from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from PySide6.QtCore import QThread, Signal


@dataclass(slots=True)
class SpeechRecognitionConfig:
    # ---------------------------------------------------------
    # Whisper
    # ---------------------------------------------------------

    # "medium" is a good starting point.
    # You can later test "turbo" as well.
    model_name: str = os.environ.get(
        "HISTORIA_WHISPER_MODEL",
        "medium",
    )

    # You requested English.
    language: str = "en"

    # Use your RTX 5070 Ti.
    device: str = "cuda"

    # FP16 is a good choice for your NVIDIA GPU.
    compute_type: str = "float16"

    # Whisper decoding.
    beam_size: int = 5

    # ---------------------------------------------------------
    # Microphone
    # ---------------------------------------------------------

    sample_rate: int = 16000

    # Small chunks are used ONLY for microphone capture.
    # Whisper does not run every 32 ms.
    chunk_seconds: float = 0.032

    # ---------------------------------------------------------
    # Streaming / buffering
    # ---------------------------------------------------------

    # Whisper is run approximately every 0.7 seconds.
    update_interval_seconds: float = 0.7

    # Maximum amount of recent speech given to Whisper.
    window_seconds: float = 5.0

    # Keep some audio before speech was detected.
    pre_roll_seconds: float = 0.5

    # ---------------------------------------------------------
    # End-of-speech
    # ---------------------------------------------------------

    # Finalize after this much silence.
    silence_seconds: float = 0.8

    # ---------------------------------------------------------
    # Queue
    # ---------------------------------------------------------

    # Maximum microphone backlog.
    # Prevents unlimited RAM growth if Whisper temporarily
    # becomes slower than real-time.
    max_queue_chunks: int = 300

    # ---------------------------------------------------------
    # VAD
    # ---------------------------------------------------------

    # We use a lightweight RMS gate before sending audio
    # into the Whisper pipeline.
    #
    # This is NOT the main Whisper VAD.
    # It is only used to decide when to start/end a speech
    # utterance.
    speech_threshold: float = 0.008

    # ---------------------------------------------------------
    # Stable text
    # ---------------------------------------------------------

    # Number of consecutive compatible Whisper results required
    # before text is considered stable.
    stable_iterations: int = 2


class SpeechRecognitionWorker(QThread):
    """
    Real-time microphone -> Whisper speech recognition worker.

    Architecture:

        Microphone
            |
            v
        sounddevice callback
            |
            v
        audio queue
            |
            v
        SpeechRecognitionWorker
            |
            +--> speech buffer
            |
            +--> Whisper every ~0.7 sec
            |
            v
        stable text
            |
            +--> partial_text
            |
            +--> final_text
    """

    partial_text = Signal(str)
    final_text = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        config: Optional[SpeechRecognitionConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config or SpeechRecognitionConfig()

        self._stop_event = threading.Event()

        # Microphone -> worker queue.
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=self.config.max_queue_chunks
        )

        # Used by the sounddevice callback to report errors.
        self._stream_error: Optional[str] = None

    # =========================================================
    # Public control
    # =========================================================

    def stop(self) -> None:
        self._stop_event.set()

    # =========================================================
    # Audio callback
    # =========================================================

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """
        Runs inside sounddevice's audio callback.

        IMPORTANT:
        Never run Whisper here.

        The callback must remain extremely lightweight.
        """

        if status:
            # Don't immediately fail the application because
            # sounddevice reports an overflow/underflow.
            #
            # We simply continue receiving audio.
            pass

        if self._stop_event.is_set():
            return

        try:
            audio = np.asarray(
                indata[:, 0],
                dtype=np.float32,
            ).copy()

            self._audio_queue.put_nowait(audio)

        except queue.Full:
            # If Whisper temporarily falls behind, discard the
            # oldest real-time opportunity rather than blocking
            # the microphone callback.
            #
            # Blocking here could cause an audio overflow.
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self._audio_queue.put_nowait(audio)
            except queue.Full:
                pass

        except Exception as exc:
            self._stream_error = str(exc)

    # =========================================================
    # Audio helpers
    # =========================================================

    @staticmethod
    def _chunk_energy(audio: np.ndarray) -> float:
        """
        Calculate RMS energy.

        This is only used as a lightweight speech gate.
        Whisper's VAD still handles the actual transcription.
        """

        if audio.size == 0:
            return 0.0

        audio = audio.astype(
            np.float32,
            copy=False,
        )

        return float(
            np.sqrt(
                np.mean(
                    np.square(audio),
                    dtype=np.float32,
                ),
                dtype=np.float32,
            )
        )

    @staticmethod
    def _concatenate(
        chunks: list[np.ndarray],
    ) -> np.ndarray:
        if not chunks:
            return np.empty(
                (0,),
                dtype=np.float32,
            )

        return np.concatenate(chunks).astype(
            np.float32,
            copy=False,
        )

    # =========================================================
    # Text helpers
    # =========================================================

    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        Normalize text for comparison.

        We do NOT change the actual emitted text.
        """

        return " ".join(text.strip().split()).lower()

    @staticmethod
    def _common_prefix(
        first: str,
        second: str,
    ) -> str:
        """
        Find a common word-level prefix.

        Example:

            first  = "hello how are you"
            second = "hello how are you doing"

            result = "hello how are you"
        """

        first_words = first.strip().split()
        second_words = second.strip().split()

        count = min(
            len(first_words),
            len(second_words),
        )

        common: list[str] = []

        for index in range(count):
            if (
                SpeechRecognitionWorker._normalize_text(
                    first_words[index]
                )
                != SpeechRecognitionWorker._normalize_text(
                    second_words[index]
                )
            ):
                break

            common.append(first_words[index])

        return " ".join(common)

    # =========================================================
    # Whisper
    # =========================================================

    def _transcribe_audio(
        self,
        model: WhisperModel,
        audio: np.ndarray,
    ) -> str:
        """
        Transcribe one rolling audio window.
        """

        if audio.size == 0:
            return ""

        try:
            segments, _ = model.transcribe(
                audio,

                # You requested English.
                language=self.config.language,

                task="transcribe",

                beam_size=self.config.beam_size,

                word_timestamps=False,

                # Important for independent rolling windows.
                condition_on_previous_text=False,

                temperature=0.0,

                # faster-whisper integrates Silero VAD.
                vad_filter=True,

                vad_parameters={
                    # Don't aggressively cut small pauses.
                    "min_silence_duration_ms": 500,
                },
            )

            # IMPORTANT:
            # faster-whisper's segments object is a generator.
            # Iterating it actually performs transcription.
            pieces = []

            for segment in segments:
                text = segment.text.strip()

                if text:
                    pieces.append(text)

            return " ".join(pieces).strip()

        except Exception as exc:
            raise RuntimeError(
                f"Whisper transcription failed: {exc}"
            ) from exc

    # =========================================================
    # Stable text handling
    # =========================================================

    def _update_stability(
        self,
        previous_text: str,
        current_text: str,
        stable_text: str,
        stable_count: int,
    ) -> tuple[str, int, str]:
        """
        Compare consecutive Whisper results.

        Returns:

            new stable text
            new stability count
            text that should be emitted as partial
        """

        if not current_text:
            return (
                stable_text,
                0,
                "",
            )

        # First result.
        if not previous_text:
            return (
                stable_text,
                1,
                current_text,
            )

        common = self._common_prefix(
            previous_text,
            current_text,
        )

        if not common:
            return (
                stable_text,
                0,
                current_text,
            )

        normalized_common = self._normalize_text(common)
        normalized_stable = self._normalize_text(stable_text)

        # If the common prefix extends our already stable text,
        # we have more confirmed material.
        if (
            normalized_common != normalized_stable
            and normalized_common.startswith(normalized_stable)
        ):
            stable_count += 1

            if stable_count >= self.config.stable_iterations:
                stable_text = common

        else:
            stable_count = 0

        return (
            stable_text,
            stable_count,
            current_text,
        )

    # =========================================================
    # Main worker
    # =========================================================

    def run(self) -> None:
        try:
            # -------------------------------------------------
            # Load Whisper
            # -------------------------------------------------

            model = WhisperModel(
                self.config.model_name,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )

            # -------------------------------------------------
            # Audio configuration
            # -------------------------------------------------

            chunk_frames = max(
                1,
                int(
                    self.config.sample_rate
                    * self.config.chunk_seconds
                ),
            )

            max_window_frames = max(
                1,
                int(
                    self.config.sample_rate
                    * self.config.window_seconds
                ),
            )

            pre_roll_frames = max(
                1,
                int(
                    self.config.sample_rate
                    * self.config.pre_roll_seconds
                ),
            )

            silence_limit_frames = max(
                1,
                int(
                    self.config.sample_rate
                    * self.config.silence_seconds
                ),
            )

            # -------------------------------------------------
            # Rolling audio buffers
            # -------------------------------------------------

            pre_roll: list[np.ndarray] = []
            pre_roll_frame_count = 0

            speech_buffer: list[np.ndarray] = []
            speech_frame_count = 0

            # -------------------------------------------------
            # Speech state
            # -------------------------------------------------

            speech_started = False

            silence_frames = 0

            # -------------------------------------------------
            # Streaming state
            # -------------------------------------------------

            last_transcription_time = time.monotonic()

            previous_partial = ""

            stable_text = ""

            stable_count = 0

            last_emitted_partial = ""

            # -------------------------------------------------
            # Open microphone
            # -------------------------------------------------

            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_frames,
                callback=self._audio_callback,
            ):
                while not self._stop_event.is_set():

                    # =========================================
                    # Get microphone audio
                    # =========================================

                    try:
                        chunk = self._audio_queue.get(
                            timeout=0.1
                        )
                    except queue.Empty:
                        continue

                    if chunk.size == 0:
                        continue

                    # =========================================
                    # Maintain pre-roll
                    # =========================================

                    pre_roll.append(chunk)
                    pre_roll_frame_count += chunk.size

                    while (
                        pre_roll_frame_count
                        > pre_roll_frames
                        and pre_roll
                    ):
                        removed = pre_roll.pop(0)
                        pre_roll_frame_count -= removed.size

                    # =========================================
                    # Lightweight speech detection
                    # =========================================

                    energy = self._chunk_energy(chunk)

                    is_voice = (
                        energy
                        >= self.config.speech_threshold
                    )

                    # =========================================
                    # Waiting for speech
                    # =========================================

                    if not speech_started:

                        if not is_voice:
                            continue

                        # Speech started.

                        speech_started = True

                        # Include audio immediately before
                        # speech started so the first word isn't
                        # clipped.
                        speech_buffer = list(pre_roll)

                        speech_frame_count = sum(
                            item.size
                            for item in speech_buffer
                        )

                        silence_frames = 0

                        previous_partial = ""

                        stable_text = ""

                        stable_count = 0

                        last_emitted_partial = ""

                        last_transcription_time = (
                            time.monotonic()
                        )

                    # =========================================
                    # Add current audio
                    # =========================================

                    speech_buffer.append(chunk)
                    speech_frame_count += chunk.size

                    # =========================================
                    # Rolling window
                    # =========================================

                    while (
                        speech_frame_count
                        > max_window_frames
                        and speech_buffer
                    ):
                        removed = speech_buffer.pop(0)
                        speech_frame_count -= removed.size

                    # =========================================
                    # Silence tracking
                    # =========================================

                    if is_voice:
                        silence_frames = 0
                    else:
                        silence_frames += chunk.size

                    # =========================================
                    # Periodic Whisper update
                    # =========================================

                    now = time.monotonic()

                    should_transcribe = (
                        now - last_transcription_time
                        >= self.config.update_interval_seconds
                    )

                    if (
                        should_transcribe
                        and speech_buffer
                    ):
                        audio = self._concatenate(
                            speech_buffer
                        )

                        partial = self._transcribe_audio(
                            model,
                            audio,
                        )

                        if partial:
                            (
                                stable_text,
                                stable_count,
                                output_text,
                            ) = self._update_stability(
                                previous_partial,
                                partial,
                                stable_text,
                                stable_count,
                            )

                            previous_partial = partial

                            # ---------------------------------
                            # Emit partial result
                            # ---------------------------------

                            if (
                                output_text
                                and output_text
                                != last_emitted_partial
                            ):
                                self.partial_text.emit(
                                    output_text
                                )

                                last_emitted_partial = (
                                    output_text
                                )

                        last_transcription_time = (
                            time.monotonic()
                        )

                    # =========================================
                    # End of speech
                    # =========================================

                    if (
                        speech_started
                        and silence_frames
                        >= silence_limit_frames
                    ):
                        break

            # =================================================
            # Final transcription
            # =================================================

            if speech_buffer:

                final_audio = self._concatenate(
                    speech_buffer
                )

                final_text = self._transcribe_audio(
                    model,
                    final_audio,
                )

            else:
                final_text = ""

            # Fallback to last partial result.
            if not final_text:
                final_text = previous_partial

            final_text = final_text.strip()

            if final_text:
                self.final_text.emit(
                    final_text
                )

        except Exception as exc:
            self.failed.emit(
                str(exc)
            )