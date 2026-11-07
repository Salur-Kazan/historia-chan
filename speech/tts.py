from __future__ import annotations

import importlib
import os
import queue
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd

from PySide6.QtCore import QObject, QThread, Signal


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(slots=True)
class TTSConfig:
    voice: str = os.environ.get(
        "HISTORIA_KOKORO_VOICE",
        "zf_xiaoyi",
    )

    # Historia speaks English. Keep the English Kokoro phonemizer even when
    # using a different voice pack such as zf_xiaoyi. The voice and text
    # language are intentionally independent here.
    language_code: str = os.environ.get(
        "HISTORIA_KOKORO_LANGUAGE",
        "a",
    )

    speed: float = float(
        os.environ.get(
            "HISTORIA_KOKORO_SPEED",
            "1.0",
        )
    )

    sample_rate: int = int(
        os.environ.get(
            "HISTORIA_KOKORO_SAMPLE_RATE",
            "24000",
        )
    )

    # Prevent tiny fragments from being sent to Kokoro.
    min_sentence_length: int = 20

    # If the LLM creates a very long sentence without
    # punctuation, force a split.
    max_buffer_length: int = 250

    # Emitted when a chunk of 16-bit LE PCM audio is ready.
    #   bytes  = raw PCM sample data (mono, little-endian)
    #   int    = sample rate in Hz (e.g. 24000 for Kokoro)
    audio_data_ready = Signal(bytes, int)
# ============================================================
# AUDIO SILENCE TRIMMING
# ============================================================

def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold_ratio: float = 0.035,
    minimum_rms: float = 0.0035,
    frame_ms: float = 8.0,
    padding_ms: float = 8.0,
) -> np.ndarray:
    """Trim leading/trailing silence without touching pauses in the middle.

    Kokoro voices can have different loudness envelopes. Peak-based trimming
    is therefore unreliable for some voices (notably multilingual voices).
    This uses short-frame RMS energy with an adaptive threshold based on the
    generated waveform's own peak RMS.
    """
    audio = np.asarray(
        audio,
        dtype=np.float32,
    ).reshape(-1)

    if audio.size == 0:
        return audio

    frame_size = max(1, int(sample_rate * frame_ms / 1000.0))
    frame_count = int(np.ceil(audio.size / frame_size))

    rms_values = np.empty(
        frame_count,
        dtype=np.float32,
    )

    for index in range(frame_count):
        start = index * frame_size
        end = min(audio.size, start + frame_size)
        frame = audio[start:end]
        rms_values[index] = float(
            np.sqrt(np.mean(frame * frame))
        )

    peak_rms = float(rms_values.max())

    if peak_rms <= 0.0:
        return np.empty((0,), dtype=np.float32)

    threshold = max(
        minimum_rms,
        peak_rms * threshold_ratio,
    )

    audible_frames = np.flatnonzero(
        rms_values >= threshold
    )

    if audible_frames.size == 0:
        return np.empty((0,), dtype=np.float32)

    padding = int(
        sample_rate * padding_ms / 1000.0
    )

    start = max(
        0,
        int(audible_frames[0]) * frame_size - padding,
    )

    end = min(
        audio.size,
        (int(audible_frames[-1]) + 1) * frame_size + padding,
    )

    return audio[start:end].astype(
        np.float32,
        copy=False,
    )


# ============================================================
# KOKORO ENGINE
# ============================================================

class KokoroEngine:
    """
    Loads Kokoro once and keeps the pipeline alive.
    """

    def __init__(
        self,
        config: TTSConfig,
    ):
        self.config = config
        self.pipeline = self._load_pipeline()

    def _load_pipeline(self) -> Any:

        kokoro_module = importlib.import_module(
            "kokoro"
        )

        pipeline_cls = getattr(
            kokoro_module,
            "KPipeline",
            None,
        )

        if pipeline_cls is None:
            pipeline_cls = getattr(
                kokoro_module,
                "Kokoro",
                None,
            )

        if pipeline_cls is None:
            raise RuntimeError(
                "The installed kokoro package does not expose "
                "KPipeline or Kokoro."
            )

        # Current Kokoro API.
        try:
            return pipeline_cls(
                lang_code=self.config.language_code
            )
        except TypeError:
            pass

        # Alternate API.
        try:
            return pipeline_cls(
                self.config.language_code
            )
        except TypeError:
            pass

        return pipeline_cls()

    def generate(
        self,
        text: str,
    ):
        return self.pipeline(
            text,
            voice=self.config.voice,
            speed=self.config.speed,
        )


# ============================================================
# SENTENCE BUFFER
# ============================================================

class SentenceBuffer:
    """
    Collects streamed LLM text and emits complete sentences.

    Example:

        "Hello"
        ", how are"
        " you?"

    becomes:

        "Hello, how are you?"
    """

    def __init__(
        self,
        min_sentence_length: int = 20,
        max_buffer_length: int = 250,
    ):
        self.buffer = ""

        self.min_sentence_length = (
            min_sentence_length
        )

        self.max_buffer_length = (
            max_buffer_length
        )

    def add(
        self,
        text: str,
    ) -> list[str]:

        if not text:
            return []

        self.buffer += text

        sentences: list[str] = []

        while True:

            sentence = self._extract_sentence()

            if sentence is None:
                break

            sentences.append(sentence)

        # Don't wait forever for punctuation.
        if (
            len(self.buffer)
            >= self.max_buffer_length
        ):

            forced = self._force_split()

            if forced:
                sentences.append(forced)

        return sentences

    def _extract_sentence(
        self,
    ) -> str | None:

        if not self.buffer.strip():

            self.buffer = ""

            return None

        # Match sentence endings:
        #
        # Hello.
        # Hello!
        # Hello?
        # "Hello."
        # Hello...)
        match = re.search(
            r"""[.!?]+["'\u2019\u201d\u00bb)]*(?:\s+|$)""",
            self.buffer,
        )

        if match:

            end = match.end()

            candidate = (
                self.buffer[:end].strip()
            )

            # Avoid producing very tiny fragments.
            if (
                len(candidate)
                >= self.min_sentence_length
                or len(self.buffer.strip())
                <= len(candidate)
            ):

                self.buffer = (
                    self.buffer[end:].lstrip()
                )

                return candidate

        # Paragraph break.
        paragraph_match = re.search(
            r"\n\s*\n",
            self.buffer,
        )

        if paragraph_match:

            candidate = (
                self.buffer[
                    :paragraph_match.start()
                ].strip()
            )

            if candidate:

                self.buffer = (
                    self.buffer[
                        paragraph_match.end():
                    ].lstrip()
                )

                return candidate

        return None

    def _force_split(
        self,
    ) -> str | None:

        if (
            len(self.buffer)
            < self.max_buffer_length
        ):
            return None

        target = (
            self.max_buffer_length // 2
        )

        split_position = self.buffer.find(
            " ",
            target,
        )

        if split_position == -1:

            split_position = self.buffer.rfind(
                " ",
                0,
                target,
            )

        if split_position == -1:
            return None

        candidate = (
            self.buffer[
                :split_position
            ].strip()
        )

        self.buffer = (
            self.buffer[
                split_position:
            ].lstrip()
        )

        return candidate

    def flush(self) -> str | None:

        remaining = self.buffer.strip()

        self.buffer = ""

        if remaining:
            return remaining

        return None


# ============================================================
# STREAMING KOKORO
# ============================================================

class KokoroTTS(QObject):

    failed = Signal(str)

    sentence_started = Signal(str)
    sentence_finished = Signal(str)

    # Emitted at the exact beginning/end of audible playback.
    speech_started = Signal(str)
    speech_finished = Signal(str)

    def __init__(
        self,
        config: TTSConfig | None = None,
    ):
        super().__init__()

        self.config = config or TTSConfig()

        # IMPORTANT:
        # Load Kokoro only once.
        self.engine = KokoroEngine(
            self.config
        )

        self.sentence_queue: queue.Queue[
            str | None
        ] = queue.Queue()

        # Queue entries are either:
        #   None                         -> response boundary marker
        #   ("start", sentence)         -> begin audible playback
        #   ("audio", audio, rate)      -> one audio chunk
        #   ("end", sentence)           -> end audible playback
        self.audio_queue: queue.Queue[tuple | None] = queue.Queue()

        self.sentence_buffer = SentenceBuffer(
            min_sentence_length=(
                self.config.min_sentence_length
            ),
            max_buffer_length=(
                self.config.max_buffer_length
            ),
        )

        self.synthesis_thread = threading.Thread(
            target=self._synthesis_loop,
            daemon=True,
            name="Kokoro-Synthesis",
        )

        self.playback_thread = threading.Thread(
            target=self._playback_loop,
            daemon=True,
            name="Kokoro-Playback",
        )

        self.synthesis_thread.start()
        self.playback_thread.start()

    # ========================================================
    # FEED LLM TEXT
    # ========================================================

    def feed_text(
        self,
        text: str,
    ) -> None:

        if not text:
            return

        sentences = self.sentence_buffer.add(
            text
        )

        for sentence in sentences:

            self.sentence_queue.put(
                sentence
            )

    # ========================================================
    # LLM FINISHED
    # ========================================================

    def finish_response(self) -> None:

        remaining = (
            self.sentence_buffer.flush()
        )

        if remaining:

            self.sentence_queue.put(
                remaining
            )

        # Tell synthesis thread this response
        # has ended.
        self.sentence_queue.put(None)

    # ========================================================
    # STOP
    # ========================================================

    def stop(self) -> None:

        self._clear_queue(
            self.sentence_queue
        )

        self._clear_queue(
            self.audio_queue
        )

        try:
            sd.stop()
        except Exception:
            pass

        self.sentence_buffer.flush()

    # ========================================================
    # SYNTHESIS THREAD
    # ========================================================

    def _synthesis_loop(self) -> None:

        while True:

            sentence = self.sentence_queue.get()

            if sentence is None:
                self.audio_queue.put(None)
                continue

            try:
                self.sentence_started.emit(sentence)

                generated = self.engine.generate(sentence)

                sample_rate = self.config.sample_rate
                chunks: list[np.ndarray] = []

                for item in generated:
                    audio_chunk, chunk_rate = self._extract_audio(item)

                    if chunk_rate is not None:
                        sample_rate = chunk_rate

                    if audio_chunk.size == 0:
                        continue

                    chunks.append(audio_chunk)

                if not chunks:
                    self.sentence_finished.emit(sentence)
                    continue

                # zf_xiaoyi has a different onset/offset envelope from af_heart.
                # Keep the text phonemizer in English, but use slightly more
                # sensitive outer-silence detection for this voice.
                sentence_audio = np.concatenate(chunks)

                is_xiaoyi = self.config.voice.lower() == "zf_xiaoyi"

                sentence_audio = trim_silence(
                    sentence_audio,
                    sample_rate,
                    threshold_ratio=0.022 if is_xiaoyi else 0.035,
                    minimum_rms=0.0020 if is_xiaoyi else 0.0035,
                    frame_ms=6.0 if is_xiaoyi else 8.0,
                    padding_ms=250.0 if is_xiaoyi else 8.0,
                )

                if sentence_audio.size == 0:
                    self.sentence_finished.emit(sentence)
                    continue

                # The entire sentence is already synthesized before this point,
                # so the start marker now lands immediately before the first
                # audible sample is sent to the playback thread.
                self.audio_queue.put((
                    "start",
                    sentence,
                ))

                self.audio_queue.put((
                    "audio",
                    sentence_audio,
                    sample_rate,
                ))

                # Stop the face immediately after the trimmed waveform ends.
                self.audio_queue.put((
                    "end",
                    sentence,
                ))

                self.sentence_finished.emit(sentence)

            except Exception as exc:
                self.failed.emit(
                    f"Kokoro synthesis error: {exc}"
                )

    # ========================================================
    # PLAYBACK THREAD
    # ========================================================

    def _playback_loop(self) -> None:

        while True:

            item = (
                self.audio_queue.get()
            )

            if item is None:
                continue

            try:

                kind = item[0]

                if kind == "start":
                    self.speech_started.emit(
                        item[1]
                    )
                    continue

                if kind == "end":
                    self.speech_finished.emit(
                        item[1]
                    )
                    continue

                if kind != "audio":
                    continue

                _, audio, sample_rate = item

                sd.play(
                    audio,
                    sample_rate,
                    blocking=True,
                )

                # Emit PCM to the browser for lip-sync.
                # This is optional — if the signal isn't wired up
                # yet, just skip silently. Local playback already
                # succeeded above.
                try:
                    pcm_bytes = (audio * 32767).astype(np.int16).tobytes()
                    self.audio_data_ready.emit(pcm_bytes, sample_rate)
                except Exception:
                    pass

            except Exception as exc:

                self.failed.emit(
                    f"Audio playback error: {exc}"
                )

    # ========================================================
    # AUDIO EXTRACTION
    # ========================================================

    def _extract_audio(
        self,
        item: Any,
    ) -> tuple[np.ndarray, int | None]:

        if hasattr(item, "audio"):

            audio = np.asarray(
                getattr(item, "audio"),
                dtype=np.float32,
            )

            sample_rate = getattr(
                item,
                "sample_rate",
                None,
            )

            return (
                audio.reshape(-1),
                (
                    int(sample_rate)
                    if sample_rate is not None
                    else None
                ),
            )

        if isinstance(item, tuple):

            audio_candidate = None
            sample_rate = None

            for value in item:

                if isinstance(
                    value,
                    (int, float),
                ):

                    sample_rate = int(value)

                elif audio_candidate is None:

                    audio_candidate = value

            if audio_candidate is None:

                return (
                    np.empty(
                        (0,),
                        dtype=np.float32,
                    ),
                    sample_rate,
                )

            return (
                np.asarray(
                    audio_candidate,
                    dtype=np.float32,
                ).reshape(-1),
                sample_rate,
            )

        return (
            np.asarray(
                item,
                dtype=np.float32,
            ).reshape(-1),
            None,
        )

    # ========================================================
    # CLEAR QUEUE
    # ========================================================

    @staticmethod
    def _clear_queue(
        q: queue.Queue,
    ) -> None:

        while True:

            try:
                q.get_nowait()

            except queue.Empty:
                break


# ============================================================
# COMPATIBILITY WORKER
# ============================================================

class SpeechPlaybackWorker(QThread):

    failed = Signal(str)

    def __init__(
        self,
        text: str,
        config: TTSConfig | None = None,
    ) -> None:

        super().__init__()

        self.text = text.strip()

        self.config = (
            config or TTSConfig()
        )

    def run(self) -> None:

        try:

            if not self.text:
                return

            tts = KokoroTTS(
                self.config
            )

            tts.failed.connect(
                self.failed.emit
            )

            tts.feed_text(
                self.text
            )

            tts.finish_response()

            while True:

                if (
                    tts.sentence_queue.empty()
                    and tts.audio_queue.empty()
                ):
                    break

                self.msleep(50)

        except Exception as exc:

            self.failed.emit(
                str(exc)
            )