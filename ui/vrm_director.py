"""VRM animation & facial expression director and developer tool panel.

This module owns three things:
  1. Persistent animation settings (``config/vrm_animations.json``) —
     which ``.vrma`` files in ``assets/vrma/`` are enabled, their roles
     (Chat, Thinking, Idle), and their paired facial expressions.
  2. Context-driven reaction resolution — both a compact LLM stage-tag
     parser (``[mood:happy, anim:Clapping]`` stripped before display/TTS)
     and a multilingual (English + Turkish) heuristic fallback, with
     random selection when multiple animations share the same context
     (such as ``Showcase.vrma`` and ``Spin.vrma``).
  3. ``VrmDevPanel`` — a toggleable developer tool overlay on the Model
     page where you can preview any ``.vrma`` animation (with its paired
     facial expression), test expression sliders, and toggle animations.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)


# ============================================================
# CONSTANTS & ANIMATION ROLES
# ============================================================

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "relaxed",
    "surprised",
)

EMOTION_SYNONYMS: dict[str, str] = {
    "neutral": "neutral",
    "calm": "relaxed",
    "chill": "relaxed",
    "relaxed": "relaxed",
    "fun": "relaxed",
    "amused": "relaxed",
    "warm": "relaxed",
    "happy": "happy",
    "joy": "happy",
    "joyful": "happy",
    "cheerful": "happy",
    "excited": "happy",
    "proud": "happy",
    "smile": "happy",
    "sad": "sad",
    "sorrow": "sad",
    "sorry": "sad",
    "apologetic": "sad",
    "concerned": "sad",
    "worried": "sad",
    "melancholy": "sad",
    "angry": "angry",
    "annoyed": "angry",
    "irritated": "angry",
    "frustrated": "angry",
    "mad": "angry",
    "surprised": "surprised",
    "surprise": "surprised",
    "shocked": "surprised",
    "amazed": "surprised",
    "curious": "surprised",
}

EMOTION_DEFAULT_WEIGHTS: dict[str, float] = {
    "neutral": 0.0,
    "happy": 0.78,
    "sad": 0.75,
    "angry": 0.80,
    "relaxed": 0.68,
    "surprised": 0.85,
}

# Thinking state animation (looped while generating a reply)
THINKING_ANIMATION: str = "Thinking.vrma"

# Chat-context animations and when Historia should trigger each one
CHAT_ANIMATION_DESCRIPTIONS: dict[str, str] = {
    "Angry.vrma": "when you feel angry, annoyed, or frustrated",
    "Blush.vrma": "when the user compliments you or says something sweet about you",
    "Clapping.vrma": "when you congratulate or praise the user for something they did",
    "Goodbye.vrma": "when the user says they are leaving or saying goodbye",
    "Jump.vrma": "when you feel big excitement, hype, or hear awesome good news",
    "ModelPose.vrma": "when you are talking about yourself or how good you are at something",
    "PeaceSign.vrma": "for cheerful agreement, 'got it / no problem / all set!', or wrapping up a task",
    "Sad.vrma": "when you feel sad, sympathetic, or apologetic",
    "Shoot.vrma": "for playful teasing, jokes, or 'nailed it / right on target!' moments",
    "Showcase.vrma": "when you are talking about yourself or how good you are at something",
    "Sleepy.vrma": "when either you or the user mentions being tired, sleepy, or going to bed",
    "Spin.vrma": "when you are talking about yourself or how good you are at something",
    "Surprised.vrma": "when you are surprised, shocked, or amazed",
}

# Animations that serve the same context and are chosen randomly among enabled peers
SHARED_CONTEXT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("Showcase.vrma", "Spin.vrma", "ModelPose.vrma"),
)

# Idle animations played randomly with a random chance after > 1 minute of inactivity
IDLE_POOL_ANIMATIONS: tuple[str, ...] = (
    "LookAround.vrma",
    "Relax.vrma",
    "Sleepy.vrma",
    "Squat.vrma",
)

# Paired facial expression (emotion, weight) played whenever each VRMA runs
ANIMATION_EXPRESSIONS: dict[str, tuple[str, float]] = {
    "Angry.vrma": ("angry", 0.88),
    "Blush.vrma": ("happy", 0.68),
    "Clapping.vrma": ("happy", 0.85),
    "Goodbye.vrma": ("happy", 0.65),
    "Greeting.vrma": ("happy", 0.75),
    "Jump.vrma": ("happy", 0.85),
    "LookAround.vrma": ("surprised", 0.35),
    "ModelPose.vrma": ("happy", 0.38),
    "PeaceSign.vrma": ("happy", 0.80),
    "Reading (Loop).vrma": ("relaxed", 0.50),
    "Relax.vrma": ("relaxed", 0.85),
    "Sad.vrma": ("sad", 0.85),
    "Shoot.vrma": ("happy", 0.42),
    "Showcase.vrma": ("happy", 0.78),
    "Sleepy.vrma": ("relaxed", 0.72),
    "Spin.vrma": ("happy", 0.82),
    "Squat.vrma": ("relaxed", 0.55),
    "Surprised.vrma": ("surprised", 0.88),
    "TetorisDance.vrma": ("happy", 0.90),
    "Thinking.vrma": ("relaxed", 0.22),
    "idle.vrma": ("neutral", 0.0),
}

# Default enabled set: all chat animations + Thinking + all idle animations (deduped)
RECOMMENDED_ENABLED_ANIMATIONS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *CHAT_ANIMATION_DESCRIPTIONS.keys(),
            THINKING_ANIMATION,
            *IDLE_POOL_ANIMATIONS,
        )
    )
)

# Expressions driven by lip-sync or automatic blinking — hidden from the
# manual emotion sliders by default to keep the panel focused on emotions.
_INTERNAL_EXPRESSION_LOWER: frozenset[str] = frozenset(
    {
        "aa",
        "ih",
        "ou",
        "ee",
        "oh",
        "a",
        "i",
        "u",
        "e",
        "o",
        "blink",
        "blinkleft",
        "blinkright",
        "blink_l",
        "blink_r",
        "lookup",
        "lookdown",
        "lookleft",
        "lookright",
    }
)


# ============================================================
# DATA STRUCTURES & CONFIG
# ============================================================

@dataclass(slots=True)
class VrmReaction:
    emotion: str = "neutral"
    weight: float = 0.0
    animation: str | None = None
    source: str = "context"


def get_animation_expression(filename: str | None) -> tuple[str, float]:
    """Return the paired ``(emotion, weight)`` for a VRMA filename."""
    if not filename:
        return ("neutral", 0.0)
    if filename in ANIMATION_EXPRESSIONS:
        return ANIMATION_EXPRESSIONS[filename]
    lower = filename.lower()
    for key, pair in ANIMATION_EXPRESSIONS.items():
        if key.lower() == lower:
            return pair
    return ("neutral", 0.0)


def animation_role_tag(filename: str) -> str:
    """Return a short human-readable role badge for the Dev Tool list."""
    if filename == THINKING_ANIMATION:
        return "Think"
    in_chat = filename in CHAT_ANIMATION_DESCRIPTIONS
    in_idle = filename in IDLE_POOL_ANIMATIONS
    if in_chat and in_idle:
        return "Both"
    if in_chat:
        return "Chat"
    if in_idle:
        return "Idle"
    return ""


def discover_vrma_files(vrma_dir: Path) -> list[str]:
    """Return sorted ``.vrma`` filenames inside ``vrma_dir``."""
    if not vrma_dir.is_dir():
        return []
    files = [
        p.name
        for p in vrma_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".vrma"
    ]
    files.sort(key=lambda s: s.lower())
    return files


class VrmAnimationConfig:
    """Loads and saves user-selected VRMA animations and reactivity settings."""

    def __init__(self, project_root: Path, config_dir: Path | None = None) -> None:
        self.project_root = Path(project_root)
        self.vrma_dir = self.project_root / "assets" / "vrma"
        self._bundled_config_path = self.project_root / "config" / "vrm_animations.json"
        cfg_root = Path(config_dir) if config_dir is not None else (self.project_root / "config")
        self.config_path = cfg_root / "vrm_animations.json"

        self.auto_react_enabled: bool = True
        self.enabled_animations: list[str] = []
        self.load()

    def available_animations(self) -> list[str]:
        return discover_vrma_files(self.vrma_dir)

    def recommended_animations(self) -> list[str]:
        available = set(self.available_animations())
        return [name for name in RECOMMENDED_ENABLED_ANIMATIONS if name in available]

    def load(self) -> None:
        available = self.available_animations()
        available_set = set(available)

        source_path = self.config_path if self.config_path.is_file() else self._bundled_config_path
        if source_path.is_file():
            try:
                data = json.loads(source_path.read_text(encoding="utf-8"))
                self.auto_react_enabled = bool(
                    data.get("auto_react_enabled", True)
                )
                saved = data.get("enabled_animations")
                if isinstance(saved, list):
                    self.enabled_animations = [
                        str(item)
                        for item in saved
                        if str(item) in available_set
                    ]
                    return
            except Exception:
                pass

        # Default first-run selection
        self.auto_react_enabled = True
        self.enabled_animations = self.recommended_animations()

    def save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "auto_react_enabled": bool(self.auto_react_enabled),
            "enabled_animations": list(self.enabled_animations),
        }
        self.config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def is_enabled(self, filename: str) -> bool:
        return filename in self.enabled_animations

    def enabled_chat_animations(self) -> list[str]:
        """Enabled animations intended for conversational context triggers."""
        idle_set = set(IDLE_POOL_ANIMATIONS)
        return [
            fn
            for fn in self.enabled_animations
            if fn != THINKING_ANIMATION
            and fn != "idle.vrma"
            and (fn in CHAT_ANIMATION_DESCRIPTIONS or fn not in idle_set)
        ]

    def enabled_idle_animations(self) -> list[str]:
        """Enabled animations in the >1 minute idle pool."""
        idle_set = set(IDLE_POOL_ANIMATIONS)
        return [fn for fn in self.enabled_animations if fn in idle_set]

    def thinking_enabled(self) -> bool:
        return THINKING_ANIMATION in self.enabled_animations

    def pick_random_idle_animation(
        self,
        last_played: str | None = None,
    ) -> str | None:
        pool = self.enabled_idle_animations()
        if not pool:
            return None
        if last_played and len(pool) > 1:
            candidates = [fn for fn in pool if fn != last_played]
            if candidates:
                return random.choice(candidates)
        return random.choice(pool)

    def set_enabled(self, filename: str, enabled: bool) -> None:
        if enabled:
            if filename not in self.enabled_animations:
                self.enabled_animations.append(filename)
                self.enabled_animations.sort(key=lambda s: s.lower())
        else:
            self.enabled_animations = [
                x for x in self.enabled_animations if x != filename
            ]
        self.save()

    def set_enabled_list(self, filenames: list[str]) -> None:
        available = set(self.available_animations())
        cleaned = sorted(
            {name for name in filenames if name in available},
            key=lambda s: s.lower(),
        )
        self.enabled_animations = cleaned
        self.save()


# ============================================================
# PROMPT INSTRUCTION + TAG PARSER + CONTEXT FALLBACK
# ============================================================

_LEADING_TAG_RE = re.compile(
    r"^\s*\[([^\[\]\n]{2,120})\]\s*",
)

_PAIR_RE = re.compile(
    r"(mood|emotion|expr|expression|anim|animation)\s*[:=]\s*([A-Za-z0-9_\-\s().]+?)(?=,|;|\||$)",
    re.IGNORECASE,
)


def normalize_emotion(raw: str | None) -> str:
    if not raw:
        return "neutral"
    cleaned = re.sub(r"[^a-z]+", "", str(raw).strip().lower())
    return EMOTION_SYNONYMS.get(cleaned, "neutral")


def resolve_enabled_animation(
    raw_name: str | None,
    enabled_animations: list[str],
) -> str | None:
    """Match a requested animation name against the allowed list."""
    if not raw_name or not enabled_animations:
        return None

    candidate = str(raw_name).strip().strip("'\"")
    if not candidate or candidate.lower() in ("none", "null", "idle", "default"):
        return None

    cand_lower = candidate.lower()
    cand_stem = Path(candidate).stem.lower()
    cand_compact = re.sub(r"[^a-z0-9]+", "", cand_stem)

    for filename in enabled_animations:
        fn_lower = filename.lower()
        fn_stem = Path(filename).stem.lower()
        fn_compact = re.sub(r"[^a-z0-9]+", "", fn_stem)
        if cand_lower == fn_lower or cand_stem == fn_stem or cand_compact == fn_compact:
            return filename

    return None


def randomize_shared_context_animation(
    animation: str | None,
    enabled_animations: list[str],
) -> str | None:
    """When multiple enabled animations share a context (e.g. Showcase & Spin),
    randomly pick among the enabled peers so Historia varies her motion."""
    if not animation:
        return None
    enabled_set = set(enabled_animations)
    for group in SHARED_CONTEXT_GROUPS:
        if animation in group:
            peers = [fn for fn in group if fn in enabled_set]
            if peers:
                return random.choice(peers)
    return animation


def build_vrm_prompt_instruction(chat_animations: list[str]) -> str:
    """Build a concise system note instructing the LLM to emit a stage tag
    with exact context rules for each enabled chat animation."""
    lines = [
        "Avatar expression tag:",
        "Begin every reply with one short bracketed tag showing your facial "
        "expression (and optionally one body animation when the moment fits), "
        "then write your reply normally.",
        "Format: [mood:<emotion>] or [mood:<emotion>, anim:<animation>]",
        "Valid emotions: neutral, happy, sad, angry, relaxed, surprised.",
    ]

    if chat_animations:
        lines.append("Optional body animations (use ONLY when the context matches):")
        for fn in chat_animations:
            stem = Path(fn).stem
            desc = CHAT_ANIMATION_DESCRIPTIONS.get(fn)
            if desc:
                lines.append(f"- {stem}: {desc}")
            else:
                lines.append(f"- {stem}")
    else:
        lines.append("Do not include an anim field.")

    lines.append(
        "For ordinary replies where none of those moments apply, use only "
        "[mood:<emotion>] with no anim. Never mention or explain this tag."
    )
    return "\n".join(lines)


def parse_reply_directive(
    text: str,
    chat_animations: list[str],
) -> tuple[str, VrmReaction | None]:
    """Strip a leading ``[mood:..., anim:...]`` tag and return ``(clean, reaction)``."""
    if not text:
        return "", None

    match = _LEADING_TAG_RE.match(text)
    if not match:
        return text, None

    inner = match.group(1)
    pairs = _PAIR_RE.findall(inner)

    if not pairs:
        bare = inner.strip().lower()
        if bare in EMOTION_SYNONYMS:
            emotion = EMOTION_SYNONYMS[bare]
            clean = text[match.end():].lstrip()
            return clean, VrmReaction(
                emotion=emotion,
                weight=EMOTION_DEFAULT_WEIGHTS.get(emotion, 0.0),
                animation=None,
                source="llm_tag",
            )
        return text, None

    emotion = "neutral"
    emotion_explicit = False
    animation: str | None = None

    for key, val in pairs:
        k = key.strip().lower()
        v = val.strip()
        if k in ("mood", "emotion", "expr", "expression"):
            emotion = normalize_emotion(v)
            emotion_explicit = True
        elif k in ("anim", "animation"):
            resolved = resolve_enabled_animation(v, chat_animations)
            animation = randomize_shared_context_animation(resolved, chat_animations)

    weight = EMOTION_DEFAULT_WEIGHTS.get(emotion, 0.0)

    # Always apply the animation's tuned facial expression weight when paired
    # (for example Shoot and ModelPose intentionally use a subtler smile).
    if animation:
        anim_emotion, anim_weight = get_animation_expression(animation)
        if not emotion_explicit or emotion == "neutral" or emotion == anim_emotion:
            if anim_emotion != "neutral":
                emotion = anim_emotion
                weight = anim_weight

    clean = text[match.end():].lstrip()
    return clean, VrmReaction(
        emotion=emotion,
        weight=weight,
        animation=animation,
        source="llm_tag",
    )


class StreamingTagFilter:
    """Strips ``[mood:..., anim:...]`` directives anywhere in a streamed turn.

    Works seamlessly whether tokens arrive one character at a time or
    as a full reply in a single chunk, including multi-round tool turns
    where later rounds emit a fresh ``[mood:...]`` tag after tool calls.
    """

    def __init__(self, chat_animations: list[str]) -> None:
        self.chat_animations = list(chat_animations)
        self._in_bracket = False
        self._buffer = ""
        self._strip_ws_after_tag = False
        self._need_separator = False
        self._has_emitted_text = False
        self._last_emitted_char = ""
        self.reaction: VrmReaction | None = None

    def _emit_text(self, text: str) -> str:
        if not text:
            return ""
        out = text
        if self._strip_ws_after_tag:
            out = out.lstrip()
            if not out:
                return ""
            self._strip_ws_after_tag = False
            if self._need_separator:
                self._need_separator = False
                if self._has_emitted_text and not self._last_emitted_char.isspace():
                    out = "\n\n" + out

        self._has_emitted_text = True
        self._last_emitted_char = out[-1]
        return out

    def feed(self, token: str) -> str:
        if not token:
            return ""

        out_parts: list[str] = []
        pending = token

        while pending:
            if not self._in_bracket:
                if self._strip_ws_after_tag:
                    stripped = pending.lstrip()
                    if not stripped:
                        break
                    pending = stripped

                lt_idx = pending.find("[")
                if lt_idx == -1:
                    chunk = self._emit_text(pending)
                    if chunk:
                        out_parts.append(chunk)
                    break

                if lt_idx > 0:
                    chunk = self._emit_text(pending[:lt_idx])
                    if chunk:
                        out_parts.append(chunk)
                    pending = pending[lt_idx:]

                # Start buffering a potential directive tag at "["
                self._in_bracket = True
                self._buffer = "["
                pending = pending[1:]
                continue

            # Inside a potential "[...]" directive tag
            close_idx = pending.find("]")
            if close_idx != -1:
                self._buffer += pending[: close_idx + 1]
                pending = pending[close_idx + 1 :]
                candidate = self._buffer
                self._buffer = ""
                self._in_bracket = False

                clean, reaction = parse_reply_directive(
                    candidate,
                    self.chat_animations,
                )
                if reaction is not None:
                    self.reaction = reaction
                    self._strip_ws_after_tag = True
                    self._need_separator = self._has_emitted_text
                else:
                    chunk = self._emit_text(candidate)
                    if chunk:
                        out_parts.append(chunk)
                continue

            # No "]" in this chunk yet
            self._buffer += pending
            pending = ""

            # Safety cap: if no closing bracket within 140 chars or newline,
            # this is ordinary text, not a directive tag.
            if len(self._buffer) > 140 or "\n" in self._buffer:
                literal = self._buffer
                self._buffer = ""
                self._in_bracket = False
                chunk = self._emit_text(literal)
                if chunk:
                    out_parts.append(chunk)

        return "".join(out_parts)

    def flush(self) -> str:
        if not self._buffer:
            return ""
        literal = self._buffer
        self._buffer = ""
        self._in_bracket = False
        return self._emit_text(literal)


# ============================================================
# CONTEXTUAL FALLBACK ANALYZER (EN + TR)
# ============================================================

# Ordered (scope, keywords, emotion, candidate_animation_stems)
# scope: "user" checks user_text, "reply" checks assistant_reply, "both" checks both
_CONTEXT_RULES: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    # User says they will leave -> Goodbye
    (
        "user",
        (
            "goodbye", "bye", "gotta go", "have to go", "leaving", "see you",
            "good night", "goodnight", "heading out", "i'm off", "im off",
            "görüşürüz", "hoşça kal", "hoşçakal", "gidiyorum", "çıkıyorum",
            "iyi geceler", "bay bay",
        ),
        "happy",
        ("Goodbye",),
    ),
    # User compliments Historia -> Blush
    (
        "user",
        (
            "you are cute", "you're cute", "so cute", "pretty", "beautiful",
            "love you", "you're amazing", "you are amazing", "you're the best",
            "you are the best", "adorable", "sweetest", "smartest", "gorgeous",
            "çok tatlısın", "tatlısın", "çok güzelsin", "güzelsin",
            "seni seviyorum", "harikasın", "mükemmelsin", "en iyisisin",
        ),
        "happy",
        ("Blush",),
    ),
    # Historia congratulates the user -> Clapping
    (
        "reply",
        (
            "congrat", "well done", "great job", "good job", "proud of you",
            "you did it", "bravo", "impressive work", "nicely done",
            "tebrik", "aferin", "helal", "başardın", "harika iş", "eline sağlık",
        ),
        "happy",
        ("Clapping",),
    ),
    # Historia talks about herself / how good she is -> Showcase, Spin, or ModelPose (random)
    (
        "reply",
        (
            "i'm pretty good", "i am pretty good", "i'm great at", "i am great at",
            "i'm good at", "i am good at", "my specialty", "leave it to me",
            "of course i can", "i excel", "i'm talented", "that's what i do",
            "about myself", "i'm historia", "i am historia",
            "bu konuda iyiyim", "benim işim", "bana bırak", "uzmanlığım",
            "kendimden", "çok iyiyimdir",
        ),
        "happy",
        ("Showcase", "Spin", "ModelPose"),
    ),
    # Tired / sleepy / going to bed -> Sleepy
    (
        "both",
        (
            "sleepy", "so tired", "i'm tired", "im tired", "exhausted", "yawn",
            "going to bed", "go to bed", "need sleep", "bedtime", "half asleep",
            "uykum", "çok yorgunum", "yorgunum", "yatacağım", "uyuyacağım", "uyku",
        ),
        "relaxed",
        ("Sleepy",),
    ),
    # Big excitement / hype / good news -> Jump
    (
        "both",
        (
            "so excited", "awesome news", "great news", "let's go!", "lets go!",
            "woohoo", "yay!", "hyped", "can't wait", "cant wait", "amazing news",
            "harika haber", "çok heyecanlı", "yaşasın", "süper haber",
        ),
        "happy",
        ("Jump",),
    ),
    # Playful teasing / jokes / nailed it -> Shoot
    (
        "reply",
        (
            "nailed it", "right on target", "gotcha", "just teasing", "kidding",
            "haha", "hehe", "bullseye", "bam!", "boom!",
            "şaka", "tam isabet", "yakaladım", "takılıyorum",
        ),
        "happy",
        ("Shoot",),
    ),
    # Cheerful agreement / got it / all set -> PeaceSign
    (
        "reply",
        (
            "got it", "no problem", "all set", "you got it", "consider it done",
            "sure thing", "of course!", "happy to help", "sounds good",
            "tamamdır", "sorun değil", "hallederiz", "tabii ki", "anlaştık",
        ),
        "happy",
        ("PeaceSign",),
    ),
    # Surprise -> Surprised
    (
        "both",
        (
            "whoa", "wow", "what?!", "really?!", "no way", "seriously?!",
            "unexpected", "surpris", "shocking", "wait what", "unbelievable",
            "vay", "ciddi misin", "şaşırdım", "inanmıyorum", "yok artık",
        ),
        "surprised",
        ("Surprised",),
    ),
    # Angry -> Angry
    (
        "reply",
        (
            "angry", "annoy", "furious", "ridiculous", "unacceptable", "hate",
            "terrible", "frustrat", "ugh", "stop it", "exasperat",
            "sinir", "kızdım", "saçma", "berbat", "nefret", "bıktım",
        ),
        "angry",
        ("Angry",),
    ),
    # Sad -> Sad
    (
        "reply",
        (
            "sorry", "apolog", "sad", "unfortunately", "heartbreak", "miss you",
            "tough", "cry", "depress", "bad news", "pity", "regret",
            "üzgün", "özür", "maalesef", "kötü oldu", "ağla", "yazık",
        ),
        "sad",
        ("Sad",),
    ),
)


def infer_fallback_reaction(
    user_text: str,
    assistant_reply: str,
    chat_animations: list[str],
) -> VrmReaction:
    """Heuristic emotion & animation selector when the LLM omits a tag."""
    u = f" {user_text or ''} ".lower()
    r = f" {assistant_reply or ''} ".lower()
    both = f"{u}\n{r}"

    for scope, keywords, emotion, candidate_stems in _CONTEXT_RULES:
        haystack = u if scope == "user" else (r if scope == "reply" else both)
        if any(kw in haystack for kw in keywords):
            enabled_matches = []
            for stem in candidate_stems:
                resolved = resolve_enabled_animation(stem, chat_animations)
                if resolved and resolved not in enabled_matches:
                    enabled_matches.append(resolved)

            chosen_anim = random.choice(enabled_matches) if enabled_matches else None
            if chosen_anim:
                anim_em, anim_w = get_animation_expression(chosen_anim)
                return VrmReaction(
                    emotion=anim_em if anim_em != "neutral" else emotion,
                    weight=anim_w if anim_em != "neutral" else EMOTION_DEFAULT_WEIGHTS.get(emotion, 0.75),
                    animation=chosen_anim,
                    source="fallback",
                )
            return VrmReaction(
                emotion=emotion,
                weight=EMOTION_DEFAULT_WEIGHTS.get(emotion, 0.75),
                animation=None,
                source="fallback",
            )

    # Gentle punctuation-based mood hint
    reply_text = (assistant_reply or "").strip()
    if "!" in reply_text:
        return VrmReaction(
            emotion="happy",
            weight=0.55,
            animation=None,
            source="fallback",
        )

    return VrmReaction(emotion="neutral", weight=0.0, animation=None, source="fallback")


# ============================================================
# DEVELOPER TOOL PANEL (OVERLAY ON MODEL PAGE)
# ============================================================

class VrmDevPanel(QFrame):
    """Live developer tool for previewing VRMA clips, testing expressions,
    and selecting which animations Historia is allowed to use."""

    def __init__(
        self,
        config: VrmAnimationConfig,
        *,
        on_play_animation: Callable[[str, bool], None],
        on_return_to_idle: Callable[[], None],
        on_pause_animation: Callable[[], None],
        on_resume_animation: Callable[[], None],
        on_stop_animation: Callable[[], None],
        on_set_emotion: Callable[[str, float], None],
        on_set_expression: Callable[[str, float], None],
        on_reset_expressions: Callable[[], None],
        on_request_expressions: Callable[[Callable[[list[str]], None]], None],
        on_close: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("vrmDevPanel")

        self.config = config
        self._on_play_animation = on_play_animation
        self._on_return_to_idle = on_return_to_idle
        self._on_pause_animation = on_pause_animation
        self._on_resume_animation = on_resume_animation
        self._on_stop_animation = on_stop_animation
        self._on_set_emotion = on_set_emotion
        self._on_set_expression = on_set_expression
        self._on_reset_expressions = on_reset_expressions
        self._on_request_expressions = on_request_expressions
        self._on_close = on_close

        self._anim_checkboxes: dict[str, QCheckBox] = {}
        self._expr_sliders: dict[str, tuple[QSlider, QLabel]] = {}
        self._updating_sliders = False

        self.setFixedWidth(350)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # ---- Header ----
        header = QHBoxLayout()
        header.setSpacing(6)

        title = QLabel("VRM Dev Tools")
        title.setObjectName("vrmDevTitle")
        header.addWidget(title, 1)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("vrmDevSmallBtn")
        self.refresh_button.clicked.connect(self.refresh_all)
        header.addWidget(self.refresh_button)

        self.close_button = QPushButton("×")
        self.close_button.setObjectName("vrmDevSmallBtn")
        self.close_button.setFixedWidth(28)
        self.close_button.clicked.connect(self._on_close)
        header.addWidget(self.close_button)

        root.addLayout(header)

        # ---- Status ----
        self.status_label = QLabel("Idle — click any animation to preview.")
        self.status_label.setObjectName("vrmDevStatus")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        # ---- Auto-react toggle ----
        self.auto_react_checkbox = QCheckBox(
            "React to chat, thinking & idle (>1 min)"
        )
        self.auto_react_checkbox.setObjectName("vrmDevCheckbox")
        self.auto_react_checkbox.setChecked(self.config.auto_react_enabled)
        self.auto_react_checkbox.stateChanged.connect(self._on_auto_react_toggled)
        root.addWidget(self.auto_react_checkbox)

        # ---- Scrollable body ----
        scroll = QScrollArea()
        scroll.setObjectName("vrmDevScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        body = QWidget()
        body.setObjectName("vrmDevBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 4, 0)
        body_layout.setSpacing(10)

        # ============================================
        # SECTION 1: VRMA ANIMATIONS
        # ============================================
        anim_header = QLabel("VRMA Animations  (tick = enabled)")
        anim_header.setObjectName("vrmDevSection")
        body_layout.addWidget(anim_header)

        playback_row = QHBoxLayout()
        playback_row.setSpacing(4)

        self.loop_checkbox = QCheckBox("Loop")
        self.loop_checkbox.setObjectName("vrmDevCheckbox")
        self.loop_checkbox.setToolTip(
            "When unticked, playing an animation runs it once and smoothly returns to idle."
        )
        playback_row.addWidget(self.loop_checkbox)

        idle_btn = QPushButton("Idle")
        idle_btn.setObjectName("vrmDevSmallBtn")
        idle_btn.clicked.connect(self._handle_return_to_idle)
        playback_row.addWidget(idle_btn)

        pause_btn = QPushButton("Pause")
        pause_btn.setObjectName("vrmDevSmallBtn")
        pause_btn.clicked.connect(self._on_pause_animation)
        playback_row.addWidget(pause_btn)

        resume_btn = QPushButton("Resume")
        resume_btn.setObjectName("vrmDevSmallBtn")
        resume_btn.clicked.connect(self._on_resume_animation)
        playback_row.addWidget(resume_btn)

        stop_btn = QPushButton("Stop")
        stop_btn.setObjectName("vrmDevSmallBtn")
        stop_btn.clicked.connect(self._handle_stop_animation)
        playback_row.addWidget(stop_btn)

        body_layout.addLayout(playback_row)

        # Quick selection presets
        select_row = QHBoxLayout()
        select_row.setSpacing(4)

        sel_label = QLabel("Active set:")
        sel_label.setObjectName("vrmDevHint")
        select_row.addWidget(sel_label)

        rec_btn = QPushButton("Recommended")
        rec_btn.setObjectName("vrmDevSmallBtn")
        rec_btn.clicked.connect(self._select_recommended)
        select_row.addWidget(rec_btn)

        all_btn = QPushButton("All")
        all_btn.setObjectName("vrmDevSmallBtn")
        all_btn.clicked.connect(self._select_all)
        select_row.addWidget(all_btn)

        none_btn = QPushButton("None")
        none_btn.setObjectName("vrmDevSmallBtn")
        none_btn.clicked.connect(self._select_none)
        select_row.addWidget(none_btn)

        select_row.addStretch(1)
        body_layout.addLayout(select_row)

        self.anim_list_container = QWidget()
        self.anim_list_layout = QVBoxLayout(self.anim_list_container)
        self.anim_list_layout.setContentsMargins(0, 0, 0, 0)
        self.anim_list_layout.setSpacing(3)
        body_layout.addWidget(self.anim_list_container)

        # ============================================
        # SECTION 2: FACIAL EXPRESSIONS
        # ============================================
        expr_header_row = QHBoxLayout()
        expr_header = QLabel("Facial Expressions")
        expr_header.setObjectName("vrmDevSection")
        expr_header_row.addWidget(expr_header, 1)

        reset_face_btn = QPushButton("Reset Face")
        reset_face_btn.setObjectName("vrmDevSmallBtn")
        reset_face_btn.clicked.connect(self._handle_reset_expressions)
        expr_header_row.addWidget(reset_face_btn)
        body_layout.addLayout(expr_header_row)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(4)
        for idx, emotion in enumerate(CANONICAL_EMOTIONS):
            btn = QPushButton(emotion.capitalize())
            btn.setObjectName("vrmDevSmallBtn")
            btn.clicked.connect(
                lambda _checked=False, em=emotion: self._handle_emotion_preset(em)
            )
            preset_grid.addWidget(btn, idx // 3, idx % 3)
        body_layout.addLayout(preset_grid)

        self.expr_sliders_container = QWidget()
        self.expr_sliders_layout = QVBoxLayout(self.expr_sliders_container)
        self.expr_sliders_layout.setContentsMargins(0, 2, 0, 0)
        self.expr_sliders_layout.setSpacing(4)
        body_layout.addWidget(self.expr_sliders_container)

        body_layout.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self._rebuild_animation_list()
        self._rebuild_expression_sliders(list(CANONICAL_EMOTIONS))

    # --------------------------------------------------------
    # PUBLIC HELPERS
    # --------------------------------------------------------

    def set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def refresh_all(self) -> None:
        self.config.load()
        self.auto_react_checkbox.blockSignals(True)
        self.auto_react_checkbox.setChecked(self.config.auto_react_enabled)
        self.auto_react_checkbox.blockSignals(False)
        self._rebuild_animation_list()
        self._on_request_expressions(self.update_available_expressions)

    def update_available_expressions(self, names: list[str]) -> None:
        filtered = [
            name
            for name in names
            if str(name).strip().lower() not in _INTERNAL_EXPRESSION_LOWER
        ]
        if not filtered:
            filtered = list(CANONICAL_EMOTIONS)
        self._rebuild_expression_sliders(filtered)

    # --------------------------------------------------------
    # ANIMATION LIST
    # --------------------------------------------------------

    def _clear_layout(self, layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_animation_list(self) -> None:
        self._clear_layout(self.anim_list_layout)
        self._anim_checkboxes.clear()

        animations = self.config.available_animations()
        if not animations:
            empty = QLabel("No .vrma files found in assets/vrma/")
            empty.setObjectName("vrmDevHint")
            self.anim_list_layout.addWidget(empty)
            return

        for filename in animations:
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(2, 1, 2, 1)
            row.setSpacing(5)

            role = animation_role_tag(filename)
            label_text = f"{Path(filename).stem}"
            cb = QCheckBox(label_text)
            cb.setObjectName("vrmDevCheckbox")
            em, w = get_animation_expression(filename)
            tip = f"{filename} | Face: {em} ({int(w * 100)}%)"
            if role:
                tip = f"[{role}] " + tip
            cb.setToolTip(tip)
            cb.setChecked(self.config.is_enabled(filename))
            cb.stateChanged.connect(
                lambda state, fn=filename: self._on_anim_checkbox_changed(fn, state)
            )
            self._anim_checkboxes[filename] = cb
            row.addWidget(cb, 1)

            if role:
                badge = QLabel(role)
                badge.setObjectName("vrmDevHint")
                badge.setFixedWidth(36)
                badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                row.addWidget(badge)

            play_btn = QPushButton("Play")
            play_btn.setObjectName("vrmDevPlayBtn")
            play_btn.setFixedWidth(48)
            play_btn.clicked.connect(
                lambda _checked=False, fn=filename: self._handle_play_animation(fn)
            )
            row.addWidget(play_btn)

            self.anim_list_layout.addWidget(row_widget)

    def _rebuild_expression_sliders(self, names: list[str]) -> None:
        self._clear_layout(self.expr_sliders_layout)
        self._expr_sliders.clear()

        for name in names:
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(2, 0, 2, 0)
            row.setSpacing(6)

            lbl = QLabel(name)
            lbl.setObjectName("vrmDevHint")
            lbl.setFixedWidth(78)
            row.addWidget(lbl)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(0)
            row.addWidget(slider, 1)

            val_lbl = QLabel("0%")
            val_lbl.setObjectName("vrmDevHint")
            val_lbl.setFixedWidth(34)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(val_lbl)

            slider.valueChanged.connect(
                lambda val, n=name, vl=val_lbl: self._handle_slider_changed(n, val, vl)
            )

            self._expr_sliders[name] = (slider, val_lbl)
            self.expr_sliders_layout.addWidget(row_widget)

    # --------------------------------------------------------
    # EVENT HANDLERS
    # --------------------------------------------------------

    def _on_auto_react_toggled(self, state: int) -> None:
        self.config.auto_react_enabled = state == Qt.CheckState.Checked.value
        self.config.save()

    def _on_anim_checkbox_changed(self, filename: str, state: int) -> None:
        enabled = state == Qt.CheckState.Checked.value
        self.config.set_enabled(filename, enabled)

    def _apply_selection(self, filenames: list[str]) -> None:
        self.config.set_enabled_list(filenames)
        enabled_set = set(self.config.enabled_animations)
        for fn, cb in self._anim_checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(fn in enabled_set)
            cb.blockSignals(False)

    def _select_recommended(self) -> None:
        self._apply_selection(self.config.recommended_animations())
        self.set_status(
            f"Active set: {len(self.config.enabled_animations)} recommended animations."
        )

    def _select_all(self) -> None:
        self._apply_selection(self.config.available_animations())
        self.set_status(
            f"Active set: all {len(self.config.enabled_animations)} animations."
        )

    def _select_none(self) -> None:
        self._apply_selection([])
        self.set_status("Active set: none (face expressions only).")

    def _handle_play_animation(self, filename: str) -> None:
        loop = self.loop_checkbox.isChecked()
        self._on_play_animation(filename, loop)
        em, w = get_animation_expression(filename)
        mode = "loop" if loop else "once → idle"
        self.set_status(
            f"Playing: {Path(filename).stem} ({mode}) | face={em}"
        )

    def _handle_return_to_idle(self) -> None:
        self._on_return_to_idle()
        self.set_status("Returned to idle.vrma")

    def _handle_stop_animation(self) -> None:
        self._on_stop_animation()
        self.set_status("Stopped animation (default pose).")

    def _handle_emotion_preset(self, emotion: str) -> None:
        weight = EMOTION_DEFAULT_WEIGHTS.get(emotion, 0.75)
        self._on_set_emotion(emotion, weight)
        self.set_status(f"Emotion: {emotion} ({int(weight * 100)}%)")

        self._updating_sliders = True
        try:
            for name, (slider, val_lbl) in self._expr_sliders.items():
                is_match = name.lower() == emotion.lower()
                v = int(weight * 100) if is_match else 0
                slider.setValue(v)
                val_lbl.setText(f"{v}%")
        finally:
            self._updating_sliders = False

    def _handle_slider_changed(self, name: str, value: int, val_lbl: QLabel) -> None:
        val_lbl.setText(f"{value}%")
        if self._updating_sliders:
            return
        self._on_set_expression(name, value / 100.0)
        self.set_status(f"Expression: {name} = {value}%")

    def _handle_reset_expressions(self) -> None:
        self._on_reset_expressions()
        self._updating_sliders = True
        try:
            for slider, val_lbl in self._expr_sliders.values():
                slider.setValue(0)
                val_lbl.setText("0%")
        finally:
            self._updating_sliders = False
        self.set_status("Expressions reset to neutral.")
