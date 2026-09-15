# Historia-chan

Historia-chan is a local AI VTuber/chat companion. It connects a local llama.cpp chat model to the Historia avatar, voice input/output, and a persistent SQLite memory system.

## Current structure
- `ui/` — PySide6 application and VTuber viewer integration.
- `llm/` — llama.cpp client and automatic memory manager.
- `speech/` — faster-whisper STT and Kokoro TTS.
- `avatar/` — Historia character definition files.
- `memory/` — SQLite databases created automatically at runtime.
- `assets/` — models, animations, and other graphical assets.
- `vision/` — screenshot vision pipeline (images ‣ multimodal LLM messages).
- `tools/` — helper scripts (`input_read.py` reads clipboard screenshots globally).
- `config/` — app options, loaded at runtime.

## Screenshot vision

Historia can read screenshots captured while it is running in the background,
for example with Lightshot:

1. Press the screenshot hotkey (default: `Insert`). Lightshot starts and you
   select the area.
2. When Lightshot copies the capture to the clipboard, Historia picks it up
   automatically and asks the multimodal model about it.
3. The reply is spoken and shown in the chat like a normal message.

- The model must be multimodal (llama.cpp started with the matching `--mmproj`
  file), otherwise image messages will fail.
- Options tab ‣ System Options: enable/disable screenshot vision, change the
  hotkey (pynput syntax, e.g. `<insert>`, `<a>`, `<f8>`, `<ctrl>+<shift>+<s>`), or
  enable plain clipboard polling (any copied image is picked up, not only
  Lightshot captures).
- The "Screenshot" button sends whatever image is currently on the clipboard.
- Instructions written in the Chat Instructions panel are included for
  screenshot messages too, so you can steer how Historia answers images
  (for example "solve math problems step by step").

The vision pipeline (`vision/`) is generic: math problems, documents, code,
UI captures, photos, anything in the image works through the same path.

## Memory system
Memory is automatic; there is no Save Chat button.

### Long-term memory
After every completed user/Historia turn, the lightweight memory LLM checks only that new turn for information worth keeping across chats. It can add, update, or remove durable memories using these categories:

- `USER_FACT` — durable facts such as the user's name.
- `USER_PREFERENCE` — stable likes, dislikes, and preferences.
- `PROJECT` — ongoing projects or continuing work.
- `RELATIONSHIP` — durable interaction/relationship context.
- `IMPORTANT_EVENT` — significant events.
- `GOAL` — active goals.
- `NOSTALGIA` — meaningful past experiences worth remembering.

The memory model does not need keyword-specific code such as “if the user says their name, save it”. It decides from the conversation itself.

### Short-term memory
Every 20 non-system chat messages, the memory model creates or updates one compact current-session topic/summary. It is used to preserve the thread of a long conversation without sending the whole chat to the memory model on every checkpoint.

### Last-session memory
Pressing **Reset Chat** ends the current session. The app creates a concise previous-session summary, stores it separately, clears temporary short-term state, and starts the new session with that previous-session context available. After the next 20-message checkpoint, that previous-session context is either folded into the current short-term summary or discarded when the topic has changed.

## LLM roles
The main chat model and memory model are intentionally separate. A stronger model can handle natural conversation while a small deterministic/JSON-oriented model handles memory extraction. This keeps the memory prompt small and the memory workload asynchronous so it does not block the chat UI.

## Speech
The voice button records microphone input, transcribes it with faster-whisper, and sends the transcript as a chat message. Historia replies can be spoken with Kokoro.

## 3D avatar
The Model tab runs the local viewer and displays the Historia VRM model with the configured animations, expressions, background, and HUD overlay.
