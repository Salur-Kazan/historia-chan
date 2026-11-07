# Historia-chan

Historia-chan is a local AI VTuber/chat companion. It connects a local llama.cpp chat model to the Historia avatar, voice input/output, screenshot vision, 

## Current structure
- `ui/` — PySide6 application and VTuber viewer integration.
- `llm/` — llm related connections like llama.cpp, web search tool.
- `speech/` — faster-whisper STT and Kokoro TTS.
- `avatar/` — Historia character definition files.
- `memory/` — LanceDB long-term memory (one database folder per category inside `memory/memory_databases/`), created automatically at runtime.
- `assets/` — models, animations, and other graphical assets.
- `vision/` — screenshot vision pipeline (images ‣ multimodal LLM messages).
- `tools/` — helper scripts.
- `config/` — app options, loaded at runtime.

## Screenshot vision

Historia can read screenshots captured while it is running in the background,
it is advised to use an app to take screenshot of the designated area so llm
will not get confused reading other things. For example with Lightshot:

1. Press the screenshot hotkey. Lightshot starts and you select the area.
2. When Lightshot copies the capture to the clipboard, Historia picks it up
   automatically and asks the multimodal model about it.
3. The reply is spoken and shown in the chat like a normal message.

- The model must be multimodal (llama.cpp started with the matching `--mmproj`
  file), otherwise image messages will fail.
- Options tab ‣ System Options: enable/disable screenshot vision, change the
  hotkey (pynput syntax, e.g. `<insert>`, `<a>`, `<f8>`, `<ctrl>+<shift>+<s>`), or
  enable plain clipboard polling (any copied image is picked up).
- The "Screenshot" button sends whatever image is currently on the clipboard.
- Instructions written in the Chat Instructions panel are included for
  screenshot messages too, so you can steer how Historia answers images
  (for example "solve math problems step by step").

The vision pipeline (`vision/`) is generic: math problems, documents, code,
UI captures, photos, anything in the image works through the same path.

## Web Search

Historia can search the internet when search for the internet is needed for an information it doesn't know. It uses Bing's scraping as default, at the options you can change this to Tavily if you enter an API. Currently only Tavily is supported.

## Speech
The voice button records microphone input, transcribes it with faster-whisper, and sends the transcript as a chat message. Historia replies can be spoken with Kokoro.

## 3D avatar
The Model tab runs the local viewer and displays the Historia VRM model with the configured animations, expressions, background, and HUD overlay.

# Planned Things To Add
## Memory system
Memories will saved to Historia automatically.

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

## Expressions and animations
Historia's model do expressions according to the chat mood at model screen. It smiles, laughs, smirks, becomes angry, becomes sad and this shows on her face. To make this interactions better, Historia supports this expressions with animations to show emotions better to user.

## Learning

When a task is given to Historia, like playing a game with user, it will learn playing that game if it doesn't know anything about it and train itself in the process.

## Android Port

The app has an Android port built with PySide6. The Android UI lives in
`ui/android_chat_window.py` and `main.py` picks it automatically on
Android (the desktop app is untouched). Chat, web search, chat
instructions and character customization work; TTS, STT, screenshot
vision, the 3D model tab and the LanceDB memory are not available on
Android yet (they stay in the UI and report "not available"). See
`README-android.md` for what is supported and how to build the APK
(`python android/build.py`).