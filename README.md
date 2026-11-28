# Historia-chan

Historia-chan is a local AI VTuber/chat companion. It connects a local llama.cpp chat model to the Historia avatar, voice input/output, screenshot vision, 

## Running it

```
python3.12 main.py
```

The desktop dependencies are installed for **Python 3.12** (`requirements.txt`
says so); starting the app with another interpreter is the most common way to
break it, and `main.py` then prints which interpreter it found and which one to
use instead of failing deep inside the memory imports. A virtualenv does not
see `~/.local/lib/python3.12/site-packages`, so either run the plain
interpreter or install `requirements.txt` inside the venv.

The desktop client asks the server for the model name **`local-model`**
(`llm/client.py`; only the env vars `LLAMACPP_MODEL` / `LLAMACPP_BASE_URL`
change that, `config/system_options.json` is read by the Android client only). If
your server answers `model_not_found`, give it that name instead of editing the
app: llama.cpp takes `-a local-model`, and a PolyStrata run config takes
`"aliases": ["local-model"]` as a top-level key (an alias you add by hand survives
another `setup.py` run, since it is not one of setup's own keys).

## Current structure
- `ui/` — PySide6 application and VTuber viewer integration.
- `llm/` — llm related connections like llama.cpp, web search tool.
- `speech/` — faster-whisper STT and Kokoro TTS.
- `avatar/` — character definition files. `avatar/<name>/` is the personality,
  `avatar/system/` holds the session notes (the tool list, the game note) that
  are equipment rather than identity, and `avatar/prompt_old/` keeps the retired
  blocks for rollback. The two UIs only offer folders that `LlamaCppClient.is_character_dir`
  accepts, so the note folders never appear as characters.
- `memory/` — LanceDB long-term memory (one database folder per category inside `memory/memory_databases/`), created automatically at runtime.
- `assets/` — models, animations, and other graphical assets.
- `vision/` — screenshot vision pipeline (images ‣ multimodal LLM messages).
- `tools/` — helper scripts, including `prompt_report.py`, which prints the
  assembled system prompt per mode (`python3 -m tools.prompt_report`, add
  `--tokens` for the real cost from the running server), and
  `memory_workbench.py`, which opens the LanceDB Memory Workbench standalone.
- `gaming/` — games Historia can play with the user (`minecraft/` drives a
  mindcraft-ce body; see `gaming/minecraft/README.md`).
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

Historia can look things up when she needs an answer she does not already
have. Bing scraping is the default; Tavily is used when an API key is set in
the System Options tab.

Nothing in the prompt pushes her to search. The note in `avatar/system/tools.txt`
says what the tools are and that most turns need none, and `llm/agent.py` only ever
*stops* a turn early: a call already made in the same turn is not run again, two
tool failures in a row end the search, and a turn has a wall-clock budget. The
old "nudge" invented a user message telling her she was avoiding the tool, which
she read as something the user had said, so it is gone and no fake messages are
put into the conversation.

## Speech
The voice button records microphone input, transcribes it with faster-whisper, and sends the transcript as a chat message. Historia replies can be spoken with Kokoro.

## Memory Workbench
You can browse, edit, recategorize, search/debug recall, deduplicate, and export/import Historia's LanceDB memories (`memory/memory_databases/`) completely on CPU without running an LLM:

- **Inside Historia-chan:** Open **Options → Memory Options**.
- **Standalone (without launching Historia-chan):**
  ```
  python3.12 memory_workbench.py
  ```
  or `python3.12 -m tools.memory_workbench` (pass `--db /path/to/memory_databases` to inspect a backup folder).

## 3D avatar
The Model tab runs the local viewer and displays the Historia VRM model with the configured animations, expressions, background, and HUD overlay.

## Playing Minecraft
The Gaming tab (next to Chat / Model / Options) has a **Minecraft** panel.
Launching it starts mindcraft-ce (downloaded separately, `npm install`
already run) and gives Historia a mineflayer body in your LAN world. You
talk to Historia in the chat box or inside Minecraft; her model answers and
emits mindcraft commands (`!followPlayer("You", 4)`,
`!collectBlocks("oak_log", 10)`) which the body carries out directly — mindcraft's
own LLM loop is switched off (`max_commands: 0`), so the same model that chats
is the one that plays. World state comes back as text (`!stats`,
`!nearbyBlocks`, `!entities`, `!inventory`) and stays where it belongs:
Historia reads it as the tool's answer, the Gaming tab log shows it, the
chat panel does not, and the plugin keeps it out of Minecraft's own chat
as well. Her own reply goes the other way — the sentence she typed in the
chat is said inside the world too, through `!historiaSay`, so the body is
never silent while she talks about what it just did. Game lines are spoken
by Kokoro and the avatar reacts.

Nothing is started until a Minecraft world answers on the LAN port, and the
whole process tree closes with the app. Only one file is ever written inside
the mindcraft folder (the `HistoriaCraft` plugin); its profile and settings
reach mindcraft through `SETTINGS_PATH`, so mindcraft's own files stay
untouched. Options live in `config/minecraft_options.json`. See
`gaming/minecraft/README.md` for the port map, the command reference, the
checklist (`python -m gaming.minecraft.selftest`) and troubleshooting.

The body wears `gaming/minecraft/Historiaskin.png`: the plugin asks the game with
`/skin set upload classic <that path>`, which Fabric Tailor opens from your own
disk - you host nothing, though a sandboxed launcher gets a copy inside its own
data folder first, since it cannot see the rest of your home - and only an
instance running Fabric Tailor plus Fabric API answers it, so the skin stays
default anywhere else. Minecraft has no indicator on the chat page at all — its whole
state lives in the Gaming tab: her words in the world, the result numbers
and any real problem (a kick, a rejected command, mindcraft stopping) are
this tab's business, and the chat looks the same whether or not a
world is open. `persona_notice` and the game note (`avatar/system/game.txt`) are what
keep her sentences in the world short, and a longer reply is split into
more bubbles instead of losing its tail; see
`gaming/minecraft/README.md` for both prompt blocks and what each one costs
per request.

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