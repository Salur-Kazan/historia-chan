Historia-chan is an app that connects llm to other things like voice chat.
Folder Structure:
- ui folder is for ui codes
- llm folder is for llm codes
- speech folder is for text-to-speech and speech-to-text
- avatar folder is for character's characteristic
- vision folder is for reading things in screen (screenshot -> multimodal model pipeline)
- memory folder is for character's memory databases
- tools folder is for scripts for later time (input_read.py reads clipboard screenshots even when the app is not focused)
- assets folder is for graphical things and where models and animations are
- config folder is for options for the app
Main things used:
- For ui Pyside6 is used
- For llm llama.cpp is used
- For speech-to-text faster-whisper is used
- For text-to-speech Kokoro is used



# Outdated. Will write them later.
## Memory behavior

The memory system is event-driven and should not depend on a manual “save chat” action.

1. A completed turn is queued immediately for long-term-memory analysis. The main chat never waits for this background work.
2. Long-term decisions are made from the new turn plus a small set of relevant existing memories. This prevents the memory prompt from growing with the whole conversation.
3. Every 20 non-system messages, a larger checkpoint summarizes the latest 20 messages and updates the current short-term topic summary.
4. Reset Chat is the explicit end-of-session boundary. It records a last-session summary, clears temporary short-term memory, and starts a new session.
5. The next session is seeded with the previous-session context. At its first 20-message checkpoint that context is either incorporated into the current topic summary or replaced because the topic changed.

## Important implementation principles

- Memory failures must never break normal chatting.
- SQLite uses WAL mode so background memory work does not unnecessarily block reads.
- The memory prompt should stay compact. Do not send the entire long-term database on every turn.
- Avoid hard-coded “if user says X, remember Y” rules; the memory LLM should judge whether information is durable.
- The main model and memory model may run on different llama.cpp ports. Keep memory requests asynchronous.
