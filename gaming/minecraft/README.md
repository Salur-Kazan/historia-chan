# Historia playing Minecraft

Historia gets a body in Minecraft. **mindcraft-ce** (with
[mineflayer](https://prismarinejs.github.io/mineflayer/)) is the body: it
holds the Minecraft connection, pathfinding, item handling and the whole
`!command` vocabulary. **Historia** is the brain, the voice and the face:
the same local model that answers in the chat box decides what the body
does, Kokoro speaks what happens, and the avatar reacts to it.

Nothing about this lives in the mindcraft folder except one plugin file,
so a `git pull` inside mindcraft can never overwrite your setup.

```
you type in the chat box  → Historia thinks, and emits a command
        ↓ bridge.py → bridge_client.js → mindserver (Socket.IO)
mineflayer executes !command, no LLM involved
        ↓ the result comes back as an event
the tool answer (always) · the Gaming tab log (always)
the chat panel (only when "Show command results in the chat" is ticked)
        ↓ her own reply, once she finished typing it
said inside Minecraft through !historiaSay, one chat bubble, no extra call
```

A command's result is not shown to you by default: the model reads it as the
tool's own answer, the Gaming tab log keeps it, the chat panel stays clean.
Her sentence goes the other way — whatever she answers in the chat is said
in the world too, so the body is never silent while she talks about what it
just did.

The loop also runs the other way: a line you type **inside Minecraft**
reaches Historia as a normal message, so you can play from whichever window
is closer to you. Duplicates within a few seconds are ignored.

---

## How the body is kept honest

mindcraft normally runs its own LLM turn for every message it receives.
That would mean two brains and two model loads, so the overrides set

```json
"max_commands": 0
```

which empties mindcraft's response loop (`src/agent/agent.js`). What
remains is the path mindcraft uses for **outside** input: a message that
contains a `!command` is executed immediately by `executeCommand()`, with
no model call at all. That is why Historia can be the only brain and why
playing costs exactly one inference: her own.

| What you want | What is sent | Where it runs |
|---|---|---|
| "come here" | `!goToPlayer("YourName", 2)` | mineflayer pathfinder |
| "follow me" | `!followPlayer("YourName", 4)` | pathfinder, keeps following |
| "collect 10 wood" | `!nearbyBlocks` → `!collectBlocks("oak_log", 10)` | world query, then mining |
| "what do you see?" | `!entities`, `!nearbyBlocks`, `!stats` | text answers, no screenshots |
| Historia's own sentence in-game | `!historiaSay("nice, that worked")` | the plugin, no LLM |
| her whole reply inside Minecraft | automatic, from the finished chat reply | `!historiaSay`, no LLM, split into as many bubbles as it needs |

World state arrives as **text** (`!stats`, `!inventory`, `!nearbyBlocks`,
`!entities`, `!craftable`, `!savedPlaces`, `!searchWiki`), so the bot's
eye camera and `prismarine-viewer` stay switched off. That text is an
answer, not a caption: the plugin keeps it out of the game chat and out
of the chat panel (`quiet_game_chat`, `echo_results_in_chat`), so an
inventory dump never scrolls over the conversation.

---

## Requirements

- Minecraft Java Edition, **open to LAN** on `127.0.0.1:55916`
  (version must match `minecraft_version` in `mindcraft/overrides.json`,
  currently `1.21.4` in mindcraft's own settings).
- Node 18+ (v22 recommended). `node --version` should answer.
- mindcraft-ce downloaded with `npm install` already run — this folder
  defaults to `/home/SalurKazan/Files/LLM/mindcraft`; change it in the Gaming
  tab if yours is elsewhere.
- Historia's llama.cpp server on `http://127.0.0.1:8080` (the body shares it;
  it is only used for Historia's own chat while you drive the body directly).
- **Only for the skin**: Fabric Tailor **and Fabric API** in the mods folder of
  the instance you launch (https://modrinth.com/mod/fabrictailor,
  https://modrinth.com/mod/fabric-api), and that instance must use a mod loader
  - see "Historia's skin" below.

No `pip install` and no `npm install` for this feature: the bridge reuses
mindcraft's own `socket.io-client`, and the Python side is stdlib only.

## Port map

| Port | Owner | Notes |
|---|---|---|
| `8080` | llama.cpp | Historia's chat and the bot profile |
| `8081` | mindserver | mindcraft's agent broker; a listener here means mindcraft is already running, and Historia refuses to start a second copy |
| `55916` | Minecraft | the LAN world; the Launch gate checks this first |
| `3000+` | prismarine-viewer | disabled (`show_bot_views: false`) |
| `https://api.mineskin.org` | Fabric Tailor, not Historia | the mod sends your PNG there to have it signed; you host nothing, but that call is not optional |

---

## Using it in the app

1. Open the **Gaming** tab (next to Chat / Model / Options) → sub-panel
   **Minecraft**.
2. Tick **Enable the Minecraft bridge**, then **Launch Minecraft**.
   The button stays disabled while something is already running.
3. If no world answers on `55916`, nothing is started and the panel says
   why. Open your world to LAN first.
4. Play. Close it with **Close Minecraft**, which also happens automatically
   when the app exits — the bridge owns the whole process group, so no
   `node` process survives a closed window. Resetting the chat does **not**
   leave the world.

The panel shows the body's HP, hunger, XP and position, the game log, and
the options (mindcraft folder, host/port, mindserver port, bot name, your
in-game name, result timeout, and the checkboxes: speak events, show results
in the chat, keep result noise out of the game chat, mindcraft console
output, persona notice, skin).

The game log is where a command's answer lives:

```
Result: INVENTORY - birch_log: 3  WEARING: Nothing
Historia (in game): one crafting table, fresh out of the wood
```

Nothing about Minecraft is shown on the chat page: whether a world happens to
be open is this tab's business, and the chat looks the same either way.
What the chat page does get is Historia's own reply (said in the world as
well) and a real problem — a kick, a rejection, mindcraft stopping — which
is allowed onto the chat because silence about a failure is worse than one
extra line. Routine news (the body joined, what happened to the skin
sentence) stays in the Gaming tab.

Settings are stored in `config/minecraft_options.json`.

---

## Historia's skin

A mineflayer bot is only a *client*: how a player looks is decided by the server,
so Historia cannot dress the body — she can only hand a mod a sentence. Fabric
Tailor 2.6.2 (github.com/samolego/FabricTailor) accepts exactly two
(`SkinCommand.register`), and both end at the same call in `SkinFetcher`:

```
/skin set URL    <classic|slim> <link>   ← mindcraft, on login (profile.skin)
/skin set upload <classic|slim> <path>  ← HistoriaCraft plugin, at spawn (profile.skin_local)

        SkinFetcher → POST to https://api.mineskin.org/v2/generate
        URL form    → the JSON body carries {url, variant}: **mineskin.org** downloads it
        upload form → the PNG bytes are read from disk and uploaded
```

Minecraft keeps a skin as a **signed** identity property, and the mod uses MineSkin
to obtain that pair. Consequences, all learned from that source:

* **a localhost or LAN link can never work** — it is mineskin.org's servers that
  open the link, never Minecraft. `skin.py` refuses such a link instead of sending
  one that would be dropped on their side;
* the default therefore is the **upload form**: the plugin says
  `/skin set upload classic /home/…/gaming/minecraft/Historiaskin.png` and the
  mod opens that file itself. Nothing is published, nothing is hosted. It still
  needs internet for the signing call; the mod has no offline path;
* the path is read **on the machine that hosts the world**, so the world must be
  on this machine (the same assumption as the `127.0.0.1` launch gate) — `skin.py`
  warns when it is not;
* and a path can be correct on this machine and still be **no file at all** to
  the game: a launcher installed as a **Flatpak** sandbox (`/usr/bin/bwrap …
  prismlauncher` in `ps`) shows its home directory only as `.config`, `.local`,
  `.var`, `Downloads`. A PNG in `~/Files/…` is invisible there, and the game
  answers

  ```
  [FabricTailor] An error occurred: /home/…/gaming/minecraft/Historiaskin.png (No such file or directory)
  ```

  which is why a copy is placed under `~/.var/app/org.prismlauncher.PrismLauncher/historia/`
  — a folder that launcher sees under the same path — and *that* path is what
  the game is told to open. The copy is refreshed every launch; the PNG in this
  repository stays the file you edit;
* the model word is `classic` or `slim`, and the PNG must be exactly **64x64**
  or **64x32** (`SkinFetcher.setSkinFromFile` refuses HD sheets);
* the sentence is only answered if the mods live in the instance that hosts
  the world, **Fabric Tailor and Fabric API together** — otherwise nothing at
  all happens, silently. With PrismLauncher every instance has its own `mods/`,
  and an instance without a mod loader ignores `mods/` completely.

| What you want | What to do |
|---|---|
| the shipped skin | nothing, it is on by default |
| your own skin file | set the file in the Gaming tab (`Skin file...`) |
| a public link instead | fill in "skin link instead of a file" — it must be openable from the internet, not from your LAN |
| no skin | untick "Wear Historia's skin in the game" |
| your path sent exactly as typed (unsandboxed launcher, or the file already sits where the game reads it) | untick "Copy it where the game can read it" |
| the skin to actually show | `fabric-api-….jar` **and** `fabrictailor-….jar` in the `mods/` of the instance you launch, and that instance must use a mod loader |

Before Launch the Gaming tab and `python -m gaming.minecraft.selftest` print the
exact sentence that will be sent, the file the mod will open (your file, or the
staged copy) and a note if Fabric Tailor or Fabric API is missing from the mod
folders they can see — the check only covers this machine's launchers
(`~/.minecraft/mods`, `~/.var/app/org.prismlauncher.PrismLauncher/.../instances/<name>/minecraft/mods`).

## Without the app (useful when something misbehaves)

```bash
python -m gaming.minecraft.selftest          # checks, starts nothing
python -m gaming.minecraft.install --check   # plugin + mindcraft folder
python -m gaming.minecraft.selftest --launch # full round trip, then closes
```

The round trip sends `!stats`, `!inventory`, `!entities`, `!nearbyBlocks`,
says one sentence in-game, and closes.

---

## Files here

| File | Role |
|---|---|
| `bridge_client.js` | starts `node main.js` with `SETTINGS_PATH`, speaks Socket.IO to the mindserver, turns everything into JSON lines |
| `bridge.py` | process tree, preflight gate, event stream, command sending and result waiting, the `MINECRAFT_QUIET_CHAT` switch, `GAME_CHAT_LIMIT` plus `split_game_bubbles` |
| `qt_bridge.py` | the same events as Qt signals: `game_result` for a command answer, `noticed` for routine news, `bothered` for a real problem |
| `commands.py` | command catalogue parsed from mindcraft's `actions.js` / `queries.js` / plugins, plus validation |
| `tools.py` | `minecraft_command`, `minecraft_query`, `minecraft_status` for `llm/agent.py` (no say tool: the mirror already speaks her reply) |
| `prompt.py` | the game note (`avatar/system/game.txt`) plus the live command reference, and the persona block that is still off |
| `state.py` | `off / launching / online / offline / error` and the HUD numbers |
| `options.py` | `config/minecraft_options.json` and the TCP probes |
| `skin.py` | checks the skin PNG, spots Fabric Tailor + Fabric API, decides the sentence to send |
| `install.py` | copies the one plugin file into mindcraft, checks the folder |
| `selftest.py` | the checks above |
| `mindcraft/overrides.json` | template handed to mindcraft through `SETTINGS_PATH` |
| `mindcraft/historia.json` | the bot profile template (model id is discovered, never guessed) |
| `mindcraft/plugins/HistoriaCraft/main.js` | adds `!historiaSay` and publishes structured game events |

`gaming/minecraft/.runtime/` holds the resolved copies of the two templates;
it is regenerated on every launch and is git-ignored.

---

## The one file inside mindcraft

mindcraft hard-codes where plugins live
(`PluginManager.importPlugins("src/plugins")`), so this cannot be avoided:

```
gaming/minecraft/mindcraft/plugins/HistoriaCraft/main.js
  → <mindcraft>/src/plugins/HistoriaCraft/main.js
```

It is refreshed on every launch if it differs from the copy in this repo.
The plugin

- registers `!historiaSay("text")`, which prints Historia's exact words
  in-game at zero LLM cost (the automatic mirror of her reply goes through
  it, and nothing else does: there is no say tool),
- publishes `player_said`, `bot_said`, `command_ack`, `command_result`,
  `spawn`, `kicked`, `skin_note`, `skin_reply` events to the mindserver as
  `@@HISTORIA@@{...}` messages, so the bridge reads structured data instead
  of scraping console text,
- hides mindcraft's `*web-client used <command>*` echo line **and** its
  command results (`STATS`, `INVENTORY`, `NEARBY_BLOCKS`, `CRAFTABLE_ITEMS`,
  `NEARBY_ENTITIES`, `Agent Modes:`, `Saved place names:`,
  `Action output: …`, `Command '…' does not exist.`) from the game chat,
  republishing each one as a `command_result` event so Historia still gets
  the answer.

`openChat` in `src/agent/agent.js` is the single place where a message goes
to the game **and** to the mindserver (it emits `agent-response`, which the
mindserver rebroadcasts as `new-message`). That is why suppressing a result
has to be paired with the republish: otherwise `send_command` would wait
for an answer that was thrown away, and Historia would read
"(action still running)" for a craft that finished.

The marker list is copied from mindcraft's own source
(`src/agent/commands/queries.js`, `src/agent/modes.js`,
`src/agent/action_manager.js`, `src/agent/agent.js`). Unstructured
complaints (`Invalid item type: planks.`) carry no marker, so they are
hidden only while a command Historia sent is still waiting for its answer;
ordinary chatter from the world is never swallowed. Untick "Keep result
noise out of the game chat" (`MINECRAFT_QUIET_CHAT=0`) — or fail to load
the plugin — and the results are written into the game exactly the way
mindcraft does by itself.

Everything else reaches mindcraft as arguments: the profile and the settings
overrides are handed over through `SETTINGS_PATH`, with absolute paths, so
`settings.js` and `profiles/` in mindcraft stay untouched.

---

## Known limits

- **Query results are public chat — unless the plugin hides them.** mindcraft
  writes a command's answer into the game chat, so other players on that server
  would see her inventory dumps. With `quiet_game_chat` on (the default) and the
  plugin loaded, the plugin suppresses that write and republishes the text as
  a `command_result` event; untick the option and the old behaviour, visible
  to everyone on the server, comes back.
- **A mirrored reply is split into bubbles.** Her chat reply is said in the
  world in pieces of at most `GAME_CHAT_LIMIT` (200) characters: `split_game_bubbles`
  breaks at the last sentence end inside the limit, then at the last space,
  so a long answer arrives as two or three connected remarks instead of losing
  its tail. The game sees separate packets, which reads as separate remarks
  rather than one clipped sentence; `avatar/system/game.txt` still suggests
  keeping a game line short because that is how a bubble looks.
- **The model was not trained for Minecraft.** Your GGUF
  (`Qwen3.8-Flash-Next GSQ-RCO Coder MTP` at the time of writing) is a
  coder model, so it may write commands with the wrong argument count or
  quote things wrong. `commands.py` rejects those before they are sent and
  tells Historia what the correct syntax was. Swapping in
  `sweaterdog/andy-4` through Ollama is a one-line change in
  `mindcraft/overrides.json` if you want the trained player.
- **`!newAction` is refused** (it generates and runs code on this machine,
  and `allow_insecure_coding` is off).
- **Expression names come from the VRM file.** The reaction map in
  `chat_window.py` uses `happy`, `surprise`, `angry`, `sad`; the renderer
  ignores names its model does not have, so wrong names are silent rather
  than broken.
- **Game speech while Historia is composing is skipped.** A game line is
  read out loud only when she is not answering the chat box at that moment.
- **The skin is a request, not a result.** Historia can only say the Fabric
  Tailor sentence; the mod in the instance hosting the world does the work, and
  it calls api.mineskin.org to sign the texture, so there is no offline path.
  The skin file itself is read from your own disk and stays there.
- **The whole skin path lives on one machine.** The path in `/skin set upload`
  is opened by the JVM that hosts the world; if that is another machine, the
  file has to exist there or be replaced by a public link.
- **Persona block is off by default.** `persona_notice` adds the
  "you are embodied right now" text to the prompt. Ticking it before the
  behaviour work is done changes how Historia talks; the block is
  implemented in `prompt.mode_notice()` and ready for it.
- **The game text is only present while the body is in the world.** `command_rules()`
  goes in as `extra_guideline` from `_apply_minecraft_tools`, which gates on
  `is_in_world` (state ONLINE), not `is_active`: while mindcraft is still LAUNCHING
  there is no body, and telling her there is one makes her first command fail.
  A plain chat therefore carries no game block, no `minecraft_*` tools and no
  game vocabulary. `mode_notice()` checks `is_in_world()` too, as a call, not
  as an attribute.
- **Both prompt blocks are re-sent on every request.** `command_rules()` goes in
  as `extra_guideline`, `mode_notice()` as an extra system message when ticked
  (`_build_request_history`), and `llm/client.py` merges everything into one
  prompt: character files, then the notes, then the per-request blocks. The
  command reference is the expensive part (41 commands, ~3.5k chars), and anything
  volatile inside those blocks invalidates llama.cpp's prompt cache from that
  point on — which is why `mode_notice()` puts position/HP/hunger on the **last**
  line, and the fixed note lives in `avatar/system/game.txt` as text that never
  changes. `python3 -m tools.prompt_report` prints the real size of each mode.

## Troubleshooting

| Symptom | Meaning / fix |
|---|---|
| `No Minecraft server on 127.0.0.1:55916` | the world is not open to LAN, or it is on another port: set host/port in the Gaming tab |
| `Something already listens on port 8081` | mindcraft is already running; close it instead of launching a second copy |
| `Loaded plugins:` without `HistoriaCraft` | the plugin file did not copy: run `python -m gaming.minecraft.install` and check permissions in mindcraft |
| `write EPIPE` / `ECONNREFUSED` in the log while joining | version mismatch or the wrong port: check `minecraft_version` in mindcraft's settings and the port in the options |
| `model 'local-model' does not exist` | llama.cpp rejects a model id it did not load. The bridge reads the real id from `/models`, so an empty `llm_model` option is the safe setting |
| nothing happens after Launch, but the log is quiet | the body is walking or building; the answer can take minutes. `result_timeout_seconds` only controls how long Historia waits to hear about it |
| the body looks like every other player and the game chat shows no reply to `/skin …` | the mod is not loaded where the world runs: Fabric Tailor needs Fabric API beside it, and both must be in the mods folder of the instance that has the mod loader (with PrismLauncher, each instance has its own). `python -m gaming.minecraft.selftest` prints the sentence it would send and which jar it could not find. |
| the game chat replies with a Fabric Tailor error | the sentence arrived but the skin did not: wrong PNG size (must be 64x64 or 64x32), a path that machine cannot open, or the call to api.mineskin.org failed. `grep -i FabricTailor logs/latest.log` in that instance says which. |
| that error ends in `(No such file or directory)` for a file you can see yourself | the launcher is sandboxed (Flatpak) and cannot see that part of your home directory; the copy under `~/.var/app/org.prismlauncher.PrismLauncher/historia/` is what it opens, and "Copy it where the game can read it" being off is the usual reason it was not made. |
| command rejected with "takes N argument(s)" | mindcraft's own signature differs from what the model wrote; the rejection message names the parameters, and `python -m gaming.minecraft.selftest` prints the whole reference |
| the game chat shows no answer to a command you sent, yet Historia reports the numbers correctly | that is the result filter doing its job: the answer came back as a `command_result` event and is in the Gaming tab log as `Result: …`. Untick "Keep result noise out of the game chat" to have it written into the world; a plugin that did not load turns the filter off silently |
| a `STATS`/`INVENTORY` line still appears in the game chat | it did not match `RESULT_MARKERS` — mindcraft reworded it, or it arrived outside a command window. The Gaming tab log still holds it; add the new prefix to the list in the plugin |
| Historia's reply is not said inside Minecraft | the body must be in the world (`is_in_world`, a launch still walking does not mirror) and the reply must be non-empty. `Her reply stayed on the chat panel: …` in the Gaming tab log means the send itself refused |
| the same sentence is said twice in the game | the dedupe window is 12 seconds per sentence and a relaunch clears it; there is no say tool, so the only sender is the automatic mirror |
| she claims she did something the game never did | the tool call never ran, or the command was written into chat instead of sent through `minecraft_command` (inline commands are never executed: `max_commands: 0`). The Gaming tab line `turn: N round(s), …` says which tools really ran |
| a turn keeps searching | the Gaming tab shows `stopped by repeat guard / tool failures / call cap / time budget`; those are the guards in `llm/agent.py` ending the turn instead of letting it loop |

## Not done yet

- the persona/behaviour work behind `persona_notice`;
- recovering a tool call the model wrote in a shape the parser does not know
  (`minecraft_query` then `!nearbyBlocks` on separate lines): such a reply is
  treated as prose today, so the words can end up on screen instead of a
  command being run. `llm/agent.py` is the place to fix it, and it is shared
  with the web tools, so it deserves its own pass;
- queueing Minecraft turns into the LanceDB memory
  (`PROJECT` / `IMPORTANT_EVENT`);
- dataset logging for training (`log_*` stays off);
- the Android port, which does not have this feature at all.
