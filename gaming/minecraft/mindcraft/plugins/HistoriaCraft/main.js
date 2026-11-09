// HistoriaCraft — the bridge plugin for Historia-chan.
//
// Master copy lives in Historia's repo at:
//     gaming/minecraft/mindcraft/plugins/HistoriaCraft/main.js
// install.py copies it to:
//     <mindcraft>/src/plugins/HistoriaCraft/main.js
// and gaming/minecraft/mindcraft/overrides.json enables it through
//     "plugins": ["HistoriaCraft"]
//
// What it does:
//  1. Adds the command !historiaSay("...") so Historia's own words can be
//     printed as chat inside Minecraft. It costs no LLM call, it just
//     speaks the exact text Historia produced.
//  2. Republishes game events over the mindserver as tagged messages
//     (@@HISTORIA@@{...}) so the bridge receives structured data instead of
//     scraping console text: plugin_ready, spawn, player_said, command_ack,
//     bot_said, skin_note, kicked.
//  3. Keeps the game chat readable: mindcraft's echo of an outside command
//     ("*web-client used goToPlayer*") and its command results (INVENTORY,
//     NEARBY_BLOCKS, "Action output: ...") are published to Historia as
//     command_ack / command_result events instead of being written into the
//     world. openChat is what sends a message both to the game and to the
//     mindserver, so the plugin has to republish a result it suppresses; the
//     bridge still hands it to Historia as the command's answer. MINECRAFT_QUIET_CHAT=0
//     turns the result filter off.

import { serverProxy } from '../../agent/agent_proxy.js';

const EVENT_TAG = '@@HISTORIA@@';

// mindcraft's own answer strings to a command that arrives from outside.
// Every one of these is copied from mindcraft's source, not guessed:
//   STATS / INVENTORY / WEARING / NEARBY_BLOCKS / CRAFTABLE_ITEMS /
//   NEARBY_ENTITIES  - src/agent/commands/queries.js
//   Agent Modes:     - src/agent/modes.js getDocs()
//   Saved place names: - queries.js !savedPlaces
//   Action output... - src/agent/action_manager.js getBotOutputSummary()
// Keep this list in sync with those files; a result that is not matched here
// only means it stays visible in the game chat, never that it is lost.
const RESULT_MARKERS = [
    /^STATS\b/,
    /^INVENTORY\b/,
    /^WEARING\b/,
    /^NEARBY_BLOCKS\b/,
    /^CRAFTABLE_ITEMS\b/,
    /^NEARBY_ENTITIES\b/,
    /^Agent Modes:/,
    /^Saved place names:/,
    /^Action output\b/,
    /^Command '[^']*' does not exist/,
];

// Unstructured complaints from an action ("Invalid item type: planks.").
// Trusted only while a command Historia sent is still waiting for its
// answer, so ordinary chatter from the world is never swallowed.
const ERRORISH_RESULT =
    /^(invalid|not enough|no such|unknown|cannot|could not|failed|error|an error occurred)/i;

export class PluginInstance {

    constructor(agent) {
        this.agent = agent;
        this.speaking = false;
        this.skinAsked = false;
        // A command sent by the bridge stays "awaiting an answer" until
        // something that reads like its result comes back.
        this.awaitingResult = false;
        // bridge.py sets MINECRAFT_QUIET_CHAT=0 when the Gaming tab option
        // "Keep result noise out of the game chat" is unticked.
        this.quietChat = process.env.MINECRAFT_QUIET_CHAT !== '0';
    }

    init() {
        this._patchOpenChat();
        this._listenToGame();
        this._announce();

        // mindcraft initializes plugins from inside startEvents(), which it
        // calls from its own once('spawn') handler - so by the time this runs
        // the spawn event has already fired and the listener below would sit
        // there forever. Asking here is the path that actually works; the
        // listener stays for a mindcraft that initializes earlier. The flag
        // keeps it to one message either way.
        this._wearLocalSkin();
    }

    // ────────────────────────────────────────────────────
    // Events
    // ────────────────────────────────────────────────────

    emitEvent(kind, data) {
        const socket = serverProxy.getSocket();
        if (!socket) {
            return;
        }
        const payload = Object.assign({ kind: kind }, data || {});
        try {
            socket.emit('agent-response', this.agent.name, EVENT_TAG + JSON.stringify(payload));
        } catch (error) {
            console.warn(`[HistoriaCraft] could not publish ${kind}: ${error.message}`);
        }
    }

    _announce() {
        // The mindserver socket may still be connecting while plugins load.
        // The bridge treats plugin_ready as proof that the structured events
        // are live; without it it falls back to parsing console output.
        let attempts = 0;
        const tryAnnounce = () => {
            attempts += 1;
            if (serverProxy.getSocket()) {
                this.emitEvent('plugin_ready', { name: this.agent.name });
                return;
            }
            if (attempts < 10) {
                setTimeout(tryAnnounce, 2000);
            }
        };
        tryAnnounce();
    }

    // ────────────────────────────────────────────────────
    // Speech channel + noise filter
    // ────────────────────────────────────────────────────

    _patchOpenChat() {
        const agent = this.agent;
        const original = agent.openChat.bind(agent);

        agent.openChat = (message) => {
            if (typeof message !== 'string') {
                return original(message);
            }

            // mindcraft echoes every command that arrives from outside as
            // "*web-client used <command>*". Keep it out of the game chat,
            // but report it to Historia as a command acknowledgement; from
            // here on, anything that arrives is a candidate result.
            if (message.startsWith('*web-client used ')) {
                this.emitEvent('command_ack', { text: message.slice(1, -1) });
                this.awaitingResult = true;
                return Promise.resolve();
            }

            // Historia's own words (!historiaSay) are speech, never noise.
            if (this.speaking) {
                this.emitEvent('bot_said', { text: message });
                return original(message);
            }

            // The body's report after a command: inventory, nearby blocks,
            // "Action output: ...". It is useful to Historia's model and
            // useless on screen, so it is published as a structured event
            // instead of being written into the game chat (openChat is also
            // what sends it to the mindserver, so skipping the original keeps
            // it out of the world's chat for everyone).
            if (this.quietChat && this._isResultNoise(message)) {
                this.emitEvent('command_result', { text: message });
                this.awaitingResult = false;
                return Promise.resolve();
            }

            return original(message);
        };
    }

    _isResultNoise(message) {
        const text = String(message || '').replace(/^\s+/, '');

        for (const marker of RESULT_MARKERS) {
            if (marker.test(text)) {
                return true;
            }
        }

        if (this.awaitingResult && ERRORISH_RESULT.test(text)) {
            return true;
        }

        return false;
    }

    // ────────────────────────────────────────────────────
    // Game state events
    // ────────────────────────────────────────────────────

    _listenToGame() {
        const agent = this.agent;
        const bot = agent.bot;

        if (!bot) {
            return;
        }

        bot.on('chat', (username, message) => {
            if (username === agent.name) {
                return; // the body's own voice, already handled
            }
            this.emitEvent('player_said', { from: username, text: message });
        });

        bot.on('whisper', (username, message) => {
            if (username === agent.name) {
                return;
            }
            this.emitEvent('player_said', { from: username, text: message, whisper: true });
        });

        bot.on('spawn', () => {
            this.emitEvent('spawn', { name: agent.name });
            this._wearLocalSkin();
        });

        bot.on('messagestr', (message, type) => {
            // What the world answers to the body's own messages. Fabric
            // Tailor replies with a *system* message to the player that issued
            // the command - the body - so its "skin set success" / error line
            // is nowhere in the game chat and Historia would otherwise only
            // ever know that she asked, never what the mod thought.
            const text = String(message || '');
            if (!/skin|tailor|fabric/i.test(text)) {
                return;
            }
            this.emitEvent('skin_reply', { text: text, type: String(type || 'system') });
        });

        bot.on('kicked', (reason) => {
            this.emitEvent('kicked', { reason: String(reason || '') });
        });

        bot.on('error', (error) => {
            this.emitEvent('bot_error', { message: String((error && error.message) || error || '') });
        });
    }

    // ────────────────────────────────────────────────────
    // The local-file skin
    // ────────────────────────────────────────────────────

    _wearLocalSkin() {
        // mindcraft's own hook (profile.skin, sent on login) only knows the
        // URL form, and it is *api.mineskin.org* that opens that URL - never
        // Minecraft - so a link from this machine can never be read. The
        // upload form makes the mod open the file on the machine hosting
        // the world, which needs no hosting at all. bridge_client.js puts
        // the path in profile.skin_local, a key mindcraft itself ignores.
        if (this.skinAsked) {
            return;
        }

        const agent = this.agent;
        const profile = agent.prompter ? agent.prompter.profile : null;
        const skin = profile ? profile.skin_local : null;

        if (!skin || !skin.path) {
            // Reported rather than swallowed: "the bridge prepared a skin but
            // the plugin could not see it" is a different failure from "the
            // mod ignored the sentence".
            this.skinAsked = true;
            this.emitEvent('skin_note', {
                state: 'nothing to send',
                profile_keys: profile ? Object.keys(profile).join(',') : '(no prompter yet)',
            });
            return;
        }

        const model = skin.model === 'fine' || skin.model === 'slim' ? 'slim' : 'classic';
        const line = `/skin set upload ${model} ${skin.path}`;

        this.skinAsked = true;

        try {
            agent.bot.chat(line);
            this.emitEvent('skin_note', { state: 'said', line: line });
        } catch (error) {
            console.warn(`[HistoriaCraft] could not ask for the skin: ${error.message}`);
            this.emitEvent('skin_note', {
                state: 'could not be said',
                line: line,
                reason: error.message,
            });
        }
    }

    // ────────────────────────────────────────────────────
    // Actions
    // ────────────────────────────────────────────────────

    getPluginActions() {
        return [
            {
                name: '!historiaSay',
                description: 'Say something in the game exactly as written.',
                params: {
                    'text': {
                        type: 'string',
                        description: 'The sentence to display in the game chat.',
                    },
                },
                // Not wrapped in runAsAction: speaking is instant and must
                // not occupy the action queue that movement/building uses.
                perform: async (agent, text) => {
                    this.speaking = true;
                    try {
                        await agent.openChat(text);
                    } finally {
                        this.speaking = false;
                    }
                    // Returning nothing keeps mindcraft from printing the
                    // command result as a second chat message.
                    return;
                },
            },
        ];
    }
}
