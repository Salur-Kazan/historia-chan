#!/usr/bin/env node
/**
 * Historia-chan <-> mindcraft-ce bridge.
 *
 * Historia (Python/Qt) spawns this file as a subprocess and talks to it with
 * JSON lines: one JSON object per line on stdin (instructions) and on stdout
 * (events). Everything in between is done here:
 *
 *   1. Resolves the templates in ./mindcraft/ into ./mindcraft/.runtime/
 *      - overrides.json  -> handed to mindcraft through SETTINGS_PATH
 *      - historia.json   -> the bot profile, absolute path is inside overrides
 *                          (profile.skin carries the link to Historia's in-
 *                          game skin, when one is configured)
 *      So mindcraft's own settings.js and profiles/ are never modified.
 *   2. Starts `node main.js` inside the mindcraft folder.
 *   3. Connects to the mindserver (Socket.IO, using mindcraft's own
 *      socket.io-client) as a web client, which is how outside code is
 *      allowed to talk to the bot at all.
 *   4. Translates everything it hears into events:
 *        - structured events published by the HistoriaCraft plugin
 *          (@@HISTORIA@@{...})
 *        - new-message / analytics-update from the mindserver
 *        - raw console lines from the mindcraft process, so Historia can
 *          explain failures instead of leaving a silent window
 *
 * Nothing here is Minecraft-specific beyond mindcraft's own message shapes.
 */

const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { createRequire } = require('module');

// ─────────────────────────────────────────────────────────────────────
// Configuration (all of it comes from the environment set by Historia)
// ─────────────────────────────────────────────────────────────────────

const MC_DIR = path.resolve(__dirname); // gaming/minecraft
const MINDCRAFT_DIR = process.env.MINECRAFT_DIR || '/home/SalurKazan/Files/LLM/mindcraft';
const RUNTIME_DIR = process.env.HISTORIA_MINECRAFT_RUNTIME_DIR || path.join(MC_DIR, '.runtime');

const MINECRAFT_HOST = process.env.MINECRAFT_HOST || '127.0.0.1';
const MINECRAFT_PORT = parseInt(process.env.MINECRAFT_PORT || '55916', 10);
const MINDSERVER_HOST = process.env.MINDSERVER_HOST || 'localhost';
const MINDSERVER_PORT = parseInt(process.env.MINDSERVER_PORT || '8081', 10);
const BOT_NAME = process.env.MINECRAFT_BOT_NAME || 'Historia';

const LLM_BASE_URL = process.env.LLM_BASE_URL || 'http://127.0.0.1:8080';
const LLM_MODEL = process.env.LLM_MODEL || '';

// The body's face. Only Fabric Tailor can answer, and both of its forms end
// at api.mineskin.org (SkinFetcher), which is what signs the texture:
//   profile.skin        -> mindcraft says "/skin set URL <model> <link>" on login,
//                          and *mineskin.org* opens the link, not Minecraft,
//                          so a localhost link can never work;
//   profile.skin_local  -> our HistoriaCraft plugin says "/skin set upload
//                          <model> <path>" at spawn, and the mod reads that
//                          file from the machine hosting the world. No hosting,
//                          no URL.
// bridge.py decided which one applies; empty in both means "no skin", and
// mindcraft then says "/skin clear".
const SKIN_URL = process.env.MINECRAFT_SKIN_URL || '';
const SKIN_FILE = process.env.MINECRAFT_SKIN_FILE || '';
const SKIN_MODEL = ['classic', 'slim'].includes(process.env.MINECRAFT_SKIN_MODEL)
    ? process.env.MINECRAFT_SKIN_MODEL
    : 'classic';

const EVENT_TAG = '@@HISTORIA@@';

// Whether the HistoriaCraft plugin hides mindcraft's command results
// (inventory dumps, "Action output: ...") from the game chat. It is read from
// the environment, which bridge.py sets from the Gaming tab option and which
// this file passes on to the mindcraft process by inheriting process.env.
const QUIET_CHAT = process.env.MINECRAFT_QUIET_CHAT !== '0';

const requireFromMindcraft = createRequire(path.join(MINDCRAFT_DIR, 'index.js'));

// ─────────────────────────────────────────────────────────────────────
// Event / instruction protocol
// ─────────────────────────────────────────────────────────────────────

function emit(kind, data) {
    const payload = Object.assign({ kind: kind }, data || {});
    process.stdout.write(JSON.stringify(payload) + '\n');
}

function emitOnceSeen(kind, data) {
    emit(kind, data);
}

function fail(message, extra) {
    emit('bridge_error', Object.assign({ message: message }, extra || {}));
}

// ─────────────────────────────────────────────────────────────────────
// 1. Templates -> .runtime files
// ─────────────────────────────────────────────────────────────────────

async function discoverModel() {
    if (LLM_MODEL) {
        return LLM_MODEL;
    }
    // llama.cpp's /models endpoint reports the id it actually accepts. Asking
    // beats hard-coding a name that changes whenever a different GGUF loads.
    return await new Promise((resolve) => {
        const target = new URL('/models', LLM_BASE_URL);
        const http = target.protocol === 'https:' ? requireFromMindcraft('https') : requireFromMindcraft('http');
        const req = http.get(
            {
                hostname: target.hostname,
                port: target.port,
                path: target.pathname,
                timeout: 5000,
            },
            (res) => {
                let body = '';
                res.on('data', (chunk) => (body += chunk));
                res.on('end', () => {
                    try {
                        const parsed = JSON.parse(body);
                        resolve(parsed.data && parsed.data[0] ? parsed.data[0].id : '');
                    } catch (error) {
                        resolve('');
                    }
                });
            },
        );
        req.on('error', () => resolve(''));
        req.on('timeout', () => {
            req.destroy();
            resolve('');
        });
    });
}

async function prepareRuntimeFiles(modelId) {
    fs.mkdirSync(RUNTIME_DIR, { recursive: true });

    const overridesSrc = path.join(MC_DIR, 'mindcraft', 'overrides.json');
    const profileSrc = path.join(MC_DIR, 'mindcraft', 'historia.json');
    const overridesDst = path.join(RUNTIME_DIR, 'overrides.json');
    const profileDst = path.join(RUNTIME_DIR, 'historia.json');

    const overridesRaw = stripComments(fs.readFileSync(overridesSrc, 'utf8'));
    const profileRaw = stripComments(fs.readFileSync(profileSrc, 'utf8'));

    const profileJson = JSON.parse(
        profileRaw.replace(/__LLAMACPP_MODEL__/g, modelId).replace(/__LLAMACPP_URL__/g, LLM_BASE_URL),
    );
    profileJson.name = BOT_NAME;

    let skinCommand = '';

    if (SKIN_URL) {
        profileJson.skin = {
            model: SKIN_MODEL,
            path: SKIN_URL,
        };
        skinCommand = `/skin set URL ${SKIN_MODEL} ${SKIN_URL}`;
    } else if (SKIN_FILE) {
        // mindcraft never reads this key: it is for the HistoriaCraft plugin,
        // which sends the sentence once the body is actually in the world.
        profileJson.skin_local = {
            model: SKIN_MODEL,
            path: SKIN_FILE,
        };
        skinCommand = `/skin set upload ${SKIN_MODEL} ${SKIN_FILE}`;
    }
    fs.writeFileSync(profileDst, JSON.stringify(profileJson, null, 2));

    const overridesJson = JSON.parse(
        overridesRaw.replace(/__HISTORIA_MINECRAFT__/g, MC_DIR.replace(/\\/g, '/')),
    );
    overridesJson.profiles = [profileDst];
    overridesJson.host = MINECRAFT_HOST;
    overridesJson.port = MINECRAFT_PORT;
    overridesJson.mindserver_host = MINDSERVER_HOST;
    overridesJson.mindserver_port = MINDSERVER_PORT;
    fs.writeFileSync(overridesDst, JSON.stringify(overridesJson, null, 2));

    return { overridesDst, profileDst, modelId, skinCommand: skinCommand };
}

// The templates carry a "_comment" key so they stay valid JSON while still
// explaining themselves. Remove it before handing the file to mindcraft.
function stripComments(text) {
    const parsed = JSON.parse(text);
    if (parsed && typeof parsed._comment === 'string') {
        delete parsed._comment;
    }
    return JSON.stringify(parsed);
}

// ─────────────────────────────────────────────────────────────────────
// 2. mindcraft process
// ─────────────────────────────────────────────────────────────────────

let mindcraftProcess = null;
let shuttingDown = false;

function startMindcraft(overridesDst) {
    const child = spawn('node', ['main.js'], {
        cwd: MINDCRAFT_DIR,
        env: Object.assign({}, process.env, { SETTINGS_PATH: overridesDst }),
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    mindcraftProcess = child;

    emit('mindcraft_started', { pid: child.pid, cwd: MINDCRAFT_DIR, settings_path: overridesDst });

    attachLineReader(child.stdout, 'stdout');
    attachLineReader(child.stderr, 'stderr');

    child.on('exit', (code, signal) => {
        emit('mindcraft_exit', { code: code, signal: signal });
        if (!shuttingDown) {
            fail('mindcraft stopped on its own', { code, signal });
        }
    });

    child.on('error', (error) => {
        fail('could not start mindcraft', { reason: error.message });
    });

    return child;
}

function attachLineReader(stream, streamName) {
    let buffer = '';
    stream.setEncoding('utf8');
    stream.on('data', (chunk) => {
        buffer += chunk;
        let index = buffer.indexOf('\n');
        while (index !== -1) {
            const line = buffer.slice(0, index).replace(/\r$/, '');
            buffer = buffer.slice(index + 1);
            if (line.trim().length > 0) {
                emit('log', { stream: streamName, line: line });
            }
            index = buffer.indexOf('\n');
        }
    });
    stream.on('end', () => {
        const line = buffer.replace(/\r$/, '');
        if (line.trim().length > 0) {
            emit('log', { stream: streamName, line: line });
        }
    });
}

// ─────────────────────────────────────────────────────────────────────
// 3. The mindserver socket (Socket.IO)
// ─────────────────────────────────────────────────────────────────────

let socket = null;
let connected = false;
let sawPlugin = false;

function connectMindserver() {
    const io = requireFromMindcraft('socket.io-client');

    socket = io(`http://${MINDSERVER_HOST}:${MINDSERVER_PORT}`, {
        reconnection: true,
        reconnection_delay: 1000,
        reconnection_delay_max: 4000,
        reconnection_limit: 0,
        timeout: 8000,
    });

    socket.on('connect', () => {
        connected = true;
        emit('mindserver_connected', {
            url: `http://${MINDSERVER_HOST}:${MINDSERVER_PORT}`,
            plugin_events: sawPlugin,
        });
        // This is what makes the mindserver treat us as a UI client: only
        // "web clients" receive the new-message / analytics-update broadcasts.
        socket.emit('web-client-connect');
    });

    socket.on('disconnect', (reason) => {
        connected = false;
        emit('mindserver_disconnected', { reason: reason });
    });

    socket.on('connect_error', (error) => {
        emit('mindserver_waiting', { reason: error.message });
    });

    socket.on('register-agents-success', () => {
        emit('agents_registered', {});
    });

    socket.on('agents-update', (agents) => {
        const list = (agents || []).map((a) => ({ name: a.name, in_game: !!a.in_game }));
        emit('agents_update', { agents: list });
    });

    socket.on('new-message', (agentName, message) => {
        handleNewMessage(agentName, message);
    });

    socket.on('analytics-update', (analytics) => {
        // getAnalyticsSummary() sends agents as an ARRAY, each entry carrying
        // isOnline plus the game status fields mindcraft pushes
        // (health, hunger, xp, level, location, inventory).
        const entry = pickAgent(analytics && analytics.agents, BOT_NAME);
        if (!entry) {
            return;
        }
        emit('agent_status', {
            name: BOT_NAME,
            health: entry.health,
            hunger: entry.hunger,
            xp: entry.xp,
            level: entry.level,
            location: entry.location,
            online: !!entry.isOnline,
            sessions: entry.sessionsCount,
            commands_executed: entry.commandsExecuted,
            last_activity: entry.lastActivity,
        });
    });
}

function pickAgent(agents, name) {
    if (!Array.isArray(agents)) {
        return null;
    }
    for (const entry of agents) {
        if (entry && entry.name === name) {
            return entry;
        }
    }
    return null;
}

function handleNewMessage(agentName, message) {
    if (!message || typeof message !== 'object') {
        return;
    }
    const text = message.message;
    if (typeof text !== 'string') {
        return;
    }

    // Events published by the HistoriaCraft plugin ride on the same channel.
    if (text.startsWith(EVENT_TAG)) {
        let payload;
        try {
            payload = JSON.parse(text.slice(EVENT_TAG.length));
        } catch (error) {
            emit('plugin_event_unparsed', { text: text });
            return;
        }
        if (payload.kind === 'plugin_ready') {
            sawPlugin = true;
        }
        emitOnceSeen(payload.kind, payload);
        return;
    }

    // mindcraft sends the Fabric Tailor sentence as ordinary chat when the
    // body logs in. It is meant for the player's client, not for Historia's
    // log, and it would otherwise look like the body saying a URL to the
    // world.
    if (text.startsWith('/skin ')) {
        return;
    }

    if (message.from === 'web-client') {
        // Our own instruction, echoed back by the mindserver. Useful as an
        // ack, and the only sign that the agent is actually logged in.
        emit('sent_ack', { text: text, to: agentName });
        return;
    }

    // Anything the body said or produced as a command result.
    // The body said something that is not a command result: her own words,
    // or what the world answers to her. A filtered result never gets here,
    // because openChat is what emits agent-response; the plugin republishes
    // those as 'command_result' instead.
    emit('body_message', { text: text, from: message.from, type: message.type });
}

// ─────────────────────────────────────────────────────────────────────
// 4. Instructions arriving from Historia on stdin
// ─────────────────────────────────────────────────────────────────────

function handleInstruction(line) {
    let instruction;
    try {
        instruction = JSON.parse(line);
    } catch (error) {
        emit('instruction_rejected', { reason: 'not JSON', line: line });
        return;
    }

    const op = instruction.op;

    if (op === 'shutdown') {
        shutdown('history closed Minecraft');
        return;
    }

    if (op === 'ping') {
        emit('bridge_state', {
            connected: connected,
            plugin_events: sawPlugin,
            mindcraft_pid: mindcraftProcess ? mindcraftProcess.pid : null,
            bot_name: BOT_NAME,
        });
        return;
    }

    if (!socket || !connected) {
        emit('instruction_rejected', { reason: 'mindserver not connected', op: op });
        return;
    }

    if (op === 'command' || op === 'query') {
        // The text already contains a mindcraft '!' command. mindcraft runs
        // commands that arrive from outside directly, with no LLM involved,
        // and reports the result back over new-message.
        const text = String(instruction.text || '');
        if (!text.startsWith('!')) {
            emit('instruction_rejected', { reason: 'command must start with !', op: op, text: text });
            return;
        }
        socket.emit('send-message', BOT_NAME, text);
        emit('instruction_sent', { op: op, text: text });
        return;
    }

    if (op === 'say') {
        // Historia's own words, printed in-game through the plugin action.
        const text = String(instruction.text || '');
        const escaped = text.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
        socket.emit('send-message', BOT_NAME, `!historiaSay("${escaped}")`);
        emit('instruction_sent', { op: op, text: text });
        return;
    }

    if (op === 'status') {
        socket.emit('request-status', BOT_NAME);
        emit('instruction_sent', { op: op, text: '' });
        return;
    }

    emit('instruction_rejected', { reason: 'unknown op', op: op });
}

function shutdown(reason) {
    if (shuttingDown) {
        return;
    }
    shuttingDown = true;
    emit('shutting_down', { reason: reason });

    // Ask the mindserver to close its agents; it shuts the main process down
    // gracefully, which in turn stops the agent child process.
    if (socket && connected) {
        try {
            socket.emit('shutdown');
        } catch (error) {
            /* nothing left to do */
        }
    }

    if (mindcraftProcess && mindcraftProcess.pid) {
        try {
            mindcraftProcess.kill('SIGINT');
        } catch (error) {
            /* already gone */
        }
    }

    setTimeout(() => process.exit(0), 1500);
}

// ─────────────────────────────────────────────────────────────────────
// Entry
// ─────────────────────────────────────────────────────────────────────

async function main() {
    emit('bridge_boot', {
        mindcraft_dir: MINDCRAFT_DIR,
        runtime_dir: RUNTIME_DIR,
        mindserver: `http://${MINDSERVER_HOST}:${MINDSERVER_PORT}`,
        minecraft_server: `http://${MINECRAFT_HOST}:${MINECRAFT_PORT}`,
        bot_name: BOT_NAME,
    });

    // Reported once so the Gaming tab and the selftest can say which way the
    // result filter went, instead of leaving a silent world.
    emit('quiet_chat', {
        hidden: QUIET_CHAT,
        env: process.env.MINECRAFT_QUIET_CHAT || '(unset, hidden by default)',
    });

    if (!fs.existsSync(MINDCRAFT_DIR)) {
        fail('mindcraft folder not found', { path: MINDCRAFT_DIR });
        process.exit(2);
    }

    const modelId = await discoverModel();
    if (!modelId) {
        emit('model_discovery_failed', { llm_base_url: LLM_BASE_URL, fallback: LLM_MODEL });
    } else {
        emit('model_discovered', { model: modelId, llm_base_url: LLM_BASE_URL });
    }

    let prepared;
    try {
        prepared = await prepareRuntimeFiles(modelId || LLM_MODEL || 'local-model');
    } catch (error) {
        fail('could not prepare the mindcraft settings', { reason: error.message });
        process.exit(2);
    }
    emit('runtime_prepared', prepared);

    if (prepared.skinCommand) {
        // The exact sentence the game will be told, so the Gaming tab and
        // the log can be compared against the game chat.
        emit('skin_applied', {
            command: prepared.skinCommand,
        });
    }

    if (process.env.DRY_RUN === '1') {
        // Validates the templates, the placeholders and the llama.cpp model
        // id without starting anything. Used by the "check only" path.
        emit('dry_run_complete', { overrides: prepared.overridesDst, profile: prepared.profileDst });
        process.exit(0);
    }

    const child = startMindcraft(prepared.overridesDst);
    if (!child) {
        process.exit(2);
    }
    connectMindserver();

    process.stdin.setEncoding('utf8');
    let pending = '';
    process.stdin.on('data', (chunk) => {
        pending += chunk;
        let index = pending.indexOf('\n');
        while (index !== -1) {
            const line = pending.slice(0, index).trim();
            pending = pending.slice(index + 1);
            if (line.length > 0) {
                handleInstruction(line);
            }
            index = pending.indexOf('\n');
        }
    });
    process.stdin.on('end', () => shutdown('stdin closed'));
}

process.on('SIGINT', () => shutdown('signal SIGINT'));
process.on('SIGTERM', () => shutdown('signal SIGTERM'));
process.on('uncaughtException', (error) => {
    fail('bridge crashed', { reason: String((error && error.message) || error) });
    shutdown('uncaught exception');
});

main();
