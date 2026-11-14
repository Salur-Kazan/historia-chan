"""The command catalogue.

mindcraft-ce already describes every command it can run, in
``src/agent/commands/actions.js`` and ``queries.js``. Rather than hand-copying
a list that goes stale, this module reads those files and turns them into
specs that are used for three things:

* validating what Historia's model produced before it is sent anywhere;
* splitting a reply into "say this" plus "do this", one command at a time,
  because mindcraft only executes the first command in a message;
* building the command reference that goes into Historia's prompt.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path


logger = logging.getLogger(__name__)


COMMAND_PATTERN = re.compile(r"!([A-Za-z][A-Za-z0-9_]*)")
NAME_PATTERN = re.compile(
    r"""name:\s*['"]!(?P<name>[A-Za-z][A-Za-z0-9_]*)['"]""",
)
# A description may be written with either quote style, and single quotes
# inside double-quoted text ("Get your bot's health") must not end it early.
DESCRIPTION_PATTERN = re.compile(r"""description:\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""")
PARAM_DESCRIPTION_PATTERN = re.compile(
    r"""description:\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
)
PARAM_KEY_PATTERN = re.compile(r"params:\s*\{")
PLUGIN_GLOB = "src/plugins/*/main.js"
BARE_WORD_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PARAM_PATTERN = re.compile(
    r"""['"](?P<name>[A-Za-z][A-Za-z0-9_]*)['"]\s*:\s*\{(?P<body>[^{}]*?)\}""",
)
TYPE_PATTERN = re.compile(r"""type:\s*['"](?P<type>[^'"]+)['"]""")
ARGUMENT_PATTERN = re.compile(
    r"""(?:"([^"]*)"|'([^']*)'|(-?\d+(?:\.\d+)?|true|false))""",
    re.IGNORECASE,
)

# Commands that must never be sent. !newAction hands the work to mindcraft's
# code generator, which is both an LLM call of its own and arbitrary code
# execution on this machine; the overrides keep allow_insecure_coding off,
# so refusing it here also keeps the model from wasting a turn on it.
DENIED_COMMANDS: frozenset[str] = frozenset(
    {
        "!newAction",
        # Kills the mindcraft agent process: her body disappears and the
        # bridge dies with it.
        "!restart",
        # Starts mindcraft's own self-prompting loop, a second brain running
        # beside Historia. max_commands: 0 is what keeps that loop off, and
        # this command is the one way back in.
        "!goal",
        # Wipes the agent's own chat history. It has no use for a body
        # whose words come from the bridge, and it is the kind of thing
        # that silently breaks a session.
        "!clearChat",
    }
)

# Shown to the model or not. These work if Historia asks for them correctly;
# they are left out of the reference because they are mindcraft's own
# machinery rather than things a companion body should be reaching for,
# and anything listed is something the model will try to use.
# Kept separate from DENIED_COMMANDS on purpose: hiding is not the same
# as forbidding, so a deliberate command still runs.
HIDDEN_FROM_DOCS: frozenset[str] = frozenset(
    {
        "!help",              # dumps mindcraft's whole manual as a tool result
        "!stfu",              # silences mindcraft's agent, not Historia
        "!startConversation", # mindcraft's conversation manager (bots only)
        "!endConversation",
        "!historiaSay",       # used by the bridge to mirror her reply
    }
)

#: Why each denied command is refused. The wording reaches Historia as
# the tool's answer, so it should say what went wrong rather than repeat
# one sentence for every case.
DENIED_REASONS: dict[str, str] = {
    "!newAction": "it runs code on this computer",
    "!restart": "it kills the body itself",
    "!goal": "it starts mindcraft's own agent loop beside Historia",
    "!clearChat": "it wipes mindcraft's own chat history",
}

#: Groups for the reference: what a command is for. A grouped list is both
#: shorter and easier for a small model to use than 45 lines in alphabetical
#: order, and a command with no group is listed under "other" so nothing
#: silently disappears from the reference.
COMMAND_GROUPS: dict[str, tuple[str, ...]] = {
    "look at the world": (
        "!stats", "!inventory", "!nearbyBlocks", "!entities",
        "!craftable", "!savedPlaces", "!modes", "!viewChest",
    ),
    "move": (
        "!followPlayer", "!goToPlayer", "!goToCoordinates",
        "!goToRememberedPlace", "!moveAway", "!stay", "!goToBed",
        "!rememberHere", "!searchForBlock", "!searchForEntity",
    ),
    "work with the world": (
        "!collectBlocks", "!placeHere", "!digDown", "!craftRecipe",
        "!getCraftingPlan", "!equip", "!consume", "!discard",
        "!putInChest", "!takeFromChest", "!clearFurnace", "!smeltItem",
        "!givePlayer", "!activate", "!setMode",
    ),
    "fight": (
        "!attack", "!attackPlayer",
    ),
    "look at a person": (
        "!lookAtPlayer", "!lookAtPosition", "!dancePoping", "!searchWiki",
    ),
    "stop and pause": (
        "!stop", "!endGoal",
    ),
}

# Kept in sync with "blocked_actions" in mindcraft/overrides.json.
BLOCKED_COMMANDS: frozenset[str] = frozenset(
    {
        "!checkBlueprint",
        "!checkBlueprintLevel",
        "!getBlueprint",
        "!getBlueprintLevel",
    }
)

TYPE_ALIASES: dict[str, str] = {
    "int": "int",
    "float": "float",
    "number": "float",
    "boolean": "boolean",
    "bool": "boolean",
    "string": "string",
    "blockname": "BlockName",
    "itemname": "ItemName",
}


@dataclass(slots=True)
class CommandSpec:

    name: str
    description: str = ""
    params: dict[str, dict[str, str]] = field(default_factory=dict)
    source: str = ""

    @property
    def param_names(self) -> list[str]:
        return list(self.params.keys())


class CommandCatalog:

    def __init__(self) -> None:
        self.specs: dict[str, CommandSpec] = {}

    # ========================================================
    # Loading
    # ========================================================

    def load_from_mindcraft(self, mindcraft_dir: Path) -> int:
        self.specs.clear()

        for relative in ("src/agent/commands/queries.js", "src/agent/commands/actions.js"):
            path = mindcraft_dir / relative
            if not path.is_file():
                logger.warning("Command source not readable: %s", path)
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("Could not read %s: %s", path, exc)
                continue

            self._parse_definitions(text, source=relative)

        # Plugins add commands the same way, and mindcraft only knows about
        # the ones listed in settings.plugins. HistoriaCraft adds !historiaSay,
        # so it is read from wherever it actually landed.
        for plugin_file in sorted(Path(mindcraft_dir).glob(PLUGIN_GLOB)):
            try:
                text = plugin_file.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("Could not read plugin %s: %s", plugin_file, exc)
                continue
            self._parse_definitions(text, source=str(plugin_file.relative_to(mindcraft_dir)))

        return len(self.specs)

    def _parse_definitions(self, text: str, source: str) -> None:
        matches = list(NAME_PATTERN.finditer(text))

        for index, match in enumerate(matches):
            start = match.start()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            block = text[start:end]

            name = "!" + match.group("name")

            description = _unquote(DESCRIPTION_PATTERN.search(block))

            params: dict[str, dict[str, str]] = {}
            params_key = PARAM_KEY_PATTERN.search(block)
            params_body = _extract_braced(block, params_key.end() - 1) if params_key else ""
            if params_body:
                for param_match in PARAM_PATTERN.finditer(params_body):
                    param_name = param_match.group("name")
                    param_spec = param_match.group("body")

                    type_match = TYPE_PATTERN.search(param_spec)
                    param_type = type_match.group("type") if type_match else "string"

                    params[param_name] = {
                        "type": param_type,
                        "description": _unquote(
                            PARAM_DESCRIPTION_PATTERN.search(param_spec)
                        ),
                    }

            self.specs[name] = CommandSpec(
                name=name,
                description=description,
                params=params,
                source=source,
            )

    # ========================================================
    # Lookup helpers
    # ========================================================

    def names(self) -> list[str]:
        return sorted(self.specs.keys())

    def usable_names(self) -> list[str]:
        return [
            name
            for name in self.names()
            if name not in DENIED_COMMANDS and name not in BLOCKED_COMMANDS
        ]

    def get(self, name: str) -> CommandSpec | None:
        return self.specs.get(_normalize(name))

    def docs(self, max_commands: int | None = None) -> str:
        """A compact reference for the prompt: name, syntax, one-line meaning.

        Grouped by what a command is for, with ``HIDDEN_FROM_DOCS`` left
        out. The text is what the model reads as "what I can do", so a
        command that appears here is a command it will try to use, and
        one it needs but cannot see is a command it will guess at.
        """
        listed = self.documented_names()

        lines: list[str] = []
        seen: set[str] = set()

        for group, names in COMMAND_GROUPS.items():
            members = [name for name in names if name in listed]
            if not members:
                continue
            lines.append(f"{group}:")
            for name in sorted(members):
                lines.append(f"    {self._usage_line(name)}")
            seen.update(members)

            if max_commands is not None and len(seen) >= max_commands:
                break

        rest = sorted(name for name in listed if name not in seen)
        if rest:
            lines.append("other:")
            for name in rest:
                lines.append(f"    {self._usage_line(name)}")

        return "\n".join(lines)

    def documented_names(self) -> list[str]:
        """What the reference shows: usable and not hidden."""
        return [
            name
            for name in self.usable_names()
            if name not in HIDDEN_FROM_DOCS
        ]

    def _usage_line(self, name: str) -> str:
        spec = self.specs[name]
        syntax = ", ".join(spec.param_names)
        usage = f"{spec.name}({syntax})" if syntax else spec.name
        return f"- {usage}: {spec.description}"

    # ========================================================
    # Parsing what the model wrote
    # ========================================================

    def extract(self, text: str) -> tuple[str, list[str]]:
        """Split a reply into prose and the commands it contains.

        mindcraft stops at the first command in a message, so a reply that
        contains two of them must be sent as separate messages.
        """
        if not text:
            return "", []

        commands = [f"!{match.group(1)}" for match in COMMAND_PATTERN.finditer(text)]
        return text.strip(), commands

    def parse(self, text: str) -> dict | None:
        """Return ``{"name": "!goToPlayer", "args": [...]}`` or ``None``.

        Follows mindcraft's own rule: the first command in the message wins
        and everything after it is ignored.
        """
        match = COMMAND_PATTERN.search(text or "")
        if not match:
            return None

        name = f"!{match.group(1)}"
        open_paren = text.find("(", match.end())
        close_paren = text.find(")", open_paren) if open_paren != -1 else -1

        raw_args: list[str] = []
        unquoted_words: list[str] = []
        if open_paren != -1 and close_paren > open_paren:
            inner = text[open_paren + 1:close_paren]
            for arg_match in ARGUMENT_PATTERN.finditer(inner):
                if arg_match.group(2) is not None:
                    continue
                raw_args.append(
                    arg_match.group(1)
                    if arg_match.group(1) is not None
                    else arg_match.group(3)
                )

            # mindcraft only recognises quoted strings, numbers and
            # true/false. An unquoted word is silently invisible to it, which
            # shows up as a confusing "wrong number of arguments" complaint,
            # so the argument text is scanned without its quoted parts.
            stripped = ARGUMENT_PATTERN.sub("", inner)
            unquoted_words = BARE_WORD_PATTERN.findall(stripped)

        return {
            "name": name,
            "args": raw_args,
            "text": text.strip(),
            "unquoted": unquoted_words,
        }

    # ========================================================
    # Validation
    # ========================================================

    def validate(self, text: str) -> tuple[bool, str, dict | None]:
        """Check a command before it is sent.

        Returns ``(ok, reason, parsed)``. Anything that fails here is reported
        to Historia instead of being thrown at mindcraft, which would answer
        with a syntax complaint the model then has to guess its way out of.
        """
        parsed = self.parse(text)
        if parsed is None:
            return False, "No mindcraft command found in the message.", None

        name = parsed["name"]

        if parsed.get("unquoted"):
            return False, (
                "Text arguments must be in double quotes, for example "
                f'!collectBlocks("oak_log", 5). These look like bare words: '
                f'{", ".join(parsed["unquoted"])}.'
            ), parsed

        if name in DENIED_COMMANDS:
            reason = DENIED_REASONS.get(
                name, "it is not something this body should do",
            )
            return False, f"{name} is not allowed: {reason}.", parsed

        if name in BLOCKED_COMMANDS:
            return False, f"{name} is disabled in the Minecraft settings.", parsed

        spec = self.specs.get(name)
        if spec is None:
            # Not in the catalogue: could be a plugin command added later.
            # Let mindcraft be the judge rather than blocking unknown names.
            return True, "", parsed

        expected = len(spec.param_names)
        given = len(parsed["args"])

        if expected != given:
            return False, (
                f"{name} takes {expected} argument(s): "
                f"{', '.join(spec.param_names)} — got {given}."
            ), parsed

        for index, (param_name, spec_param) in enumerate(spec.params.items()):
            raw = parsed["args"][index]
            ok, reason = _check_type(raw, spec_param.get("type", "string"))
            if not ok:
                return False, f"{name}: argument '{param_name}' {reason}.", parsed

        return True, "", parsed


def _extract_braced(text: str, open_index: int) -> str:
    """Return the inside of the ``{...}`` group starting at open_index.

    A regex cannot do this: params blocks nest (``params: { 'x': { ... } }``)
    and a lazy match stops at the first inner brace, which silently makes a
    command look like it takes no arguments.
    """
    depth = 0
    for index in range(open_index, len(text)):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1:index]
    return ""


def _unquote(match: re.Match | None) -> str:
    """Strip the surrounding quotes from a matched JS string literal."""
    if match is None:
        return ""
    literal = match.group(1)
    return literal[1:-1].strip()


def _normalize(name: str) -> str:
    name = str(name or "").strip()
    return f"!{name}" if name and not name.startswith("!") else name


def _check_type(raw: str, expected_type: str) -> tuple[bool, str]:
    expected = TYPE_ALIASES.get(str(expected_type).lower(), "string")

    if expected == "int":
        try:
            int(float(raw))
        except ValueError:
            return False, f"must be a whole number, got {raw!r}"
        return True, ""

    if expected == "float":
        try:
            float(raw)
        except ValueError:
            return False, f"must be a number, got {raw!r}"
        return True, ""

    if expected == "boolean":
        if str(raw).strip().lower() in {"true", "false", "1", "0", "on", "off", "t", "f"}:
            return True, ""
        return False, f"must be true or false, got {raw!r}"

    # BlockName / ItemName / string: mindcraft checks those against its own
    # block database, which this process does not have.
    return True, ""
