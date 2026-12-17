"""How the body gets its face inside the game.

Read against mindcraft (``src/agent/agent.js``) and Fabric Tailor 2.6.2
(https://github.com/samolego/FabricTailor) rather than guessed, because a
mineflayer bot is only a *client*: how a player looks is decided by the
server, so Historia can merely hand the mod a sentence. Two sentences exist
(``SkinCommand.register()`` in the mod):

    /skin set URL   <classic|slim> <link>   ← mindcraft, on login (profile.skin)
    /skin set upload <classic|slim> <path>  ← our plugin, on spawn (profile.skin_local)

Both end at the same call in ``SkinFetcher``:

    URL form     → POST {url: <link>,  variant} to https://api.mineskin.org/v2/generate
    upload form  → POST the PNG bytes, read from the disk of the machine hosting the world

Minecraft stores a skin as a *signed* identity property, and the mod uses
MineSkin to produce that pair. What that means in practice:

* a localhost or LAN link can never work — it is **mineskin.org's** servers
  that open the link, never the game. This is why the file form exists here
  and why no local HTTP server is started any more;
* the file form needs no hosting, but it is not offline either: the bytes
  still go to api.mineskin.org to be signed;
* the path in the file form is read **on the machine that hosts the world**,
  so a path from another machine means nothing there;
* the mod only loads when it sits, next to Fabric API, in the very instance
  that hosts the world — otherwise the sentence is ignored in total silence,
  which is what the checks below are for.
"""

from __future__ import annotations

import logging
import re
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path


logger = logging.getLogger(__name__)

# The skin shipped with this repository (64x64, verified).
SKIN_FILE_NAME = "Historiaskin.png"

# Fabric Tailor's parser only accepts these two words; anything else makes
# the whole command fail to parse (SkinCommand.register).
SKIN_MODELS: tuple[str, ...] = ("classic", "slim")
# A launcher's Flatpak sandbox shows only these names from the home directory.
SANDBOX_VISIBLE_HOME_DIRS = (".config", ".local", ".var", "Downloads")

# Where a modded client keeps its mods, including PrismLauncher instances
# (each instance has its own mods folder - the jar has to be in the one
# that hosts the world).
CLIENT_MOD_FOLDER_PATTERNS: tuple[str, ...] = (
    ".minecraft/mods",
    "minecraft/mods",
    # PrismLauncher (org.prismlauncher.PrismLauncher) and other launchers
    # that keep per-instance folders.
    ".var/app/*/data/PrismLauncher/instances/*/minecraft/mods",
    ".var/app/*/data/*/instances/*/minecraft/mods",
    ".var/app/*/data/com.mojominecraft*/mods",
    ".local/share/*/data/com.mojominecraft*/mods",
    ".local/share/*/minecraft/mods",
)

MOD_FILE_SUFFIXES: frozenset[str] = frozenset({".jar", ".zip"})


# ============================================================
# The file itself
# ============================================================

def default_skin_file() -> Path:
    from app_paths import bundle_dir
    return bundle_dir() / "gaming" / "minecraft" / SKIN_FILE_NAME


def png_size(path: Path) -> tuple[int, int] | None:
    """Read the PNG header without any image library."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(24)
    except OSError:
        return None

    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None

    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def describe_skin_file(path: Path) -> tuple[bool, str]:
    """Returns (usable, note). ``note`` explains what is wrong, or what was found.

    The size rule is Fabric Tailor's own (``SkinFetcher.setSkinFromFile``):
    ``"Image dimensions are not 64x64 or 32x64!"`` — an HD sheet is refused
    by the mod, so accepting it here would only move the failure into the game.
    """
    skin_path = Path(path)

    if not skin_path.is_file():
        return False, "file not found"

    size = png_size(skin_path)
    if size is None:
        return False, "not a PNG"

    width, height = size
    if width != 64 or height not in (64, 32):
        return False, f"{width}x{height}: the mod only takes 64x64 or 64x32"

    return True, f"{skin_path.name} ({width}x{height})"


def is_clean_argument(value: str) -> bool:
    """The argument is the rest of one chat line (``message()`` in the mod),
    so a newline would cut the command in half and a leading space would
    become part of the path."""
    return "\n" not in value and "\r" not in value and not value.startswith(" ")


# ============================================================
# The sentences that can be sent
# ============================================================

def upload_command(model: str, path: Path) -> str:
    """The form that needs no hosting: the mod opens this path itself."""
    return f"/skin set upload {model} {Path(path)}"


def url_command(model: str, url: str) -> str:
    """The form mindcraft emits from ``profile.skin``."""
    return f"/skin set URL {model} {url}"


# ============================================================
# Is the client able to wear it?
# ============================================================

def client_mod_folders() -> list[Path]:
    home = Path.home()
    folders: list[Path] = []
    seen: set[str] = set()

    for pattern in CLIENT_MOD_FOLDER_PATTERNS:
        try:
            matches = sorted(home.glob(pattern))
        except (OSError, NotImplementedError):
            continue
        for folder in matches:
            # Two patterns can reach the same instance; the note below
            # would otherwise name the same folder twice.
            if folder.is_dir() and str(folder) not in seen:
                seen.add(str(folder))
                folders.append(folder)

    return folders


def mod_files_matching(needle: str) -> list[Path]:
    hits: list[Path] = []
    for folder in client_mod_folders():
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            continue
        for entry in entries:
            name = entry.name.lower()
            if entry.suffix.lower() in MOD_FILE_SUFFIXES and needle in name:
                hits.append(entry)
    return hits


def fabric_tailor_mods() -> list[Path]:
    return mod_files_matching("fabrictailor") or mod_files_matching("fabric tailor")


def fabric_api_mods() -> list[Path]:
    """Fabric Tailor is a Fabric mod and lists Fabric API as a requirement."""
    return mod_files_matching("fabricapi") or mod_files_matching("fabric-api")


def fabric_tailor_note() -> str:
    """Empty when the client can wear skins, a warning when it cannot.

    Empty mods folder and missing Fabric API are separate failures, and both
    are silent in the game, so the wording says which one was seen.
    """
    folders = client_mod_folders()

    if not folders:
        return (
            "no mod folder found in the usual places (~/.minecraft/mods, "
            "~/.var/app/org.prismlauncher.PrismLauncher/.../<instance>/minecraft/mods), "
            "so the game looks vanilla. The /skin sentence then sits in the chat unread "
            "and the body walks in with the default skin."
        )

    missing: list[str] = []

    if not fabric_tailor_mods():
        missing.append(
            "Fabric Tailor (modrinth.com/mod/fabrictailor) is not in: "
            + ", ".join(str(folder) for folder in folders)
        )
    elif not fabric_api_mods():
        missing.append(
            "Fabric API is missing next to Fabric Tailor — the mod needs it and "
            "will not load without it (modrinth.com/mod/fabric-api)."
        )

    if not missing:
        return ""

    return (
        "; ".join(missing)
        + " Note that a mod only counts in the instance that actually hosts "
        "the world: with PrismLauncher each instance has its own mods folder, and "
        "an instance without a mod loader ignores mods/ completely."
    )


def flatpak_app_from_mod_folders() -> str:
    """Which Flatpak app hosts the world, read off the mods folder we found.

    An instance under ``~/.var/app/<id>/`` can only have been written by that
    app, and it launches the game inside its own ``bwrap`` sandbox - which
    matters because that sandbox sees less of the disk than this side does.
    """
    for folder in client_mod_folders():
        parts = Path(folder).parts
        for index, part in enumerate(parts):
            if part == ".var" and index + 2 < len(parts) and parts[index + 1] == "app":
                return parts[index + 2]
    return ""


def hidden_from_sandbox(path: Path) -> bool:
    """True when the sandboxed launcher cannot see this file at all.

    Read off the running sandbox rather than guessed: inside it the home
    directory contains only .config, .local, .var and Downloads, so a PNG
    anywhere else in that tree is *no file at all* to that JVM however correct
    the path looks from here - which is what
    ``An error occurred: <path> (No such file or directory)`` means. Outside
    the home directory nothing is hidden, so nothing is done there.
    """
    home = Path.home()
    try:
        relative = Path(path).resolve().relative_to(home)
    except (ValueError, OSError):
        return False

    if not relative.parts:
        return False
    return relative.parts[0] not in SANDBOX_VISIBLE_HOME_DIRS


def stage_copy_for_sandbox(source: Path, app_id: str) -> Path:
    """Put the skin where the sandbox can read it.

    ``~/.var/app/<app id>/`` is visible inside that sandbox at the very same
    path string and is the app's own private data folder, so a copy goes there
    instead of asking the player to move their file around. It is a copy: the
    PNG in this repository stays the one place the skin is written, refreshed
    on every launch so editing it takes effect next time.
    """
    target = Path.home() / ".var" / "app" / app_id / "historia" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def same_machine_note(options: dict) -> str:
    """The file form is read on the machine hosting the world."""
    world_host = str(options.get("minecraft_host", "127.0.0.1")).strip() or "127.0.0.1"

    if world_host in ("127.0.0.1", "localhost"):
        return ""

    return (
        f"the world is reached at {world_host}, so it is not on this machine: the "
        "skin path would be read there, where this file does not exist. Put the "
        "PNG on that machine, or write a public skin URL instead."
    )


# ============================================================
# Resolving what the launch should ask for
# ============================================================

@dataclass(slots=True)
class SkinPlan:

    """What the launch should do about the body's face.

    ``url`` set   → mindcraft's ``profile.skin``, which sends ``/skin set URL``.
    ``file`` set  → our plugin sends ``/skin set upload`` at spawn (no hosting).
    neither       → no skin; mindcraft sends ``/skin clear`` instead.

    ``command`` is the exact sentence the game will be told, for the Gaming
    tab and the log.
    """

    url: str = ""
    file: Path | None = None
    model: str = "classic"
    command: str = ""
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def plan(options: dict) -> SkinPlan:
    """Decide the skin from the Gaming tab's settings. Touches nothing."""
    decision = SkinPlan()

    if not bool(options.get("minecraft_skin_enabled", True)):
        return decision

    decision.model = normalize_model(options.get("minecraft_skin_model"))

    # The client has to be able to hear the request at all; checked here so
    # the same note reaches preflight, the selftest and the Gaming tab.
    tailoring = fabric_tailor_note()
    if tailoring:
        decision.warnings.append(tailoring)

    external = str(options.get("minecraft_skin_url", "")).strip()
    if external:
        # A link of the player's own. It has to be openable by mineskin.org,
        # which is why localhost links are refused here rather than sent and
        # silently dropped on their side.
        if not is_clean_argument(external) or " " in external:
            decision.warnings.append(
                f"the skin link you typed ({external!r}) has whitespace in it; the "
                "game reads the /skin sentence as one line, so it would be broken."
            )
            return decision

        if _is_private_address(external):
            decision.warnings.append(
                f"the skin link ({external}) points at this machine, and it is "
                "mineskin.org that opens the link, not Minecraft — the mod would "
                "never reach it. Use the skin file instead, or a public link."
            )
            return decision

        decision.url = external
        decision.command = url_command(decision.model, external)
        decision.notes.append(f"skin: mindcraft will say {decision.command}")
        return decision

    skin_file = Path(str(options.get("minecraft_skin_file", "") or default_skin_file()))

    usable, note = describe_skin_file(skin_file)
    if not usable:
        decision.warnings.append(
            f"skin: {note} for {skin_file}. The body joins with the default skin;"
            " the mod only takes a 64x64 or 64x32 PNG."
        )
        return decision

    decision.notes.append(f"skin: {note}")

    if not is_clean_argument(str(skin_file)):
        decision.warnings.append(
            f"the skin path contains a newline ({skin_file!r}); it cannot be sent "
            "as a game command."
        )
        return decision

    machine_warning = same_machine_note(options)
    if machine_warning:
        decision.warnings.append(machine_warning)
        return decision

    # A sandboxed launcher reads less of the disk than the path suggests, so
    # the PNG is copied into the app's own data folder, which both sides see
    # under the same path. Refused in the open when that copy fails.
    app_id = flatpak_app_from_mod_folders()
    if app_id and hidden_from_sandbox(skin_file):
        if not bool(options.get("minecraft_skin_stage_file", True)):
            decision.warnings.append(
                f"the launcher runs the game inside Flatpak's sandbox ({app_id}), "
                f"which cannot see {skin_file} at all; the copy step is switched "
                f"off, so the mod would report no such file. Turn the copy back on "
                f"or choose a PNG under "
                f"{Path.home() / '.var' / 'app' / app_id}."
            )
            return decision
        try:
            staged = stage_copy_for_sandbox(skin_file, app_id)
        except OSError as error:
            decision.warnings.append(
                f"the skin could not be copied where the sandbox can read it: {error}"
            )
            return decision
        decision.notes.append(
            f"skin: the launcher's sandbox cannot see {skin_file}, so the copy at "
            f"{staged} is what the game is told to open"
        )
        skin_file = staged

    decision.file = skin_file
    decision.command = upload_command(decision.model, skin_file)
    decision.notes.append(f"skin: the plugin will say {decision.command}")
    return decision


def normalize_model(value: object) -> str:
    """Keep the model inside Fabric Tailor's vocabulary."""
    model = str(value or "").strip().lower()
    return model if model in SKIN_MODELS else SKIN_MODELS[0]


def _is_private_address(url: str) -> bool:
    """True when only this machine (or this LAN) could open the link."""
    try:
        host = re.split(r"^[a-zA-Z]+://", url, maxsplit=1)[-1].split("/", 1)[0]
    except re.error:
        host = url
    host = host.split(":")[0].strip().lower()

    if not host:
        return True
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return True
    # Anything on this machine's own private ranges.
    return bool(re.match(r"^(10|192\.168|172\.(1[6-9]|2\d|3[01]))", host))
