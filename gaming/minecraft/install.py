"""The one file mindcraft needs, plus checks on the whole arrangement.

Everything else reaches mindcraft through the ``SETTINGS_PATH`` environment
variable, so the only file written inside the mindcraft folder is the bridge
plugin:

    gaming/minecraft/mindcraft/plugins/HistoriaCraft/main.js   (master copy)
            ->  <mindcraft>/src/plugins/HistoriaCraft/main.js

mindcraft hard-codes where plugins live (``PluginManager.importPlugins("src/plugins")``)
so this copy cannot be avoided. The repository keeps the master copy, and
this module can be run directly:

    python -m gaming.minecraft.install            # check + install
    python -m gaming.minecraft.install --check    # check only
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
from pathlib import Path


logger = logging.getLogger(__name__)

PLUGIN_DIR_NAME = "HistoriaCraft"
PLUGIN_FILE_NAME = "main.js"

MUST_EXIST_IN_MINDCRAFT: tuple[str, ...] = (
    "main.js",
    "settings.js",
    "src/server/mind_server.js",
    "profiles/defaults/_default.json",
)

NICE_TO_HAVE_IN_MINDCRAFT: tuple[str, ...] = (
    "node_modules/mineflayer/package.json",
    "node_modules/socket.io-client/package.json",
)


def repo_root() -> Path:
    from app_paths import bundle_dir
    return bundle_dir()


def plugin_source() -> Path:
    return repo_root() / "gaming" / "minecraft" / "mindcraft" / "plugins" / PLUGIN_DIR_NAME / PLUGIN_FILE_NAME


def plugin_target(mindcraft_dir: Path) -> Path:
    return Path(mindcraft_dir) / "src" / "plugins" / PLUGIN_DIR_NAME / PLUGIN_FILE_NAME


def _digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def plugin_installed(mindcraft_dir: Path) -> bool:
    return plugin_target(mindcraft_dir).is_file()


def plugin_is_current(mindcraft_dir: Path) -> bool:
    target = plugin_target(mindcraft_dir)
    return target.is_file() and _digest(target) == _digest(plugin_source())


def ensure_plugin(mindcraft_dir: Path) -> tuple[bool, str]:
    """Install or refresh the plugin. Safe to call on every launch."""
    source = plugin_source()
    if not source.is_file():
        return False, f"master copy is missing: {source}"

    mindcraft = Path(mindcraft_dir)
    if not mindcraft.is_dir():
        return False, f"mindcraft folder not found: {mindcraft}"

    target = plugin_target(mindcraft)

    if target.is_file() and _digest(target) == _digest(source):
        return True, "plugin already up to date"

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    except OSError as exc:
        return False, f"could not write {target}: {exc}"

    return True, f"installed {target}"


def check_mindcraft_install(mindcraft_dir: Path) -> tuple[bool, list[str], list[str]]:
    """Returns (ok, errors, warnings)."""
    mindcraft = Path(mindcraft_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if not mindcraft.is_dir():
        return False, [f"mindcraft folder not found: {mindcraft}"], []

    for relative in MUST_EXIST_IN_MINDCRAFT:
        if not (mindcraft / relative).is_file():
            errors.append(f"missing {relative}")

    if errors:
        return False, errors, warnings

    for relative in NICE_TO_HAVE_IN_MINDCRAFT:
        if not (mindcraft / relative).is_file():
            warnings.append(
                f"{relative} is missing — run `npm install` inside {mindcraft} first."
            )

    if not plugin_installed(mindcraft):
        warnings.append(
            "HistoriaCraft plugin is not installed yet; Historia installs it on launch."
        )
    elif not plugin_is_current(mindcraft):
        warnings.append(
            "HistoriaCraft plugin is older than the copy in this repository; "
            "it will be refreshed on launch."
        )

    return True, errors, warnings


def skin_file() -> Path:
    """The skin shipped with this repository."""
    from gaming.minecraft.skin import default_skin_file

    return default_skin_file()


def describe(mindcraft_dir: Path) -> list[str]:
    ok, errors, warnings = check_mindcraft_install(mindcraft_dir)

    lines = [f"mindcraft folder: {mindcraft_dir} ({'ok' if ok else 'broken'})"]

    # Reported here because a broken skin is invisible in the game: the body
    # simply walks in with the default face.
    from gaming.minecraft import skin as mc_skin

    skin_path = skin_file()
    usable, note = mc_skin.describe_skin_file(skin_path)
    lines.append(
        f"skin: {note}" if usable else f"skin: {skin_path} ({note})"
    )

    target = plugin_target(mindcraft_dir)
    if target.is_file():
        lines.append(f"plugin: {target} ({'current' if plugin_is_current(mindcraft_dir) else 'out of date'})")
    else:
        lines.append(f"plugin: not installed ({target})")

    lines.extend(f"error: {item}" for item in errors)
    lines.extend(f"note: {item}" for item in warnings)

    for mod in mc_skin.fabric_tailor_mods():
        lines.append(f"fabric tailor: {mod}")
    for mod in mc_skin.fabric_api_mods():
        lines.append(f"fabric api: {mod}")

    tailoring = mc_skin.fabric_tailor_note()
    if tailoring:
        lines.append(f"note: {tailoring}")

    # A path that exists here can be no file at all to a sandboxed launcher.
    app_id = mc_skin.flatpak_app_from_mod_folders()
    if app_id and mc_skin.hidden_from_sandbox(skin_path):
        lines.append(
            f"note: the launcher runs the game inside Flatpak's sandbox ({app_id}), "
            f"which cannot see {skin_path} at all; at launch a copy is placed under "
            f"{Path.home() / '.var' / 'app' / app_id / 'historia'} and that path "
            "is what the game is told to open."
        )

    return lines


# ============================================================
# Command line use
# ============================================================

def _default_mindcraft_dir() -> Path:
    from gaming.minecraft.options import DEFAULT_MINECRAFT_OPTIONS, mindcraft_folder

    return mindcraft_folder(DEFAULT_MINECRAFT_OPTIONS["mindcraft_dir"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up mindcraft for Historia.")
    parser.add_argument(
        "--mindcraft-dir",
        default=str(_default_mindcraft_dir()),
        help="where mindcraft-ce was downloaded to",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report only, do not write anything",
    )
    args = parser.parse_args(argv)

    mindcraft_dir = Path(args.mindcraft_dir)

    for line in describe(mindcraft_dir):
        print(line)

    if args.check:
        return 0

    installed, message = ensure_plugin(mindcraft_dir)
    print(f"plugin: {message}")
    return 0 if installed else 1


if __name__ == "__main__":
    raise SystemExit(main())
