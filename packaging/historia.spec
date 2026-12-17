# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for Historia-chan (Linux AppImage & Windows .exe).

Build from the repository root using a clean CPU-PyTorch Python 3.12 venv so
the bundle does not pull in ~5 GB of nvidia/triton/CUDA wheels:

    pyinstaller --clean --noconfirm packaging/historia.spec

External binaries (llama-server), GGUF models, and user data (config/,
memory/) are intentionally excluded. At runtime, app_paths.py stores writable
data in ~/.local/share/Historia-chan (Linux) or %APPDATA%\\Historia-chan
(Windows).
"""

from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

REPO_ROOT = Path(SPECPATH).resolve().parent


def _safe_collect_data(pkg: str, **kwargs) -> list[tuple[str, str]]:
    try:
        return collect_data_files(pkg, **kwargs)
    except Exception:
        return []


def _safe_collect_bins(pkg: str) -> list[tuple[str, str]]:
    try:
        return collect_dynamic_libs(pkg)
    except Exception:
        return []


def _safe_collect_subs(pkg: str) -> list[str]:
    try:
        return collect_submodules(pkg)
    except Exception:
        return []


def _safe_copy_metadata(pkg: str) -> list[tuple[str, str]]:
    try:
        return copy_metadata(pkg)
    except Exception:
        return []


def _add_tree(src: Path, dst_root: str, *, skip_names: set[str] | None = None) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if not src.exists():
        return items
    skip = skip_names or set()
    for path in src.rglob("*"):
        if any(part in skip for part in path.relative_to(src).parts):
            continue
        if path.is_file():
            rel_parent = path.relative_to(src).parent.as_posix()
            target = dst_root if rel_parent == "." else f"{dst_root}/{rel_parent}"
            items.append((str(path), target))
    return items


datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = []

# Read-only application assets & prompts
datas += _add_tree(REPO_ROOT / "assets", "assets")
datas += _add_tree(REPO_ROOT / "avatar", "avatar", skip_names={"prompt_old"})

viewer_html = REPO_ROOT / "ui" / "viewer.html"
if viewer_html.is_file():
    datas.append((str(viewer_html), "ui"))

# Default VRMA animation config (copied/seeded into writable config_dir on save)
vrm_anim_cfg = REPO_ROOT / "config" / "vrm_animations.json"
if vrm_anim_cfg.is_file():
    datas.append((str(vrm_anim_cfg), "config"))

# Minecraft bridge templates & skin (exclude node_modules and .runtime)
mc_dir = REPO_ROOT / "gaming" / "minecraft"
for fname in ("bridge_client.js", "Historiaskin.png"):
    fpath = mc_dir / fname
    if fpath.is_file():
        datas.append((str(fpath), "gaming/minecraft"))
datas += _add_tree(
    mc_dir / "mindcraft",
    "gaming/minecraft/mindcraft",
    skip_names={"node_modules", ".runtime", "__pycache__"},
)

# Project packages (some imported dynamically or inside branches)
for local_pkg in ("agent_tools", "gaming", "llm", "memory", "speech", "tools", "ui", "vision"):
    hiddenimports += _safe_collect_subs(local_pkg)

# Third-party data/binaries/submodules needed by STT, TTS, OCR, and memory
for pkg in (
    "kokoro",
    "misaki",
    "espeakng_loader",
    "language_tags",
    "phonemizer",
    "segments",
    "csvw",
    "rfc3986",
    "num2words",
    "kernels",
    "spacy",
    "en_core_web_sm",
    "thinc",
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    "rapidocr",
    "onnxruntime",
    "lancedb",
    "pyarrow",
    "certifi",
    "pynput",
):
    datas += _safe_collect_data(pkg)
    binaries += _safe_collect_bins(pkg)

for pkg in ("pynput", "lancedb", "rapidocr", "kokoro", "misaki", "kernels", "en_core_web_sm"):
    hiddenimports += _safe_collect_subs(pkg)

# Package dist-info metadata queried at runtime via importlib.metadata
for pkg in (
    "spacy",
    "en_core_web_sm",
    "transformers",
    "huggingface_hub",
    "kernels",
    "kokoro",
    "misaki",
    "tokenizers",
    "safetensors",
    "torch",
    "numpy",
    "tqdm",
    "regex",
    "requests",
    "packaging",
    "filelock",
):
    datas += _safe_copy_metadata(pkg)

# Deduplicate while preserving order
hiddenimports = list(dict.fromkeys(hiddenimports))

excludes = [
    "android",
    "discord",
    "discord_bot",
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    # Exclude huge CUDA/Triton packages if accidentally present in the build venv.
    "nvidia",
    "triton",
]

if sys.platform == "win32":
    icon_path = REPO_ROOT / "assets" / "historia_h_icon.ico"
else:
    icon_path = REPO_ROOT / "assets" / "historia_h_icon.png"

a = Analysis(
    [str(REPO_ROOT / "main.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Historia-chan",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Historia-chan",
)
