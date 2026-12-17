#!/usr/bin/env bash
set -euo pipefail

# Build a standalone Linux AppImage for Historia-chan.
#
# Recommended setup (CPU-only PyTorch keeps the AppImage under ~1 GB instead
# of bundling ~5 GB of nvidia/triton CUDA wheels):
#
#   python3.12 -m venv .venv-build
#   .venv-build/bin/pip install --upgrade pip
#   .venv-build/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
#   .venv-build/bin/pip install PySide6 requests numpy sounddevice faster-whisper \
#       kokoro Pillow pynput beautifulsoup4 lancedb rapidocr evdev pyinstaller
#   .venv-build/bin/python -m spacy download en_core_web_sm
#   bash packaging/build_appimage.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x "${REPO_ROOT}/.venv-build/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/.venv-build/bin/python"
    elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="python3.12"
    fi
fi

echo "==> Using Python: ${PYTHON_BIN}"
if ! "${PYTHON_BIN}" -m PyInstaller --version >/dev/null 2>&1; then
    echo "Error: PyInstaller is not installed in ${PYTHON_BIN}." >&2
    echo "Install it with: ${PYTHON_BIN} -m pip install pyinstaller" >&2
    exit 1
fi

if ! "${PYTHON_BIN}" -c "import en_core_web_sm" >/dev/null 2>&1; then
    echo "Error: spaCy model 'en_core_web_sm' is not installed in ${PYTHON_BIN}." >&2
    echo "Install it with: ${PYTHON_BIN} -m spacy download en_core_web_sm" >&2
    exit 1
fi

echo "==> Running PyInstaller (--onedir)..."
"${PYTHON_BIN}" -m PyInstaller --clean --noconfirm packaging/historia.spec

APPDIR="${REPO_ROOT}/AppDir"
OUT_DIR="${REPO_ROOT}/packaging/out"
VERSION="${VERSION:-0.1.0}"
OUT_FILE="${OUT_DIR}/Historia-chan-${VERSION}-x86_64.AppImage"

echo "==> Assembling ${APPDIR}..."
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" "${OUT_DIR}"

cp -a "${REPO_ROOT}/dist/Historia-chan/." "${APPDIR}/usr/bin/"
cp "${REPO_ROOT}/packaging/historia-chan.desktop" "${APPDIR}/historia-chan.desktop"
cp "${REPO_ROOT}/assets/historia_h_icon.png" "${APPDIR}/historia-chan.png"
ln -sf "historia-chan.png" "${APPDIR}/.DirIcon"

cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
export PATH="${HERE}/usr/bin:${PATH}"
export QT_AUTO_SCREEN_SCALE_FACTOR=1
# Avoid QtWebEngine Chromium sandbox failures inside FUSE-mounted AppImages.
export QTWEBENGINE_DISABLE_SANDBOX="${QTWEBENGINE_DISABLE_SANDBOX:-1}"
exec "${HERE}/usr/bin/Historia-chan" "$@"
EOF
chmod +x "${APPDIR}/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [[ -z "${APPIMAGETOOL}" && -x "${REPO_ROOT}/appimagetool-x86_64.AppImage" ]]; then
    APPIMAGETOOL="${REPO_ROOT}/appimagetool-x86_64.AppImage"
fi
if [[ -z "${APPIMAGETOOL}" ]]; then
    echo "Error: appimagetool was not found on PATH." >&2
    echo "Download it from: https://github.com/AppImage/appimagetool/releases/latest" >&2
    echo "Then run: chmod +x appimagetool-x86_64.AppImage && APPIMAGETOOL=./appimagetool-x86_64.AppImage bash packaging/build_appimage.sh" >&2
    exit 1
fi

echo "==> Packing ${OUT_FILE}..."
ARCH=x86_64 "${APPIMAGETOOL}" --no-appstream "${APPDIR}" "${OUT_FILE}"
chmod +x "${OUT_FILE}"

echo "==> Done: ${OUT_FILE}"
ls -lh "${OUT_FILE}"
