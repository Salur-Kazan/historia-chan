# Android port (PySide6 for Android)

Historia-chan runs on Android as a normal APK. The app talks to a llama.cpp
server over the network, so the phone needs no model file.

The build uses the toolchain that ships with **PySide6 6.12**:
`pyside6-android-deploy` → [buildozer](https://buildozer.readthedocs.io/) →
[python-for-android](https://python-for-android.readthedocs.io/). The older
instructions in git history (`android/build.py` driving a hand-written Gradle
project, `pyside6-deploy android`, `pip install pyside6-android-tools`) do not
work with this version; `android/build.py` is the current helper and
`android/BUILD-NOTES.md` records the decisions behind it.

## What the Android build does

| Works on the phone | Same as on PC |
|---|---|
| Chat with llama.cpp, streaming replies | yes, identical prompts and history handling |
| Options page (server URL, temp, context size, chat options…) | yes |
| Character customization, `avatar/**.txt` prompts | yes, bundled in the APK |
| Chat instructions / reset / edit / copy buttons | yes |
| Web search | **visible but disabled** (no scraping stack in the APK yet) |
| TTS voice output | silent stub, UI unchanged |
| Voice input (STT), screenshot vision, LanceDB memory | present, disabled with a hint |
| 3D VRM model tab | not available (no QtWebEngine for Android) |

Desktop-only features stay in the UI so the port stays 1:1 with the PC app;
they report that the feature is not available on Android yet instead of
crashing. Chat on Android goes straight to the model server
(`llm/client.py` streaming), without the agent's tool schemas.

## Build machine

Checklist for a Fedora-like host. Everything below lives under `$HOME`, so
nothing system-wide is required except the host build tools.

| Item | Value on the reference machine | Env var to override |
|---|---|---|
| Host Python | `python3.12` with PySide6 6.12.0 (owns `pyside6-android-deploy`) | use that interpreter to run the helper |
| JDK | **17 only**, `~/tools/java-17-openjdk` (python-for-android rejects 18+; the system JDK may stay at 25) | `HISTORIA_JDK` |
| Android SDK | `~/Android/sdk` (must expose `cmdline-tools/bin/sdkmanager`) | `HISTORIA_SDK` |
| Android NDK | `~/Android/ndk/android-ndk-r28c` | `HISTORIA_NDK` |
| Cross wheels | `~/android-wheels/pyside6-6.12.0-6.12.0-cp310-abi3-android_aarch64.whl` and the matching `shiboken6-…` wheel (from `download.qt.io`, PyPI has no Android wheels) | `HISTORIA_WHEELS` |
| Staging dir | `~/Android/work/historiachan` | `HISTORIA_STAGE` |
| Host packages | `autoconf automake libtool libffi-devel pkg-config cmake ccache unzip git make ninja` |

python-for-android installs nothing on Linux; it only checks a whitelist, so a
missing host tool shows up as a compile error deep inside the build.

OpenSSL is compiled during the build and its scripts are Perl scripts, while
Fedora splits the Perl standard library across RPMs. Fix it without root:

    python3.12 android/build.py --add-perl-modules

That downloads the RPM closure (`perl-FindBin`, `perl-IPC-Cmd`,
`perl-Text-Template`, `perl-version` + deps) into `/tmp`, unpacks it into
`~/tools/perlmods`, and `android/recipes/openssl/__init__.py` (a local recipe
override) sets `PERL5LIB` inside the recipe env. A shell `PERL5LIB` does not
work: python-for-android builds a curated environment per recipe.

## Building the APK

    python3.12 android/build.py --check-only   # verify the machine, nothing else
    python3.12 android/build.py                # full build, first APK
    python3.12 android/build.py --no-stage     # rerun after code changes (fast)

The helper does four things:

1. **Stages the payload** into `~/Android/work/historiachan`. This is not
   cosmetic: python-for-android refuses a source path containing spaces, and this
   repository's directory name has them. The payload is chosen by an include list
   (`main.py`, `llm/`, `avatar/`, `vendor/`, `ui/android_chat_window.py`, icon),
   so `assets/`, `config/`, the desktop UI and the desktop-only packages never
   reach the APK. `config/system_options.json` contains a live API key: excluding
   `config/` is deliberate, the app starts from built-in defaults and writes its
   own config into the device's writable data directory.
2. **Runs `pyside6-android-deploy … --init --keep-deployment-files`**, which
   generates `buildozer.spec` plus the PySide6/shiboken6 recipes and jar files.
   The wrapper is only useful for that generation: on every run it deletes
   `deployment/`, `buildozer.spec` and the whole `.buildozer/` build cache, and
   it rewrites `buildozer.spec` with its own defaults, so it is not used for the
   build itself.
3. **Patches the spec** in the staging tree (and keeps a reviewed copy at
   `android/buildozer.spec`): app id `com.historia.historiachan`, label
   `Historia-chan`, `source.include_exts` with `txt, json, pem` (otherwise
   `avatar/**.txt` and `certifi/cacert.pem` are silently dropped),
   `source.exclude_dirs`, `android.permissions` with `internet`.
4. **Runs `buildozer android debug`** in the staging tree, which makes reruns
   incremental: python-for-android keeps its build cache in `.buildozer/`.

The APK appears as `~/Android/work/historiachan/historiachan-0.1-arm64-v8a-debug.apk`
(≈163 MiB: CPython 3.14 plus the whole Qt runtime from the wheel; trimming Qt
modules is a job for the next pass, see the size note below).

## Verifying an APK before touching a phone

    cd ~/Android/work/historiachan
    unzip -o historiachan-0.1-arm64-v8a-debug.apk assets/private.tar AndroidManifest.xml -d /tmp/apkcheck
    tar -tf /tmp/apkcheck/assets/private.tar          # payload: main.py, llm/, avatar/*.txt, vendor/
    # Does the APK really contain the change you just made? Compare the packaged
    # file with the repository copy (a size/line-count diff is enough):
    tar -xOf /tmp/apkcheck/assets/private.tar ui/android_chat_window.py | wc -l
    wc -l ui/android_chat_window.py
    python -c "d=open('/tmp/apkcheck/AndroidManifest.xml','rb').read(); \
    print(d.find('com.historia.historiachan'.encode('utf-16-le')))"   # app id, manifest strings are UTF-16

Expected: `avatar/**.txt` present, `vendor/requests` present, `config/` absent,
`deployment/` absent, `lib/arm64-v8a/*.so` for Qt + CPython.

## Screen fit (why the first phone build was cut off)

Qt for Android lays widgets out in **logical pixels**: the panel resolution
divided by the screen's pixel ratio. On a Samsung A-series panel (1080x2340,
ratio 2.25) the app is given about **480x1040**, not 1080x2340. A stylesheet
written for a desktop window therefore asks for roughly twice the width the
phone has, and QtWidgets neither wraps nor shrinks: controls past the right edge
are never drawn, and a too-tall column pushes the bottom row off the screen. That
is what made the Send / Voice / Screenshot buttons and the right-hand part of
the top bar disappear. The port now follows four rules:

* every pixel size in the stylesheet passes through
  `scaled_stylesheet(..., ui_scale)`, where `ui_scale` comes from the viewport
  width and the pixel ratio (capped, so a phone gets readable text while a
  desktop window keeps the original sizes);
* rows of controls go through `grid_row(...)`, which derives the column count
  from the available width: a five-button top bar becomes two rows on a phone
  instead of running off the screen;
* the input box has a viewport-derived min/max height and the chat log a
  minimum height, so no part of the chat page can grow past the screen;
* the chat page lives in a `QScrollArea` whose horizontal scrollbar is off, as
  the safety net: if a page ever asks for more height than the screen has it
  scrolls, and nothing can hide sideways.

The Options sub-tab captions are shortened under 620 logical pixels
(`System`, `Vision`, `Character`) because a `QTabBar` cannot wrap; the full
section titles are still inside each page.

Keep those rules when changing the UI: a new button row needs `grid_row`, a new
fixed size needs `scaled_stylesheet`, a new page needs the same scroll wrapper.
To check the geometry without a phone: build the window with
`-platform offscreen`, force `viewport_metrics()` to the phone's numbers, then
walk `win.findChildren(QWidget)` and compare
`widget.mapTo(win, rect.topLeft())` against the viewport - both pages now report
"offscreen: 0".

The streaming answer also has to keep its own line. Chat entries go through
`_append_html`, which parks the caret at the end of the document first:
`QTextEdit.append` leaves the caret where it was while `insertPlainText` writes
at the caret, and that mismatch is what made the model's text land inside the
message that had just been typed. User text is HTML-escaped on the way in, so a
message containing angle brackets cannot silently vanish.

## Running it on a phone

1. Start the model server on the PC (or on the phone) so the two devices see
   each other:

       llama-server -m <model.gguf> --host 0.0.0.0 --port 8080

2. Get the APK onto the phone. With `adb` connected:

       adb install -r historiachan-0.1-arm64-v8a-debug.apk

   or serve it once over the LAN and open the link in the phone's browser:

       python3 -m http.server 8000        # in the directory holding the APK

   Android 10 (API 28) is the minimum; `debug` mode means no signature checks
   and a readable crash dialog.

3. In Options → Model server, point the app at the PC:
   `http://<PC address on the LAN>:8080`. `http://127.0.0.1:8080` (the default)
   only works if llama.cpp runs on the phone itself.

4. Watch the console while testing:

       adb logcat -s python-python-for-android:INFO *:error

   Python tracebacks from the app surface there; a missing import shows up as
   `ModuleNotFoundError` on first chat attempt, not at launch.

## Things that will bite you

* **The URL is wrong** → the chat fails with a connection error in the chat
  bubble; check `llama-server --host 0.0.0.0` (binding to `127.0.0.1` is the
  classic reason a LAN address refuses).
* **`ModuleNotFoundError` at chat time** → the payload missed a file: check
  `source.include_exts` in `buildozer.spec` (the wrapper's defaults drop `.txt`
  prompts and `.pem`) and the include list in `android/build.py`.
* **BeautifulSoup is not in the APK.** The web-search helpers import it lazily
  and report that the feature is unavailable; do not import it at module level.
* **Reusing a stale stage** → `--no-stage` keeps `deployment/` and `.buildozer/`;
  after changing the payload list, run without `--no-stage` (it is slower but
  always correct).
* **APK size**: every Qt module from the wheel is shipped. The app itself only
  needs Core/Gui/Widgets, so the next pass can strip `lib/arm64-v8a/` and cut
  most of 163 MiB.

## Roadmap for the next pass

* Trim the Qt runtime that is shipped: the APK carries **176** `.so` files while
  the app uses `QtCore.abi3`, `QtGui.abi3`, `QtWidgets.abi3`, `libpyside6.abi3`,
  `libshiboken6.abi3`, `libpython3.14` and the plugin loader only. A post-build
  step (or a tighter `qt-libs`/`load_local_libs` pair) that removes the
  `lib/arm64-v8a/libQt6*.so` set is by far the biggest size win. Drop `vendor/`
  afterwards in favour of `urllib.request` in `llm/client.py`.
* Web search on Android: `beautifulsoup4` is pure Python and the import in
  `llm/safe_web_tool.py` is already lazy, so bundling it plus re-enabling the
  `llm/agent.py` tool loop behind the existing option is enough. TTS via a system
  player or `jnius`/`QMediaPlayer` instead of `sounddevice`, then STT, then
  LanceDB memory.
* Icons/splash, an `About` panel, real version numbers instead of `0.1`.
* Stop/CANCEL during a streaming reply clears the UI, but the phone-side worker
  does not interrupt the server-side generation yet (`ChatWorker` has no stop
  event), so the model may keep producing tokens for a while.
* `llm/agent.py` is still shipped inside the APK (imported by `llm/__init__.py`)
  even though the Android chat path never uses it; harmless, trim in the next pass.

See `android/BUILD-NOTES.md` for the decision log and the toolchain facts
this document deliberately keeps out of the way.
