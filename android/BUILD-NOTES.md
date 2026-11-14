# Historia-chan Android APK — decision log & build plan (v2)

Working dir: `/home/SalurKazan/Files/GithubPush/Historia-chan/historia-chan - android sürümü denemek`

## Toolchain reality (verified)
- Host Python for the PySide CLI tools: `/usr/bin/python3.12` (3.12.16), user-site PySide6 **6.12.0**
  (`~/.local/lib/python3.12/site-packages/PySide6/`) → `~/.local/bin/pyside6-*`
- System `python`/`python3` = 3.14 with PySide6 6.11.2 (desktop app). Not the Android host.
- `pyside6-deploy` (6.12) = desktop/Nuitka only. **`pyside6-deploy android` no longer exists**
  (`error: unrecognized arguments: --entry-point ... --output-dir ...`).
- Android deployer is now `pyside6-android-deploy` → buildozer + python-for-android
  (`P4A_COMMIT = 58d21141f17c889bf8585f5665921d72028f8831`, `p4a.bootstrap = qt`).
- `pip install "pyside6-android-tools"` (README-android.md) = **does not exist on PyPI (404)**.
- p4a host prerequisites at that commit: JDK **17**, openssl, autoconf, automake, libtool, pkg-config, cmake.
  Installed on this Fedora 44 box: autoconf, automake, libtool(ize), ccache, cmake, pkg-config, unzip, git, make, ninja ✅
  `/usr/lib/jvm` has **only java-25-openjdk** → JDK 17 install needed for builds only.
- `sqlite3-devel`: **not needed** (not a p4a prerequisite; on-device CPython is python.org's prebuilt
  Android 3.14 tarball; `requirements` is forced to `python3,shiboken6,PySide6`).
- Missing pip bits in the 3.12 env: `pkginfo`, `buildozer`, `cython` (auto-installed via
  `[python] android_packages = buildozer==1.6.0,cython==0.29.33`); `packaging` is 26.3 vs pin `==24.1`.
- Android wheels needed (not on PyPI, present on download.qt.io, name must contain arch):
  `pyside6-6.12.0-6.12.0-cp310-abi3-android_aarch64.whl`, `shiboken6-6.12.0-6.12.0-cp310-abi3-android_aarch64.whl`
- NDK pinned: **r28c** (`ANDROID_NDK_VERSION = "28c"`); must contain
  `toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readobj`.
- API levels: min 28 (Android 10+), build api 35, ndk_api 28. Arch: aarch64 or x86_64 only.
- `mode = debug` → `.apk`; `mode = release` → `.aab`.
- `cleanup()` deletes `buildozer.spec` + `.buildozer` unless `--keep-deployment-files`.
- If `buildozer.spec` already exists in the project dir, `Buildozer.initialize()` returns early →
  **`BuildozerConfig` is skipped**, so all auto-computed keys (p4a.commit/branch/bootstrap/local_recipes/
  extra_args, android.add_jars, api/minapi/ndk_api, archs, permissions, icon, bin_dir) must be copied from a
  generated one, not invented.

## Locked decisions
| Item | Decision |
|---|---|
| arch | aarch64 (real phone) |
| features in APK | chat + Options + character customization |
| web search | dropped from the Android build |
| unavailable features | kept visible + disabled + hint text (1:1 with PC) |
| chat path on phone | **no-tools**: `llm/client.py` chat without tool schemas when web search is off |
| beautifulsoup4 | lazy/guarded import inside `llm/safe_web_tool.py`; Tavily (JSON) keeps working, Bing/YouTube/title extraction report "not available in this build" |
| requests | vendored into `android/vendor/` + one `sys.path` line in `main.py` |
| identity | label `Historia-chan`, package `com.historia` + name `historiachan` |
| icon | `android/icon/icon.png` (verified 312×312 PNG RGBA — square, acceptable) |
| config/ | excluded from APK → built-in defaults on device, no Tavily key shipped |
| llama.cpp | started manually (phone or PC); URL stays editable in Options; default `http://127.0.0.1:8080` |
| git | **no commits by the assistant**; files only, user commits later |
| build helper | `android/build.py` = one-shot (check prereqs → write specs → run build) |
| first build | one lean debug APK |
| `buildozer.spec` | maintained as `android/buildozer.spec` in the repo, copied to the project root by the helper before each build (so the auto-generated values are pinned, not invented) |
| thinking/tool markup on the lean path | a stream-safe stripper in the Android chat worker (buffer partial tag fragments across SSE deltas) |
| JDK handling | JDK 17 installed next to 25, used **only** as `JAVA_HOME` for the build command; system default stays 25 |
| SDK/NDK handling | shared install, passed with `--sdk-path` / `--ndk-path` (Android-Studio friendly), **not** the tool's own `~/.pyside6_android_deploy` cache |
| scope of this pass | second pass (stdlib HTTP instead of vendored requests, web search back on Android, TTS/STT/memory ports) explicitly out of scope |

## Machine values captured (filled in as steps 3-7 run)

| Value | Status |
|---|---|
| JDK 17 prefix | `~/tools/java-17-openjdk` (Temurin **OpenJDK17U-jdk_x64_linux_hotspot_17.0.21_9**, sha256 verified, `javac 17.0.21`); tarball kept at `~/tools/jdk17.tar.gz` |
| pip bits (pkginfo / packaging pin) | `pkginfo 2.0` installed into the python3.12 user-site. `packaging` **left at 26.3** (the `==24.1` pin in `requirements-android.txt` deliberately NOT applied — see deviation note) |
| shared SDK root | `~/Android/sdk` — `cmdline-tools/latest/{bin,lib}` (real) + `cmdline-tools/{bin,lib}` symlinks so **both** the PySide tool's `<sdk>/cmdline-tools/bin/sdkmanager` check and Android Studio's `latest` convention resolve; `licenses/` accepted; installed `platform-tools`, `build-tools;37.0.0` (newest non-rc, 44 available), `platforms;android-35`; sdkmanager reports **20.0**; size 468M. cmdline-tools tag `14742923` sha1 `48833c34…` **matches** the checksum baked into `android_utilities._CLTOOLS_SHA1["linux"]` |
| NDK r28c path + `llvm-readobj` check | `~/Android/ndk/android-ndk-r28c` — downloaded `android-ndk-r28c-linux.zip`, sha1 `a7b54a5d…` **matches** `android_utilities._NDK_SHA1["linux"]`; `toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readobj` present (7.2 MB); NDK is 2.2G. Pass with `--ndk-path ~/Android/ndk/android-ndk-r28c` |
| wheels folder + exact wheel names | `~/android-wheels/` → `pyside6-6.12.0-6.12.0-cp310-abi3-android_aarch64.whl` (87M, 3494 files) and `shiboken6-6.12.0-6.12.0-cp310-abi3-android_aarch64.whl` (276K, 61 files, `shiboken6/{include,lib}`). ⚠️ shiboken wheels live under `…/QtForPython/shiboken6/`, **not** under `…/pyside6/` (first attempt 404'd and silently saved an HTML page) |

## Wheel contents verified (step 7)

- Qt libs inside the wheel are named **`libQt6<Module>_arm64-v8a.so`** and the dependency files
  **`Qt6<Module>_arm64-v8a-android-dependencies.xml`** (24 of them) — the arch tag inside the wheel is
  `arm64-v8a`, while the **file name** says `aarch64`. That is consistent, because
  `deploy_lib/android/__init__.platform_map = {"aarch64": "arm64-v8a", "x86_64": "x86_64", "arm64-v8a": "arm64-v8a"}`
  maps the wheel-name arch to the Android platform name used for the lookups
  (`_find_arch()` → `aarch64`, then `self._arch = platform_map[...]` → `arm64-v8a`).
  ⇒ any hand-written `buildozer.spec` must use the value the tool would write for `android.archs`.
- `PySide6/jar/Qt6AndroidBindings.jar` exists (plus 10 more `Qt6Android*.jar`) → `extract_and_copy_jar()`
  (which filters on `PySide6/jar`) will find it, so `jars_dir` resolves and `android.add_jars` can be filled.
- `PySide6/Qt/{lib,plugins,qml,translations,modules}` are all present.

## ⚠️ Risk identified for steps 8-10

`AndroidConfig` auto-detects Qt modules by scanning **every** `.py` in the project, so the desktop-only
packages (`ui/chat_window.py`, `vision/`, `speech/`, `memory/`) can drag extra modules (e.g. WebEngine)
into `--qt-libs`. The escape hatch is the explicit `[qt] modules =` key in `pysidedeploy.spec`
(which skips the scan, and also skips `_find_dependent_qt_modules`, so dependent modules must then be listed
by hand). Step 8 must capture what auto-detection picks so the right override is known.
| APK output path + size | `~/Android/work/historiachan/historiachan-0.1-arm64-v8a-debug.apk`, 171,240,409 bytes (~163 MiB) |

## Deviations from the documented pins (deliberate)

- Fedora 44 has **no `java-17-*` package** (`dnf list available "java-17*"` → "No matches found"); that is
  why the manual `dnf` attempt failed. JDK 17 was installed user-space from Adoptium instead of system-wide.
- `requirements-android.txt` pins `packaging==24.1`; the env has 26.3 and downgrading it would ripple through
  the other packages in that env (spacy/huggingface stack). The PySide tool only uses
  `packaging.version.Version`, which 26.3 satisfies, so the pin was skipped. Revisit only if the tool errors on it.
- `sudo` requires a password here, so nothing system-wide is installed; everything lives under `$HOME`.

## Extra p4a facts learned (steps 3-4)

- `prerequisites.get_required_prerequisites("linux")` filters on `mandatory[platform]`, and **every**
  prerequisite (JDK, autoconf, automake, libtool, pkg-config, cmake, openssl) is `linux=False`
  → on Linux p4a checks and installs **nothing**; a missing host tool only shows up deep inside the build.
  That is why the host tools had to be verified by hand.
- `bootstraps/qt/__init__.py` logs "Copying gradle build" and `distribute_javaclasses(... src/main/java)`
  → the Qt bootstrap **uses Gradle/javac at build time**, so JDK 17 is a hard requirement on Linux too,
  not just for `sdkmanager`.
- `pyside6-android-deploy --help` confirms `--wheel-pyside` / `--wheel-shiboken` are **required**
  (unless a `-c` config file supplies `wheel_pyside` / `wheel_shiboken` in the `[android]` section).

## Step checklist

- [x] 1. Lock the decision set
- [x] 2. Feature-gating audit (no UI work needed)
- [x] 3. JDK 17 alongside 25 (`~/tools/java-17-openjdk`, `javac 17.0.21`, system JDK stays 25)
- [x] 4. `pkginfo 2.0` in the python3.12 env; `packaging` deliberately left at 26.3
- [x] 5. Shared Android SDK location (`~/Android/sdk`, sdkmanager 20.0, api 35 / minapi 28)
- [x] 6. NDK r28c into that location (`~/Android/ndk/android-ndk-r28c`, llvm-readobj present)
- [x] 7. The two `android_aarch64` 6.12.0 wheels (`~/android-wheels/`)
- [x] 8. Capture the tool's own buildozer.spec (wrapper `--init` pass)
- [x] 9. Rewrite `android/build.py` (two-phase helper, see above)
- [x] 10. Encode the spec-override list (extensions, excludes, identity, version)
- [x] 11. Vendor the pure-Python deps at the repo root as `vendor/`
- [x] 12. Guarded `bs4` import in `llm/safe_web_tool.py` (`BS4_AVAILABLE`)
- [x] 13. Web Search widgets kept, forced disabled, hint label added
- [x] 14. Chat worker on `client.chat_stream()` + `StreamCleaner`; `config/` out of the payload
- [x] 15. Import-graph / payload verification (runtime probes, see step 17 audit)
- [x] 16. First real build (APK produced by `android/build.py`)
- [x] 17. Inspect the APK (payload + manifest audit below)
- [x] 18. Device run: phone-fit bugs found and fixed (see "Phone-fit facts");
      the install itself is the user's to do
- [x] 19. Failure-mode handling documented
- [x] 20. `README-android.md` rewritten for the 6.12 flow
- [x] 21. Retired `android/AndroidManifest.xml` (deleted, see below)
- [ ] 22. Repo hygiene (root `.buildozer/` removed, `.gitignore` extended)
- [ ] 23. Second pass: considered and written down (README "Roadmap for the
      next pass"), deliberately not implemented in this pass

## Feature-gating audit (step 2, read-only) — already correct, keep
`ui/android_chat_window.py`: docstring table; `AndroidTtsStub` ~177; voice/screenshot tooltips ~295/310 +
handlers ~1013/1022; `vision_checkbox.setEnabled(False)` ~600; `vrm_model_combo.setEnabled(False)` ~645;
`_retrieve_memories` ~983 / `_start_memory_check` ~988 no-ops; `writable_config_dir()` ~98 (QStandardPaths fallback).

## Key dependency findings (amend the plan)
1. Chat on Android goes through the web agent:
   `ChatWorker.run` → `self.agent.ask_stream(...)` → `client.chat_with_tools(messages, self.tools)`.
2. `llm/__init__.py` line 2 eagerly imports `.safe_web_tool`; `llm/agent.py` line 18 imports
   `.safe_web_tool` → import guard must live in `llm/safe_web_tool.py` / `llm/__init__.py`, not only in the UI.
3. `bs4` is used only inside methods of `safe_web_tool.py` (~492 Bing search, ~630 page title, YouTube path)
   → Tavily provider needs **no bs4**.
4. The agent's nudge logic (`_SEARCH_PROMISE_PATTERNS`) is gone: it invented a
   user message telling the model it was avoiding the tool, which the model read
   as something the user had said. Nothing in `llm/agent.py` adds text to the
   conversation any more; the guards only *stop* a turn (repeat guard, two
   failures in a row, a call cap, a time budget). Android never ran the agent,
   so this was never a phone problem, but the note stays here because the same
   fear (a tool firing that the user never asked for) applies to the phone build
   where web search is off.
5. `client.chat_stream()` (real SSE, temp 0.7, no tools) is the Android path;
   `chat_with_tools()` (temp 0.35, non-stream) is the desktop agent path. Both
   go through `_build_messages`, and the tool note appears only when a tool is
   actually registered (`include_tools=bool(tools) or bool(extra_guideline)`),
   so the phone prompt is the character and nothing else. `chat_stream()` still
   needs the phone-side `StreamCleaner` for thinking markup: `ask_stream` on
   desktop strips markup per answer, the SSE deltas need their own cleaner.

## Step 17 APK audit (verified facts)

- APK: `historiachan-0.1-arm64-v8a-debug.apk`, 171,240,409 bytes, arch `arm64-v8a`.
- Payload lives inside **`assets/private.tar`** (buildozer tars the private
  data; grepping the APK for files is therefore useless, unpack the tar).
- Inside the tar: `main.py`, `sitecustomize.py`, `p4a_env_vars.txt`, `llm/`,
  `ui/android_chat_window.py`, `avatar/**.txt` (9 prompt files), `icon.png`,
  `vendor/{requests,urllib3,idna,certifi,charset_normalizer}` incl. `cacert.pem`.
- Not inside: `config/` (grep for `tvly-` in the APK: 0 hits), `assets/`,
  `deployment/`, `.buildozer/`, `memory/`, `speech/`, `vision/`, `tools/`,
  `ui/chat_window.py`.
- Manifest (strings are UTF-16 there): package `com.historia.historiachan`,
  permissions `INTERNET` + `WRITE_EXTERNAL_STORAGE` (both from the Qt
  dependency XML), display label `Historia-chan` (found in `resources.arsc`).
- `lib/arm64-v8a/` ships 176 `.so`: the PySide6/shiboken6 extensions **and
  every Qt module in the wheel** (3D, Bluetooth, Canvas, ...). That is where the
  ~163 MiB goes; trimming Qt is the first job of the second pass.

## Step 15 verification (runtime probes, not just an import graph)

A static import graph was misleading: `main.py` selects `ui.chat_window` or
`ui.android_chat_window` at runtime, so both branches look reachable. The
useful checks were runtime ones, run against the staged tree:

- `python3.14 -S` with only `.` + `vendor/` on `sys.path`: `requests`,
  `urllib3`, `certifi` (CACert path resolves), `idna`, `charset_normalizer`,
  `llm.client` import, and `LlamaCppClient.chat_stream` exists.
- With a meta-path finder that raises for `bs4`: `import llm` and
  `import ui.android_chat_window` still work, `llm.safe_web_tool.BS4_AVAILABLE`
  is `False`.
- `StreamCleaner` unit probe fed a hostile stream (tags split across deltas,
  nested hidden regions, pseudo tool calls): output was the visible text only.
  Two real bugs found and fixed this way: `re.split` needed a capture group
  (the markers were being discarded, so hidden regions were never entered) and
  the hidden-region state had to persist between `feed()` calls.

## Why `android/recipes/openssl/__init__.py` exists

`Arch.get_env()` builds the recipe environment from an empty dict, keeping only
HOME, the proxy variables, `CCACHE_*` and the reproducibility variables, so
`PERL5LIB` set by the shell (or by a `perl` wrapper on `PATH`: Configure records
the resolved interpreter and the generated Makefile then runs `/usr/bin/perl`)
never reaches OpenSSL's Perl scripts. A same-named recipe under
`--local-recipes` wins (`Recipe.recipe_dirs()` looks there first), and the
override sets `PERL5LIB` inside `get_recipe_env()`. The built-in recipe is loaded
by path from `pythonforandroid/recipes/openssl/__init__.py`, because importing
that module name from here would resolve to this half-initialised module.

## Phone-fit facts (step 18)

- `ui/android_chat_window.py` assumes nothing about the window: `viewport_metrics()`
  reads `QApplication.primaryScreen().logicalSize()` and `devicePixelRatio()`. For
  the reported phone (Samsung A-series, 1080x2340 @ 2.25) that is about 480x1040,
  which is half the panel size the stylesheet used to be designed against.
- `grid_row(grid, widgets, available_width, minimum_item_width)` replaces `QHBoxLayout`
  rows. Measured at 480x1040: the five top-bar controls wrap into two rows,
  the three chat buttons fit one row (right edges 470, bottom edge 996).
- The chat page sits in a `QScrollArea` with `setWidgetResizable(True)` and the
  horizontal scrollbar off: vertical overflow scrolls, sideways overflow cannot
  happen.
- Reply placement is caret-defined: `_append_html` moves the caret to the document
  end before writing an entry and `handle_token` moves it again before
  `insertPlainText`. `QTextEdit.append` does not move the caret, and the old
  code depended on it, which is how the streaming answer ended up on top of the
  text that had just been typed. User text is `html.escape`d, so `<...>` typed
  by the user cannot disappear as markup.
- Headless geometry check (kept for regressions, no phone needed): `-platform
  offscreen`, monkeypatch `viewport_metrics`, `setFixedSize(480, 1040)`, walk
  `win.findChildren(QWidget)` and compare `mapTo(win, rect.topLeft())` against
  the viewport. Two PySide6 gotchas hit on the way: 6.11/6.12 expose no
  `QWidget.childWidgets`, and `QGridLayout` has `setSpacing` only (no
  `setColumnSpacing`/`setColumnAlignment`); `QGridLayout.addWidget` takes the
  widget first.

## Open items to close
- APK payload rules: `source.include_exts` must include `txt` (+ `json`, `pem`) — buildozer's default list
  is narrower and the tool only appends `qml,js`; `source.exclude_dirs` must exclude
  `assets, memory, speech, vision, tools, config, android, deployment, .git, dist, __pycache__`.
- Permissions now come from Qt dependency XML → `android.permissions` in buildozer.spec (INTERNET must be
  verified inside the built APK).
- `android/AndroidManifest.xml` = documentation only.
- ⚠️ `config/system_options.json` currently contains a live Tavily API key; it is git-ignored but would
  otherwise be copied into the APK — hence the `config/` exclusion above.
- `.gitignore` additions (user commits later): `deployment/`, `.buildozer/`, `bin/`, `*.apk`, `*.aab`,
  wheels dir, possibly `pysidedeploy.spec` / `buildozer.spec`.

## Build sequence (verified, short form)

1. Host tools + JDK 17 + `pkginfo` in the python3.12 env (`--check-only` verifies all of it).
2. Shared Android SDK (`~/Android/sdk`) and NDK r28c (`~/Android/ndk/android-ndk-r28c`).
3. The two `android_aarch64` wheels in `~/android-wheels/`.
4. `python3.12 android/build.py --add-perl-modules` once (Fedora Perl RPM closure
   into `~/tools/perlmods`; needed because the build compiles OpenSSL).
5. `python3.12 android/build.py`: stage → wrapper `--init --keep-deployment-files`
   → patch the spec in the staging tree → `buildozer -v android debug`.
   Reruns after a code change: `python3.12 android/build.py --no-stage` (spec is
   re-patched, python-for-android cache is reused).
6. Audit the APK (step 17 checklist above) before touching a phone.
7. Device: `llama-server --host 0.0.0.0 --port 8080`, `adb install -r …`, set
   Options → Model server to `http://<PC>:8080`, watch `adb logcat`.

## Failure-mode plan (step 19)

0. **Controls missing on a small screen** (no crash, easy to miss in the code):
   Qt for Android works in logical pixels, so a Samsung A-series 1080x2340 panel
   at pixel ratio 2.25 gives the app about 480x1040. QtWidgets neither wraps nor
   shrinks: desktop-sized control rows were cut off at the right edge (Send /
   Voice / Screenshot and the right half of the top bar). Fixed by deriving every
   size from `viewport_metrics()`: `ui_scale` + `scaled_stylesheet`, `grid_row`
   for wrapping control rows, viewport-derived heights, a horizontal-off
   `QScrollArea` around the chat page, shortened Options captions under 620
   logical pixels. Verified headlessly: "offscreen: 0" for both pages at 480x1040.
1. **Wrong/unreachable server URL** (the most likely complaint, and the
   easiest to misdiagnose). The app shows a connection error in the chat bubble
   and the Options field still reads `http://127.0.0.1:8080`, which on a phone
   points at the phone itself. Check `llama-server --host 0.0.0.0`; the app's
   INTERNET permission is already verified inside the APK, so a refusal there
   is a routing/firewall problem, not a permission problem.
2. **`ModuleNotFoundError` on the first chat attempt**, not at launch (the app
   imports lazily where it can). Read the traceback in `adb logcat`, then check
   `assets/private.tar` for the file. Known causes: buildozer's default
   `source.include_exts` silently drops `.txt`/`.pem`/`.json`, and
   `python-for-android` refuses a source path with spaces (this repository's
   name has spaces, hence the staging directory).
3. **Build dies inside the OpenSSL recipe** with "Can't locate … .pm": missing
   Fedora Perl modules; fixed by `--add-perl-modules` + the local recipe override.
   If it comes back, re-run `--add-perl-modules` (dnf resolves the closure) rather
   than editing the recipe.
4. **A patched value had no effect** (wrong app id, prompt files missing): the
   wrapper deletes `deployment/`, `buildozer.spec` and `.buildozer/` and regenerates
   the spec at the start of every run. If a manual `buildozer` call was used, it
   picked up a regenerated spec instead of the patched one. Always build through
   `android/build.py`, and diff `android/buildozer.spec` when in doubt.
5. **JDK mismatch**: `sdkmanager` and the Qt bootstrap's Gradle/javac step need JDK
   17; the system JDK 25 stays default, so a build that forgot `JAVA_HOME` fails
   in the Gradle step with an unsupported release version.
6. **A code change never reaches the APK** (silent, and very misleading: the phone
   keeps showing the old behaviour). buildozer packages the *staging tree*, not
   the repository, and `--no-stage` used to skip the payload copy entirely. Fixed
   in `android/build.py`: `--no-stage` keeps `deployment/` and the python-for-android
   cache but calls `copy_payload()`, which re-copies the payload (payload dirs are
   removed first so deleted files cannot linger). Detect it by extracting
   `assets/private.tar` from the APK and comparing the packaged file with the
   repository copy - the first phone build after the UI fixes was caught this way.
7. **UI controls missing on the phone** - see the "Phone-fit facts" section: Qt
   for Android lays out in logical pixels (panel / pixel ratio), and QtWidgets
   neither wraps nor shrinks.
