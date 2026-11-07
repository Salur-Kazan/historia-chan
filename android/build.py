"""Build the Historia-chan Android APK (PySide6 6.12 + buildozer flow).

Run from the repository root with the interpreter that owns PySide6:

    python3.12 android/build.py --check-only     # verify the machine
    python3.12 android/build.py --prepare        # stage + spec + recipes
    python3.12 android/build.py                  # everything, then the APK

Machine paths come from environment variables (see DEFAULTS), never from edits.

Why this script exists at all
-----------------------------
PySide6 6.12 deploys Android through ``pyside6-android-deploy``, which wraps
buildozer and python-for-android: there is no Gradle project to configure, no
manifest to merge, no ``python/`` folder to fill. ``buildozer.spec`` is the one
place where app identity, permissions and payload selection are decided, and
the tool generates it with values only it knows (pinned ``p4a.commit``,
``p4a.bootstrap = qt``, ``p4a.local_recipes``, ``android.add_jars``, the
arch taken from the wheel file name).

Two properties of that tool shape everything below (both verified against
PySide6 6.12's ``scripts/android_deploy.py``):

* When ``pysidedeploy.spec`` already exists, the tool starts by deleting
  ``deployment/``, ``buildozer.spec`` and ``.buildozer/`` in the project
  directory, then regenerates them. Any patch to ``buildozer.spec`` and any
  extra local recipe is therefore wiped by the next wrapper run, and the
  python-for-android build cache is thrown away too.
* ``Buildozer.initialize()`` recreates ``buildozer.spec`` on every run, so the
  payload rules this project needs (extra extensions, exclude lists, package
  domain, permissions) cannot be injected through the wrapper.

Hence the two-phase build: the wrapper is called ONCE with ``--init`` to
produce ``pysidedeploy.spec``, ``buildozer.spec``, ``deployment/recipes`` and
``deployment/jar``; from then on the build runs ``buildozer`` directly in the
staging directory against the patched spec, which is also what makes reruns
incremental (the python-for-android cache stays in ``.buildozer``).

The staging directory is not a convenience: python-for-android refuses a source
path containing spaces ("storage dir path cannot contain spaces"), and this
repository lives in "historia-chan - android sürümü denemek". The payload is
decided by an include list, so the 212 MB assets/ tree, config/ (which holds a
live Tavily API key), the desktop UI and every desktop-only package stay out
of the APK.
"""

from __future__ import annotations

import argparse
import configparser
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANDROID_DIR = PROJECT_ROOT / "android"
SPEC_COPY = ANDROID_DIR / "buildozer.spec"      # patched spec, kept for review

# ---------------------------------------------------------------- values

#: Machine-local; override with env vars rather than edits.
DEFAULTS = {
    "HISTORIA_JDK": str(Path.home() / "tools/java-17-openjdk"),
    "HISTORIA_SDK": str(Path.home() / "Android/sdk"),
    "HISTORIA_NDK": str(Path.home() / "Android/ndk/android-ndk-r28c"),
    "HISTORIA_WHEELS": str(Path.home() / "android-wheels"),
    "HISTORIA_STAGE": str(Path.home() / "Android/work/historiachan"),
    "HISTORIA_PERLMODS": str(Path.home() / "tools/perlmods/usr/share/perl5"),
}

#: One arch per build: real phones. An emulator build needs its own wheels.
ANDROID_ARCH = "aarch64"
WHEEL_PYSIDE = f"pyside6-6.12.0-6.12.0-cp310-abi3-android_{ANDROID_ARCH}.whl"
WHEEL_SHIBOKEN = f"shiboken6-6.12.0-6.12.0-cp310-abi3-android_{ANDROID_ARCH}.whl"

APP_TITLE_ID = "HistoriaChan"   # identifier-safe; the tool derives names from it
APP_LABEL = "Historia-chan"     # display name, written into the patched spec
APP_DOMAIN = "com.historia"     # -> app id com.historia.historiachan
APP_VERSION = "0.1"
ICON = "icon.png"               # copied to the staging root

#: The payload. ui/ is copied file by file on purpose: ui/chat_window.py imports
#: QtWebEngineWidgets, which has no counterpart in the Android wheel, and the
#: deployment's Qt scanner aborts when it walks that import.
PAYLOAD_FILES = ("main.py",)
PAYLOAD_DIRS = ("llm", "avatar", "vendor")
PAYLOAD_UI_FILES = ("android_chat_window.py",)

#: Qt modules to link in. Passed on the command line because the scanner cannot
#: see them once the desktop UI is out of the tree, and the [qt] modules key
#: in pysidedeploy.spec is ignored by this PySide6 version (verified).
#: --extra-modules is applied after the automatic Qt dependency walk, so every
#: module needed at load time has to be listed here.
QT_MODULES = ("Core", "Gui", "Widgets")

#: Payload extensions beyond buildozer's defaults: avatar/**.txt are the
#: character prompts, certifi ships a .pem CA bundle, options are .json.
EXTRA_INCLUDE_EXTS = ("txt", "json", "pem")

#: Build output that must not become part of the payload.
EXCLUDE_FROM_APK = (".buildozer", "deployment", "bin", "dist", "__pycache__")

#: Extra permissions to declare. Buildozer prefixes bare names with
# android.permission., so a value must not repeat that prefix (a hand-written
# "internet" produced a bogus android.permission.internet entry). INTERNET and
# WRITE_EXTERNAL_STORAGE already come from the Qt dependency XML in the wheels,
# so nothing has to be added for the current feature set.
EXTRA_PERMISSIONS: tuple[str, ...] = ()

#: RPMs python-for-android's OpenSSL recipe needs on a Fedora host. dnf
#: resolves the rest of the closure (Params-Check, Module-Load-Conditional, ...).
PERL_PACKAGES = ("perl-FindBin", "perl-IPC-Cmd", "perl-Text-Template", "perl-version")


# ---------------------------------------------------------------- checks

def log(message: str) -> None:
    print(f"[historia-android] {message}", flush=True)


def env_path(name: str) -> Path:
    return Path(os.environ.get(name, DEFAULTS[name]))


def javac_version(jdk: Path) -> str | None:
    javac = jdk / "bin/javac"
    if not javac.is_file():
        return None
    result = subprocess.run([str(javac), "-version"], capture_output=True, text=True)
    output = (result.stdout or result.stderr or "").strip()
    return output.splitlines()[0] if output else None


def check_machine() -> list[str]:
    """Problems with the local build machine; empty list means ready."""
    problems: list[str] = []

    if not (PROJECT_ROOT / "main.py").is_file():
        problems.append("no main.py here: run this script from the repository root")

    if shutil.which("pyside6-android-deploy") is None:
        problems.append("pyside6-android-deploy is not on PATH: use the python that "
                        "has PySide6 installed")

    try:
        import pkginfo  # noqa: F401  hard dependency of the deploy tool
    except ImportError:
        problems.append("pkginfo is missing from this interpreter's environment")

    jdk = env_path("HISTORIA_JDK")
    version = javac_version(jdk)
    if version is None:
        problems.append(f"JDK 17 not found at {jdk}: sdkmanager and python-for-android "
                        f"need it (p4a accepts version 17 only)")
    elif not version.split()[-1].startswith("17"):
        problems.append(f"{jdk} reports {version!r}: p4a needs exactly JDK 17")

    for tool in ("autoconf", "automake", "libtool", "pkg-config", "cmake", "unzip",
                 "git", "make", "rpm2cpio", "cpio"):
        if shutil.which(tool) is None:
            problems.append(f"host build tool '{tool}' is missing: python-for-android "
                            f"checks and installs nothing on Linux")

    if not (env_path("HISTORIA_SDK") / "cmdline-tools/bin/sdkmanager").exists():
        problems.append(f"no cmdline-tools/bin/sdkmanager under "
                        f"{env_path('HISTORIA_SDK')} (the SDK layout expects one)")

    ndk = env_path("HISTORIA_NDK")
    readobj = ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readobj"
    if not readobj.exists():
        problems.append(f"NDK unusable at {ndk}: {readobj} missing (the tool inspects "
                        f"the Qt libraries' dependencies with it)")

    wheels = env_path("HISTORIA_WHEELS")
    for wheel in (WHEEL_PYSIDE, WHEEL_SHIBOKEN):
        path = wheels / wheel
        if not path.is_file():
            problems.append(f"missing {path}")

    stage = env_path("HISTORIA_STAGE")
    if " " in str(stage):
        problems.append(f"staging path may not contain spaces (python-for-android "
                        f"refuses them): {stage}")

    payload_paths = [PROJECT_ROOT / name for name in (*PAYLOAD_FILES, *PAYLOAD_DIRS)]
    payload_paths += [PROJECT_ROOT / "ui" / name for name in PAYLOAD_UI_FILES]
    payload_paths += [ANDROID_DIR / "icon/icon.png"]
    for path in payload_paths:
        if not path.exists():
            problems.append(f"payload entry {path} is missing from the repository")

    return problems


# ---------------------------------------------------------------- staging

def copy_payload(stage: Path) -> None:
    """Copy the app's files into an existing staging tree.

    Payload directories are removed first, so a file deleted in the repository
    cannot survive inside the APK.
    """
    for name in PAYLOAD_FILES:
        shutil.copy2(PROJECT_ROOT / name, stage / name)

    for name in PAYLOAD_DIRS:
        target = stage / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            PROJECT_ROOT / name,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"),
        )

    (stage / "ui").mkdir(exist_ok=True)
    for name in PAYLOAD_UI_FILES:
        shutil.copy2(PROJECT_ROOT / "ui" / name, stage / "ui" / name)

    # buildozer wants the icon inside the tree it builds from.
    shutil.copy2(ANDROID_DIR / "icon/icon.png", stage / ICON)


def stage_payload() -> Path:
    """Start from scratch: wipe the staging tree, then copy the payload in."""
    stage = env_path("HISTORIA_STAGE")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    copy_payload(stage)

    log(f"payload staged in {stage}")
    return stage


def write_pysidedeploy_spec(stage: Path) -> Path:
    """The wrapper's own config file, written into the staging tree."""
    wheels = env_path("HISTORIA_WHEELS")
    # No leading comment: .spec files are read with
    # ConfigParser(comment_prefixes="/"), which trips MissingSectionHeaderError.
    spec = [
        "[app]",
        f"title = {APP_TITLE_ID}",
        f"icon = {ICON}",
        "",
        "[python]",
        "android_packages = buildozer==1.6.0,cython==0.29.33",
        "",
        "[android]",
        f"wheel_pyside = {wheels / WHEEL_PYSIDE}",
        f"wheel_shiboken = {wheels / WHEEL_SHIBOKEN}",
        "",
        "[buildozer]",
        "mode = debug",
        f"arch = {ANDROID_ARCH}",
        f"sdk_path = {env_path('HISTORIA_SDK')}",
        f"ndk_path = {env_path('HISTORIA_NDK')}",
        "",
    ]
    spec_file = stage / "pysidedeploy.spec"
    spec_file.write_text("\n".join(spec), encoding="utf-8")
    log(f"wrote {spec_file}")
    return spec_file


def run_wrapper_init(stage: Path, spec_file: Path) -> bool:
    """Let the wrapper generate buildozer.spec, deployment/recipes and jars."""
    # --keep-deployment-files matters: the wrapper's finally-block otherwise
    # deletes deployment/ and buildozer.spec again, even with --init.
    command = ["pyside6-android-deploy", "-c", str(spec_file), "-v", "-f", "--init",
               "--keep-deployment-files", "--extra-modules", ",".join(QT_MODULES)]
    log(f"running {' '.join(command)}")
    result = subprocess.run(command, cwd=stage, env=build_env(stage),
                            stdin=subprocess.DEVNULL)
    recipes = stage / "deployment" / "recipes"
    if not (recipes / "PySide6").is_dir() or not (stage / "buildozer.spec").is_file():
        log("the wrapper did not leave a usable spec/recipes behind")
        return False
    log(f"wrapper artifacts: {recipes}, {stage / 'buildozer.spec'}")
    return True


def _read_spec(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(
        delimiters=("=",), comment_prefixes=("#",), interpolation=None,
        empty_lines_in_values=False, strict=False,
    )
    parser.read(str(path), encoding="utf-8")
    if "app" not in parser:
        raise SystemExit("[historia-android] error: spec has no [app] section")
    return parser


def patch_spec(stage: Path) -> None:
    """Add what this project needs to the spec the wrapper generated, in place.

    Running buildozer directly is what makes this stick: the wrapper would
    regenerate the file on its next run.
    """
    spec = stage / "buildozer.spec"
    parser = _read_spec(spec)
    app = parser["app"]

    app["title"] = APP_LABEL
    app["package.name"] = APP_TITLE_ID.lower()
    app["package.domain"] = APP_DOMAIN
    app["version"] = APP_VERSION

    extensions = [e.strip() for e in app.get("source.include_exts", "py").split(",")
                  if e.strip()]
    for extension in EXTRA_INCLUDE_EXTS:
        if extension not in extensions:
            extensions.append(extension)
    app["source.include_exts"] = ", ".join(extensions)

    excluded = {e.strip() for e in app.get("source.exclude_dirs", "").split(",")
                if e.strip()}
    excluded.update(EXCLUDE_FROM_APK)
    app["source.exclude_dirs"] = ", ".join(sorted(excluded))

    # Values are re-normalised instead of merely appended, because this spec is
    # patched repeatedly (--no-stage reruns) and an earlier run had added a literal
    # "internet", which buildozer prefixed into a bogus
    # android.permission.internet entry. Permission names are the Java
    # CONSTANT_CASE suffixes.
    permissions: set[str] = set()
    for entry in app.get("android.permissions", "").split(","):
        name = entry.strip()
        bare = name.removeprefix("android.permission.")
        if not bare:
            continue
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", bare):
            log(f"dropping invalid permission entry: {name}")
            continue
        permissions.add(bare)
    permissions.update(EXTRA_PERMISSIONS)
    app["android.permissions"] = ", ".join(
        f"android.permission.{p}" for p in sorted(permissions)
    )
    if "INTERNET" not in " ".join(permissions).upper():
        log("warning: no INTERNET permission in the spec; the app cannot reach "
            "a llama.cpp server on the LAN")

    with spec.open("w", encoding="utf-8") as handle:
        parser.write(handle)
    shutil.copy2(spec, SPEC_COPY)   # kept in the repo for review
    log(f"patched {spec}")
    log(f"  app id:       {app['package.domain']}.{app['package.name']}")
    log(f"  extensions:   {app['source.include_exts']}")
    log(f"  excluded dirs:{app['source.exclude_dirs']}")
    log(f"  permissions:  {app['android.permissions']}")
    log(f"  copy kept at {SPEC_COPY.relative_to(PROJECT_ROOT)}")


def stage_local_recipes(stage: Path) -> None:
    """Copy recipe overrides into the wrapper's --local-recipes directory.

    Done after the wrapper ran: the wrapper wipes deployment/ at the start of
    its run, and python-for-android looks in --local-recipes first, so a
    same-named recipe here replaces a built-in one (android/recipes/openssl).
    """
    target = stage / "deployment" / "recipes"
    source = ANDROID_DIR / "recipes"
    if not source.is_dir():
        return
    for recipe_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        shutil.copytree(recipe_dir, target / recipe_dir.name)
        log(f"local recipe {recipe_dir.name} staged in {target}")


def build_env(stage: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["JAVA_HOME"] = str(env_path("HISTORIA_JDK"))
    # p4a otherwise blocks on an interactive prerequisite install prompt that
    # buildozer hides from the console.
    env["PYTHONFORANDROID_PREREQUISITES_INSTALL_INTERACTIVE"] = "0"
    return env


# ---------------------------------------------------------------- host fixes

def add_perl_packages(packages: tuple[str, ...] = PERL_PACKAGES) -> None:
    """Unpack the Perl module RPMs the OpenSSL recipe needs, no sudo needed.

    Fedora splits the Perl standard library across RPMs, and the OpenSSL recipe
    drives its build with Perl scripts (``perl Configure``, then a Makefile
    calling util/mkdef.pl). A shell PERL5LIB does not reach them: p4a builds a
    curated env per recipe (Arch.get_env starts from an empty dict), which is
    why android/recipes/openssl sets it inside get_recipe_env instead.
    """
    import shlex
    import tempfile

    rpm_dir = Path(tempfile.gettempdir()) / "historia-perl-rpms"
    rpm_dir.mkdir(parents=True, exist_ok=True)

    solve = subprocess.run(["dnf", "install", "--assumeno", *packages],
                           capture_output=True, text=True, check=False)
    names: list[str] = []
    for line in (solve.stdout or "").splitlines():
        if line.strip().startswith("Installing"):
            break
        match = re.match(r"^ +(perl-[A-Za-z0-9.]+) \b", line)
        if match:
            names.append(match.group(1))
    if not names:
        log(f"dnf offered no Perl packages for {' '.join(packages)}")
        return
    log(f"closure: {' '.join(sorted(names))}")

    subprocess.run(["dnf", "download", "--destdir", str(rpm_dir), *names], check=False)
    root = env_path("HISTORIA_PERLMODS").parent.parent  # .../perlmods
    root.mkdir(parents=True, exist_ok=True)
    for rpm in sorted(rpm_dir.glob("perl-*.rpm")):
        subprocess.run(f"rpm2cpio {shlex.quote(str(rpm))} | "
                       f"(mkdir -p {shlex.quote(str(root))} "
                       f"&& cd {shlex.quote(str(root))} && cpio -idmu)",
                       shell=True, check=False)
    log(f"unpacked {len(names)} RPM trees into {root}")


# ---------------------------------------------------------------- build

def run_buildozer(stage: Path, dry_run: bool) -> int:
    """The real build: buildozer reads the patched spec in the staging tree."""
    command = [sys.executable, "-m", "buildozer", "-v", "android", "debug"]
    if dry_run:
        command.append("--dry-run")
    log(f"running {' '.join(command)}")
    return subprocess.run(command, cwd=stage, env=build_env(stage),
                          stdin=subprocess.DEVNULL).returncode


def report_apk(stage: Path) -> None:
    found = sorted(stage.glob("*.apk")) + sorted((stage / "bin").glob("*.apk"))
    if not found:
        log("no APK in the staging tree: read the tool's 'apk created in ...' line")
        return
    for apk in found:
        log(f"APK: {apk} ({apk.stat().st_size // 1024} KiB, "
            f"built {int(apk.stat().st_mtime)})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-only", action="store_true",
                       help="verify the machine, then stop")
    parser.add_argument("--prepare", action="store_true",
                       help="stage, run the wrapper with --init, patch the spec")
    parser.add_argument("--dry-run", action="store_true",
                       help="pass --dry-run to buildozer")
    parser.add_argument("--no-stage", action="store_true",
                       help="keep the staging scaffolding (deployment/, .buildozer/ "
                            "recipe cache) but refresh the payload")
    parser.add_argument("--add-perl-modules", nargs="*", metavar="RPM",
                       help="unpack the Fedora perl-* RPMs the OpenSSL recipe "
                            "needs (default: " + " ".join(PERL_PACKAGES) + ")")
    args = parser.parse_args()

    log(f"project root: {PROJECT_ROOT}")
    problems = check_machine()
    if problems:
        for problem in problems:
            log(f"  {problem}")
        return 1
    log("machine checks passed (JDK 17, NDK r28c, SDK, "
        f"{ANDROID_ARCH} wheels, host tools, staging path)")

    if args.check_only:
        return 0

    if args.add_perl_modules is not None:
        add_perl_packages(tuple(args.add_perl_modules) or PERL_PACKAGES)

    if args.no_stage:
        stage = env_path("HISTORIA_STAGE")
        if not (stage / "pysidedeploy.spec").is_file():
            log(f"--no-stage asked for, but {stage} has no pysidedeploy.spec")
            return 1
        # Refreshing the payload is not optional: without it a code change in the
        # repository never reaches the APK, because buildozer packages the staging
        # tree, not the repository.
        copy_payload(stage)
        log("payload refreshed in the existing staging tree")
    else:
        stage = stage_payload()
        spec_file = write_pysidedeploy_spec(stage)
        if not run_wrapper_init(stage, spec_file):
            return 1
        stage_local_recipes(stage)

    patch_spec(stage)
    if args.prepare:
        return 0
    code = run_buildozer(stage, dry_run=args.dry_run)
    report_apk(stage)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
