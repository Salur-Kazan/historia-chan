"""Read-only file reading and folder search tools for Historia's agent loop.

Exposes three separately toggleable tools in the ``Agent Tools`` UI tab:

* ``read_file``    — Read a text, Markdown, code, config, JSON, CSV, or PDF
  file with line/page ranges and bounded output so large files cannot overflow
  the model's context window. PDF reading tries ``pypdf`` / ``fitz`` if
  installed and falls back to the system ``pdftotext`` / ``pdfinfo`` binaries.
* ``list_folder``  — List files and subdirectories inside a folder (with
  optional glob filtering and bounded recursion).
* ``search_files`` — Search a folder by filename glob and/or text content
  (using ``rg`` when available, with a pure-Python fallback, plus bounded PDF
  text search when ``filename_pattern`` targets ``.pdf`` or ``include_pdf`` is
  true).
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# TOOL REGISTRATION METADATA
# ──────────────────────────────────────────────────────────────

TOOL_NAMES: frozenset[str] = frozenset({"read_file", "list_folder", "search_files"})

TOOL_INFO: tuple[dict, ...] = (
    {
        "name": "read_file",
        "label": "Read File / PDF",
        "description": (
            "Read PDF documents, Markdown, code, notes, and other text files "
            "with line or page ranges."
        ),
        "default_enabled": True,
        "prompt_line": (
            "read_file(path, start_line, end_line, start_page, end_page)  read "
            "a PDF, Markdown, code, or text file cleanly with pagination"
        ),
        "usage_note": (
            "Prefer read_file, list_folder, and search_files over run_shell "
            "when reading documents, PDFs, code, or searching folders."
        ),
    },
    {
        "name": "list_folder",
        "label": "List Folder",
        "description": (
            "List files and subfolders in a directory (with optional glob "
            "pattern and recursion)."
        ),
        "default_enabled": True,
        "prompt_line": (
            "list_folder(path, pattern, recursive, max_depth, include_hidden)  "
            "browse files and subfolders in a directory"
        ),
        "usage_note": "",
    },
    {
        "name": "search_files",
        "label": "Search Files",
        "description": (
            "Search a folder for files by name pattern or text inside files."
        ),
        "default_enabled": True,
        "prompt_line": (
            "search_files(path, query, filename_pattern, case_sensitive, "
            "max_results, include_pdf)  find files by name or text content"
        ),
        "usage_note": "",
    },
)

#: Maximum characters returned by a single tool call.
MAX_OUTPUT_CHARS = 16_000

#: Default number of lines returned for text/code files when end_line is omitted.
DEFAULT_LINE_WINDOW = 300
MAX_LINE_WINDOW = 1000

#: Default number of pages returned for PDF files when end_page is omitted.
DEFAULT_PAGE_WINDOW = 10
MAX_PAGE_WINDOW = 40

#: Maximum directory entries returned by list_folder.
MAX_LIST_ENTRIES = 200
MAX_LIST_DEPTH = 5

#: Maximum results returned by search_files.
DEFAULT_SEARCH_RESULTS = 50
MAX_SEARCH_RESULTS = 150
MAX_PDF_SEARCH_FILES = 20

#: Maximum text file size scanned by the pure-Python fallback search (10 MB).
MAX_FALLBACK_SCAN_BYTES = 10 * 1024 * 1024

#: Subprocess timeout for pdftotext / pdfinfo / rg.
SUBPROCESS_TIMEOUT_SECONDS = 20

#: Heavy/generated directories skipped during recursive traversal by default.
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        "target",
    }
)

# ──────────────────────────────────────────────────────────────
# OPEN-AI STYLE TOOL SCHEMAS
# ──────────────────────────────────────────────────────────────


def get_tool_schemas() -> list[dict]:
    """Return OpenAI-style schemas for the file tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read a PDF, Markdown, code, config, or plain-text file. "
                    "Supports start_line/end_line for text files and "
                    "start_page/end_page for PDFs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "Path to the file to read (supports ~), e.g. "
                                "'~/Documents/notes.md' or '~/Downloads/paper.pdf'."
                            ),
                        },
                        "start_line": {
                            "type": "integer",
                            "description": (
                                "1-based starting line for text/code files "
                                "(default 1)."
                            ),
                        },
                        "end_line": {
                            "type": "integer",
                            "description": (
                                "1-based inclusive ending line for text/code "
                                f"files (default start_line + {DEFAULT_LINE_WINDOW - 1})."
                            ),
                        },
                        "start_page": {
                            "type": "integer",
                            "description": (
                                "1-based starting page for PDF files (default 1)."
                            ),
                        },
                        "end_page": {
                            "type": "integer",
                            "description": (
                                "1-based inclusive ending page for PDF files "
                                f"(default start_page + {DEFAULT_PAGE_WINDOW - 1})."
                            ),
                        },
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_folder",
                "description": (
                    "List files and subfolders in a directory. Defaults to the "
                    "user's home folder if path is omitted."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "Folder path (supports ~). Defaults to '~'."
                            ),
                        },
                        "pattern": {
                            "type": "string",
                            "description": (
                                "Optional filename glob filter, e.g. '*.pdf', "
                                "'*.py', or '*.md'."
                            ),
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": (
                                "Whether to include subfolders (default false)."
                            ),
                        },
                        "max_depth": {
                            "type": "integer",
                            "description": (
                                f"Maximum depth when recursive=true "
                                f"(default 2, max {MAX_LIST_DEPTH})."
                            ),
                        },
                        "include_hidden": {
                            "type": "boolean",
                            "description": (
                                "Include hidden dotfiles/dotfolders (default false)."
                            ),
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": (
                    "Search a folder for files matching a filename pattern, "
                    "containing specific text, or both."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "Root folder to search (supports ~), e.g. "
                                "'~/Documents' or '~/Files'."
                            ),
                        },
                        "query": {
                            "type": "string",
                            "description": (
                                "Optional text to search for inside files. "
                                "Omit to search by filename_pattern only."
                            ),
                        },
                        "filename_pattern": {
                            "type": "string",
                            "description": (
                                "Optional glob pattern for filenames, e.g. "
                                "'*.md', '*.py', or '*invoice*.pdf'."
                            ),
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": (
                                "Whether text search is case-sensitive "
                                "(default false)."
                            ),
                        },
                        "max_results": {
                            "type": "integer",
                            "description": (
                                f"Maximum number of matches to return "
                                f"(default {DEFAULT_SEARCH_RESULTS}, max {MAX_SEARCH_RESULTS})."
                            ),
                        },
                        "include_pdf": {
                            "type": "boolean",
                            "description": (
                                "Also search text inside PDF files when query "
                                "is set (automatically enabled if filename_pattern "
                                "ends with .pdf)."
                            ),
                        },
                    },
                    "required": ["path"],
                },
            },
        },
    ]


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES


# ──────────────────────────────────────────────────────────────
# SHARED HELPERS
# ──────────────────────────────────────────────────────────────


def _resolve_path(raw: str | None, *, default_home: bool = False) -> tuple[Path | None, str | None]:
    text = str(raw).strip() if raw is not None else ""
    if not text:
        if default_home:
            return Path.home().resolve(), None
        return None, "Path cannot be empty."
    try:
        expanded = os.path.expandvars(os.path.expanduser(text))
        return Path(expanded).resolve(), None
    except Exception as exc:
        return None, f"Invalid path {text!r}: {exc}"


def _parse_int(value: Any, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]", True


def _format_size(num_bytes: int) -> str:
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _is_binary_file(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(4096)
    except OSError:
        return False
    return b"\x00" in chunk


def _is_hidden_name(name: str) -> bool:
    return name.startswith(".") and name not in (".", "..")


def _matches_glob(name: str, pattern: str | None) -> bool:
    if not pattern:
        return True
    return fnmatch.fnmatch(name.lower(), pattern.lower())


# ──────────────────────────────────────────────────────────────
# PDF EXTRACTION
# ──────────────────────────────────────────────────────────────


def _pdf_extract_pypdf(path: Path, start_page: int, end_page: int) -> tuple[str | None, int | None]:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return None, None
    reader = PdfReader(str(path))
    total = len(reader.pages)
    first = min(max(1, start_page), max(1, total))
    last = min(max(first, end_page), total)
    chunks: list[str] = []
    for idx in range(first - 1, last):
        page_text = (reader.pages[idx].extract_text() or "").strip()
        chunks.append(f"--- Page {idx + 1} ---\n{page_text or '(no extractable text)'}")
    return "\n\n".join(chunks), total


def _pdf_extract_fitz(path: Path, start_page: int, end_page: int) -> tuple[str | None, int | None]:
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        return None, None
    with fitz.open(str(path)) as doc:
        total = len(doc)
        first = min(max(1, start_page), max(1, total))
        last = min(max(first, end_page), total)
        chunks: list[str] = []
        for idx in range(first - 1, last):
            page_text = (doc[idx].get_text("text") or "").strip()
            chunks.append(f"--- Page {idx + 1} ---\n{page_text or '(no extractable text)'}")
    return "\n\n".join(chunks), total


_PDFINFO_PAGES_RE = re.compile(r"^Pages:\s*(\d+)\s*$", re.MULTILINE)


def _pdf_page_count_cli(path: Path) -> int | None:
    pdfinfo = shutil.which("pdfinfo")
    if not pdfinfo:
        return None
    try:
        res = subprocess.run(
            [pdfinfo, str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode == 0:
            m = _PDFINFO_PAGES_RE.search(res.stdout or "")
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return None


def _pdf_extract_pdftotext(path: Path, start_page: int, end_page: int) -> tuple[str | None, int | None]:
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        return None, None
    total = _pdf_page_count_cli(path)
    first = max(1, start_page)
    last = max(first, end_page)
    if total is not None and total > 0:
        if first > total:
            return "", total
        last = min(last, total)
    res = subprocess.run(
        [pdftotext, "-f", str(first), "-l", str(last), "-layout", str(path), "-"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )
    if res.returncode != 0:
        err = (res.stderr or "").strip()
        raise RuntimeError(err or f"pdftotext exited with code {res.returncode}")
    # pdftotext separates pages with form-feed (\f).
    raw_pages = (res.stdout or "").split("\f")
    # Drop trailing empty slice produced by the final form-feed.
    if raw_pages and not raw_pages[-1].strip():
        raw_pages.pop()
    chunks: list[str] = []
    for offset, page_text in enumerate(raw_pages):
        cleaned = page_text.strip()
        chunks.append(
            f"--- Page {first + offset} ---\n{cleaned or '(no extractable text)'}"
        )
    return "\n\n".join(chunks), total


def _read_pdf(path: Path, start_page: Any, end_page: Any) -> str:
    first = _parse_int(start_page, 1, minimum=1)
    default_last = first + DEFAULT_PAGE_WINDOW - 1
    last = _parse_int(end_page, default_last, minimum=first, maximum=first + MAX_PAGE_WINDOW - 1)

    text: str | None = None
    total: int | None = None
    last_error: str | None = None

    for extractor in (_pdf_extract_pypdf, _pdf_extract_fitz, _pdf_extract_pdftotext):
        try:
            text, total = extractor(path, first, last)
            if text is not None:
                break
        except subprocess.TimeoutExpired:
            return f"Error: timed out reading PDF: {path}"
        except Exception as exc:
            last_error = str(exc)

    if text is None:
        if last_error:
            return f"Error: failed to read PDF {path}: {last_error}"
        return (
            "Error: cannot read PDF files because neither pypdf, PyMuPDF (fitz), "
            "nor pdftotext (poppler-utils) is installed."
        )

    if total is not None and total == 0:
        return f"[PDF: {path} | 0 pages]\n(empty PDF)"
    if total is not None and first > total:
        return f"Error: start_page {first} is past the end of {path} ({total} pages)."

    actual_last = min(last, total) if total is not None else last
    total_label = str(total) if total is not None else "?"
    header = f"[PDF: {path} | pages {first}-{actual_last} of {total_label}]"

    if not text.strip():
        return (
            f"{header}\n(no extractable text on these pages — the PDF may be "
            "scanned images)"
        )

    body, was_truncated = _truncate(text, MAX_OUTPUT_CHARS)
    footer = ""
    if total is not None and actual_last < total:
        footer = f"\n[More pages available: call read_file with start_page={actual_last + 1}]"
    elif was_truncated:
        footer = "\n[Output truncated: call read_file with a smaller page range]"
    return f"{header}\n{body}{footer}"


# ──────────────────────────────────────────────────────────────
# TOOL ENTRYPOINTS
# ──────────────────────────────────────────────────────────────


def read_file(
    path: str,
    *,
    start_line: Any = None,
    end_line: Any = None,
    start_page: Any = None,
    end_page: Any = None,
) -> str:
    resolved, err = _resolve_path(path)
    if err or resolved is None:
        return f"Error: {err}"
    if not resolved.exists():
        return f"Error: file does not exist: {resolved}"
    if resolved.is_dir():
        return f"Error: path is a folder, not a file: {resolved}. Use list_folder instead."

    if resolved.suffix.lower() == ".pdf":
        return _read_pdf(resolved, start_page, end_page)

    if _is_binary_file(resolved):
        try:
            size_str = _format_size(resolved.stat().st_size)
        except OSError:
            size_str = "unknown size"
        return (
            f"Error: {resolved} appears to be a binary file ({size_str}) and "
            "cannot be read as text."
        )

    first = _parse_int(start_line, 1, minimum=1)
    default_last = first + DEFAULT_LINE_WINDOW - 1
    last = _parse_int(
        end_line,
        default_last,
        minimum=first,
        maximum=first + MAX_LINE_WINDOW - 1,
    )

    try:
        with open(resolved, "r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
    except OSError as exc:
        return f"Error: could not read {resolved}: {exc}"

    total = len(all_lines)
    if total == 0:
        return f"[File: {resolved} | 0 lines]\n(empty file)"
    if first > total:
        return f"Error: start_line {first} is past the end of {resolved} ({total} lines)."

    actual_last = min(last, total)
    numbered: list[str] = []
    char_budget = MAX_OUTPUT_CHARS
    used_chars = 0
    stopped_early_at: int | None = None

    for lineno in range(first, actual_last + 1):
        line_text = all_lines[lineno - 1].rstrip("\r\n")
        formatted = f"{lineno}: {line_text}"
        if used_chars + len(formatted) + 1 > char_budget and numbered:
            stopped_early_at = lineno
            break
        numbered.append(formatted)
        used_chars += len(formatted) + 1

    shown_last = (stopped_early_at - 1) if stopped_early_at is not None else actual_last
    header = f"[File: {resolved} | lines {first}-{shown_last} of {total}]"
    body = "\n".join(numbered)
    footer = ""
    if shown_last < total:
        footer = f"\n[More lines available: call read_file with start_line={shown_last + 1}]"
    return f"{header}\n{body}{footer}"


def list_folder(
    path: str | None = None,
    *,
    pattern: str | None = None,
    recursive: bool = False,
    max_depth: Any = None,
    include_hidden: bool = False,
) -> str:
    resolved, err = _resolve_path(path, default_home=True)
    if err or resolved is None:
        return f"Error: {err}"
    if not resolved.exists():
        return f"Error: folder does not exist: {resolved}"
    if not resolved.is_dir():
        return f"Error: path is not a folder: {resolved}. Use read_file instead."

    depth_limit = (
        _parse_int(max_depth, 2, minimum=1, maximum=MAX_LIST_DEPTH)
        if recursive
        else 1
    )
    clean_pattern = str(pattern).strip() if pattern is not None else ""
    entries: list[str] = []
    truncated = False

    def _walk(current: Path, depth: int) -> None:
        nonlocal truncated
        if truncated or depth > depth_limit:
            return
        try:
            children = sorted(
                current.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            return

        for child in children:
            if truncated:
                return
            name = child.name
            if not include_hidden and _is_hidden_name(name):
                continue
            is_dir = child.is_dir()
            if is_dir and recursive and not include_hidden and name in SKIP_DIRS:
                continue

            rel = child.relative_to(resolved).as_posix()
            if _matches_glob(name, clean_pattern or None):
                if len(entries) >= MAX_LIST_ENTRIES:
                    truncated = True
                    return
                if is_dir:
                    entries.append(f"{rel}/")
                else:
                    try:
                        size_str = _format_size(child.stat().st_size)
                    except OSError:
                        size_str = "?"
                    entries.append(f"{rel}  ({size_str})")

            if is_dir and recursive and depth < depth_limit and not child.is_symlink():
                _walk(child, depth + 1)

    _walk(resolved, 1)

    header = f"[Folder: {resolved} | {len(entries)} item(s)]"
    if clean_pattern:
        header = f"[Folder: {resolved} | pattern: {clean_pattern} | {len(entries)} item(s)]"
    if not entries:
        return f"{header}\n(no matching items)"

    body = "\n".join(entries)
    if truncated:
        body += f"\n... [capped at {MAX_LIST_ENTRIES} items; narrow with pattern or subfolder]"
    body, _ = _truncate(body, MAX_OUTPUT_CHARS)
    return f"{header}\n{body}"


def _search_by_filename(
    root: Path,
    filename_pattern: str | None,
    max_results: int,
) -> tuple[list[str], bool]:
    matches: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not _is_hidden_name(d) and d not in SKIP_DIRS
        )
        for fname in sorted(filenames):
            if _is_hidden_name(fname):
                continue
            if not _matches_glob(fname, filename_pattern):
                continue
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            try:
                size_str = _format_size(full.stat().st_size)
            except OSError:
                size_str = "?"
            matches.append(f"{rel}  ({size_str})")
            if len(matches) >= max_results:
                truncated = True
                return matches, truncated
    return matches, truncated


def _search_text_rg(
    root: Path,
    query: str,
    filename_pattern: str | None,
    case_sensitive: bool,
    max_results: int,
) -> tuple[list[str] | None, bool]:
    rg = shutil.which("rg")
    if not rg:
        return None, False

    cmd = [
        rg,
        "--line-number",
        "--no-heading",
        "--color=never",
        "--fixed-strings",
        "--no-messages",
        f"--max-count={max_results}",
    ]
    if not case_sensitive:
        cmd.append("--ignore-case")
    if filename_pattern:
        cmd.extend(["--glob", filename_pattern])
    for skip in SKIP_DIRS:
        cmd.extend(["--glob", f"!{skip}/"])
    cmd.extend(["--", query, str(root)])

    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return [], True
    except OSError:
        return None, False

    # rg exits 0 on matches, 1 on no matches, 2 on error.
    if res.returncode not in (0, 1):
        return None, False

    lines: list[str] = []
    truncated = False
    prefix = str(root).rstrip(os.sep) + os.sep
    for raw_line in (res.stdout or "").splitlines():
        if raw_line.startswith(prefix):
            raw_line = raw_line[len(prefix) :]
        if len(raw_line) > 300:
            raw_line = raw_line[:297] + "..."
        lines.append(raw_line)
        if len(lines) >= max_results:
            truncated = True
            break
    return lines, truncated


def _search_text_python(
    root: Path,
    query: str,
    filename_pattern: str | None,
    case_sensitive: bool,
    max_results: int,
) -> tuple[list[str], bool]:
    needle = query if case_sensitive else query.lower()
    matches: list[str] = []
    truncated = False

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not _is_hidden_name(d) and d not in SKIP_DIRS
        )
        for fname in sorted(filenames):
            if _is_hidden_name(fname):
                continue
            if fname.lower().endswith(".pdf"):
                continue
            if not _matches_glob(fname, filename_pattern):
                continue
            full = Path(dirpath) / fname
            try:
                if full.stat().st_size > MAX_FALLBACK_SCAN_BYTES:
                    continue
            except OSError:
                continue
            if _is_binary_file(full):
                continue
            rel = full.relative_to(root).as_posix()
            try:
                with open(full, "r", encoding="utf-8", errors="replace") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        hay = line if case_sensitive else line.lower()
                        if needle in hay:
                            snippet = line.rstrip("\r\n")
                            if len(snippet) > 260:
                                snippet = snippet[:257] + "..."
                            matches.append(f"{rel}:{lineno}:{snippet}")
                            if len(matches) >= max_results:
                                return matches, True
            except OSError:
                continue
    return matches, truncated


def _search_pdfs(
    root: Path,
    query: str,
    filename_pattern: str | None,
    case_sensitive: bool,
    max_results: int,
) -> tuple[list[str], bool]:
    needle = query if case_sensitive else query.lower()
    matches: list[str] = []
    scanned = 0
    truncated = False

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not _is_hidden_name(d) and d not in SKIP_DIRS
        )
        for fname in sorted(filenames):
            if _is_hidden_name(fname) or not fname.lower().endswith(".pdf"):
                continue
            if not _matches_glob(fname, filename_pattern):
                continue
            if scanned >= MAX_PDF_SEARCH_FILES:
                return matches, True
            scanned += 1
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()

            extracted: str | None = None
            for extractor in (_pdf_extract_pypdf, _pdf_extract_fitz, _pdf_extract_pdftotext):
                try:
                    extracted, _ = extractor(full, 1, 50)
                    if extracted is not None:
                        break
                except Exception:
                    continue
            if not extracted:
                continue

            current_page = 1
            for line in extracted.splitlines():
                m = re.match(r"^--- Page (\d+) ---$", line)
                if m:
                    current_page = int(m.group(1))
                    continue
                hay = line if case_sensitive else line.lower()
                if needle in hay:
                    snippet = line.strip()
                    if len(snippet) > 240:
                        snippet = snippet[:237] + "..."
                    matches.append(f"{rel} (p.{current_page}): {snippet}")
                    if len(matches) >= max_results:
                        return matches, True
    return matches, truncated


def search_files(
    path: str,
    *,
    query: str | None = None,
    filename_pattern: str | None = None,
    case_sensitive: bool = False,
    max_results: Any = None,
    include_pdf: bool = False,
) -> str:
    resolved, err = _resolve_path(path)
    if err or resolved is None:
        return f"Error: {err}"
    if not resolved.exists():
        return f"Error: folder does not exist: {resolved}"
    if not resolved.is_dir():
        return f"Error: path is not a folder: {resolved}."

    clean_query = str(query).strip() if query is not None else ""
    clean_pattern = str(filename_pattern).strip() if filename_pattern is not None else ""
    limit = _parse_int(max_results, DEFAULT_SEARCH_RESULTS, minimum=1, maximum=MAX_SEARCH_RESULTS)

    if not clean_query:
        if not clean_pattern:
            return "Error: provide either 'query' (text to search) or 'filename_pattern' (e.g. '*.pdf')."
        matches, truncated = _search_by_filename(resolved, clean_pattern, limit)
        header = f"[Search: {resolved} | pattern: {clean_pattern} | {len(matches)} file(s)]"
        if not matches:
            return f"{header}\n(no matching files)"
        body = "\n".join(matches)
        if truncated:
            body += f"\n... [capped at {limit} results]"
        body, _ = _truncate(body, MAX_OUTPUT_CHARS)
        return f"{header}\n{body}"

    want_pdf = bool(include_pdf) or clean_pattern.lower().endswith(".pdf")
    matches: list[str] = []
    truncated = False

    if not clean_pattern.lower().endswith(".pdf"):
        rg_matches, rg_trunc = _search_text_rg(
            resolved, clean_query, clean_pattern or None, bool(case_sensitive), limit
        )
        if rg_matches is None:
            py_matches, py_trunc = _search_text_python(
                resolved, clean_query, clean_pattern or None, bool(case_sensitive), limit
            )
            matches.extend(py_matches)
            truncated = truncated or py_trunc
        else:
            matches.extend(rg_matches)
            truncated = truncated or rg_trunc

    if want_pdf and len(matches) < limit:
        remaining = limit - len(matches)
        pdf_matches, pdf_trunc = _search_pdfs(
            resolved, clean_query, clean_pattern or None, bool(case_sensitive), remaining
        )
        matches.extend(pdf_matches)
        truncated = truncated or pdf_trunc

    parts = [f"Search: {resolved}", f"query: {clean_query!r}"]
    if clean_pattern:
        parts.append(f"pattern: {clean_pattern}")
    parts.append(f"{len(matches)} match(es)")
    header = "[" + " | ".join(parts) + "]"

    if not matches:
        return f"{header}\n(no matches)"

    body = "\n".join(matches)
    if truncated:
        body += f"\n... [capped at {limit} matches; narrow path or filename_pattern]"
    body, _ = _truncate(body, MAX_OUTPUT_CHARS)
    return f"{header}\n{body}"


def format_status(tool_name: str, arguments: dict) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "read_file":
        raw = str(args.get("path") or "").strip()
        name = Path(raw).name if raw else ""
        return f"Reading file: {name}" if name else "Reading file..."
    if tool_name == "list_folder":
        raw = str(args.get("path") or "~").strip() or "~"
        return f"Listing folder: {raw}"
    if tool_name == "search_files":
        q = str(args.get("query") or args.get("filename_pattern") or "").strip()
        return f"Searching files: {q}" if q else "Searching files..."
    return f"Running {tool_name}..."


def dispatch(tool_name: str, arguments: dict, abort_event=None) -> str:
    """Dispatch a file tool call from ``WebAgent``."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "read_file":
        return read_file(
            path=args.get("path", ""),
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
            start_page=args.get("start_page"),
            end_page=args.get("end_page"),
        )
    if tool_name == "list_folder":
        return list_folder(
            path=args.get("path"),
            pattern=args.get("pattern"),
            recursive=bool(args.get("recursive", False)),
            max_depth=args.get("max_depth"),
            include_hidden=bool(args.get("include_hidden", False)),
        )
    if tool_name == "search_files":
        return search_files(
            path=args.get("path", ""),
            query=args.get("query"),
            filename_pattern=args.get("filename_pattern"),
            case_sensitive=bool(args.get("case_sensitive", False)),
            max_results=args.get("max_results"),
            include_pdf=bool(args.get("include_pdf", False)),
        )
    return f"Unknown file tool: {tool_name}"
