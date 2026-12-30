"""Check local paths, explicit IDs, HTTP link syntax and Markdown fences offline."""
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def check_file(path, root):
    source = path.read_text(encoding="utf-8")
    errors = []
    fence = None
    prose = []
    for number, line in enumerate(source.splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            value = marker.group(1)
            if fence is None:
                fence = value
            elif value[0] == fence[0] and len(value) >= len(fence):
                fence = None
            continue
        if fence is None:
            prose.append((number, line))
    if fence:
        errors.append(f"{path}: unclosed code fence")
    count = 0
    for number, line in prose:
        targets = re.findall(r"\]\(([^)]+)\)", line)
        targets.extend(re.findall(r"""<(?:a|img)\s+[^>]*?(?:href|src)=["']([^"']+)["']""", line, re.I))
        for value in targets:
            target = value.strip().split(' "', 1)[0].strip("<>")
            try:
                url = urlsplit(target)
                if url.scheme in ("http", "https"):
                    # Offline syntax only. A literal backtick often comes from misplaced Markdown.
                    if not url.hostname or re.search(r"[`\s]", target):
                        errors.append(f"{path}:{number}: malformed HTTP link {target}")
                    continue
            except ValueError:
                errors.append(f"{path}:{number}: malformed link {target}")
                continue
            if url.scheme or url.netloc:
                continue
            raw = unquote(url.path)
            destination = (root / "docs" / raw.lstrip("/")) if raw.startswith("/") else path.parent / raw
            if not raw:
                destination = path
            count += 1
            if not destination.exists():
                errors.append(f"{path}:{number}: missing local path {target}")
                continue
            if url.fragment and destination.suffix == ".md":
                content = destination.read_text(encoding="utf-8")
                fragment = unquote(url.fragment)
                # Cross-page links use explicit IDs so Docsify and GitHub agree.
                ids = re.findall(r"\bid=[\"']([^\"']+)[\"']", content)
                if fragment not in ids:
                    errors.append(f"{path}:{number}: missing explicit anchor {target}")
    return count, errors


def markdown_files(root: Path) -> list[Path]:
    """Share the same repository scope with bibliography tests, without walking dependencies."""
    excluded = {"output", ".git", ".venv", "venv", "node_modules", "__pycache__"}
    files = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name not in excluded]
        files.extend(Path(directory) / name for name in names if name.endswith(".md"))
    return sorted(files)


def main() -> int:
    errors, count = [], 0
    for path in markdown_files(ROOT):
        checked, problems = check_file(path, ROOT)
        count += checked
        errors.extend(problems)
    for error in errors:
        print(error, file=sys.stderr)
    print(f"Local links checked: {count}; errors: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
