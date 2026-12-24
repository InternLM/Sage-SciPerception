"""Audit built Hugo site sources, internal links, assets, and llms.txt outputs."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys


HREF_RE = re.compile(r'href=["\']?([^\s"\'<>]+)')
SRC_RE = re.compile(r'src=["\']?([^\s"\'<>]+)')
SKIP_PREFIXES = ("http://", "https://", "#", "mailto:", "javascript:", "data:")


def check_source_links(content_dir: pathlib.Path, data_dir: pathlib.Path) -> list[str]:
    """Fail if Chinese markdown/yaml hardcodes `/zh/` links instead of letting Hugo resolve locale."""
    errors: list[str] = []
    for root, pattern in ((content_dir, "*.md"), (data_dir, "*.yaml")):
        if not root.exists():
            continue
        for path in sorted(root.rglob(pattern)):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "](/zh/" in line:
                    errors.append(f"hardcoded /zh/ link in {path}:{lineno}")
    return errors


def resolve_local_target(
    public_dir: pathlib.Path,
    page: pathlib.Path,
    url: str,
    base_path: str,
    *,
    allow_dir_index: bool,
) -> bool:
    clean = url.split("#", 1)[0].split("?", 1)[0]
    if url.startswith("/"):
        if base_path:
            if clean != base_path and not clean.startswith(base_path + "/"):
                return False
            rel = clean[len(base_path) :].lstrip("/")
        else:
            rel = clean.lstrip("/")
        target = public_dir / rel
    else:
        target = (page.parent / clean).resolve()

    if target.is_file():
        return True
    if allow_dir_index and (target / "index.html").is_file():
        return True
    return False


def check_html(public_dir: pathlib.Path, base_path: str) -> tuple[list[str], int]:
    errors: list[str] = []
    html_files = sorted(public_dir.rglob("*.html"))
    for page in html_files:
        text = page.read_text(encoding="utf-8")
        for href in HREF_RE.findall(text):
            if href.startswith(SKIP_PREFIXES):
                continue
            if not resolve_local_target(public_dir, page, href, base_path, allow_dir_index=True):
                errors.append(f"broken href in {page}: {href}")
        for src in SRC_RE.findall(text):
            if src.startswith(SKIP_PREFIXES):
                continue
            if not resolve_local_target(public_dir, page, src, base_path, allow_dir_index=False):
                errors.append(f"broken src in {page}: {src}")
    return errors, len(html_files)


def check_required_files(public_dir: pathlib.Path, content_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for rel in ("index.html", "zh/index.html", "llms.txt", "zh/llms.txt"):
        path = public_dir / rel
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty required output: {path}")
    release_dir = content_dir / "release"
    if release_dir.is_dir():
        for md in sorted(release_dir.glob("*.md")):
            if md.name.startswith("_index"):
                continue
            if md.name.endswith(".zh.md"):
                slug = md.name[: -len(".zh.md")]
                expected = public_dir / "zh" / "release" / slug / "index.html"
            else:
                slug = md.stem
                expected = public_dir / "release" / slug / "index.html"
            if not expected.is_file() or expected.stat().st_size == 0:
                errors.append(f"release note missing from built output (future date or draft?): {md} -> {expected}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate generated Hugo site outputs.")
    parser.add_argument("--content-dir", type=pathlib.Path, default=pathlib.Path("content"))
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--public-dir", type=pathlib.Path, default=pathlib.Path("public"))
    parser.add_argument("--base-path", default="/Sage-SciPerception")
    args = parser.parse_args()

    base_path = "/" + args.base_path.strip("/") if args.base_path.strip("/") else ""
    errors = []
    errors.extend(check_source_links(args.content_dir, args.data_dir))
    html_errors, page_count = check_html(args.public_dir, base_path)
    errors.extend(html_errors)
    errors.extend(check_required_files(args.public_dir, args.content_dir))

    if errors:
        for err in errors[:50]:
            print(f"ERROR: {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"... and {len(errors) - 50} more errors", file=sys.stderr)
        return 1

    print(f"OK: checked {page_count} HTML files under {args.public_dir} (0 broken links, 0 bad sources).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
