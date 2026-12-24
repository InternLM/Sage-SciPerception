"""Audit built Hugo site sources, internal links, assets, and llms.txt outputs."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys


HREF_RE = re.compile(r'href=["\']?([^\s"\'<>]+)')
SRC_RE = re.compile(r'src=["\']?([^\s"\'<>]+)')
UNEXPANDED_PLACEHOLDER_RE = re.compile(
    r"\{(?:modalities|disciplines|wanted|benchmarks|checkpoints|cached_checkpoints|training_overview_rows|version)\}"
    r"|\{\{[<%]\s*stat\b"
)
SKIP_PREFIXES = ("http://", "https://", "#", "mailto:", "javascript:", "data:")


def parse_simple_yaml_scalars(path: pathlib.Path) -> dict[str, str]:
    """Parse top-level `key: value` scalars from a flat YAML file without third-party deps."""
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        result[key.strip()] = val.strip().strip('"').strip("'")
    return result


def parse_modalities_summary(path: pathlib.Path) -> tuple[int, int, int]:
    """Compute (modalities, disciplines, wanted) from data/modalities.yaml using stdlib only."""
    in_modalities = False
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        if stripped == "modalities:":
            in_modalities = True
            continue
        if not in_modalities:
            continue
        if not raw.startswith(" "):
            break
        if stripped.startswith("  - "):
            if current is not None:
                entries.append(current)
            current = {}
            rest = stripped[4:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                current[k.strip()] = v.strip().strip('"').strip("'")
        elif current is not None and stripped.startswith("    ") and not stripped.startswith("      "):
            part = stripped.strip()
            if ":" in part:
                k, v = part.split(":", 1)
                current[k.strip()] = v.strip().strip('"').strip("'")
    if current is not None:
        entries.append(current)

    disciplines = 0
    modalities = 0
    wanted = 0
    for entry in entries:
        status = entry.get("status", "")
        if status == "released":
            disciplines += 1
            modalities += int(entry.get("modality_count", "1"))
        elif status == "wanted":
            wanted += 1
    return modalities, disciplines, wanted


def check_catalog_consistency(
    content_dir: pathlib.Path,
    data_dir: pathlib.Path,
    public_dir: pathlib.Path,
) -> list[str]:
    """Verify data/catalog.yaml + data/modalities.yaml match task pages and rendered outputs."""
    errors: list[str] = []
    catalog_path = data_dir / "catalog.yaml"
    modalities_path = data_dir / "modalities.yaml"
    if not catalog_path.is_file():
        return [f"missing catalog config: {catalog_path}"]
    if not modalities_path.is_file():
        return [f"missing modalities config: {modalities_path}"]

    catalog = parse_simple_yaml_scalars(catalog_path)
    required_int_keys = ("benchmarks", "checkpoints", "cached_checkpoints", "training_overview_rows")
    for key in required_int_keys:
        if key not in catalog or not catalog[key].isdigit():
            errors.append(f"invalid or missing integer key {key!r} in {catalog_path}")
    if not catalog.get("version"):
        errors.append(f"missing 'version' in {catalog_path}")
    if errors:
        return errors

    checkpoints = int(catalog["checkpoints"])
    cached_checkpoints = int(catalog["cached_checkpoints"])
    benchmarks = int(catalog["benchmarks"])
    training_rows = int(catalog["training_overview_rows"])
    modalities, disciplines, wanted = parse_modalities_summary(modalities_path)

    if disciplines <= 0 or modalities < disciplines:
        errors.append(
            f"invalid modalities summary from {modalities_path}: modalities={modalities}, disciplines={disciplines}"
        )
    if cached_checkpoints > checkpoints:
        errors.append(f"cached_checkpoints ({cached_checkpoints}) > checkpoints ({checkpoints}) in {catalog_path}")
    if training_rows != checkpoints * 2:
        errors.append(
            f"training_overview_rows ({training_rows}) != checkpoints * 2 ({checkpoints * 2}) in {catalog_path}"
        )

    tasks_dir = content_dir / "docs" / "tasks"
    if tasks_dir.is_dir():
        en_tasks = [p for p in tasks_dir.glob("*.md") if not p.name.startswith("_index") and not p.name.endswith(".zh.md")]
        zh_tasks = [p for p in tasks_dir.glob("*.zh.md") if not p.name.startswith("_index")]
        if len(en_tasks) != checkpoints:
            errors.append(
                f"catalog checkpoints ({checkpoints}) != EN task pages ({len(en_tasks)}) in {tasks_dir}"
            )
        if len(zh_tasks) != checkpoints:
            errors.append(
                f"catalog checkpoints ({checkpoints}) != ZH task pages ({len(zh_tasks)}) in {tasks_dir}"
            )

    for out_file in sorted(public_dir.rglob("*")):
        if not out_file.is_file() or out_file.suffix not in (".html", ".md", ".txt"):
            continue
        text = out_file.read_text(encoding="utf-8", errors="ignore")
        match = UNEXPANDED_PLACEHOLDER_RE.search(text)
        if match:
            errors.append(f"unexpanded catalog placeholder {match.group(0)!r} in {out_file}")

    en_mod = public_dir / "modalities" / "index.html"
    if en_mod.is_file():
        en_text = en_mod.read_text(encoding="utf-8")
        expected_en = (
            f"{modalities} supported scientific modalities across {disciplines} disciplines "
            f"({benchmarks} benchmarks, {checkpoints} checkpoints)"
        )
        if expected_en not in en_text:
            errors.append(f"expected dynamic caption {expected_en!r} missing in {en_mod}")
        if wanted == 0 and re.search(r'data-filter=["\']?wanted\b', en_text):
            errors.append(f"empty wanted filter tab should be hidden when wanted==0 in {en_mod}")

    zh_mod = public_dir / "zh" / "modalities" / "index.html"
    if zh_mod.is_file():
        zh_text = zh_mod.read_text(encoding="utf-8")
        expected_zh = (
            f"已支持 {modalities} 类科学表征模态，覆盖 {disciplines} 个学科方向"
            f"（{benchmarks} 项基准、{checkpoints} 组权重）"
        )
        if expected_zh not in zh_text:
            errors.append(f"expected dynamic caption {expected_zh!r} missing in {zh_mod}")
        if wanted == 0 and re.search(r'data-filter=["\']?wanted\b', zh_text):
            errors.append(f"empty wanted filter tab should be hidden when wanted==0 in {zh_mod}")

    return errors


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
    errors.extend(check_catalog_consistency(args.content_dir, args.data_dir, args.public_dir))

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
