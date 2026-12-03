#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASE_URL="${PAGES_BASE_URL:-https://internlm.github.io/Sage-SciPerception/}"
REMOTE="${PAGES_REMOTE:-origin}"
REMOTE_URL=$(git -C "$ROOT" remote get-url "$REMOTE")

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

OUT="$WORK/public"
cd "$ROOT"
GOWORK=off HUGO_MODULE_WORKSPACE=off hugo \
  --cleanDestinationDir \
  --gc \
  --minify \
  --environment production \
  --printPathWarnings \
  --panicOnWarning \
  --baseURL "$BASE_URL" \
  -d "$OUT"

python3 "$ROOT/scripts/check_site.py" --public-dir "$OUT" --base-path /Sage-SciPerception
: > "$OUT/.nojekyll"

git -C "$OUT" init -b gh-pages
git -C "$OUT" add -A
git -C "$OUT" commit -m "chore(site): deploy static gh-pages build"
git -C "$OUT" push --force "$REMOTE_URL" gh-pages:gh-pages
