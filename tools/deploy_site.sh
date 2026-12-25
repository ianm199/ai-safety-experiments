#!/usr/bin/env bash
# Build the whole site and commit it to the local gh-pages branch, ready for git push origin gh-pages.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOKENSCOPE="$ROOT/compute-verification/tokenscope"
DEMO_MODEL=compute-verification/tokenscope/demo/model

cd "$TOKENSCOPE"
if [[ ! -d webgpu/replay-model ]]; then
  python3 -m scripts.pack_browser "${TS_MODEL_DIR:-$HOME/.cache/tokenscope/12fd25f7}" --download
fi
node scripts/test_replay.mjs
cd "$ROOT"
node tools/build_site.mjs

source_commit=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
git worktree add "$tmp" gh-pages
trap 'git worktree remove --force "$tmp"' EXIT
(
  cd "$tmp"
  git merge --ff-only origin/gh-pages
  # Keep published WebGPU chunks when the optional WebGPU checkpoint is absent.
  if [[ ! -f "$ROOT/_site/$DEMO_MODEL/manifest.json" && -d "$DEMO_MODEL" ]]; then
    cp -a "$DEMO_MODEL" "$ROOT/_site/$DEMO_MODEL"
  fi
  git rm -qr -- .
  cp -a "$ROOT/_site/." .
  git add -A
  if ! git diff --cached --quiet; then
    git commit -m "Publish the site from $source_commit"
  fi
)
