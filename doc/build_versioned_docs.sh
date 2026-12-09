#!/usr/bin/env bash
# Build the documentation site that GitHub Pages publishes.
#
# Usage: doc/build_versioned_docs.sh [OUTPUT_DIR]
#
# The site has one folder per version: stable/ from the release branch, dev/ from the development
# branch, and one folder per v* tag whose docs support the version switcher. The root page redirects
# to stable/, or to dev/ when stable/ is missing. Each version is built from its own git worktree,
# so the checked-out branch does not matter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="${1:-site}"
BASE_URL="${PTAF_DOC_BASE_URL:-https://petercalifano.github.io/pyTorchAutoForge}"
SWITCHER_JSON_URL="${PTAF_DOC_SWITCHER_JSON_URL:-${BASE_URL}/_static/switcher.json}"
STABLE_REF="${PTAF_DOC_STABLE_REF:-origin/main}"
DEV_REF="${PTAF_DOC_DEV_REF:-origin/develop}"

cd "${REPO_ROOT}"

rm -rf "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/_static"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"

TEMP_WORKTREE_ROOT="$(mktemp -d)"
cleanup_() {
    find "${TEMP_WORKTREE_ROOT}" -mindepth 1 -maxdepth 1 -type d -print0 2>/dev/null |
        while IFS= read -r -d '' worktree_dir_; do
            git worktree remove --force "${worktree_dir_}" >/dev/null 2>&1 || true
        done
    rm -rf "${TEMP_WORKTREE_ROOT}"
}
trap cleanup_ EXIT

build_ref_() {
    local ref_="$1"
    local output_name_="$2"
    local version_name_="$3"
    local worktree_dir_="${TEMP_WORKTREE_ROOT}/${output_name_}"

    if ! git rev-parse --verify --quiet "${ref_}^{commit}" >/dev/null; then
        echo "Skipping ${version_name_}: ${ref_} not found"
        return 0
    fi

    # Older docs have no version switcher, so they would not link back to the other versions
    if ! git show "${ref_}:doc/conf.py" 2>/dev/null | grep -q "PTAF_DOC_VERSION"; then
        echo "Skipping ${version_name_}: the docs at ${ref_} do not support the version switcher"
        return 0
    fi

    git worktree add --detach --quiet "${worktree_dir_}" "${ref_}"
    echo "Building docs ${version_name_} from ${ref_} -> ${OUTPUT_DIR}/${output_name_}"
    if ! PTAF_DOC_BASE_URL="${BASE_URL}/${output_name_}/" \
        PTAF_DOC_VERSION="${version_name_}" \
        PTAF_DOC_SWITCHER_JSON_URL="${SWITCHER_JSON_URL}" \
            python -m sphinx -b html "${worktree_dir_}/doc" "${OUTPUT_DIR}/${output_name_}"; then
        echo "Skipping ${version_name_}: Sphinx build failed"
        rm -rf "${OUTPUT_DIR:?}/${output_name_}"
    fi
    git worktree remove --force "${worktree_dir_}" >/dev/null
}

build_ref_ "${STABLE_REF}" "stable" "stable"
build_ref_ "${DEV_REF}" "dev" "dev"

while IFS= read -r tag_name_; do
    [ -n "${tag_name_}" ] || continue
    build_ref_ "${tag_name_}" "${tag_name_//\//-}" "${tag_name_}"
done < <(git tag --list 'v*' --sort=-v:refname)

python - "${OUTPUT_DIR}" "${BASE_URL}" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

output_dir_ = Path(sys.argv[1])
base_url_ = sys.argv[2].rstrip("/")

# List stable and dev first, then the tags from newest to oldest
built_ = [path_.name for path_ in output_dir_.iterdir() if (path_ / "index.html").is_file()]
branches_ = [name_ for name_ in ("stable", "dev") if name_ in built_]
tags_ = sorted(
    (name_ for name_ in built_ if name_ not in branches_),
    key=lambda name_: [int(part_) if part_.isdigit() else part_ for part_ in re.split(r"(\d+)", name_)],
    reverse=True,
)
if not branches_:
    sys.exit("Neither stable nor dev was built, so the site has no entry page.")

entries_ = [
    {"name": name_, "version": name_, "url": f"{base_url_}/{name_}/"} for name_ in branches_ + tags_
]
(output_dir_ / "_static" / "switcher.json").write_text(
    json.dumps(entries_, indent=2) + "\n", encoding="utf-8"
)

# GitHub Pages must serve folders that start with an underscore, such as _static
(output_dir_ / ".nojekyll").write_text("", encoding="utf-8")
(output_dir_ / "index.html").write_text(
    f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta http-equiv="refresh" content="0; url={branches_[0]}/">
    <link rel="canonical" href="{branches_[0]}/">
    <title>pyTorchAutoForge Documentation</title>
  </head>
  <body>
    <p><a href="{branches_[0]}/">Open the {branches_[0]} documentation</a></p>
  </body>
</html>
""",
    encoding="utf-8",
)
PY
