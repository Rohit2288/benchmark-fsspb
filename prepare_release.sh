#!/usr/bin/env bash
# prepare_release.sh — Assemble the benchmark-fsspb GitHub release.
#
# This script is idempotent: it can be re-run safely. It:
#   1. Verifies SHA-256 integrity of the v2 instance corpus
#   2. Reports the planned repo contents and sizes
#   3. If '--push' is given, commits and pushes to the GitHub remote
#   4. If '--tag VERSION' is given, also tags the commit (for Zenodo)
#
# Usage:
#   ./prepare_release.sh                       # dry run; report only
#   ./prepare_release.sh --push                # commit + push to main
#   ./prepare_release.sh --push --tag v1.0.0   # also tag the release

set -euo pipefail

cd "$(dirname "$0")"
REPO_ROOT="$(pwd)"

PUSH=false
TAG=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --push) PUSH=true; shift ;;
        --tag)  TAG="$2"; shift 2 ;;
        -h|--help)
            head -n 14 "$0" | tail -n 13
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

echo "=========================================="
echo "benchmark-fsspb release preparation"
echo "=========================================="
echo "Repo root: $REPO_ROOT"

# --- 1. Integrity check (v2 corpus) ---
echo
echo "[1/4] Verifying v2 instance integrity..."
if [[ -f instances_out_v2/MANIFEST.sha256 ]]; then
    # The manifest stores repo-root-relative paths
    # (e.g. "instances_out_v2/instances/suite_T/..."), so the check must
    # run from the repo root, not from inside instances_out_v2/.
    if sha256sum -c instances_out_v2/MANIFEST.sha256 --quiet; then
        echo "  ✓ All v2 files match manifest"
    else
        echo "  ✗ MANIFEST mismatch — refusing to release"
        exit 1
    fi
else
    echo "  ! MANIFEST.sha256 not found; skipping integrity check"
fi

# --- 2. Inventory ---
echo
echo "[2/4] Repository inventory:"
echo "  algorithm/:                   $(find algorithm -name '*.py' 2>/dev/null | wc -l | tr -d ' ') Python files"
echo "  generator/:                   $(find generator -name '*.py' 2>/dev/null | wc -l | tr -d ' ') Python files"
echo "  experiments/:                 $(find experiments -name '*.py' 2>/dev/null | wc -l | tr -d ' ') Python files"
echo "  results/ CSVs:                $(ls results/*.csv 2>/dev/null | wc -l | tr -d ' ')"
if [[ -d instances_out/instances ]]; then
    echo "  v1 instances:                 $(find instances_out/instances -name '*.json' 2>/dev/null | wc -l | tr -d ' ')"
fi
if [[ -d instances_out_v2/instances ]]; then
    echo "  v2 instances:                 $(find instances_out_v2/instances -name '*.json' 2>/dev/null | wc -l | tr -d ' ')"
fi

echo
echo "  Sizes:"
echo "    Total:                      $(du -sh . 2>/dev/null | awk '{print $1}')"
for d in algorithm generator experiments results instances_out instances_out_v2; do
    if [[ -d "$d" ]]; then
        echo "    $(printf '%-28s' "$d/"):$(du -sh "$d" 2>/dev/null | awk '{print $1}')"
    fi
done

# --- 3. Git status ---
echo
echo "[3/4] Git status:"
if [[ ! -d .git ]]; then
    echo "  ! Not a git repo; initialize first with 'git init'"
    exit 1
fi

git status --short

# --- 4. Push (if requested) ---
if [[ "$PUSH" = true ]]; then
    echo
    echo "[4/4] Pushing to GitHub..."

    git add -A

    # Confirm before committing
    echo "  About to commit and push to: $(git remote get-url origin 2>/dev/null || echo NONE)"
    echo "  Files staged:"
    git diff --cached --stat | head -20
    echo
    read -p "  Continue? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "  Aborted."
        exit 0
    fi

    if git diff --cached --quiet; then
        echo "  No changes to commit."
    else
        git commit -m "Reproducibility artifact release (paper revision)"
    fi

    git push origin "$(git rev-parse --abbrev-ref HEAD)"

    if [[ -n "$TAG" ]]; then
        echo "  Tagging release as $TAG..."
        git tag -a "$TAG" -m "Release $TAG: artifact for paper submission"
        git push origin "$TAG"
        echo "  ✓ Tagged and pushed $TAG"
        echo
        echo "  Next steps for Zenodo:"
        echo "    1. Visit https://zenodo.org/account/settings/github/"
        echo "    2. Authorize and toggle on the benchmark-fsspb repo"
        echo "    3. Visit https://github.com/Rohit2288/benchmark-fsspb/releases"
        echo "    4. Click 'Draft a new release' → choose tag $TAG → publish"
        echo "    5. Zenodo will auto-mint a DOI within ~1 minute"
    fi
else
    echo
    echo "[4/4] Dry-run mode — re-run with --push to commit and push."
fi

echo
echo "Done."
