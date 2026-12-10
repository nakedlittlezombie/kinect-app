#!/usr/bin/env bash
#
# build-and-push.sh - configure & build kinect-app, then commit everything
# and push to GitHub.
#
# Usage:
#   ./build-and-push.sh                 # build, commit all, push to origin/main
#   ./build-and-push.sh -m "message"   # custom commit message
#   ./build-and-push.sh --build-only   # just build, skip git entirely
#   ./build-and-push.sh --no-push      # commit locally, don't push
#
# Optional env overrides:
#   GIT_REMOTE  (default git@github.com:nakedlittlezombie/kinect-app.git)
#   GIT_BRANCH  (default main)
#   GIT_USER_NAME / GIT_USER_EMAIL (only used if git has no global identity)

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

REMOTE_URL="${GIT_REMOTE:-git@github.com:nakedlittlezombie/kinect-app.git}"
BRANCH="${GIT_BRANCH:-main}"
MESSAGE=""
BUILD_ONLY=0
NO_PUSH=0

while [ $# -gt 0 ]; do
  case "$1" in
    -m) MESSAGE="$2"; shift 2 ;;
    --build-only) BUILD_ONLY=1; shift ;;
    --no-push) NO_PUSH=1; shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \?//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- build
JOBS="$(nproc 2>/dev/null || echo 4)"
echo "==> Configuring (cmake)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

echo "==> Building with $JOBS jobs"
cmake --build build -j"$JOBS"

if [ "$BUILD_ONLY" -eq 1 ]; then
  echo "==> Build-only mode, skipping git. Binary: build/kinect-app"
  exit 0
fi

# ---------------------------------------------------------------- git
BRANCH="$(git -C . rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
if [ -z "$BRANCH" ]; then BRANCH="main"; fi

echo "==> Ensuring git repository"
if [ ! -d .git ]; then
  git init -b "$BRANCH"
fi

# Make sure an identity exists somewhere (global first, then repo-local).
if ! git config user.name >/dev/null 2>&1; then
  NAME="${GIT_USER_NAME:-nakedlittlezombie}"
  EMAIL="${GIT_USER_EMAIL:-nakedlittlezombie@users.noreply.github.com}"
  echo "==> No git identity configured; using repo-local $NAME <$EMAIL>"
  git config user.name "$NAME"
  git config user.email "$EMAIL"
fi

echo "==> Staging all changes"
git add -A

echo "==> Committing"
if git diff --cached --quiet; then
  echo "    Nothing to commit (working tree clean)."
else
  if [ -z "$MESSAGE" ]; then
    MESSAGE="Update $(date +%Y-%m-%d\ %H:%M)"
  fi
  git commit -m "$MESSAGE"
fi

echo "==> Setting remote '$REMOTE_URL'"
if git remote get-url origin >/dev/null 2>&1; then
  CURRENT="$(git remote get-url origin)"
  if [ "$CURRENT" != "$REMOTE_URL" ]; then
    git remote set-url origin "$REMOTE_URL"
  fi
else
  git remote add origin "$REMOTE_URL"
fi

if [ "$NO_PUSH" -eq 1 ]; then
  echo "==> --no-push: skipping push. Ready to run: git push -u origin $BRANCH"
  exit 0
fi

echo "==> Pushing to origin/$BRANCH"
if ! git push -u origin "$BRANCH" 2>&1; then
  # Push rejected (remote has commits we don't). Merge them in and retry.
  echo "==> Push rejected; fetching and merging origin/$BRANCH"
  git fetch origin "$BRANCH"
  if ! git pull origin "$BRANCH" --no-rebase --allow-unrelated-histories --no-edit; then
    echo "!! Merge conflict - resolve it, commit, then run: git push -u origin $BRANCH" >&2
    exit 1
  fi
  git push -u origin "$BRANCH"
fi

echo "==> Done. Pushed $(git rev-parse --short HEAD) to $REMOTE_URL"
