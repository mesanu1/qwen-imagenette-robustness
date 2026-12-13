#!/bin/bash
# Run on the laptop after committing. Git refuses non-fast-forward pushes.
set -euo pipefail
cd "$(dirname "$0")"
test "$(git branch --show-current)" = main || { echo "Switch to main first."; exit 1; }
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Review and commit your code changes before syncing."
    exit 1
fi
git push origin main

# The laptop connects to both checkouts. No GitHub credentials go to Yale.
export GIT_SSH_COMMAND='ssh -o ControlMaster=auto -o ControlPath=/tmp/cpsc4710-ssh-%C -o ControlPersist=2h'
for account in lab course; do
    git push "$account" main
done
