#!/usr/bin/env bash
# Show what the cloud runs have pushed: one block per claude/* branch with its latest chunk lines.
cd "$(dirname "$0")/../.." || exit 1
git fetch -q origin '+refs/heads/claude/*:refs/remotes/origin/claude/*' 2>/dev/null
branches=$(git for-each-ref --format='%(refname:short)' refs/remotes/origin/claude/)
[ -z "$branches" ] && { echo "no cloud branches yet"; exit 0; }
for b in $branches; do
  echo "== $b  ($(git log -1 --format='%cr' "$b"), $(git rev-list --count origin/main.."$b") commits)"
  git log -4 --format='   %s' "$b"
  git show "$b:private/cloud/reports/${b#origin/claude/mech-}.md" >/dev/null 2>&1 && echo "   report: private/cloud/reports/${b#origin/claude/mech-}.md"
done
