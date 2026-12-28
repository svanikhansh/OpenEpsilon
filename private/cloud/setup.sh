#!/usr/bin/env bash
# SessionStart hook: install the search code's Python packages, but only in a Claude Code cloud VM.
# Local sessions exit at once and change nothing.
[ "$CLAUDE_CODE_REMOTE" = "true" ] || exit 0
cd "$(dirname "$0")/../.." || exit 0
python3 -c "import numpy, scipy, numba, pandas, highspy, mpmath" 2>/dev/null && exit 0
python3 -m pip install -q -r requirements.txt 2>&1 | tail -3 \
  || python3 -m pip install -q --break-system-packages -r requirements.txt 2>&1 | tail -3
exit 0
