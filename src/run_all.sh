#!/usr/bin/env bash
# One command for the whole study: the smoke check, then the full run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -u"
PERMS="${PERMS:-200}"
SHUFFLES="${SHUFFLES:-10}"
mkdir -p outputs

echo "== smoke: 20 permutations, 3 shuffles ($(date -Is)) =="
"$PY" -W ignore src/experiment.py --perms 20 --shuffles 3 --out /tmp/ovarian-smoke >/dev/null
echo "smoke ok"

echo "== full run: $PERMS permutations, $SHUFFLES shuffles per k ($(date -Is)) =="
"$PY" -W ignore src/experiment.py --perms "$PERMS" --shuffles "$SHUFFLES"
