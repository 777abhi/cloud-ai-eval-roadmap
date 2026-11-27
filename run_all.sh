#!/usr/bin/env bash
set -euo pipefail

for d in day-*; do
  echo "== $d =="
  PYTHONPATH=. python3 -m unittest discover -s "$d" -v
done

echo "== Running Day 7 CI/CD Release Gate =="
python3 day-7-ci-release-gate/gate.py
