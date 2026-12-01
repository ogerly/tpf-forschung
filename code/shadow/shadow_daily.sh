#!/bin/bash
# shadow_daily.sh — TPF Shadow-Tageskette (TPF-7 + D-45a Stufe b, WP-026/029)
# Reihenfolge: 1) Kerzen sammeln (idempotent, Backfill) → 2) Predictions (Catch-up)
# Log: WORKING/LOGS/shadow_daily.log — nach Ausfall einfach erneut ausführen (Backfill holt nach).
set -u
cd /mnt/d/Entwicklung/Projekte/BTC-MA-SPEC-FUTURE/Tiefpassfilter-verschiedener-Ordnung || exit 1
PY=WORKING/TOOLS/.venv/bin/python
LOG=WORKING/LOGS/shadow_daily.log
mkdir -p WORKING/LOGS
{
  echo "=== shadow_daily $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
  "$PY" WORKING/TOOLS/shadow/shadow_collect.py && \
  "$PY" WORKING/TOOLS/shadow/shadow_predict.py
  rc=$?
  echo "=== Ende rc=$rc ==="
  exit $rc
} >> "$LOG" 2>&1
