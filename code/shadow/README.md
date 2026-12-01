# shadow/ — Live-Shadow-Run, Stufe (a) (D-45a, WP-020 §1/§4)

**Zweck:** Ab 2026-11-22 laufende Rohdaten-Sammlung (1m, `[open_time_ms, close]`) für das
**saubere OOS 2027** — getrennt vom M1-Bestand (`data/*.npy` unangetastet, P-1). Alles ab
Archiv-Start war nie in Selektion/Fit (D-21) und wird **nie** für Selektion verwendet.

| Asset | Archiv-Start (UTC) | Grundlage |
|---|---|---|
| BTCUSDT | 2026-11-11 06:00 | M1-Bestand endet 05:59 (`data/manifest.json`) |
| ETHUSDT | 2026-11-20 20:19 | M1-Bestand endet 20:18 (`data/manifest_eth.json`) |

## Was täglich automatisch startet (die Kette)

**Task-Scheduler (02:10) → wsl.exe → `shadow_collect.py`** — pro Asset (BTC, ETH; später 3. Asset):

```
1. Lade Archiv (data/shadow/{SYM}_1m_shadow.npy)
2. t5  Bestands-SHA = Manifest-SHA?          → bei FAIL: Abbruch, nichts überschrieben
3. t1  Timestamps = ms? (µs-Abweisung, D-47) → bei FAIL: Abbruch
4. Fetch  alles seit letzter Kerze           → verpasste Tage werden automatisch nachgeholt
5. Filter nur abgeschlossene Kerzen (t3)
6. Merge + t1/t2 (ms, streng monoton) + t4 Lücken-Zählung (Doku, keine Imputation)
7. Atomicschreiben (tmp→replace), neue kumulative SHA
8. Manifest aktualisieren (rows/first/last/SHA-Kette prev→new)
9. Log-Zeile (data/shadow/{SYM}_shadow.log) + last_run.json
```

**Was die Kette NICHT tut (bewusst, D-45a):** keine Feature-Berechnung (M2), kein
Modell-Kontakt, keine Website-Generierung — Stufe (a) = nur Rohdaten. Stufe (b)
(Predictions/Eval) startet erst mit Frozen-Modell + fixierten Auswertungsterminen.
Die OOS-2027-Datenbasis wächst damit täglich von selbst; verpasste Tage sind kein
Verlust (Backfill), bei `t5 FAIL` Melden (Integritätsalarm).

## Betrieb (täglich, idempotent)

```bash
# manuell / Test
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/shadow/shadow_collect.py
# Offline-Selbsttest (ohne Netz)
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/shadow/shadow_collect.py --selftest
```

Das Skript holt bei **jedem** Lauf alles seit dem letzten Archiv-Stand → täglicher Task
genügt; verpasste Läufe kosten keinen Datenverlust (Solange-Backfill). Nur abgeschlossene
Kerzen (close_time ≥ 60 s zurück). **Selbsttests je Lauf (hart, Abbruch bei FAIL):**
t1 Timestamp-Einheit ms (µs-Risiko, D-47) · t2 streng monoton · t3 keine unvollständigen
Kerzen · t4 Lücken-Zählung (Doku, keine Imputation) · t5 Bestands-SHA = Manifest-SHA.

## Windows-Task-Scheduler (WSL)

```
schtasks /Create /TN "TPF-Shadow-Collect" /SC DAILY /ST 02:10 /TR "wsl.exe -e /bin/bash -lc 'cd /mnt/d/Entwicklung/Projekte/BTC-MA-SPEC-FUTURE/Tiefpassfilter-verschiedener-Ordnung && WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/shadow/shadow_collect.py >> WORKING/LOGS/shadow_collect.log 2>&1'"
```

- Kontrolle: `tail WORKING/LOGS/shadow_collect.log` · `data/shadow/last_run.json` ·
  `data/shadow/*_shadow.log` (je Zeile: rows alt→neu, SHA-Kette, Lücken, Requests, OK)
- **Nach Ausfall einfach erneut ausführen** (Backfill holt nach); bei `t5 FAIL`:
  NICHT überschreiben — Bestand prüfen (Integritätsalarm) und im WP dokumentieren.

## Artefakte

| Datei | Inhalt |
|---|---|
| `data/shadow/{SYM}_1m_shadow.npy` | Append-only Kerzen [open_time_ms, close] (float64) |
| `data/shadow/{SYM}_shadow_manifest.json` | SHA-256, rows, first/last, Lücken, Self-Test-Status |
| `data/shadow/{SYM}_shadow.log` | JSONL-Lauflog (SHA-Kette prev→new) |
| `data/shadow/last_run.json` | Letzter Lauf (Beide Assets) |

## Stufe (b) — später (WP-019 §10)

Frozen-Modell (Modell-SHA + signierter Commit) + **vorab fixierte Auswertungstermine** —
erst dann Predictions/Evaluation auf diesem Archiv. Kein Modell-Kontakt in Stufe (a).

**3. Asset:** Sobald Nutzer die D-45a-Wahl bestätigt (WP-020 §6), `ARCHIVE_START_UTC` dort
ergänzen → Sammlung startet für das dritte Asset automatisch im nächsten Lauf.
