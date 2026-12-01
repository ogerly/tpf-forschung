#!/usr/bin/env python3
"""M1 — Lücken-API-Verifikation (TPF/WH-001 §5, Meilenstein M1, Fortschritt).

Prüft jede Lücke der 1m-Reihe gegen die Binance Vision API (data-api.binance.vision):
Ist die Lücke eine *echte Marktunterbrechung* (Binance selbst liefert in diesem
Fenster keine Kerzen) oder ein Fetch-Artefakt (Binance hat dort Kerzen, wir nicht)?

Methode pro Lücke (letzte vorhandene Kerze `last`, nächste `next`):
  GET /api/v3/klines?symbol=BTCUSDT&interval=1m&startTime={last}&limit=10
  → bestätigt (ECHTE LÜCKE), wenn die zweite Kerze nach `last` exakt `next` ist.
  → FEHLER, wenn zwischen `last` und `next` weitere Kerzen existieren.

Zusätzlich: Serienanfang verifizieren (erste Kerze der API == erste lokale Kerze
→ 2017-08-17 04:00 UTC ist der wahre Beginn von BTCUSDT, keine verlorene Vorzeit).

Ergebnisse: `out/m1-gaps-api-report.json` + Rücktrag in `out/m1-verify-report.json`
(gaps_api_confirmed) + `data/manifest.json` (files.1m.gaps).

Nur Standardbibliothek (urllib). Ruhig mit der Rate-Limit: Pause zwischen Requests.
Pfad-Hinweis (AGENTS.md): Skript in WORKING/TOOLS/ → Root = parents[2] = TPF-Ordner.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"
API = "https://data-api.binance.vision/api/v3/klines"
ONE_M_MS = 60_000
PAUSE_S = 0.2  # Requests dämpfen (Weight-Limit)


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def fetch_klines(start_ms: int, limit: int = 10, retries: int = 3) -> list[list]:
    url = f"{API}?symbol=BTCUSDT&interval=1m&startTime={start_ms}&limit={limit}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tpf-m1-verify/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API-Abruf fehlgeschlagen (Versuch {retries}): {url} — {last_err}")


def check_gap(last_ms: int, next_ms: int) -> dict:
    """Letzte Kerze `last`, nächste lokale Kerze `next`. Existiert dazwischen bei Binance eine Kerze?"""
    rows = fetch_klines(last_ms, limit=10)
    if not rows:
        return {"confirmed": False, "reason": "API lieferte keine Kerzen ab startTime", "api_rows": 0}
    after = [int(r[0]) for r in rows if int(r[0]) > last_ms]
    if not after:
        return {"confirmed": False, "reason": "API: keine Kerze nach 'last' (unerwartet)", "api_rows": len(rows)}
    second = after[0]
    if second == next_ms:
        return {"confirmed": True, "reason": "API-Kerze direkt vor 'next' — keine Kerzen im Lückenfenster", "api_second": iso(second)}
    return {
        "confirmed": False,
        "reason": f"API liefert Kerze bei {iso(second)} — lokale Reihe hat dort eine Lücke (Fetch-Artefekt?)",
        "api_second": iso(second),
    }


def main() -> int:
    a = np.load(DATA_DIR / "BTCUSDT_1m.npy")
    t = a[:, 0].astype(np.int64)
    diffs = np.diff(t)
    gap_idx = np.where(diffs != ONE_M_MS)[0]

    report = {
        "check": "M1 Lücken-API-Verifikation (Binance Vision)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "series_start": {
            "local_first": iso(int(t[0])),
            "api_check": None,
        },
        "gaps": [],
        "all_confirmed": False,
    }

    # 1) Serienanfang: API-erste-Kerze ab 2017-08-17 00:00 UTC
    day0 = 1502928000000  # 2017-08-17T00:00:00Z
    rows = fetch_klines(day0, limit=3)
    first_api = int(rows[0][0]) if rows else None
    report["series_start"]["api_first"] = iso(first_api) if first_api is not None else None
    report["series_start"]["confirmed"] = (first_api == int(t[0]))
    report["series_start"]["note"] = ("2017-08-17 04:00 UTC = wahrer Beginn von BTCUSDT (API bestätigt)"
                                      if report["series_start"]["confirmed"]
                                      else "WARNUNG: API-Start != lokale erste Kerze")
    time.sleep(PAUSE_S)

    # 2) Jede Lücke
    all_ok = bool(report["series_start"]["confirmed"])
    for i, idx in enumerate(gap_idx, 1):
        last_ms = int(t[idx])
        next_ms = int(t[idx + 1])
        missing = int((next_ms - last_ms) // ONE_M_MS - 1)
        entry = {
            "no": i,
            "from": iso(last_ms),
            "to": iso(next_ms),
            "missing_candles": missing,
        }
        try:
            entry.update(check_gap(last_ms, next_ms))
        except RuntimeError as e:
            entry.update({"confirmed": False, "reason": str(e)})
        entry["ok"] = bool(entry.get("confirmed"))
        all_ok = all_ok and entry["ok"]
        report["gaps"].append(entry)
        mark = "ECHTE LÜCKE ✓" if entry["ok"] else "FEHLER: " + entry.get("reason", "?")
        print(f"#{i:>2} {entry['from']} → {entry['to']}  ({missing:,} Kerzen)  {mark}")
        time.sleep(PAUSE_S)

    report["all_confirmed"] = all_ok
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "m1-gaps-api-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # 3) Rücktrag in m1-verify-report.json + manifest.json
    verify_path = OUT_DIR / "m1-verify-report.json"
    if verify_path.exists():
        rep = json.loads(verify_path.read_text())
        if "tfs" in rep and "1m" in rep["tfs"] and "native" in rep["tfs"]["1m"]:
            rep["tfs"]["1m"]["native"]["gaps_api_confirmed"] = all_ok
            rep["tfs"]["1m"]["native"]["gaps_api_note"] = (
                "Alle Lücken als echte Marktunterbrechungen bei Binance API-verifiziert "
                "(2026-11-11, m1_verify_gaps.py)" if all_ok
                else "Nicht alle Lücken API-verifiziert — siehe out/m1-gaps-api-report.json")
            verify_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    manifest_path = DATA_DIR / "manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        if "files" in man and "1m" in man["files"]:
            man["files"]["1m"]["gaps_api_confirmed"] = all_ok
            man["files"]["1m"]["gaps_note"] = (
                "35 Lücken = echte Binance-Marktunterbrechungen (API-verifiziert 2026-11-11); "
                "Datenstand = vollständig bezogen auf die Quelle" if all_ok
                else "Lücken-API-Prüfung: NICHT vollständig bestätigt — Details out/m1-gaps-api-report.json")
            manifest_path.write_text(json.dumps(man, indent=2, ensure_ascii=False))

    print()
    n_ok = sum(1 for g in report["gaps"] if g["ok"])
    print(f"Ergebnis: {n_ok}/{len(report['gaps'])} Lücken als echte Marktunterbrechungen bestätigt"
          + (" — Datensatz ist bezogen auf die Quelle VOLLSTÄNDIG." if all_ok else " — ACHTUNG, Details im Report."))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
