#!/usr/bin/env python3
"""M1 — Datenbasis-Verifikation (TPF/WH-001 §5, Meilenstein M1).

Prüft die übernommenen patternlab-Kerzen in `data/` (BTCUSDT, 9 Intervalle):

1. **Dateiformat je TF:** [Öffnungszeit ms, Schlusskurs], sortiert, auf
   Intervall-Grenzen ausgerichtet, keine Duplikate, Lücken gezählt.
2. **Synthese höherer TFs aus 1m** (WH-001 D-8): nur abgeschlossene Kerzen,
   absolute Zeitstempel-Synchronisation. Abgeschlossener 1m-Schluss = t_last + 60 s.
3. **Cross-Check Synthese vs. nativ geladene Datei:** im gemeinsamen Zeitbereich
   muss die Schlusskurve exakt übereinstimmen (gleiche Kerzen, gleicher Close).
   Nativ-Dateien dürfen *später* enden (Fetch-Zeitpunkte 07:16→07:35 UTC
   unterschiedlich) — wird gemeldet, ist kein Fehler.
4. **Erfassung:** `out/m1-verify-report.json` + `data/manifest.json`
   (SHA-256, Zeilen, Zeitraum, Provenienz).

Exit-Code: 0 = alle Checks OK, 1 = mindestens ein Check fehlgeschlagen.

Pfad-Hinweis (AGENTS.md): Skript liegt in WORKING/TOOLS/ →
Projekt-Root = parents[2] (verifiziert: zeigt auf den TPF-Ordner, nicht auf AGENT-MEMORY).

Nur Standardbibliothek + numpy. Keine Netzwerke, keine Cloud (Invariante I-2).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

# Projekt-Root = Tiefpassfilter-verschiedener-Ordnung/ (Skript: WORKING/TOOLS/)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"

INTERVALS_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}
ORDER = ["1m", "5m", "15m", "30m", "1h", "4h", "6h", "12h", "1d"]

ONE_M_MS = 60_000


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def load_tf(tf: str) -> np.ndarray:
    path = DATA_DIR / f"BTCUSDT_{tf}.npy"
    a = np.load(path)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"{path}: erwartet 2 Spalten [Zeit ms, Close], hat {a.shape}")
    return a.astype(np.float64, copy=False)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_native(tf: str, t: np.ndarray, c: np.ndarray) -> dict:
    iv = INTERVALS_MS[tf]
    n = int(t.size)
    problems: list[str] = []
    if n == 0:
        return {"rows": 0, "ok": False, "problems": ["leer"]}
    diffs = np.diff(t)
    dups = int(np.sum(diffs == 0))
    gap_mask = diffs != iv
    gaps = int(np.sum(gap_mask))
    max_gap_ms = int(diffs[gap_mask].max()) if gaps else 0
    aligned = bool(np.all(t % iv == 0))
    finite = bool(np.all(np.isfinite(c)) and np.all(c > 0))
    if dups:
        problems.append(f"{dups} Duplikate")
    if not aligned:
        problems.append("nicht auf Intervall-Grenzen ausgerichtet")
    if not finite:
        problems.append("nicht-finite oder nicht-positive Close-Werte")
    gap_detail = []
    if gaps:
        for idx in np.where(gap_mask)[0][:50]:
            gap_detail.append({
                "from": iso(int(t[idx])),
                "to": iso(int(t[idx + 1])),
                "missing_candles": int((t[idx + 1] - t[idx]) // iv - 1),
            })
    return {
        "rows": n,
        "first": iso(int(t[0])),
        "last_open": iso(int(t[-1])),
        "duplicates": dups,
        "gaps": gaps,
        "max_gap_ms": max_gap_ms,
        "gaps_detail": gap_detail,
        "gaps_api_confirmed": None,  # wird von m1_verify_gaps.py gesetzt (True = echte Marktunterbrechung)
        "aligned": aligned,
        "monotonic_strict": bool(dups == 0 and gaps == 0),
        "close_finite_positive": finite,
        "ok": not problems,
        "problems": problems,
    }


def synthesize_from_1m(t1: np.ndarray, c1: np.ndarray, iv: int) -> tuple[np.ndarray, np.ndarray]:
    """Höhere TF aus 1m synthetisieren (nur abgeschlossene Kerzen).

    Kerze mit Open T (T ≡ 0 mod iv) ist abgeschlossen, wenn
    T + iv <= t_last_1m + 60 s. Close = letzter 1m-Close in [T, T+iv).
    """
    last_completed_1m = int(t1[-1]) + ONE_M_MS
    bucket_starts = (t1 // iv) * iv
    uniq, idx_first = np.unique(bucket_starts, return_index=True)
    idx_last = np.searchsorted(t1, uniq + iv, side="left") - 1
    valid = (uniq + iv) <= last_completed_1m
    valid &= idx_last >= idx_first
    return uniq[valid].astype(np.float64), c1[idx_last[valid]].astype(np.float64)


def crosscheck(T_s: np.ndarray, C_s: np.ndarray,
               T_n: np.ndarray, C_n: np.ndarray) -> dict:
    """Synthese vs. nativ: im gemeinsamen Zeitbereich exakter Close-Match erwartet."""
    pos = np.searchsorted(T_n, T_s, side="left")
    in_native = (pos < T_n.size) & (T_n[np.minimum(pos, T_n.size - 1)] == T_s)
    common_idx_s = np.where(in_native)[0]
    common_idx_n = pos[common_idx_s]
    n_common = int(common_idx_s.size)
    mismatch = C_s[common_idx_s] != C_n[common_idx_n]
    n_mismatch = int(np.sum(mismatch))
    synth_only = int(T_s.size - n_common)
    native_only = int(T_n.size - n_common)
    first_mm = []
    if n_mismatch:
        for i in np.where(mismatch)[0][:5]:
            j = common_idx_s[i]
            first_mm.append({
                "time": iso(int(T_s[j])),
                "synthetic_close": float(C_s[j]),
                "native_close": float(C_n[common_idx_n[i]]),
            })
    return {
        "synthetic_rows": int(T_s.size),
        "native_rows": int(T_n.size),
        "common": n_common,
        "close_mismatches": n_mismatch,
        "synthetic_only": synth_only,
        "native_only": native_only,
        "synthetic_last": iso(int(T_s[-1])) if T_s.size else None,
        "native_last": iso(int(T_n[-1])) if T_n.size else None,
        "first_mismatches": first_mm,
        "ok": n_mismatch == 0,
    }


def main() -> int:
    if not DATA_DIR.is_dir():
        print(f"FEHLER: Datenverzeichnis nicht gefunden: {DATA_DIR}")
        return 1
    for tf in ORDER:
        p = DATA_DIR / f"BTCUSDT_{tf}.npy"
        if not p.exists():
            print(f"FEHLER: fehlt: {p}")
            return 1

    t1, c1 = load_tf("1m")[:, 0], load_tf("1m")[:, 1]
    report = {
        "milestone": "M1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_dir": str(DATA_DIR),
        "source": "btc-patternlab/data/*.npy (copied into TPF 2026-11-11, cp -p)",
        "symbol": "BTCUSDT",
        "convention": "[Öffnungszeit ms, Schlusskurs], nur abgeschlossene Kerzen",
        "canonical": "1m-synthesierte Reihe (WH-001 D-8: Höheres aus 1m, synchrone Zeitstempel)",
        "tfs": {},
    }
    manifest = {
        "symbol": "BTCUSDT",
        "generated_utc": report["generated_utc"],
        "source": "btc-patternlab/data (Fetch 2026-11-11, Binance Vision; npy = [Öffnungszeit ms, Schlusskurs], abgeschlossene Kerzen)",
        "note": "Kanoniche Reihe für M2 = aus 1m synthetisiert (synchrone Zeitstempel); nativ geladene Dateien = Cross-Check-Referenz.",
        "files": {},
    }

    all_ok = True
    for tf in ORDER:
        t, c = load_tf(tf)[:, 0], load_tf(tf)[:, 1]
        entry = {"native": check_native(tf, t, c)}
        if tf != "1m":
            Ts, Cs = synthesize_from_1m(t1, c1, INTERVALS_MS[tf])
            entry["synthetic_from_1m"] = {
                "rows": int(Ts.size),
                "first": iso(int(Ts[0])) if Ts.size else None,
                "last": iso(int(Ts[-1])) if Ts.size else None,
            }
            entry["crosscheck"] = crosscheck(Ts, Cs, t, c)
            entry["ok"] = entry["native"]["ok"] and entry["crosscheck"]["ok"]
        else:
            entry["ok"] = entry["native"]["ok"]
        entry["problems"] = (entry["native"].get("problems", [])
                             + (entry["crosscheck"].get("problems", []) if tf != "1m" else [])
                             + (["Close-Mismatch im Cross-Check"] if tf != "1m" and not entry["crosscheck"]["ok"] else []))
        if not entry["ok"]:
            all_ok = False
        report["tfs"][tf] = entry

        f = DATA_DIR / f"BTCUSDT_{tf}.npy"
        st = f.stat()
        manifest["files"][tf] = {
            "file": f"BTCUSDT_{tf}.npy",
            "sha256": sha256(f),
            "bytes": st.st_size,
            "rows": entry["native"]["rows"],
            "first": entry["native"]["first"],
            "last_open": entry["native"]["last_open"],
            "role": "basis" if tf == "1m" else "cross-check (kanonisch = 1m-synthese)",
        }

    report["overall_ok"] = all_ok
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "m1-verify-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    # Konsolen-Zusammenfassung
    print(f"{'TF':<5} {'Zeilen':>10} {'von':<20} {'bis (open)':<20} {'Lücken':>6} {'Synthese':>10} {'Match':>6}  Status")
    for tf in ORDER:
        e = report["tfs"][tf]
        n = e["native"]
        syn = e.get("synthetic_from_1m", {}).get("rows", "—")
        cc = e.get("crosscheck")
        match = f"{cc['common'] - cc['close_mismatches']}/{cc['common']}" if cc else "—"
        note = "" if n["gaps"] == 0 else f"  [{n['gaps']} Lücken — API-Prüfung: m1_verify_gaps.py]"
        print(f"{tf:<5} {n['rows']:>10,} {n['first']:<20} {n['last_open']:<20} {n['gaps']:>6} {str(syn):>10} {match:>6}  {'OK' if e['ok'] else 'FEHLER: ' + '; '.join(e['problems'])}{note}")
    print()
    print(f"Gesamt: {'OK — Format + Cross-Check bestanden (Lücken: separate API-Prüfung)' if all_ok else 'FEHLER — Details im Report'}")
    print(f"Report:   {OUT_DIR / 'm1-verify-report.json'}")
    print(f"Manifest: {DATA_DIR / 'manifest.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
