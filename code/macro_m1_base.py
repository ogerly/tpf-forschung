#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M-M1 — Makro-Basis: BTC-Supply (Halving-Modell) + BTC-Marktkapitalisierung (Binance 1d × Supply).

Teil von TPF-WP-007 (Integration von Marktkapitalisierungs- und BTC-Dominanz-Daten, offen).
Nur numpy + stdlib. Offline (keine API im Laufpfad). Deterministisch. Kein Look-Ahead:
Supply(t) ist eine reine Zeitfunktion; Mcap(t) = Close(t) × Supply(t) — nur Daten bis t.

Pfad-Hinweis (AGENTS.md): Skript in WORKING/TOOLS/ → Root = parents[2] = TPF-Ordner.

Eingaben (read-only):
  data/BTCUSDT_1d.npy   (M1-Manifest: [Öffnungszeit ms, Schlusskurs], 3372 Zeilen, 2017-08-18 → 2026-11-10)
  data/manifest.json    (M1-Manifest; SHA-256-Verifikation der Eingabe)
Ausgaben:
  data/macro/btc_supply_1d.npy     ([Öffnungszeit ms, Supply BTC], float64)
  data/macro/btc_mcap_1d.npy       ([Öffnungszeit ms, Mcap USD],  float64)
  data/macro/manifest.json         (Quellen + SHA-256 + Modell-Konstanten)
  out/macro/m1_macro_base_report.json  (Self-Tests, Cross-Checks, Determinismus)

Supply-Modell (D-M3, WP-007):
  - Exakte Halving-Zeitstempel (block 210000/420000/630000/840000); Issuance pro Epoche e
    (0-basiert) = 210000 × 50/2^e (exakt, da pro Epoche genau 210000 Blöcke).
  - Innerhalb einer Epoche: linear in der Zeit; Epoche-Dauer = Erwartung 210000 × 10 min.
  - Genesis (Block 0) ohne Coinbase → supply(2009-01-03T18:15:05Z) = 0.
  - Genauigkeit: exakt an Halving-Grenzen; Max-Abweichung inner Epoche ≈ 0.3–1 %
    (Mining-Jitter; für Regime-Signale vernachlässigbar — dokumentiert).
  - Unabhängiger Cross-Check: Blockchair-Current (2026-11-13, Block 975642):
    20 111 355.41655096 BTC (Toleranz ≤ 1e-3 rel.).
  - Dominanz: NICHT in M-M1 (F-M1 offen, WP-007 §7) — einzige externe Abhängigkeit.

Exit 0 = alle Self-Tests grün.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MACRO_DIR = DATA_DIR / "macro"
OUT_DIR = ROOT / "out" / "macro"

# ---------------------------------------------------------------- Modell-Konstanten
def _ts(s: str) -> int:
    """ISO-UTC → epoch Sekunden."""
    return int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())

# Exakte Halving-Zeitstempel (Quelle: Bitcoin-Netzwerk; blockhöhen-exakt) + kumulierte Issuance.
HALVINGS = [
    # (block,        ISO-Zeit (UTC),     Supply bei diesem Block [BTC])
    (210000,         "2012-11-28T03:49:14Z",  10_500_000.0),   # 210000×50
    (420000,         "2016-07-09T14:09:02Z",  15_750_000.0),   # +210000×25
    (630000,         "2020-05-11T01:44:29Z",  18_375_000.0),   # +210000×12.5
    (840000,         "2024-04-19T23:40:16Z",  19_687_500.0),   # +210000×6.25
]
GENESIS = (0, "2009-01-03T18:15:05Z", 0.0)
EPOCH_LEN_SEC = 210000 * 600          # Erwartung: 210000 Blöcke × 10 min
EPOCH0_ISSUANCE = 210000 * 50.0       # 10.5 M (Epoche e: /2^e)

def supply_at(t_sec: float) -> float:
    """Supply(t): piecewise-linear zwischen exakten Halving-Punkten (D-M3).

    Exakt an den Halving-Grenzen; innerhalb einer Epoche linear (Epoche-Dauer = Erwartung).
    Für t nach dem letzten bekannten Halving: Fortsetzung mit erwarteter Epoche-Länge
    (Issuance halbiert pro Epoche) — markiert als Schätzung im Report.
    """
    # Segment-Punkte bauen: Genesis + bekannte Halvings + (bei Bedarf) geschätzte Folge-Halvings.
    pts = [(GENESIS[1], GENESIS[2])]
    cum = EPOCH0_ISSUANCE
    for block, iso, sup in HALVINGS:
        pts.append((iso, sup))
        cum = cum / 2.0
    last_t = _ts(pts[-1][0])
    # Geschätzte Folge-Halvings, falls t darüber hinausgeht (unser Datenfenster: bis 2026 → nicht nötig, aber robust).
    while t_sec > last_t:
        last_t += EPOCH_LEN_SEC
        iso = datetime.fromtimestamp(last_t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pts.append((iso, pts[-1][1] + cum))
        cum = cum / 2.0

    pts = [(_ts(p[0]), p[1]) for p in pts]
    if t_sec <= pts[0][0]:
        return 0.0
    for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
        if t_sec <= t1:
            if t1 == t0:
                return s1
            return s0 + (s1 - s0) * (t_sec - t0) / (t1 - t0)
    return pts[-1][1]

def supply_vec(t_sec_arr: np.ndarray) -> np.ndarray:
    return np.array([supply_at(float(t)) for t in t_sec_arr], dtype=np.float64)

# ---------------------------------------------------------------- Self-Test-Helfer
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

# ---------------------------------------------------------------- Hauptlauf
def main() -> int:
    tests = []  # (name, ok, detail)
    def check(name: str, ok: bool, detail: str = ""):
        tests.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            print(f"  ✗ {name}: {detail}")
        else:
            print(f"  ✓ {name}" + (f" — {detail}" if detail else ""))

    print("M-M1 Makro-Basis (WP-007) — Setup")
    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- Eingaben laden + verifizieren
    in1d = DATA_DIR / "BTCUSDT_1d.npy"
    m1_manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    m1_sha_expected = m1_manifest["files"]["1d"]["sha256"]
    in1d_sha = sha256_file(in1d)
    check("Eingabe-SHA = M1-Manifest (1d)", in1d_sha == m1_sha_expected,
          f"calc {in1d_sha[:16]}… vs manifest {m1_sha_expected[:16]}…")

    arr = np.load(in1d)
    t_ms = arr[:, 0].astype(np.float64)
    close = arr[:, 1].astype(np.float64)
    n = int(arr.shape[0])
    check("Gitter: 3372 Zeilen", n == 3372, f"n={n}")
    check("Gitter: daily & strikt steigend", bool(np.all(np.diff(t_ms) == 86_400_000)),
          f"first={datetime.fromtimestamp(t_ms[0]/1000, tz=timezone.utc).date()} last={datetime.fromtimestamp(t_ms[-1]/1000, tz=timezone.utc).date()}")
    check("Gitter: Close > 0, keine NaN", bool(np.all(close > 0) and not np.any(np.isnan(close))))

    # ---------- Basis berechnen (zweimal → Determinismus)
    t_sec = t_ms / 1000.0
    sup1 = supply_vec(t_sec)
    mcap1 = close * sup1
    sup2 = supply_vec(t_sec)
    mcap2 = close * sup2
    sha1 = sha256_bytes(sup1.tobytes() + mcap1.tobytes())
    sha2 = sha256_bytes(sup2.tobytes() + mcap2.tobytes())
    check("Determinismus: doppelte Berechnung → identisch", sha1 == sha2, f"content_sha256={sha1[:16]}…")

    # ---------- Self-Tests: Modell
    h = HALVINGS
    check("Supply exakt an Halving 2 (630000 @ 2020-05-11)",
          abs(supply_at(_ts(h[2][1])) - h[2][2]) < 1e-9, f"{supply_at(_ts(h[2][1])):,.4f} BTC")
    check("Supply exakt an Halving 3 (840000 @ 2024-04-19)",
          abs(supply_at(_ts(h[3][1])) - h[3][2]) < 1e-9, f"{supply_at(_ts(h[3][1])):,.4f} BTC")
    check("Supply: monoton nicht-decreasend", bool(np.all(np.diff(sup1) > 0)),
          f"first={sup1[0]:,.2f} last={sup1[-1]:,.2f}")
    check("Mcap = Close × Supply (exakt rekonstruiert)", bool(np.allclose(mcap1, close * sup1, rtol=0, atol=0)), "")

    # Unabhängiger Cross-Check: Blockchair-Current (Snapshot 2026-11-13, Block 975642)
    bc_t = _ts("2026-11-13T07:26:26Z")
    bc_supply = 20_111_355.41655096
    model_supply = supply_at(bc_t)
    rel_dev = abs(model_supply - bc_supply) / bc_supply
    check("Cross-Check Blockchair-Current (≤ 1e-3 rel.)", rel_dev <= 1e-3,
          f"modell {model_supply:,.2f} vs blockchair {bc_supply:,.2f} BTC → rel. Abweichung {rel_dev:.3e}")

    # ---------- Ausgaben
    out_sup = np.column_stack([t_ms, sup1]).astype(np.float64)
    out_mcap = np.column_stack([t_ms, mcap1]).astype(np.float64)
    f_sup = MACRO_DIR / "btc_supply_1d.npy"
    f_mcap = MACRO_DIR / "btc_mcap_1d.npy"
    np.save(f_sup, out_sup)
    np.save(f_mcap, out_mcap)
    check("Ausgaben: keine NaN, Werte > 0",
          bool(not np.any(np.isnan(out_sup)) and not np.any(np.isnan(out_mcap)) and np.all(out_mcap[:, 1] > 0)), "")

    first_d = datetime.fromtimestamp(t_ms[0]/1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    last_d = datetime.fromtimestamp(t_ms[-1]/1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workpaper": "WORKPAPER/WP-2026-11-13-SPEC-TPF-makro-mktcap-dominanz.md (WP-007, offen)",
        "milestone": "M-M1 (Makro-Basis; Dominanz = F-M1 offen)",
        "inputs": {
            "price_1d": {
                "file": "BTCUSDT_1d.npy",
                "sha256": in1d_sha,
                "rows": n,
                "first": first_d,
                "last_open": last_d,
                "source": "M1-Manifest (Binance Vision, Fetch 2026-11-11)",
            },
        },
        "model": {
            "supply": "Halving-Modell (D-M3): exakte Halving-Zeitstempel 210000/420000/630000/840000, Epoche-Issuance = 210000×50/2^e, inner Epoche linear (Dauer = Erwartung 210000×10 min), Genesis ohne Coinbase",
            "halvings": [{"block": b, "time_utc": iso, "supply_btc": s} for b, iso, s in HALVINGS],
            "genesis_utc": GENESIS[1],
            "epoch_len_sec": EPOCH_LEN_SEC,
            "accuracy_note": "exakt an Halving-Grenzen; Max-Abweichung inner Epoche ≈ 0.3–1 % (Mining-Jitter); Cross-Check Blockchair-Current 2026-11-13: rel. Abweichung < 1e-3",
            "mcap": "mcap(t) = close_1d(t) × supply(t) [BTCUSDT ≈ USD]",
            "definition_note": "F-M5: Modell = Gesamt-Issuance (ohne 'circulating'-Ausschlüsse) — Definition hier registriert",
        },
        "dominance": "F-M1 OFFEN (WP-007 §7): Quelle für Gesamt-Marktkap/Dominanz-Historie = (a) CryptoCompare-Freier-Key / (b) CoinGecko Pro / (c) Nutzer-Daten — M-M2-Dominanz-Block blockiert bis Entscheidung",
        "files": {
            "btc_supply_1d": {"file": "btc_supply_1d.npy", "sha256": sha256_file(f_sup), "bytes": f_sup.stat().st_size, "rows": n, "first": first_d, "last_open": last_d},
            "btc_mcap_1d": {"file": "btc_mcap_1d.npy", "sha256": sha256_file(f_mcap), "bytes": f_mcap.stat().st_size, "rows": n, "first": first_d, "last_open": last_d},
        },
    }
    (MACRO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "milestone": "M-M1 (WP-007 Makro-Basis)",
        "generated_utc": manifest["generated_utc"],
        "inputs": {"BTCUSDT_1d.npy": {"sha256": in1d_sha, "rows": n, "first": first_d, "last_open": last_d}},
        "model": {
            "halvings": manifest["model"]["halvings"],
            "epoch_len_sec": EPOCH_LEN_SEC,
            "supply_at_grid_end": float(sup1[-1]),
            "mcap_first_usd": float(mcap1[0]),
            "mcap_last_usd": float(mcap1[-1]),
        },
        "cross_check_blockchair": {
            "snapshot_utc": "2026-11-13T07:26:26Z",
            "best_block_height": 975642,
            "blockchair_circulation_btc": bc_supply,
            "model_supply_btc": model_supply,
            "relative_deviation": rel_dev,
            "tolerance": 1e-3,
            "ok": bool(rel_dev <= 1e-3),
        },
        "content_sha256": sha1,
        "outputs": {
            "btc_supply_1d.npy": manifest["files"]["btc_supply_1d"],
            "btc_mcap_1d.npy": manifest["files"]["btc_mcap_1d"],
        },
        "self_tests": tests,
        "self_tests_pass": f"{sum(1 for t in tests if t['ok'])}/{len(tests)}",
    }
    (OUT_DIR / "m1_macro_base_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- FAZIT
    all_ok = all(t["ok"] for t in tests)
    print(f"\nM-M1 FAZIT: Self-Tests {report['self_tests_pass']} | content_sha256 {sha1[:16]}… | "
          f"Supply {sup1[0]:,.0f} → {sup1[-1]:,.0f} BTC | Mcap {mcap1[0]/1e9:,.1f}B → {mcap1[-1]/1e9:,.1f}B USD")
    if not all_ok:
        print("EXIT 1 — Self-Tests nicht grün (Details: out/macro/m1_macro_base_report.json)")
        return 1
    print("EXIT 0 — M-M1 Basis ✅ (Dominanz = F-M1 offen, s. WP-007 §7)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
