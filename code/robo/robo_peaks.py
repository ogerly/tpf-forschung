#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_peaks.py — Peak-Treffer-Quantifizierung für den Robo-Trader-Wettkampf (WP-026 §6e, Runde 4).

FRAGE (Nutzer, 2026-11-25): Haben die Robots die großen Spitzen getroffen — 2017/18, Nov-2021,
Ende-2025/Anfang-2026 — und wer handelt überhaupt nach 2023?

DEFINITION (für diesen Report, registriert §6e): „Treffer" = SELL-Event mit |Δ Tage| ≤ 14 zum
1d-Close-Peak UND Verkaufspreis ≥ 90 % des Peak-Closes. Peacks = Max des 1d-Closes im jeweiligen
Zeitfenster (2017-12→2018-01 · 2021-10→12 · 2025-10→2026-02). Die Peaks sind BEWERTUNGS-Maßstab
(Nutzer-Endpunkte), NICHT Regel-Input — ein v2-Design „verkaufe bei bekannten Peaks" wäre
In-Sample-Konstruktion (P-Hacking-Warnung, WP-026 §6e).

IN : out/robo/decisions/*.jsonl + Market (1d-Resample) — OUT: out/robo/peak_treffer_v1.json
STATUS: Labor-Experiment (I-7) — kein Handelssignal-Beleg.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

HIT_D, HIT_P = 14, 0.90
PEAKS = [("2017/18", "2017-12-01", "2018-01-31"), ("2021", "2021-10-01", "2021-12-31"),
         ("2025/26", "2025-10-01", "2026-02-28")]

def fmt_utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

def main() -> None:
    from robo_sim import Market
    import phase_d_modeling as pdm
    mk = Market()
    T, C = mk.T1d, mk.C1d
    peaks = []
    for name, lo, hi in PEAKS:
        t_lo = int(np.datetime64(lo + "T00:00:00").astype("datetime64[ms]").astype(np.int64))
        t_hi = int(np.datetime64(hi + "T00:00:00").astype("datetime64[ms]").astype(np.int64))
        m = (T >= t_lo) & (T <= t_hi)
        i = np.where(m)[0][int(np.argmax(C[m]))]
        peaks.append({"name": name, "t": int(T[i]), "price": float(C[i]),
                      "reachable": bool(T[i] >= mk.t0)})

    robots = ["G1-H", "G1-M", "G1-0", "G2-H", "G2-M", "G2-0", "G3-H", "G3-M", "G3-0",
              "Z1-H", "Z1-M", "Z1-0", "Z2-H", "Z2-M", "Z2-0", "Z3-H", "Z3-M", "Z3-0",
              "R-B&H", "R-DCA", "R-Zufall"]
    out = {"definition": {"hit_days": HIT_D, "hit_price_share": HIT_P,
                          "note": "Peaks = Bewertung-Maßstab, nicht Regel-Input (I-7)"},
           "peaks": peaks, "robots": {}}
    t2024 = int(np.datetime64("2024-01-01T00:00:00").astype("datetime64[ms]").astype(np.int64))
    for r in robots:
        path = os.path.join(TPF_ROOT, "out", "robo", "decisions", f"{r}.jsonl")
        if not os.path.exists(path):
            continue
        ev = [json.loads(l) for l in open(path, encoding="utf-8")]
        sells = [e for e in ev if e["kind"] == "SELL"]
        row = {"n_sells": len(sells),
               "trades_after_2024": sum(1 for e in ev if e["kind"] in ("BUY", "SELL") and e["t"] >= t2024),
               "peaks": {}}
        for p in peaks:
            if not sells:
                row["peaks"][p["name"]] = {"hit": None}
                continue
            best = min(sells, key=lambda e: abs(e["t"] - p["t"]))
            dd = abs(best["t"] - p["t"]) / 86_400_000.0
            dp = best["p_exec"] / p["price"]
            row["peaks"][p["name"]] = {"hit": bool(dd <= HIT_D and dp >= HIT_P and p["reachable"]),
                                       "nearest_sell_utc": fmt_utc(best["t"]),
                                       "days_off": round(dd, 1), "price_share_of_peak": round(dp, 3),
                                       "note": "unerreichbar (vor Fensterstart)" if not p["reachable"] else None}
        if r == "R-DCA":
            buys = [e for e in ev if e["kind"] == "BUY"]
            row["n_buys"] = len(buys)
            row["last_buy_utc"] = fmt_utc(max(e["t"] for e in buys)) if buys else None
        out["robots"][r] = row
    dst = os.path.join(TPF_ROOT, "out", "robo", "peak_treffer_v1.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[peaks] {dst}")
    for p in peaks:
        print(f"  Peak {p['name']}: {fmt_utc(p['t'])} @ {p['price']:.0f} · im Fenster: {p['reachable']}")
    hits = {r: {k: v["hit"] for k, v in row["peaks"].items()} for r, row in out["robots"].items()}
    print("  Treffer:", {r: h for r, h in hits.items() if any(h.values())})

if __name__ == "__main__":
    main()
