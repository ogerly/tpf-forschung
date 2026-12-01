#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_scene_s1.py — Daten-Feld für Journal-Szene S1 „Der Flug durch den Zustandsraum"
(WP-035 §1.1, WH-004 D-J2 Belegt-Pflicht).

Was: BTC 2017→heute als 3D-Trajektorie — je Punkt ein 12h-Zustand:
     t · Kurs · MA200-Abstand (kausal: letzter bekannter 1d-SMA200 ≤ t)
     Farbe = Bein-Richtung (D-53, zigzag_confirm 12h, k3×σ_sel = 0,071839) · Pivots = Knoten.
Quelle (Beleg): data/BTCUSDT_12h.npy + data/BTCUSDT_1d.npy (M1-Quellen) ·
     zigzag/σ_sel = phase_d_modeling (kanonisch) · ≤ 2.000 Punkte (hart gesampelt).

OUT: WORKING/TOOLS/hf/space_tagebuch/scene_s1.json  (wird von build_journal_html.py eingebettet)
Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/site/build_scene_s1.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TPF = HERE.parents[2]
sys.path.insert(0, str(TPF / "WORKING" / "TOOLS"))
sys.path.insert(0, str(TPF / "WORKING" / "TOOLS" / "phase_d"))

import phase_d_modeling as pdm  # noqa: E402

OUT = HERE.parent / "hf" / "space_tagebuch" / "scene_s1.json"
MAX_POINTS = 2_000
DAY_MS = 86_400_000
SMA_N = 200


def sha8(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def main() -> int:
    # 1) Kanonische 12h-Serie (M1-Quelle, identisch zu Market/Explorer)
    T12, C12 = pdm.load_scale("12h")
    T12 = T12.astype(np.int64)
    C12 = C12.astype(np.float64)
    dt12 = pdm.DT_MS["12h"]
    tt12 = T12 + dt12                                  # Wissenszeit je 12h-Close

    # 2) 1d-Closes (M1-Quelle) + SMA200
    d1 = np.load(TPF / "data" / "BTCUSDT_1d.npy")
    T1d, C1d = d1[:, 0].astype(np.int64), d1[:, 1].astype(np.float64)
    dt1d = pdm.DT_MS["1d"]
    sma200 = np.full(len(C1d), np.nan)
    cs = np.cumsum(np.insert(C1d, 0, 0.0))
    sma200[SMA_N - 1:] = (cs[SMA_N:] - cs[:-SMA_N]) / SMA_N
    tt1d = T1d + dt1d

    # 3) Kausaler MA200-Abstand je 12h-Punkt: letzter bekannter 1d-SMA200 ≤ t
    j = np.searchsorted(tt1d, tt12, side="right") - 1
    dist = np.full(len(T12), np.nan)
    ok = j >= 0
    dist[ok] = (C12[ok] / sma200[np.maximum(j, 0)][ok] - 1.0) * 100.0

    # 4) Bein-Richtung D-53 (kausal: Bestätigungszeit)
    frac_k3 = 3.0 * pdm.sigma_sel_of("12h")
    tp_i, tp_d, tp_c = pdm.zigzag_confirm(C12, frac_k3)
    confirm_t = (T12[tp_c] + dt12).astype(np.int64)
    k = np.searchsorted(confirm_t, tt12, side="right") - 1
    bein = np.full(len(T12), 0, dtype=np.int8)         # 0 = noch keine bestätigte Richtung
    m = k >= 0
    bein[m] = np.where(tp_d[np.maximum(k, 0)][m] == -1, 1, -1).astype(np.int8)

    # 5) Hart gesampelte Punkte (≤ MAX_POINTS), nur vollständige Zustände
    valid = np.isfinite(dist) & (bein != 0)
    idx_all = np.where(valid)[0]
    stride = max(1, int(np.ceil(len(idx_all) / MAX_POINTS)))
    idx = idx_all[::stride]

    # 6) Pivots (bestätigte Hochs/Tiefs — die „Boden"-Knoten der Erzählung)
    #    Zeitachse = WISSENSZEIT (T12 + dt12): Preis C12 ist genau dann bekannt (D-4).
    pv_t = (T12[tp_i] + dt12).astype(np.int64)
    pv_p = np.round(C12[tp_i], 0).astype(np.int64)

    pts = [[int(tt12[i]), round(float(C12[i]), 1), round(float(dist[i]), 1),
            int(bein[i])] for i in idx]
    data = {
        "meta": {
            "version": "scene-s1-v1",
            "scene": "Der Flug durch den Zustandsraum",
            "achsen": {"x": "Zeit (Epochenzeit ms, 12h-Wissenszeit)",
                       "y": "Kurs USDT (log10)",
                       "z": "MA200-Abstand % (kausal: letzter bekannter 1d-SMA200 ≤ t)"},
            "farbe": {"1": "Bein aufwärts (D-53)", "-1": "Bein abwärts (D-53)", "0": "—"},
            "beleg": {
                "12h_source": f"data/BTCUSDT_12h.npy (SHA {sha8(TPF / 'data' / 'BTCUSDT_12h.npy')}…)",
                "1d_source": f"data/BTCUSDT_1d.npy (SHA {sha8(TPF / 'data' / 'BTCUSDT_1d.npy')}…)",
                "sigma_sel_12h": round(float(pdm.sigma_sel_of("12h")), 6),
                "frac_k3": round(float(frac_k3), 6),
                "sma_n": SMA_N,
                "i7": "deskriptiv, in-sample-gelabelt; OOS-Schonfenster 2025–26 unberührt (kein Claim)"},
            "bars_12h": int(len(T12)),
            "points": int(len(pts)),
            "stride": int(stride),
            "pivots": int(len(pv_t)),
            "fenster": [str(T12[0]), str(T12[-1])],
        },
        "points": pts,
        "pivots": [[int(a), int(b)] for a, b in zip(pv_t, pv_p)],
    }

    # ---- Selbsttests ----
    ok = True

    def st(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)

    print("=== build_scene_s1 SELFTEST ===", flush=True)
    st("t1_punkt_budget", 0 < len(pts) <= MAX_POINTS, f"({len(pts)} ≤ {MAX_POINTS}, stride {stride})")
    st("t2_kausal_dist", bool(np.isfinite(dist[idx]).all()) and j[idx].max() < len(tt1d))
    st("t3_preis_positiv", all(p[1] > 0 for p in pts))
    st("t4_bein_nur_±1", set(p[3] for p in pts) <= {1, -1},
       f"(aufwärts {sum(1 for p in pts if p[3] == 1)} · abwärts {sum(1 for p in pts if p[3] == -1)})")
    st("t5_pivots_im_fenster", bool(pv_t.min() >= tt12[0] and pv_t.max() <= tt12[-1]),
       f"({len(pv_t)} Pivots)")
    st("t6_zeit_monoton", all(pts[i][0] < pts[i + 1][0] for i in range(len(pts) - 1)))
    # Kausalitäts-Stichprobe: kein Punkt kennt eine SMA200-Zeile, deren Wissenszeit > Punktzeit liegt
    jchk = np.searchsorted(tt1d, np.array([p[0] for p in pts]), side="right") - 1
    st("t7_dist_kausal_stichprobe", bool((jchk >= 0).all()) and bool(np.isfinite(sma200[jchk]).all()))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size = OUT.stat().st_size
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} === JSON {size:,} B → {OUT}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
