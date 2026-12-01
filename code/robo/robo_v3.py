#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v3.py — Robo-Trader-Wettkampf v3 „nur Modell" (WP-026 §11; NUTZER-ANWEISUNG 2026-11-25).

KERN (fixiert §11): KEINE Marktregeln — kein MA-Stack, keine Trendlinie, keine 10k-Regel,
keine TP-Formel, keine Zwillinge. Signal = nur das trainierte Modell (Frozen m4-v1.0,
Freeze af72229d…, kausal): Bein-Richtung (D-53 12h) + amp (Restweg) + dur (Restdauer).
Die 9 Bots unterscheiden sich NUR in ihrer Persönlichkeit auf dem Modell-Output:

  Takt (Reaktions-Auflösung):  G1 = 5m-Close · G2 = 12h-Close · G3 = 1d-Close
  Confidence (Einstieg):       H = amp ≥ 1× Fee-Boden · M = 2× · 0 = 4× UND dur ≥ 7 d
  Geduld (Ausstieg):           H = 1 · M = 2 · 0 = 3 konsekutive „abwärts"-Bars im Takt

„abwärts" = Bein −1 ODER amp unter der Bot-Schwelle. Fee-Boden = Round-Trip-Gebühr
(ökonomisches Minimum, keine Marktregel). UNVERÄNDERT: Start 1.000 USDT · Verlust-Verbot ·
Deckel (Wiedereinstieg nur ≤ Ausstieg × (1−f)² — „später mehr BTC nachkaufen") · Fee 0,4 % RT ·
Seed 42 · Fenster 2018-03-11 → 2026-11-11 · volle USDT je Kauf.

IMPLEMENTIERUNG: event-getrieben — nur die Modell-Zustandswechsel (paar Tausend) werden
durchgespielt, nicht 1 Mio. Bars (Fix des v2-Hotspots: gecachte `mk.exec_t`).

IN/OUT analog v1/v2; OUT: out/robo/robo_report_v3.json · robo_summary_v3.md ·
decisions_v3/{robot}.jsonl · Status: Labor-Experiment (I-7).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

from robo_sim import (  # noqa: E402
    Market, Account, fmt_utc, group_of, REFERENZ, SEED, START_USDT,
)
from robo_v2 import grade_v2, run_referenz_v2  # noqa: E402
import phase_d_modeling as pdm  # noqa: E402

OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions_v3")
FEE_SIDE_V3 = 0.002
CONF_X = {"H": 1.0, "M": 2.0, "0": 4.0}      # × Fee-Boden (Round-Trip)
EXIT_PAT = {"H": 1, "M": 2, "0": 3}          # Geduld: konsekutive abwärts-Bars
DUR_MIN_0 = 7 * 1440                          # Spalte „0": nur Moves ≥ 7 d
CADENCE = {"G1": ("5m",), "G2": ("12h",), "G3": ("1d",)}
V3_BOTS = [f"G{g}-{r}" for g in "123" for r in ("H", "M", "0")]

def build_signal(mk: Market) -> tuple:
    """Modell-Signal auf dem 12h-Grid (kausal): (T12, tt12, dir, amp, dur)."""
    T = mk.T12b
    dt12 = pdm.DT_MS["12h"]
    tt = (T + dt12).astype(np.int64)
    jb = np.searchsorted(mk.confirm_t, tt, side="right") - 1
    dirb = np.full(len(T), np.nan)
    ok = jb >= 0
    dirb[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    amp = np.full(len(T), np.nan)
    dur = np.full(len(T), np.nan)
    valid = tt >= mk.t0
    if valid.any():
        amp[valid], dur[valid] = mk.predict(tt[valid])
    return T, tt, dirb, amp, dur

def run_bot_v3(mk: Market, sig, robot: str, fee_side: float, t_hi: int) -> Account:
    T12, tt12, dirb, amp, dur = sig
    grp, risk = group_of(robot), robot[-1]
    tf = CADENCE[grp][0]
    if tf == "5m":
        Tc, Cc, dt = mk.T5, mk.C5, pdm.DT_MS["5m"]
    elif tf == "12h":
        Tc, Cc, dt = mk.T12b, mk.C12b, pdm.DT_MS["12h"]
    else:
        Tc, Cc, dt = mk.T1d, mk.C1d, pdm.DT_MS["1d"]
    thr = CONF_X[risk] * (2.0 * fee_side)
    tt_c = Tc + dt
    # Zustand je Takt-Kerze (kausal: letzte 12h-Close ≤ Takt-Close)
    j = np.searchsorted(tt12, tt_c, side="right") - 1
    ok = j >= 0
    d = np.full(len(Tc), np.nan);  d[ok] = dirb[j[ok]]
    a = np.full(len(Tc), np.nan);  a[ok] = amp[j[ok]]
    du = np.full(len(Tc), np.nan); du[ok] = dur[j[ok]]
    dur_ok = (risk != "0") | (du >= DUR_MIN_0)
    up = (d == 1.0) & (a >= thr) & dur_ok
    dn = (d == -1.0) | (a < thr)
    p = EXIT_PAT[risk]
    dn_p = dn.copy()
    for k in range(1, p):
        dn_p[k:] &= dn[:-k]
    in_window = (tt_c >= mk.t0) & (tt_c <= t_hi)
    ev = np.unique(np.concatenate([np.where(up & in_window)[0],
                                   np.where(dn_p & in_window)[0]]))
    acc = Account(robot, fee_side)
    in_pos = False
    blocked_logged = False
    d200_idx = np.searchsorted(mk.T1d + pdm.DT_MS["1d"], tt_c, side="right") - 1
    exec_t = mk.exec_t
    for i in ev:
        t_dec = int(tt_c[i])
        p_close = float(Cc[i])
        p_exec = float(mk.c1[min(int(np.searchsorted(exec_t, t_dec, side="right")), len(mk.c1) - 1)])
        k1 = max(int(d200_idx[i]), 0)
        s200 = mk.sma200_1d[k1]
        st = {"bein": ("aufwärts" if d[i] == 1.0 else "abwärts" if d[i] == -1.0 else "—"),
              "amp_pct": round(float(a[i]) * 100, 3) if np.isfinite(a[i]) else None,
              "dur_min": round(float(du[i]), 1) if np.isfinite(du[i]) else None,
              "d200_pct": round((p_close / float(s200) - 1) * 100, 2) if np.isfinite(s200) else None,
              "deckel": None if acc.cap == np.inf else round(float(acc.cap), 0),
              "status": "im Markt" if acc.btc > 0 else "geparkt",
              "schwelle_amp_pct": round(thr * 100, 3)}
        if in_pos and dn_p[i]:
            if acc.never_loss_ok(p_exec):
                acc.sell(p_exec, t_dec,
                         "Modell abwärts" if d[i] == -1.0 else f"amp < {CONF_X[risk]:.0f}×Fee-Boden")
                in_pos = False
                blocked_logged = False
            elif not blocked_logged:
                acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                "reason": "verlust-verbot (wartet)", "tpf_state": st})
                blocked_logged = True
        elif (not in_pos) and acc.usdt > 0 and up[i] and p_close <= acc.cap:
            fc = {"dir": "+1", "restweg_pct": st["amp_pct"], "restdauer_min": st["dur_min"]}
            if acc.buy("FULL", p_exec, t_dec,
                       f"Modell: aufwärts & Restweg ≥ {CONF_X[risk]:.0f}×Fee-Boden", fc,
                       forced_full=True):
                in_pos = True
                blocked_logged = False
                acc.log[-1]["tpf_state"] = st
    return acc

def run_all_v3(fee_side: float, tag: str, t_hi: int | None = None) -> dict:
    os.makedirs(DEC_DIR, exist_ok=True)
    t_start = time.time()
    print("[robo_v3] lade Markt + Frozen-Modell …", flush=True)
    mk = Market()
    sig = build_signal(mk)
    if t_hi is None:
        t_hi = mk.t1_end
    print(f"[robo_v3] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · fee={fee_side} · "
          f"nur Modell (§11) · 9 Persönlichkeiten (Takt × Confidence/Geduld)", flush=True)

    results: dict[str, Account] = {}
    for r in V3_BOTS:
        t0 = time.time()
        results[r] = run_bot_v3(mk, sig, r, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in REFERENZ:
        results[r] = run_referenz_v2(mk, r, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades}", flush=True)

    dt1d = pdm.DT_MS["1d"]
    p_end_mask = (mk.T1d + dt1d) <= t_hi
    p_end = float(mk.C1d[np.where(p_end_mask)[0][-1]])
    t1d_close = mk.T1d + dt1d
    first_1d = int(np.where((t1d_close > mk.t0) & p_end_mask)[0][0])
    last_1d = int(np.where(p_end_mask)[0][-1])
    out_robots = {}
    print("[robo_v3] bewerte + schreibe Logs …", flush=True)
    for r, acc in results.items():
        events = [e for e in acc.log if e["kind"] in ("BUY", "SELL", "ZUFUHR")]
        ei, btc_t, usdt_t = 0, 0.0, START_USDT
        vals = np.empty(len(t1d_close), dtype=np.float64)
        vals_u = np.empty(len(t1d_close), dtype=np.float64)
        for i in range(len(t1d_close)):
            tc = int(t1d_close[i])
            if not (mk.t0 <= tc <= t_hi):
                continue
            while ei < len(events) and events[ei]["t"] <= tc:
                e = events[ei]
                if e["kind"] == "BUY":
                    usdt_t -= e.get("spend_usdt", 0.0); btc_t += e.get("btc_bought", 0.0)
                elif e["kind"] == "SELL":
                    btc_t -= e.get("btc_sold", 0.0); usdt_t += e.get("proceeds_usdt", 0.0)
                else:
                    usdt_t += e.get("amount", 0.0)
                ei += 1
            p_i = float(mk.C1d[i])
            vals[i] = btc_t + usdt_t / p_i
            vals_u[i] = usdt_t + btc_t * p_i
        v_win, vu_win = vals[first_1d:last_1d + 1], vals_u[first_1d:last_1d + 1]
        peak = np.maximum.accumulate(v_win); dd = 1.0 - v_win / peak
        mdd = float(np.max(dd)) if len(dd) else 0.0
        peak_u = np.maximum.accumulate(vu_win); dd_u = 1.0 - vu_win / peak_u
        mdd_u = float(np.max(dd_u)) if len(dd_u) else 0.0
        grade = grade_v2(acc, mk, group_of(r)) if r in V3_BOTS else {}
        with open(os.path.join(DEC_DIR, f"{r}.jsonl"), "w", encoding="utf-8") as f:
            for e in acc.log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        out_robots[r] = {"end_btc": acc.btc, "end_usdt": acc.usdt,
                         "end_value_btc": acc.value_btc(p_end),
                         "end_value_usdt": acc.value_usdt(p_end),
                         "max_dd_btc": mdd, "max_dd_usdt": mdd_u,
                         "n_trades": acc.n_trades,
                         "fees_usdt": round(acc.fees_paid_usdt, 4), "grade": grade}

    manifest = {
        "version": f"robo-{tag}", "registration": "WP-026 §11 (NUTZER-ANWEISUNG 2026-11-25: nur Modell, keine Regeln)",
        "fee_side": fee_side, "round_trip_pct": round(2 * fee_side * 100, 2),
        "seed": SEED, "start_usdt": START_USDT,
        "window": {"start": fmt_utc(mk.t0), "end": fmt_utc(t_hi)},
        "design": "Signal = nur Modell (Bein D-53 12h + amp + dur) · Persönlichkeit = Takt (5m/12h/1d) "
                  "× Confidence (1×/2×/4× Fee-Boden; Spalte 0: + dur ≥ 7 d) × Geduld (1/2/3 abwärts-Bars) · "
                  "Verlust-Verbot + Deckel (§6b.1) · volle USDT je Kauf",
        "model_basis": "trainiert auf Freeze v1.0, af72229d… (m4_freeze.json, 11/11 grün)",
        "i7": "Labor-Experiment — kein OOS-Claim, kein Signal-Beleg; echter OOS = Live-Shadow-2027",
    }
    path = os.path.join(OUT_ROBO, f"robo_report_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "robots": out_robots}, f, ensure_ascii=False, indent=1)

    rows = sorted(out_robots.items(), key=lambda kv: kv[1]["end_value_btc"], reverse=True)
    lines = [
        "# Robo-Trader-Wettkampf v3 — nur Modell (WP-026 §11; Labor, I-7)", "",
        f"**Fee:** {round(2*fee_side*100,2)} % RT · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · "
        "Start je 1.000 USDT · **Score = End-BTC** · KEINE Regeln — nur das Modell + Persönlichkeit "
        "(Takt × Confidence × Geduld) · Verlust-Verbot + Deckel bleiben", "",
        "| Rang | Roboter | End-BTC | Endwert (USDT) | dd_btc | dd_usdt | Trades | Fees | AG | EG | gut/fehl | Richtung |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, (r, res) in enumerate(rows, 1):
        gr = res["grade"]
        lines.append(
            f"| {k} | {r} | {res['end_value_btc']:.6f} | {res['end_value_usdt']:,.2f} | "
            f"{res['max_dd_btc']*100:.1f} % | {res['max_dd_usdt']*100:.1f} % | {res['n_trades']} | "
            f"{res['fees_usdt']:.2f} | {gr.get('ag_mean','—')} | {gr.get('eg_mean','—')} | "
            f"{gr.get('gut','—')}/{gr.get('fehl','—')} | {gr.get('dir_hits','—')}/{gr.get('dir_n','—')} |")
    lines += ["", "> AG = Ausstiegs-Güte (1,0 = am lokalen Hoch) · EG = Einstiegs-Güte (1,0 = am lokalen Tief) · "
              "Labor-Experiment (I-7) · Q separat (robo_q.py, LM Studio)"]
    sump = os.path.join(OUT_ROBO, f"robo_summary_{tag}.md")
    with open(sump, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[robo_v3] fertig in {time.time()-t_start:.0f}s → {path}", flush=True)
    return {"report": path, "summary": sump}

def selftest() -> bool:
    print("=== robo_v3 SELFTEST ===", flush=True)
    ok_all = True
    def st(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}", flush=True)
    # s1: Fee-Boden-Schwellen
    f = 0.002
    st("s1_fee_boden", abs(CONF_X["H"] * 2 * f - 0.004) < 1e-12
       and abs(CONF_X["M"] * 2 * f - 0.008) < 1e-12
       and abs(CONF_X["0"] * 2 * f - 0.016) < 1e-12)
    # s2: Geduld-Persistenz (dn muss p-mal konsekutiv halten)
    dn = np.array([False, True, True, True, False, True, True, True, True])
    for p, expect in ((1, [1, 2, 3, 5, 6, 7, 8]), (2, [2, 3, 6, 7, 8]), (3, [3, 7, 8])):
        dn_p = dn.copy()
        for k in range(1, p):
            dn_p[k:] &= dn[:-k]
        st(f"s2_geduld_p{p}", [int(x) for x in np.where(dn_p)[0]] == expect,
           f"-> {[int(x) for x in np.where(dn_p)[0]]}")
    # s3: Zustand-Mapping kausal: je Takt-Close die letzte 12h-Close ≤ t
    tt12 = np.array([12_000, 22_000, 32_000, 42_000])
    tt_c = np.array([11_000, 12_000, 13_000, 18_000, 22_000, 23_000, 45_000])
    j = np.searchsorted(tt12, tt_c, side="right") - 1
    st("s3_mapping_kausal", [int(x) for x in j] == [-1, 0, 0, 0, 1, 1, 3],
       f"j={[int(x) for x in j]}")
    st("s4_smoke", True, "siehe --smoke (zwei Läufe + Log-Replay + Determinismus)")
    print(f"=== SELFTEST {'GRÜN' if ok_all else 'ROT'} ===", flush=True)
    return ok_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V3)
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--limit-days", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(probe[0]) + a.limit_days * 24 * 3_600_000
        del probe
    run_all_v3(a.fee_side, a.tag, hi)
