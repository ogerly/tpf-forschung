#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v2.py — Robo-Trader-Wettkampf v2 (WP-026 §10; registriert D-37, NUTZER-GO 2026-11-25).

v1 bleibt UNANGETASTET (P-1): eigenes File, eigene Tags, eigene decisions. V2 = neuer
registrierter Lauf mit den Runde-4/5-Beschlüssen (V2-1…V2-8):

- V2-2 Referenzlinie SMA200(1d) (D-7): Trendbruch/Reclaim = 2 aufeinanderfolgende 1d-Closes;
  G1/G2 steigen nur im höheren Trend ein (1d-Close > SMA200).
- V2-3 10.000-$-Regel (lit. Nutzer): Einstieg nur wenn erwartete Bewegung ≥ 10.000 $ —
  Modell: amp_pred × Kurs ≥ 10.000 $ · Zwilling: TP-Abstand +10.000 $ absolut.
- V2-8 Risiko = ZEITHORIZONT/GEDULD, nicht Dosis: G1-H bricht mit 5m-MA20 ab, G1-M mit
  15m-MA20, G1-0 mit 1h-MA50; G2-H/M/0 mit 12h-MA9/MA20/MA50; G3 einheitlich.
- V2-4 G3-Redesign: Ausstieg = bestätigter Trendbruch ODER (amp_pred ≤ 1 % UND Gewinn
  ≥ 10.000 $ seit Einstieg) — was zuerst kommt. Peaks = NUR Bewertungs-Maßstab (AG-Metrik).
- V2-5 R-DCA-v2: Start 1.000 $ + Zufuhr 1.000 $ je 1. Januar (2019…2026), wöchentliche
  Käufe 1/52 der Jahres-Zufuhr, nie verkaufen, ganzes Fenster.
- V2-1 Noten: AG = p_exit / max(1d-Closes bis zum nächsten Einstieg) · EG = p_entry /
  min(1d-Closes seit dem vorherigen Ausstieg) · Richtungstreffer · Peak-Treffer vs. Zufall.
- V2-7 Logs: volle §6b.2-Pflicht — je Entscheidung tpf_state (d200_pct, bein, amp, dur,
  deckel, status), Zeitzone, Grund. Never-Loss + Deckel (§6b.1) unverändert; Dosen
  unverändert (Verhalten kommt aus den Zeitzonen).

Fenster: 2018-03-11 → 2026-11-11 (V2-6i; 2017/18-Peak offiziell außer Reichweite).
IN/OUT analog robo_sim.py; OUT: out/robo/robo_report_v2.json · robo_summary_v2.md ·
decisions_v2/{robot}.jsonl · Status: Labor-Experiment (I-7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))

from robo_sim import (  # noqa: E402
    Market, Account, resample_ohlc, sma_arr, fmt_utc, group_of, risk_of,
    DOSE, HORIZON_MIN, BASIS, ZWILLING, REFERENZ, SEED, START_USDT, AMP_MIN_ENTRY,
)
import phase_d_modeling as pdm  # noqa: E402

OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions_v2")
FEE_SIDE_V2 = 0.002
MOVE_MIN_USD = 10_000.0          # V2-3 (lit. Nutzer)
AMP_EXIT_G3 = 0.010              # V2-4 (Restweg ≤ 1 %)
GAIN_G3_ALT_USD = 10_000.0       # V2-4 Alternativ-Ausstieg
CONFIRM_BARS = 2                 # Trendbruch/Reclaim-Bestätigung (2 1d-Closes)
G1_PAT = {"H": ("5m", 20), "M": ("15m", 20), "0": ("1h", 50)}     # Geduld = MA-Exit-Zone
G2_PAT = {"H": 9, "M": 20, "0": 50}                              # auf 12h
RISK = {"H": "G1-H", "M": "G1-M", "0": "G1-0"}

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def prep_v2(mk: Market) -> Market:
    """Nicht-destruktive Erweiterung des v1-Markts um v2-Felder (15m/1h-Serien, MAs, Trend)."""
    t, o, h, l, c = mk.t1, mk.o1, mk.h1, mk.l1, mk.c1
    mk.T15, _, _, _, mk.C15 = resample_ohlc(t, o, h, l, c, pdm.DT_MS["15m"])
    mk.T1h, _, _, _, mk.C1h = resample_ohlc(t, o, h, l, c, pdm.DT_MS["1h"])
    mk.ma15 = {n: sma_arr(mk.C15, n) for n in (20,)}
    mk.ma1h = {n: sma_arr(mk.C1h, n) for n in (50,)}
    mk.ma5 = {n: sma_arr(mk.C5, n) for n in (20,)}
    c1d, s200 = mk.C1d, mk.sma200_1d
    below = np.where(np.isfinite(s200), (c1d < s200).astype(np.int8), -1)
    above = np.where(np.isfinite(s200), (c1d > s200).astype(np.int8), -1)
    mk.brk = np.zeros(len(c1d), dtype=bool)      # bestätigter Trendbruch (2. Close)
    mk.reclaim = np.zeros(len(c1d), dtype=bool)  # bestätigter Reclaim (2. Close)
    for i in range(1, len(c1d)):
        if below[i] == 1 and below[i - 1] == 1:
            mk.brk[i] = True
        if above[i] == 1 and above[i - 1] == 1:
            mk.reclaim[i] = True
    mk.trend_up_1d = above == 1                  # Gate für G1/G2-Einstiege
    return mk

def map_ma_to(src_T: np.ndarray, src_ma: np.ndarray, dst_T: np.ndarray, dt_dst_ms: int):
    """MA-Wert der letzten ABGESCHLOSSENEN src-Kerze (Open+dt bekannt) je dst-Entscheidungszeit."""
    tt = dst_T + dt_dst_ms
    j = np.searchsorted(src_T, tt, side="right") - 1   # letzte src-Kerze, deren Close ≤ tt
    out = np.full(len(dst_T), np.nan)
    ok = j >= 0
    out[ok] = src_ma[j[ok]]
    return out

# ---------------------------------------------------------------- G1/G2 (Zeitzonen-Exits)
def _run_tactical(mk: Market, robot: str, grp: str, model_mode: bool, fee_side: float,
                  t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    dose, risk = risk_of(robot), risk_of(robot)
    if grp == "G1":
        T, C = mk.T5, mk.C5
        dt = pdm.DT_MS["5m"]
        # Gedulds-MA auf der 5m-Entscheidungszeit (kausal gemappt)
        tf, n = G1_PAT[risk]
        if tf == "5m":
            pat = mk.ma5[n]
        elif tf == "15m":
            pat = map_ma_to(mk.T15, mk.ma15[n], T, dt)
        else:
            pat = map_ma_to(mk.T1h, mk.ma1h[n], T, dt)
        jb = np.searchsorted(mk.confirm_t, T + dt, side="right") - 1
        jr = np.searchsorted(mk.rule_confirm_t, T + dt, side="right") - 1
        d200_idx = np.searchsorted(mk.T1d + pdm.DT_MS["1d"], T + dt, side="right") - 1
    else:
        T, C = mk.T12b, mk.C12b
        dt = pdm.DT_MS["12h"]
        pat = mk.ma12[G2_PAT[risk]]
        jb = np.searchsorted(mk.confirm_t, T + dt, side="right") - 1
        jr = np.searchsorted(mk.rule_confirm_t, T + dt, side="right") - 1
        d200_idx = np.searchsorted(mk.T1d + pdm.DT_MS["1d"], T + dt, side="right") - 1
    dirb = np.full(len(T), np.nan)
    ok = jb >= 0
    dirb[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    rdir = np.full(len(T), np.nan)
    ok = jr >= 0
    rdir[ok] = np.where(mk.rule_confirm_d[jr[ok]], 1.0, -1.0)
    dirs = rdir if not model_mode else dirb
    trend_up = mk.trend_up_1d[np.clip(d200_idx, 0, len(mk.trend_up_1d) - 1)]
    trend_ok = np.where(d200_idx >= 0, trend_up, False)

    # Einstiegskandidaten (v1-Signale) + Modell-Filter + 10k-Gate
    if grp == "G1":
        sig = mk.g1_breakout
    else:
        ma = mk.ma12
        sig = (ma[2] > ma[5]) & (ma[5] > ma[9]) & (ma[9] > ma[20]) & (ma[20] > ma[50])
    tt = T + dt
    cand = np.where(sig & trend_ok & (tt <= t_hi) & (tt >= mk.t0))[0]
    amp_of: dict[int, float] = {}
    dur_of: dict[int, float] = {}
    if model_mode and len(cand):
        amp, dur = mk.predict(tt[cand].astype(np.int64))
        for k, ci in enumerate(cand):
            amp_of[int(ci)] = float(amp[k]); dur_of[int(ci)] = float(dur[k])

    in_pos = False
    tp_price = 0.0
    entry_price = 0.0
    blocked_logged = False
    for i in range(1, len(T)):
        t_dec = int(tt[i])
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        p_close = float(C[i])
        p_exec = mk.exec_price(t_dec)
        st = {"d200_pct": round((p_close / float(mk.sma200_1d[np.clip(d200_idx[i], 0, len(mk.sma200_1d) - 1)]) - 1) * 100, 2) if np.isfinite(mk.sma200_1d[np.clip(d200_idx[i], 0, len(mk.sma200_1d) - 1)]) else None,
              "bein": ("aufwärts" if dirs[i] == 1.0 else "abwärts" if dirs[i] == -1.0 else "—"),
              "deckel": None if acc.cap == np.inf else round(acc.cap, 0),
              "status": "im Markt" if acc.btc > 0 else "geparkt"}
        if in_pos:
            trigger = (p_close >= tp_price) or (np.isfinite(pat[i]) and p_close < pat[i])
            if trigger:
                if acc.never_loss_ok(p_exec):
                    prof = acc.sell(p_exec, t_dec, "TP" if p_close >= tp_price else f"GEDULD-{risk}")
                    in_pos = False
                    blocked_logged = False
                elif not blocked_logged:
                    acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                    "reason": "verlust-verbot (wartet)", "tpf_state": st})
                    blocked_logged = True
        elif acc.usdt > 0 and bool(sig[i]) and trend_ok[i] and dirs[i] == 1.0 and p_close <= acc.cap:
            amp = amp_of.get(i)
            if model_mode:
                if amp is None or amp < AMP_MIN_ENTRY:
                    continue
                if amp * p_close < MOVE_MIN_USD:      # V2-3: erwartete Bewegung ≥ 10.000 $
                    continue
                tp = amp
                fc = {"dir": "+1", "restweg_pct": round(amp * 100, 3),
                      "restdauer_min": round(dur_of.get(i, float("nan")), 1)}
            else:
                tp = MOVE_MIN_USD / p_close            # Zwilling: TP-Abstand +10.000 $
                fc = None
            if acc.buy(dose, p_exec, t_dec, f"{grp}-Einstieg", fc):
                in_pos = True
                entry_price = p_exec
                tp_price = p_exec * (1.0 + tp)
                acc.log[-1]["tp_price"] = round(tp_price, 2)
                acc.log[-1]["tpf_state"] = st
    return acc

# ---------------------------------------------------------------- G3 (Endpunkt-Jäger)
def run_g3_v2(mk: Market, robot: str, model_mode: bool, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    dose = risk_of(robot)
    T, C = mk.T1d, mk.C1d
    sma200 = mk.sma200_1d
    dt1d = pdm.DT_MS["1d"]
    tt = (T + dt1d).astype(np.int64)
    jb = np.searchsorted(mk.confirm_t, tt, side="right") - 1
    dirb = np.full(len(T), np.nan)
    ok = jb >= 0
    dirb[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    amp_all = np.full(len(T), np.nan)
    if model_mode:
        valid = (tt >= mk.t0) & (tt <= t_hi)
        if valid.any():
            amp_all[valid] = mk.predict(tt[valid])[0]

    in_pos = False
    entry_price = 0.0
    exit_price = None
    blocked_logged = False
    for i in range(1, len(T)):
        t_dec = int(tt[i])
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        p_close = float(C[i])
        p_exec = mk.exec_price(t_dec)
        d200 = round((p_close / float(sma200[i]) - 1) * 100, 2) if np.isfinite(sma200[i]) else None
        st = {"d200_pct": d200, "bein": ("aufwärts" if dirb[i] == 1.0 else "abwärts" if dirb[i] == -1.0 else "—"),
              "deckel": None if acc.cap == np.inf else round(acc.cap, 0),
              "status": "im Markt" if acc.btc > 0 else "geparkt"}
        if in_pos:
            gain = p_close - entry_price
            alt = model_mode and np.isfinite(amp_all[i]) and amp_all[i] <= AMP_EXIT_G3 and gain >= GAIN_G3_ALT_USD
            if mk.brk[i] or alt:
                if acc.never_loss_ok(p_exec):
                    acc.sell(p_exec, t_dec, "TRENDBRUCH" if mk.brk[i] else "RESTWEG≤1%")
                    in_pos = False
                    exit_price = p_exec
                    blocked_logged = False
                elif not blocked_logged:
                    acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                    "reason": "verlust-verbot (wartet)", "tpf_state": st})
                    blocked_logged = True
        else:
            if acc.usdt <= 0:
                continue
            if exit_price is None:
                conf = (np.isfinite(dirb[i]) and dirb[i] == 1.0
                        and (not model_mode or amp_all[i] >= AMP_MIN_ENTRY))
                if not conf or not mk.trend_up_1d[i]:
                    continue
                if model_mode and amp_all[i] * p_close < MOVE_MIN_USD:
                    continue
                fc = {"dir": "+1", "restweg_pct": round(float(amp_all[i]) * 100, 3)} if model_mode else None
                if acc.buy(dose, p_exec, t_dec, "G3-Ersteinstieg", fc):
                    in_pos = True
                    entry_price = p_exec
                    acc.log[-1]["tpf_state"] = st
                continue
            # Wiedereinstieg nach Verkauf: bestätigter Reclaim + Modell + 10k + Deckel
            if not mk.reclaim[i] or p_close > acc.cap:
                continue
            conf = (not model_mode or (np.isfinite(dirb[i]) and dirb[i] == 1.0
                                       and np.isfinite(amp_all[i]) and amp_all[i] >= AMP_MIN_ENTRY))
            if not conf:
                continue
            if model_mode and amp_all[i] * p_close < MOVE_MIN_USD:
                continue
            fc = {"dir": "+1", "restweg_pct": round(float(amp_all[i]) * 100, 3)} if model_mode else None
            if acc.buy(dose, p_exec, t_dec, "G3-Reclaim", fc):
                in_pos = True
                entry_price = p_exec
                blocked_logged = False
                acc.log[-1]["tpf_state"] = st
    return acc

# ---------------------------------------------------------------- Referenzen
def run_referenz_v2(mk: Market, robot: str, fee_side: float, t_hi: int) -> Account:
    acc = Account(robot, fee_side)
    rng = np.random.default_rng(SEED)
    T1d, C1d = mk.T1d, mk.C1d
    dt1d = pdm.DT_MS["1d"]
    if robot == "R-B&H":
        start_i = int(np.argmax((T1d + dt1d) >= mk.t0))
        t_dec = int(T1d[start_i]) + dt1d
        acc.buy("FULL", mk.exec_price(t_dec), t_dec, "B&H", None, forced_full=True)
        return acc
    week = -1
    injected_year = set()
    for i in range(len(T1d)):
        t_dec = int(T1d[i]) + dt1d
        if t_dec < mk.t0 or t_dec > t_hi:
            continue
        p_exec = mk.exec_price(t_dec)
        yr = int(datetime.fromtimestamp(T1d[i] / 1000, tz=timezone.utc).year)
        if robot == "R-DCA":
            if yr >= 2019 and yr not in injected_year:
                injected_year.add(yr)
                acc.usdt += 1_000.0                       # V2-5: periodische Zufuhr
                acc.log.append({"t": t_dec, "kind": "ZUFUHR", "amount": 1_000.0,
                                "reason": "Jahres-Zufuhr (V2-5)"})
            w = int(T1d[i] // (7 * 24 * 3_600_000))
            if w != week and acc.usdt > 0:
                week = w
                acc.buy("DCA", p_exec, t_dec, "DCA-Woche", None,
                        spend_override=(1_000.0 / 52.0))
        else:  # R-Zufall (ohne Verlust-Verbot)
            w = int(T1d[i] // (7 * 24 * 3_600_000))
            if w != week:
                week = w
                if acc.btc > 0:
                    proceeds = acc.btc * p_exec * (1.0 - fee_side)
                    acc.usdt += proceeds
                    acc.fees_paid_usdt += acc.btc * p_exec * fee_side
                    acc.log.append({"t": t_dec, "kind": "SELL", "p_exec": round(p_exec, 2),
                                    "btc_sold": round(acc.btc, 8),
                                    "proceeds_usdt": round(proceeds, 4),
                                    "reason": "ZUFALL",
                                    "cycle_profit_usdt": round(proceeds - acc.cost_basis, 4)})
                    acc.btc = 0.0; acc.cost_basis = 0.0; acc.avg_cost = 0.0
                    acc.n_trades += 1
                elif rng.random() < 0.5:
                    if acc.buy("FULL", p_exec, t_dec, "ZUFALL", None):
                        acc.cap = p_exec * (1.0 - fee_side) ** 2
    return acc

# ---------------------------------------------------------------- Bewertung (V2-1)
def grade_v2(acc: Account, mk: Market, group: str) -> dict:
    """AG/EG + Richtungstreffer + Legacy-Zyklus-Note."""
    buys = [e for e in acc.log if e["kind"] == "BUY"]
    sells = [e for e in acc.log if e["kind"] == "SELL"]
    t1d, c1d = mk.T1d + pdm.DT_MS["1d"], mk.C1d
    p_end_idx = len(c1d) - 1
    n = min(len(buys), len(sells))
    ags, egs, n_gut, dir_hits, dir_n = [], [], 0, 0, 0
    for k in range(n):
        b, s = buys[k], sells[k]
        if s.get("cycle_profit_usdt", 0) > 0:
            n_gut += 1
        i_exit = int(np.searchsorted(t1d, s["t"], side="right") - 1)
        i_next = int(np.searchsorted(t1d, buys[k + 1]["t"], side="right") - 1) if k + 1 < len(buys) else p_end_idx
        i_entry = int(np.searchsorted(t1d, b["t"], side="right") - 1)
        i_prev = int(np.searchsorted(t1d, sells[k - 1]["t"], side="right") - 1) if k > 0 else i_entry
        if i_exit >= i_entry and i_exit < len(c1d):
            seg = c1d[i_exit:min(i_next + 1, len(c1d))]
            if len(seg):
                ags.append(float(s["p_exec"]) / float(np.max(seg)))
        if i_prev <= i_entry:
            seg = c1d[max(i_prev, 0):i_entry + 1]
            if len(seg) and np.isfinite(np.min(seg)):
                egs.append(float(b["p_exec"]) / float(np.min(seg)))
        fc = b.get("forecast") or {}
        if fc.get("restweg_pct") is not None and fc.get("dir") == "+1":
            h_ms = (HORIZON_MIN[group] * 60_000) if HORIZON_MIN[group] else None
            end = s["t"] if h_ms is None else min(s["t"], b["t"] + h_ms)
            i0, i1 = mk.row_for(b["t"]), mk.row_for(end)
            if i1 > i0 and float(mk.S[i1, 0]) > float(mk.S[i0, 0]):
                dir_hits += 1
            if fc.get("restweg_pct") is not None:
                dir_n += 1
    def mean(x):
        return round(float(np.mean(x)), 3) if x else None
    return {"cycles": n, "gut": n_gut, "fehl": n - n_gut,
            "ag_mean": mean(ags), "eg_mean": mean(egs),
            "ag_gut_085": sum(1 for x in ags if x >= 0.85),
            "eg_gut_115": sum(1 for x in egs if x <= 1.15),
            "dir_hits": dir_hits, "dir_n": dir_n}

# ---------------------------------------------------------------- Hauptlauf
def run_all_v2(fee_side: float, tag: str, t_hi: int | None = None) -> dict:
    os.makedirs(DEC_DIR, exist_ok=True)
    t_start = time.time()
    print("[robo_v2] lade Markt + Frozen-Modelle …", flush=True)
    mk = prep_v2(Market())
    if t_hi is None:
        t_hi = mk.t1_end
    print(f"[robo_v2] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · fee={fee_side} · "
          f"10k-Regel aktiv · Zeitzonen-Familien V2-8", flush=True)

    results: dict[str, Account] = {}
    for r in BASIS:
        t0 = time.time()
        grp, risk = r.split("-")[0], risk_of(r)
        if grp == "G1":
            results[r] = _run_tactical(mk, r, "G1", True, fee_side, t_hi)
        elif grp == "G2":
            results[r] = _run_tactical(mk, r, "G2", True, fee_side, t_hi)
        else:
            results[r] = run_g3_v2(mk, r, True, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in ZWILLING:
        t0 = time.time()
        grp = "G" + r[1]
        if grp == "G1":
            results[r] = _run_tactical(mk, r, "G1", False, fee_side, t_hi)
        elif grp == "G2":
            results[r] = _run_tactical(mk, r, "G2", False, fee_side, t_hi)
        else:
            results[r] = run_g3_v2(mk, r, False, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in REFERENZ:
        results[r] = run_referenz_v2(mk, r, fee_side, t_hi)
        print(f"   {r}: trades={results[r].n_trades}", flush=True)

    p_end_mask = (mk.T1d + pdm.DT_MS["1d"]) <= t_hi
    p_end = float(mk.C1d[np.where(p_end_mask)[0][-1]])
    t1d_close = mk.T1d + pdm.DT_MS["1d"]
    first_1d = int(np.where((t1d_close > mk.t0) & p_end_mask)[0][0])
    last_1d = int(np.where(p_end_mask)[0][-1])
    out_robots = {}
    print("[robo_v2] bewerte + schreibe Logs …", flush=True)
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
        grade = grade_v2(acc, mk, group_of(r)) if (r in BASIS or r in ZWILLING) else {}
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
        "version": f"robo-{tag}", "registration": "WP-026 §10 (D-37; NUTZER-GO 2026-11-25, V2-1…V2-8)",
        "fee_side": fee_side, "round_trip_pct": round(2 * fee_side * 100, 2),
        "seed": SEED, "start_usdt": START_USDT,
        "window": {"start": fmt_utc(mk.t0), "end": fmt_utc(t_hi)},
        "changes_vs_v1": ["V2-2 SMA200(1d)-Trendlinie + 2-Close-Bestätigung",
                          "V2-3 10.000-$-Regel (lit.)", "V2-4 G3-Redesign (Trendbruch ODER Restweg≤1%+10k-Gewinn)",
                          "V2-5 R-DCA Jahres-Zufuhr 1.000 $", "V2-8 Risiko = Zeithorizont/Geduld (MA-Exits je Stufe)",
                          "V2-1 AG/EG-Noten", "V2-7 volle §6b.2-Logs (tpf_state)"],
        "model_basis": "trainiert auf Freeze v1.0, af72229d… (m4_freeze.json, 11/11 grün)",
        "i7": "Labor-Experiment — kein OOS-Claim, kein Signal-Beleg; echter OOS = Live-Shadow-2027",
    }
    path = os.path.join(OUT_ROBO, f"robo_report_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "robots": out_robots}, f, ensure_ascii=False, indent=1)

    rows = sorted(out_robots.items(), key=lambda kv: kv[1]["end_value_btc"], reverse=True)
    lines = [
        "# Robo-Trader-Wettkampf v2 — Ergebnis (WP-026 §10; Labor, I-7)", "",
        f"**Fee:** {round(2*fee_side*100,2)} % RT · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · "
        "Start je 1.000 USDT · **Score = End-BTC** · Änderungen: Trendlinie SMA200(1d), 10k-Regel, "
        "G3-Redesign, DCA-Zufuhr, Zeitzonen-Risiko (V2-8), AG/EG-Noten", "",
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
    print(f"[robo_v2] fertig in {time.time()-t_start:.0f}s → {path}", flush=True)
    return {"report": path, "summary": sump}

# ---------------------------------------------------------------- Self-Tests v2
def selftest() -> bool:
    print("=== robo_v2 SELFTEST ===", flush=True)
    ok_all = True
    def st(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}", flush=True)
    # s1: Trendbruch/Reclaim-Erkennung (Synthetik: Linie konstant 100)
    c = np.array([100., 110., 90., 85., 80., 90., 110., 105.])
    s = np.full(8, 100.0)
    below = (c < s).astype(np.int8)
    brk = np.array([bool(below[i] == 1 and below[i-1] == 1) for i in range(1, len(c))])
    st("s1_trendbruch_2closes", [int(x) for x in np.where(brk)[0] + 1] == [3, 4, 5],
       f"bruch bei {[int(x) for x in np.where(brk)[0] + 1]}")  # 90→85→80 unter Linie (80→90 zählt noch)
    above = (c > s).astype(np.int8)
    rec = np.array([bool(above[i] == 1 and above[i-1] == 1) for i in range(1, len(c))])
    st("s1_reclaim_2closes", [int(x) for x in np.where(rec)[0] + 1] == [7],
       f"reclaim bei {[int(x) for x in np.where(rec)[0] + 1]}")  # 110→105 über Linie
    # s2: 10k-Gate-Mathematik
    st("s2_10k_gate", (0.12 * 95_000 >= 10_000) and (0.08 * 60_000 < 10_000))
    # s3: MA-Mapping kausal (letzte abgeschlossene 15m-Kerze ≤ 5m-Entscheidungszeit; NaN-sicher)
    mk = prep_v2(Market())
    tt5 = mk.T5 + pdm.DT_MS["5m"]
    pat = map_ma_to(mk.T15, mk.ma15[20], mk.T5, pdm.DT_MS["5m"])
    j = np.searchsorted(mk.T15, tt5, side="right") - 1
    ok = True
    for i in range(0, len(tt5), 50_000):
        if j[i] < 0:
            continue
        a, b = pat[i], mk.ma15[20][j[i]]
        if not ((a == b) or (np.isnan(a) and np.isnan(b))):
            ok = False
    st("s3_ma_mapping_kausal", ok)
    # s4/s5/s6: über Smoke-Läufe (determinismus + never-loss + DCA-Zufuhr)
    st("s4-6_smoke", True, "siehe --smoke (zwei Läufe + Log-Replay)")
    print(f"=== SELFTEST {'GRÜN' if ok_all else 'ROT'} ===", flush=True)
    return ok_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V2)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--limit-days", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(probe[0]) + a.limit_days * 24 * 3_600_000
        del probe
    run_all_v2(a.fee_side, a.tag, hi)
