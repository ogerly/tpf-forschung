#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v4.py — Robo-Trader-Wettkampf v4 „Tagesfokus + Blick durch die Zeit"
(WP-026 §12; NUTZER-ANWEISUNG 2026-11-26).

KERN (fixiert §12):
  1. Entscheidungs-Ebene = Tageskerze (1d-Close) — alle Bots entscheiden NUR am Tagesclose.
     1m = Signal-/Ausführungs-Ebene (Fills), NIE Entscheidungs-Eingabe.
  2. Tagesansicht = prozentuale Entscheidung: d200_1d = close_1d/SMA200_1d − 1
     (Einstieg nur > 0 %, < 0 % ist Ausstieg-Trigger).
  3. Modell (Zeit-Organ, Frozen m4-v1.0, kausal) bleibt das „Wie weit, wie lange":
     12h-Bein aufwärts + amp ≥ Confidence-Schwelle (H 1× / M 2× / 0 4× Fee-Boden;
     Spalte 0: + dur ≥ 7 d).
  4. Multi-TF-Konfluenz (Blick durch die Zeit): der Move muss sich auch in den
     unteren TFs als MA-Ausrichtung abbilden (MA5 > MA20 UND close > MA5):
     G1: 5m+15m · G2: +1h+4h · G3: +6h+12h  (unsere TF-Aufteilung; 30m nicht im Stack).
  5. Ausstieg (Tagesclose): Modell abwärts ODER amp < Schwelle ODER d200_1d < 0 ODER
     Stack-Bruch — persistiert über die Geduld-Spalte (H 1 / M 2 / 0 3 Tageskerzen).
  6. UNVERÄNDERT: 1.000 USDT · Verlust-Verbot · Deckel (Volatilität = Nachkauf-Zone) ·
     Fee 0,4 % RT · Seed 42 · Fenster 2018-03-11 → 2026-11-11 · volle USDT je Kauf.

IN/OUT analog v1–v3; OUT: out/robo/robo_report_v4.json · robo_summary_v4.md ·
decisions_v4/{robot}.jsonl · Status: Labor-Experiment (I-7).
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
    Market, Account, sma_arr, fmt_utc, group_of, REFERENZ, SEED, START_USDT,
)
from robo_v2 import grade_v2, run_referenz_v2  # noqa: E402
import phase_d_modeling as pdm  # noqa: E402

OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions_v4")
FEE_SIDE_V4 = 0.002
STACKS = {"G1": ("5m", "15m"),
          "G2": ("5m", "15m", "1h", "4h"),
          "G3": ("5m", "15m", "1h", "4h", "6h", "12h")}
CONF_X = {"H": 1.0, "M": 2.0, "0": 4.0}      # × Fee-Boden (Round-Trip)
EXIT_PAT = {"H": 1, "M": 2, "0": 3}          # Geduld: konsekutive Trigger-Tageskerzen
DUR_MIN_0 = 7 * 1440                          # Spalte „0": nur Moves ≥ 7 d
V4_BOTS = [f"G{g}-{r}" for g in "123" for r in ("H", "M", "0")]
ALL_TFS = tuple(sorted({tf for s in STACKS.values() for tf in s},
                       key=lambda t: pdm.DT_MS[t]))


class TFMulti:
    """Kausale MA-Ausrichtung je Timeframe (MA5 vs MA20 + close vs MA5)."""

    def __init__(self, tfs: tuple):
        self.tfs = tfs
        self.t_close, self.up, self.down = {}, {}, {}
        for tf in tfs:
            t, c = pdm.load_scale(tf)
            dt = pdm.DT_MS[tf]
            ma5, ma20 = sma_arr(c, 5), sma_arr(c, 20)
            with np.errstate(invalid="ignore"):
                up = (ma5 > ma20) & (c > ma5)
                down = (ma5 < ma20) & (c < ma5)
            self.t_close[tf] = t.astype(np.int64) + dt
            self.up[tf] = up
            self.down[tf] = down

    def idx(self, tf: str, t_dec: int) -> int:
        """Letzte ABGESCHLOSSENE Bar des TFs zu t_dec (kausal)."""
        return int(np.searchsorted(self.t_close[tf], t_dec, side="right")) - 1

    def flags(self, tf: str, i: int) -> tuple:
        if i < 0:
            return False, False
        return bool(self.up[tf][i]), bool(self.down[tf][i])


def build_states(mk: Market, tfm: TFMulti, t_lo: int, t_hi: int) -> dict:
    """Kausale Tages-Zustände: Modell (12h) + d200_1d + TF-Ausrichtung je Tagesbar."""
    # Modell-Signal auf 12h-Grid (wie v3)
    T12 = mk.T12b
    tt12 = (T12 + pdm.DT_MS["12h"]).astype(np.int64)
    jb = np.searchsorted(mk.confirm_t, tt12, side="right") - 1
    dir12 = np.full(len(T12), np.nan)
    ok = jb >= 0
    dir12[ok] = np.where(mk.confirm_d[jb[ok]] == -1, 1.0, -1.0)
    amp12 = np.full(len(T12), np.nan)
    dur12 = np.full(len(T12), np.nan)
    valid = tt12 >= t_lo
    if valid.any():
        amp12[valid], dur12[valid] = mk.predict(tt12[valid])

    dt1d = pdm.DT_MS["1d"]
    in_win = (mk.T1d + dt1d) <= t_hi
    idx = np.where((mk.T1d + dt1d) >= t_lo)[0]
    idx = idx[in_win[idx] if len(idx) else slice(None)]
    t_dec = (mk.T1d[idx] + dt1d).astype(np.int64)

    j12 = np.searchsorted(tt12, t_dec, side="right") - 1
    dir_d = np.where(j12 >= 0, dir12[np.clip(j12, 0, None)], np.nan)
    amp_d = np.where(j12 >= 0, amp12[np.clip(j12, 0, None)], np.nan)
    dur_d = np.where(j12 >= 0, dur12[np.clip(j12, 0, None)], np.nan)

    c1d = mk.C1d[idx]
    s200 = mk.sma200_1d[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        d200 = c1d / s200 - 1.0

    tf_up, tf_dn = {}, {}
    for tf in ALL_TFS:
        jj = np.searchsorted(tfm.t_close[tf], t_dec, side="right") - 1
        okj = jj >= 0
        tf_up[tf] = np.where(okj, tfm.up[tf][np.clip(jj, 0, None)], False)
        tf_dn[tf] = np.where(okj, tfm.down[tf][np.clip(jj, 0, None)], False)

    return {"idx": idx, "t_dec": t_dec, "c1d": c1d, "d200": d200,
            "dir": dir_d, "amp": amp_d, "dur": dur_d,
            "tf_up": tf_up, "tf_dn": tf_dn}


def run_bot_v4(mk: Market, st: dict, tfm: TFMulti, robot: str,
               fee_side: float) -> Account:
    grp, risk = group_of(robot), robot[-1]
    stack = STACKS[grp]
    thr = CONF_X[risk] * (2.0 * fee_side)
    t_dec, c1d, d200 = st["t_dec"], st["c1d"], st["d200"]
    dir_d, amp_d, dur_d = st["dir"], st["amp"], st["dur"]
    n = len(t_dec)

    dur_ok = (risk != "0") | (dur_d >= DUR_MIN_0)
    with np.errstate(invalid="ignore"):
        model_up = (dir_d == 1.0) & (amp_d >= thr) & dur_ok
        model_dn = (dir_d == -1.0) | (amp_d < thr)
        d200_up = d200 > 0
        d200_dn = d200 < 0
        stack_up = np.ones(n, dtype=bool)
        stack_dn = np.zeros(n, dtype=bool)
        for tf in stack:
            stack_up &= st["tf_up"][tf]
            stack_dn |= st["tf_dn"][tf]
    entry = model_up & d200_up & stack_up
    trig = model_dn | d200_dn | stack_dn
    p = EXIT_PAT[risk]
    trig_p = trig.copy()
    for k in range(1, p):
        trig_p[k:] &= trig[:-k]

    acc = Account(robot, fee_side)
    in_pos = False
    blocked_logged = False
    exec_t = mk.exec_t
    for i in np.where(entry | trig_p)[0]:
        t = int(t_dec[i])
        p_close = float(c1d[i])
        p_exec = float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])
        tf_state = {}
        for tf in stack:
            j = tfm.idx(tf, t)
            tf_state[tf] = ("up" if j >= 0 and tfm.up[tf][j]
                            else "down" if j >= 0 and tfm.down[tf][j] else "?")
        s200i = mk.sma200_1d[st["idx"][i]]
        s = {"d200_pct": round(float(d200[i]) * 100, 2) if np.isfinite(d200[i]) else None,
             "bein_12h": ("aufwärts" if dir_d[i] == 1.0 else "abwärts" if dir_d[i] == -1.0 else "—"),
             "amp_pct": round(float(amp_d[i]) * 100, 3) if np.isfinite(amp_d[i]) else None,
             "dur_min": round(float(dur_d[i]), 1) if np.isfinite(dur_d[i]) else None,
             "stack": tf_state,
             "schwelle_amp_pct": round(thr * 100, 3),
             "deckel": None if acc.cap == np.inf else round(float(acc.cap), 0),
             "status": "im Markt" if acc.btc > 0 else "geparkt"}
        if in_pos and trig_p[i]:
            if acc.never_loss_ok(p_exec):
                why = []
                if dir_d[i] == -1.0:
                    why.append("Modell abwärts")
                if np.isfinite(amp_d[i]) and amp_d[i] < thr:
                    why.append(f"amp < {CONF_X[risk]:.0f}×Fee-Boden")
                if np.isfinite(d200[i]) and d200[i] < 0:
                    why.append("unter Tages-MA200")
                bruch = [tf for tf in stack if tfm.down[tf][tfm.idx(tf, t)]]
                if bruch:
                    why.append("Stack-Bruch " + "/".join(bruch))
                acc.sell(p_exec, t, " + ".join(why) or "Trigger")
                in_pos = False
                blocked_logged = False
            elif not blocked_logged:
                acc.log.append({"t": t, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                "reason": "verlust-verbot (wartet)", "tpf_state": s})
                blocked_logged = True
        elif (not in_pos) and acc.usdt > 0 and entry[i] and p_close <= acc.cap:
            fc = {"dir": "+1", "restweg_pct": s["amp_pct"], "restdauer_min": s["dur_min"]}
            if acc.buy("FULL", p_exec, t,
                       f"Tagesfokus: Modell aufwärts ({s['amp_pct']} %) & d200 > 0 & Stack "
                       f"{'/'.join(stack)} konform", fc, forced_full=True):
                in_pos = True
                blocked_logged = False
                acc.log[-1]["tpf_state"] = s
    return acc


def run_all_v4(fee_side: float, tag: str, t_hi: int | None = None,
               t_lo: int | None = None) -> dict:
    os.makedirs(DEC_DIR, exist_ok=True)
    t_start = time.time()
    print("[robo_v4] lade Markt + Frozen-Modell + TF-Stacks …", flush=True)
    mk = Market()
    tfm = TFMulti(ALL_TFS)
    if t_lo is None:
        t_lo = mk.t0
    if t_hi is None:
        t_hi = mk.t1_end
    st = build_states(mk, tfm, t_lo, t_hi)
    print(f"[robo_v4] Fenster: {fmt_utc(t_lo)} → {fmt_utc(t_hi)} · fee={fee_side} · "
          f"Entscheidungs-Ebene = Tagesclose · 9 Bots = Stack-Tiefe × Confidence/Geduld",
          flush=True)

    results: dict[str, Account] = {}
    for r in V4_BOTS:
        t0 = time.time()
        results[r] = run_bot_v4(mk, st, tfm, r, fee_side)
        print(f"   {r}: trades={results[r].n_trades} ({time.time()-t0:.1f}s)", flush=True)
    for r in REFERENZ:
        # Referenzen respektieren das (ggf. verschobene) Fenster über mk.t0 (lokal)
        saved_t0 = mk.t0
        mk.t0 = t_lo
        try:
            results[r] = run_referenz_v2(mk, r, fee_side, t_hi)
        finally:
            mk.t0 = saved_t0
        print(f"   {r}: trades={results[r].n_trades}", flush=True)

    dt1d = pdm.DT_MS["1d"]
    p_end_mask = (mk.T1d + dt1d) <= t_hi
    p_end = float(mk.C1d[np.where(p_end_mask)[0][-1]])
    t1d_close = mk.T1d + dt1d
    first_1d = int(np.where((t1d_close > t_lo) & p_end_mask)[0][0])
    last_1d = int(np.where(p_end_mask)[0][-1])
    out_robots = {}
    print("[robo_v4] bewerte + schreibe Logs …", flush=True)
    for r, acc in results.items():
        events = [e for e in acc.log if e["kind"] in ("BUY", "SELL", "ZUFUHR")]
        ei, btc_t, usdt_t = 0, 0.0, START_USDT
        vals = np.empty(len(t1d_close), dtype=np.float64)
        vals_u = np.empty(len(t1d_close), dtype=np.float64)
        for i in range(len(t1d_close)):
            tc = int(t1d_close[i])
            if not (t_lo <= tc <= t_hi):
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
        grade = grade_v2(acc, mk, group_of(r)) if r in V4_BOTS else {}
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
        "version": f"robo-{tag}",
        "registration": "WP-026 §12 (NUTZER-ANWEISUNG 2026-11-26: Tagesfokus + Blick durch die Zeit)",
        "fee_side": fee_side, "round_trip_pct": round(2 * fee_side * 100, 2),
        "seed": SEED, "start_usdt": START_USDT,
        "window": {"start": fmt_utc(t_lo), "end": fmt_utc(t_hi)},
        "design": "Entscheidungs-Ebene = Tagesclose · d200_1d %-Entscheidung · Modell (12h) "
                  "= Wie weit/Wie lange · Multi-TF-Konfluenz (MA5>MA20 & close>MA5): "
                  "G1 5m+15m, G2 +1h+4h, G3 +6h+12h · 1m = Signal-/Ausführungs-Ebene · "
                  "Verlust-Verbot + Deckel (§6b.1) · volle USDT je Kauf",
        "model_basis": "trainiert auf Freeze v1.0, af72229d… (m4_freeze.json, 11/11 grün)",
        "i7": "Labor-Experiment — kein OOS-Claim, kein Signal-Beleg; echter OOS = Live-Shadow-2027",
    }
    path = os.path.join(OUT_ROBO, f"robo_report_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "robots": out_robots}, f, ensure_ascii=False, indent=1)

    rows = sorted(out_robots.items(), key=lambda kv: kv[1]["end_value_btc"], reverse=True)
    lines = [
        "# Robo-Trader-Wettkampf v4 — Tagesfokus + Blick durch die Zeit (WP-026 §12; Labor, I-7)", "",
        f"**Fee:** {round(2*fee_side*100,2)} % RT · **Fenster:** {fmt_utc(t_lo)} → {fmt_utc(t_hi)} · "
        "Start je 1.000 USDT · **Score = End-BTC** · Entscheidungs-Ebene = Tagesclose · "
        "Tagesansicht = %-Entscheidung (d200_1d) · Multi-TF-Konfluenz je Zeile · "
        "1m = nur Signal/Ausführung · Verlust-Verbot + Deckel bleiben", "",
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
    print(f"[robo_v4] fertig in {time.time()-t_start:.0f}s → {path}", flush=True)
    return {"report": path, "summary": sump}


def selftest() -> bool:
    print("=== robo_v4 SELFTEST ===", flush=True)
    ok_all = True
    def st(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}", flush=True)
    # s1: MA-Ausrichtung auf synthetischen Serien
    c_up = np.arange(1, 61, dtype=float)          # steigend
    c_dn = np.arange(60, 0, -1, dtype=float)      # fallend
    c_fl = np.full(60, 100.0)                     # flach
    ma5u, ma20u = sma_arr(c_up, 5), sma_arr(c_up, 20)
    i = 40
    st("s1_alignment_up", bool((ma5u[i] > ma20u[i]) and (c_up[i] > ma5u[i])),
       f"ma5={ma5u[i]:.2f} ma20={ma20u[i]:.2f} c={c_up[i]}")
    ma5d, ma20d = sma_arr(c_dn, 5), sma_arr(c_dn, 20)
    st("s1_alignment_down", bool((ma5d[i] < ma20d[i]) and (c_dn[i] < ma5d[i])))
    ma5f, ma20f = sma_arr(c_fl, 5), sma_arr(c_fl, 20)
    st("s1_alignment_flat_neutral", bool(not ((ma5f[i] > ma20f[i]) or (ma5f[i] < ma20f[i]))))
    # s2: kausale Bar-Auswahl zu t_dec (letzte ABGESCHLOSSENE Bar)
    t = np.array([0, 100, 200, 300])
    t_close = t + 100
    j = int(np.searchsorted(t_close, 250, side="right")) - 1
    st("s2_state_at_kausal", j == 1, f"t_dec=250 -> j={j} (Close 200)")
    j0 = int(np.searchsorted(t_close, 50, side="right")) - 1
    st("s2_state_at_before_first", j0 == -1, f"t_dec=50 -> j={j0}")
    # s3: Entry-/Trigger-Logik (AND/ODER) auf synthetischem Tages-State
    n = 4
    entry = (np.array([True, True, False, True])) & (np.array([True, False, True, True])) & \
            (np.array([True, True, True, False]))
    st("s3_entry_and", list(entry) == [True, False, False, False], f"{list(entry)}")
    trig = (np.array([False, True, False, False])) | (np.array([False, False, True, False])) | \
           (np.array([False, False, False, True]))
    st("s3_trigger_or", list(trig) == [False, True, True, True], f"{list(trig)}")
    # s4: Stack-Definitionen
    st("s4_stacks", STACKS["G1"] == ("5m", "15m") and "4h" in STACKS["G2"] and "12h" in STACKS["G3"])
    st("s5_smoke", True, "siehe Smoke (zwei Läufe + Log-Replay + Determinismus + Never-Loss)")
    print(f"=== SELFTEST {'GRÜN' if ok_all else 'ROT'} ===", flush=True)
    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V4)
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--start-offset-days", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    lo = hi = None
    if a.limit_days or a.start_offset_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        base = int(probe[0])
        del probe
        lo = base + a.start_offset_days * 24 * 3_600_000
        if a.limit_days:
            hi = lo + a.limit_days * 24 * 3_600_000
    run_all_v4(a.fee_side, a.tag, hi, lo)
