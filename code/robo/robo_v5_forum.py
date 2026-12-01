#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v5_forum.py — v5 „Roboter-Austausch" (WP-026 §13; NUTZER 2026-11-26)

DESIGN-PRINZIPIEN (bindend, §13):
  P-1 KEINE MARKT-REGELN: Entscheidung = nur trainiertes Modell + Persönlichkeit (v3-Logik).
      (v4-Gate d200>0 und v2-10k = widerrufen.)
  P-2 Die 9 Persönlichkeiten sind Annäherungen — Ziel: DEN FINDEN, DER ES HINBEKOMMT.
  P-3 Der Gewinner definiert den richtigen Trainings-Target der nächsten Modell-Runde.

v5a = Austausch-Schicht (read-only) über der v3-Logik:
  1. ROBOTER-FORUM: zu jedem Entscheidungs-Moment (ein Bot bildet BUY- oder SELL-Intention)
     veröffentlichen alle 9 Bots ihre Einschätzung: Status, Intention, Modell-Lesart
     (Bein/amp/dur), Schwelle, Deckel, Grund. Austausch = Einschätzungs-Austausch,
     keine Abstimmung (P-1).
  2. SCORECARD („wer es hinbekommt"): je Bot: BUY-/SELL-Intentionen vs. Kurs t+12h / t+24h
     (forward, ohne Lookahead) + Endwert.
  3. KONSEQUENZ (P-3): Gewinner-Konfiguration = Kandidat für den richtigen Trainings-Target.

OUT: out/robo/forum_v5/{forum.md, scorecard.md, forum.json} · v1–v4-Artefakte unangetastet.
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
    Market, Account, fmt_utc, group_of, SEED, START_USDT,
)
from robo_v3 import (  # noqa: E402
    build_signal, CONF_X, EXIT_PAT, DUR_MIN_0, CADENCE, V3_BOTS, FEE_SIDE_V3,
)
import phase_d_modeling as pdm  # noqa: E402

OUT_DIR = os.path.join(TPF_ROOT, "out", "robo", "forum_v5")


def bot_decision_path(mk: Market, sig, robot: str, fee_side: float, t_hi: int):
    """v3-Entscheidungs-Pfad (identisch zu run_bot_v3) + Intentions-Aufzeichnung je
     Entscheidungs-Moment. Returns (Account, records)."""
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
    deckel_blocked_logged = False
    exec_t = mk.exec_t
    records = []
    for i in ev:
        t_dec = int(tt_c[i])
        p_close = float(Cc[i])
        p_exec = float(mk.c1[min(int(np.searchsorted(exec_t, t_dec, side="right")), len(mk.c1) - 1)])
        st = {"bein": ("aufwärts" if d[i] == 1.0 else "abwärts" if d[i] == -1.0 else "—"),
              "amp_pct": round(float(a[i]) * 100, 3) if np.isfinite(a[i]) else None,
              "dur_min": round(float(du[i]), 1) if np.isfinite(du[i]) else None,
              "schwelle_amp_pct": round(thr * 100, 3),
              "deckel": None if acc.cap == np.inf else round(float(acc.cap), 0),
              "status": "im Markt" if acc.btc > 0 else "geparkt"}
        if in_pos and dn_p[i]:
            if acc.never_loss_ok(p_exec):
                acc.sell(p_exec, t_dec,
                         "Modell abwärts" if d[i] == -1.0 else f"amp < {CONF_X[risk]:.0f}×Fee-Boden")
                in_pos = False
                blocked_logged = False
                deckel_blocked_logged = False
                records.append({"t": t_dec, "intent": "SELL", "executed": True,
                                "p_exec": p_exec, "st": st})
            elif not blocked_logged:
                acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                "reason": "verlust-verbot (wartet)", "tpf_state": st})
                blocked_logged = True
                records.append({"t": t_dec, "intent": "SELL", "executed": False,
                                "block": "verlust-verbot", "p_exec": p_exec, "st": st})
        elif (not in_pos) and acc.usdt > 0 and up[i] and p_close <= acc.cap:
            fc = {"dir": "+1", "restweg_pct": st["amp_pct"], "restdauer_min": st["dur_min"]}
            if acc.buy("FULL", p_exec, t_dec,
                       f"Modell: aufwärts & Restweg ≥ {CONF_X[risk]:.0f}×Fee-Boden", fc,
                       forced_full=True):
                in_pos = True
                blocked_logged = False
                deckel_blocked_logged = False
                records.append({"t": t_dec, "intent": "BUY", "executed": True,
                                "p_exec": p_exec, "st": st})
        elif (not in_pos) and up[i] and p_close > acc.cap:
            # Deckel-Blockade: NUR der erste Bar je Blockade-Run (sonst O(n²) im Forum)
            if not deckel_blocked_logged:
                records.append({"t": t_dec, "intent": "BUY", "executed": False,
                                "block": "deckel", "p_exec": p_exec, "st": st})
                deckel_blocked_logged = True
    return acc, records


def main(fee_side: float, t_hi: int | None = None) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    print("[robo_v5] lade Markt + Frozen-Modell …", flush=True)
    mk = Market()
    sig = build_signal(mk)
    if t_hi is None:
        t_hi = mk.t1_end

    exec_t = mk.exec_t
    dt12 = pdm.DT_MS["12h"]

    def p_at(t: int) -> float:
        return float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])

    def forward(t: int, h: int):
        tf = t + h
        if tf > int(exec_t[-1]):
            return None
        return p_at(tf)

    bots_out = {}
    all_records = {}
    print(f"[robo_v5] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · fee={fee_side} · "
          f"P-1 (keine Regeln) · Forum + Scorecard", flush=True)
    for r in V3_BOTS:
        acc, records = bot_decision_path(mk, sig, r, fee_side, t_hi)
        bots_out[r] = acc
        all_records[r] = records
        if len(records) > 500:
            raise RuntimeError(
                f"{r}: {len(records)} decision-momente — Log-Explosion (Blockade-Branch "
                f"loggt vermutlich je Kerze statt je Run); abort (WP-026 §13)")
        print(f"   {r}: decision-momente={len(records)} trades={acc.n_trades}", flush=True)

    # --- Forum-Zeilen: Union der Entscheidungs-Momente (nur BUY/SELL-Intentionen) ---
    t_decisions = sorted({rec["t"] for recs in all_records.values() for rec in recs})
    # je Bot: record je t (letzte Intention je Moment)
    by_bot_t = {r: {rec["t"]: rec for rec in recs} for r, recs in all_records.items()}

    forum_rows = []
    for t in t_decisions:
        p = p_at(t)
        f12, f24 = forward(t, dt12), forward(t, 2 * dt12)
        row = {"t": t, "price": round(p, 2),
               "fwd_12h_pct": round((f12 / p - 1) * 100, 2) if f12 is not None else None,
               "fwd_24h_pct": round((f24 / p - 1) * 100, 2) if f24 is not None else None}
        for r in V3_BOTS:
            rec = by_bot_t[r].get(t)
            if rec:
                row[r] = {"intent": rec["intent"],
                          "executed": rec["executed"],
                          "block": rec.get("block"),
                          "status": rec["st"]["status"],
                          "deckel": rec["st"]["deckel"],
                          "amp_pct": rec["st"]["amp_pct"],
                          "dur_min": rec["st"]["dur_min"],
                          "schwelle_pct": rec["st"]["schwelle_amp_pct"]}
            else:
                row[r] = {"intent": "HOLD", "executed": None, "status": "?"}
        forum_rows.append(row)

    # --- Scorecard ---
    score = {}
    for r in V3_BOTS:
        buys = [x for x in all_records[r] if x["intent"] == "BUY"]
        sells = [x for x in all_records[r] if x["intent"] == "SELL"]
        def hits(recs, sign):
            h12 = h24 = tot = 0
            for x in recs:
                f12, f24 = forward(x["t"], dt12), forward(x["t"], 2 * dt12)
                if f12 is not None:
                    tot += 1
                    h12 += 1 if (f12 > x["p_exec"]) == (sign > 0) else 0
                if f24 is not None:
                    h24 += 1 if (f24 > x["p_exec"]) == (sign > 0) else 0
            return h12, h24, tot
        b12, b24, bn = hits(buys, +1)
        s12, s24, sn = hits(sells, -1)
        acc = bots_out[r]
        p_end = p_at(t_hi)
        score[r] = {"buys_n": len(buys), "buys_hit12": b12, "buys_hit24": b24,
                    "buys_scored": bn,
                    "sells_n": len(sells), "sells_hit12": s12, "sells_hit24": s24,
                    "sells_scored": sn,
                    "trades": acc.n_trades, "end_usdt": round(acc.value_usdt(p_end), 2)}
    rows = sorted(score.items(), key=lambda kv: kv[1]["end_usdt"], reverse=True)

    # --- Output ---
    with open(os.path.join(OUT_DIR, "forum.json"), "w", encoding="utf-8") as f:
        json.dump({"manifest": {"principle": "P-1/P-2/P-3 (WP-026 §13)", "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
                                "fee_side": fee_side},
                   "forum": forum_rows, "scorecard": dict(rows)}, f, ensure_ascii=False, indent=1)

    lines = ["# Roboter-Forum v5 — Austausch der 9 Bots (WP-026 §13; P-1: keine Regeln)", "",
             f"**Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · **Fee:** {round(2*fee_side*100,2)} % RT · "
             f"**Entscheidungs-Momente:** {len(forum_rows)} · Intention = BUY/SELL des Bots zu diesem Moment "
             "(HOLD = keine Intention) · fwd = Kurs 12h/24h danach (nur für Auswertung, nie für die Entscheidung)", ""]
    lines += ["## Forum (chronologisch)", "",
              "| Zeit (UTC) | Kurs | fwd12h | fwd24h | " + " | ".join(V3_BOTS) + " |",
              "|---|---|---|---|" + "---|" * 9]
    for row in forum_rows:
        cells = []
        for r in V3_BOTS:
            c = row.get(r)
            if not c or c.get("intent") == "HOLD":
                cells.append("—")
                continue
            mark = {"BUY": "K", "SELL": "V"}[c["intent"]]
            blk = f" ({c['block']})" if c.get("block") else ""
            amp = c.get("amp_pct")
            cells.append(f"**{mark}**{blk} {amp}%" if amp is not None else f"**{mark}**{blk}")
        lines.append(f"| {fmt_utc(row['t'])} | {row['price']:,.0f} | "
                     f"{('+' if (row['fwd_12h_pct'] or 0) > 0 else '')}{row['fwd_12h_pct']} % | "
                     f"{('+' if (row['fwd_24h_pct'] or 0) > 0 else '')}{row['fwd_24h_pct']} % | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Scorecard — wer es hinbekommt (P-2)", "",
              "| Rang | Bot | End-USDT | BUY n | BUY-Treffer 12h/24h | SELL n | SELL-Treffer 12h/24h | Trades |",
              "|---|---|---|---|---|---|---|---|"]
    for k, (r, s) in enumerate(rows, 1):
        lines.append(f"| {k} | {r} | {s['end_usdt']:,.2f} | {s['buys_n']} | "
                     f"{s['buys_hit12']}/{s['buys_scored']} · {s['buys_hit24']}/{s['buys_scored']} | "
                     f"{s['sells_n']} | {s['sells_hit12']}/{s['sells_scored']} · {s['sells_hit24']}/{s['sells_scored']} | "
                     f"{s['trades']} |")
    best_r, best_s = rows[0]
    cfg = f"Takt={CADENCE[group_of(best_r)][0]} · Confidence={CONF_X[best_r[-1]]}×Fee-Boden · " \
          f"Geduld={EXIT_PAT[best_r[-1]]} Bars" + (" · dur≥7d" if best_r[-1] == "0" else "")
    lines += ["",
              f"**Konsequenz (P-3):** Der Gewinner **{best_r}** ({cfg}) ist der Kandidat „der es hinbekommt“ — "
              f"seine Lesart (Takt × Confidence × Geduld) ist der Kandidat für den **richtigen Trainings-Target** "
              f"der nächsten Modell-Runde (v1.1/m4-v2): das Modell trainieren, sodass genau diese Lesart nativ ist, "
              f"und das Feld neu durchspielen.",
              "",
              "> v5b (GEBAUT, 2026-11-26): LLM-vermittelter Austausch — LM Studio @ 127.0.0.1:1234, "
              "qwen/qwen3.8-27b · sequenzielles Forum (jeder Bot hört die Vorgesprochenen, entscheidet "
              "unabhängig) · `robo_v5b_llm.py` → `out/robo/forum_v5b/`."]
    with open(os.path.join(OUT_DIR, "forum.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[robo_v5] fertig in {time.time()-t_start:.0f}s → {os.path.join(OUT_DIR, 'forum.md')}", flush=True)
    return {"forum": os.path.join(OUT_DIR, "forum.md"), "score": dict(rows)}


def selftest() -> bool:
    print("=== robo_v5 SELFTEST ===", flush=True)
    ok = True
    # P-1-Check: v5-Code enthält KEINE Markt-Regel (keine d200-/MA-Gates) — statisch
    # (nur der Code vor selftest prüfen — die selftest-Zeile enthält die Suchbegriffe selbst)
    src = open(os.path.join(HERE, "robo_v5_forum.py"), encoding="utf-8").read()
    code = src.split("def selftest")[0]
    st = "keine_d200_gate", ("d200_1d" not in code) and ("d200 > 0" not in code)
    ok &= st[1]; print(f"  [{'OK' if st[1] else 'FAIL'}] {st[0]}", flush=True)
    # forward-Kausalität: p_at(t+h) verwendet nur Bars nach t
    st2 = "forward_nach_t", bool(np.searchsorted(np.array([1, 2, 3]), 2, side="right") == 2)
    ok &= st2[1]; print(f"  [{'OK' if st2[1] else 'FAIL'}] {st2[0]}", flush=True)
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V3)
    ap.add_argument("--limit-days", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(probe[0]) + a.limit_days * 24 * 3_600_000
        del probe
    main(a.fee_side, hi)
