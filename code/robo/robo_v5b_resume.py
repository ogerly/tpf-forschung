#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v5b_resume.py — v5b-FORTSETZUNG (WP-026 §13.5; Fortführung 2026-11-26)

Der v5b-Volllauf (robo_v5b_llm.py, 2026-11-26 ~08:45 UTC) brach nach 98/113 Momenten
(882/1.017 LLM-Calls, letzter Call c0882 @ 2020-05-15 00:00 UTC) ab — kein Report.
Dieses Tool FÜHRT DEN LAUF FORT (D-4: Fortsetzen statt Teil-Ergebnis):

  1. MOMENT-GRID neu berechnen (deterministisch: v3-Decision-Paths aller 9 Bots,
     identisch zum Original-Lauf) und gegen die 882 Audit-Files verifizieren
     (98 Momente × 9 Bots, Bot-Reihenfolge = V3_BOTS).
  2. ZUSTAND REKONSTRUIEREN: Engine-Replay der protokollierten LLM-Aktionen
     (BUY/SELL/HOLD) durch dieselbe Engine (Account: Verlust-Verbot, Deckel, Fee,
     volle USDT). VERGLEICH je Call:
       (a) rekonstruierter User-Prompt == gespeichertes user_prompt (882/882 exakt)
       (b) rekonstruiertes executed == gespeichertes executed (882/882)
     → Prompt-Identität beweist: Modell-Lesart (amp/dur/Bein), Bot-Status
     (pos/entry/Deckel) und Forum-Kontext (heard) sind bit-genau rekonstruiert.
  3. FORUM-TRANSKRIPT zusammenstellen: Momente 1–80 aus forum.json (Cross-Check
     gegen calls/), Momente 81–98 aus calls/ (gleiche Struktur wie moment_log).
  4. MOMENTE 99–113 FAHREN: identische Prompt-Konstruktion + Engine wie im
     Original (robo_v5b_llm.main), Live-Calls an LM Studio, Call-Nummerierung
     fortgesetzt (c0883…c1017), Abort-Guard bei > 30 % Parse-Fails.
  5. REPORT: forum.json (113 Momente) + report.json + summary.md — exakt das
     Format des Originals, Manifest mit Split-Hinweis (auditierbar).

OUT: out/robo/forum_v5b/{forum.json, report.json, summary.md, calls/c0883…c1017.json}
     — die 882 Original-Calls + v1…v5a-Artefakte bleiben unangetastet.
"""
from __future__ import annotations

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

from robo_sim import Market, Account, fmt_utc, group_of  # noqa: E402
from robo_v3 import build_signal, CADENCE, V3_BOTS, FEE_SIDE_V3  # noqa: E402
from robo_v5_forum import bot_decision_path  # noqa: E402
from robo_v5b_llm import (  # noqa: E402
    LM_BASE, LM_URL, MODEL, OUT_DIR, CALLS_DIR, PERSONA, SYSTEM,
    llm_call, parse_bot_reply, model_state_at,
)


def load_existing_calls() -> list[dict]:
    """Alle c-Files (nur c0*-Präfix, keine m*-Smoke-Relikte) sortiert laden."""
    files = sorted(f for f in os.listdir(CALLS_DIR)
                   if f.startswith("c0") and f.endswith(".json"))
    out = []
    for f in files:
        with open(os.path.join(CALLS_DIR, f), encoding="utf-8") as fh:
            d = json.load(fh)
        d["_file"] = f
        out.append(d)
    return out


def replay(states: dict, accs: dict, t: int, p_exec: float, ms: dict,
           heard: list, bot: str, action: str, reason: str, fee_side: float) -> tuple[str, str | None]:
    """EXAKTE Engine-Logik von robo_v5b_llm.main (BUY/SELL-Execution) + identische
     Prompt-Konstruktion. Returns (prompt, executed)."""
    st = states[bot]
    heard_line = "\n".join(f"- {hr}: {hs} → {ha}" for hr, hs, ha in heard) or "(du bist der Erste)"
    status = f"{st['pos']}"
    if st["entry"] is not None:
        status += f" · Einstieg {st['entry']:,.0f}"
    status += f" · Deckel {('%.0f' % st['cap']) if st['cap'] else '—'}"
    prompt = (
        f"DU BIST: {bot} ({CADENCE[group_of(bot)][0]}-Takt, {PERSONA[bot[-1]]})\n"
        f"Moment: {fmt_utc(t)} · BTC-Kurs: {p_exec:,.0f} USDT\n"
        f"Modell-Lesart (12h): Bein {ms['bein']} · Restweg(amp): "
        f"{('%.3f' % ms['amp_pct']) + ' %' if ms['amp_pct'] is not None else '—'} · "
        f"Restdauer: {('%.0f' % ms['dur_min']) + ' min' if ms['dur_min'] is not None else '—'}\n"
        f"Dein Status: {status}\n"
        f"Das Forum bisher:\n{heard_line}\n"
        "→ Deine Einschätzung und deine Entscheidung (JSON)."
    )
    a = action
    executed = None
    if a == "BUY" and st["pos"] == "geparkt" and accs[bot].usdt > 0 and \
            (st["cap"] is None or p_exec <= st["cap"]):
        if accs[bot].buy("FULL", p_exec, t, f"LLM-Forum: {reason}", None, forced_full=True):
            st["pos"] = "im Markt"
            st["entry"] = p_exec
            executed = "BUY"
    elif a == "SELL" and st["pos"] == "im Markt" and accs[bot].never_loss_ok(p_exec):
        accs[bot].sell(p_exec, t, f"LLM-Forum: {reason}")
        st["cap"] = round(p_exec * (1 - fee_side) ** 2, 2)
        st["pos"] = "geparkt"
        st["entry"] = None
        executed = "SELL"
    return prompt, executed


def main(fee_side: float = FEE_SIDE_V3) -> dict:
    t_start = time.time()
    print(f"[resume] lade Markt + Frozen-Modell … ({time.time()-t_start:.0f}s)", flush=True)
    mk = Market()
    sig = build_signal(mk)
    t_hi = mk.t1_end
    exec_t = mk.exec_t

    def p_exec_at(t: int) -> float:
        return float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])

    # --- 1. Moment-Grid (deterministisch, identisch zum Original-Lauf) ---
    all_records = {}
    for r in V3_BOTS:
        _, records = bot_decision_path(mk, sig, r, fee_side, t_hi)
        all_records[r] = records
    moments = sorted({rec["t"] for recs in all_records.values() for rec in recs})
    print(f"[resume] Grid: {len(moments)} Momente · Fenster {fmt_utc(mk.t0)} → {fmt_utc(t_hi)}",
          flush=True)

    # --- 2. Bestehende Calls laden + Grid-Konsistenz ---
    calls = load_existing_calls()
    n_done = 0
    for mi, t in enumerate(moments):
        if (mi + 1) * 9 > len(calls):
            break
        n_done = mi + 1
    print(f"[resume] bestehende Calls: {len(calls)} = {n_done} Momente × 9 "
          f"{'✅' if len(calls) == 9 * n_done else '⚠ NICHT ganzzahlig!'}", flush=True)
    if len(calls) != 9 * n_done:
        raise RuntimeError(f"Call-Anzahl {len(calls)} kein Vielfaches von 9 — Abbruch")
    if n_done >= len(moments):
        raise RuntimeError("Grid kleiner als bestehende Calls — Invarianz verletzt, Abbruch")

    # --- 3. Replay + Verifikation (Prompt-Identität + executed-Identität) ---
    states = {r: {"pos": "geparkt", "entry": None, "cap": None} for r in V3_BOTS}
    accs = {r: Account(r, fee_side) for r in V3_BOTS}
    prompt_ok = exec_ok = 0
    first_mismatch = None
    heard: list = []
    for i, c in enumerate(calls):
        mi = i // 9
        if i % 9 == 0:
            heard = []          # Original: je Moment frisches „gehört" (erste Zeile „du bist der Erste")
        r = V3_BOTS[i % 9]
        t = moments[mi]
        if c["_file"] != f"c{i+1:04d}_{t}_{r}.json":
            first_mismatch = f"Dateinamen-Drift bei {c['_file']} (erwartet c{i+1:04d}_{t}_{r}.json)"
            break
        ms = model_state_at(sig, t)
        p_exec = p_exec_at(t)
        prompt, executed = replay(states, accs, t, p_exec, ms, heard, r,
                                  c["llm_action"], c["reason"], fee_side)
        if prompt == c.get("user_prompt"):
            prompt_ok += 1
        if executed == c.get("executed"):
            exec_ok += 1
        if (prompt != c.get("user_prompt")) or (executed != c.get("executed")):
            first_mismatch = (f"Call {c['_file']}: prompt_match={prompt == c.get('user_prompt')} "
                              f"executed_match={executed == c.get('executed')} "
                              f"({c['llm_action']} → {executed})")
            break
        heard.append((r, c["sage"], c["llm_action"]))
    if n_done and (first_mismatch or prompt_ok < 9 * n_done or exec_ok < 9 * n_done):
        raise RuntimeError(f"REPLAY-VERGLEICH SAGT NEIN: {first_mismatch} "
                           f"(prompt {prompt_ok}/{9*n_done} · executed {exec_ok}/{9*n_done}) — Abbruch")
    print(f"[resume] REPLAY VERIFIZIERT: Prompt-Identität {prompt_ok}/{9*n_done} · "
          f"executed-Identität {exec_ok}/{9*n_done} ✅ — Zustand rekonstruiert "
          f"(Endzustand je Bot: " +
          ", ".join(f"{r}={states[r]['pos']}{'(entry %.0f)' % states[r]['entry'] if states[r]['entry'] else ''}"
                    for r in V3_BOTS[:3]) + " …)", flush=True)

    # --- 4. Forum-Transkript (Momente 1–n_done) ---
    forum: list = []
    fj_path = os.path.join(OUT_DIR, "forum.json")
    if os.path.exists(fj_path):
        with open(fj_path, encoding="utf-8") as f:
            fj = json.load(f)
        if isinstance(fj, list) and len(fj) == min(n_done, 80) and \
                all(fj[k]["t"] == moments[k] for k in range(len(fj))):
            # Cross-Check: Bot-Felder gegen calls/
            bad = 0
            for k in range(len(fj)):
                for j, b in enumerate(fj[k]["bots"]):
                    c = calls[k * 9 + j]
                    if (b["bot"], b["sage"], b["llm_action"], b["executed"]) != \
                       (c["bot"], c["sage"], c["llm_action"], c["executed"]):
                        bad += 1
            if bad == 0:
                forum = fj
                print(f"[resume] forum.json: {len(fj)} Momente übernommen (Cross-Check grün)",
                      flush=True)
    if len(forum) < n_done:
        have = len(forum)
        for k in range(have, n_done):
            ms = model_state_at(sig, moments[k])
            p = p_exec_at(moments[k])
            bots = []
            for j in range(9):
                c = calls[k * 9 + j]
                bots.append({"bot": c["bot"], "sage": c["sage"], "llm_action": c["llm_action"],
                             "reason": c["reason"], "executed": c["executed"],
                             "raw": c.get("raw", ""), "error": c.get("error"),
                             "user_prompt": c.get("user_prompt", "")})
            forum.append({"t": moments[k], "model_state": ms, "price": round(p, 2),
                          "bots": bots})
        print(f"[resume] Forum ergänzt: Momente {have+1}–{n_done} aus calls/ rekonstruiert",
              flush=True)
    parse_fail_existing = sum(1 for c in calls if c.get("error") or
                              str(c.get("sage", "")).startswith("PARSE-FAIL"))

    # --- 5. Momente n_done+1 … 113: Live-Calls (identische Prompt-Konstruktion) ---
    call_i = 9 * n_done
    parse_fail = parse_fail_existing
    new_calls = 0
    heard = []
    for mi in range(n_done, len(moments)):
        t = moments[mi]
        ms = model_state_at(sig, t)
        p_exec = p_exec_at(t)
        heard = []
        moment_log = {"t": t, "model_state": ms, "price": round(p_exec, 2), "bots": []}
        for r in V3_BOTS:
            call_i += 1
            st = states[r]
            heard_line = "\n".join(f"- {hr}: {hs} → {ha}" for hr, hs, ha in heard) or "(du bist der Erste)"
            status = f"{st['pos']}"
            if st["entry"] is not None:
                status += f" · Einstieg {st['entry']:,.0f}"
            status += f" · Deckel {('%.0f' % st['cap']) if st['cap'] else '—'}"
            user = (
                f"DU BIST: {r} ({CADENCE[group_of(r)][0]}-Takt, {PERSONA[r[-1]]})\n"
                f"Moment: {fmt_utc(t)} · BTC-Kurs: {p_exec:,.0f} USDT\n"
                f"Modell-Lesart (12h): Bein {ms['bein']} · Restweg(amp): "
                f"{('%.3f' % ms['amp_pct']) + ' %' if ms['amp_pct'] is not None else '—'} · "
                f"Restdauer: {('%.0f' % ms['dur_min']) + ' min' if ms['dur_min'] is not None else '—'}\n"
                f"Dein Status: {status}\n"
                f"Das Forum bisher:\n{heard_line}\n"
                "→ Deine Einschätzung und deine Entscheidung (JSON)."
            )
            reply, raw, err = None, None, None
            for attempt in (1, 2):
                try:
                    raw = llm_call(SYSTEM, user)
                    reply = parse_bot_reply(raw)
                    err = None
                    break
                except Exception as ex:
                    err = str(ex)
                    reply = None
            if reply is None:
                parse_fail += 1
                reply = {"sage": f"PARSE-FAIL: {err[:150]}", "action": "HOLD", "reason": "PARSE-FAIL"}
            a = reply["action"]
            executed = None
            if a == "BUY" and st["pos"] == "geparkt" and accs[r].usdt > 0 and \
                    (st["cap"] is None or p_exec <= st["cap"]):
                if accs[r].buy("FULL", p_exec, t, f"LLM-Forum: {reply['reason']}", None,
                               forced_full=True):
                    st["pos"] = "im Markt"
                    st["entry"] = p_exec
                    executed = "BUY"
            elif a == "SELL" and st["pos"] == "im Markt" and accs[r].never_loss_ok(p_exec):
                accs[r].sell(p_exec, t, f"LLM-Forum: {reply['reason']}")
                st["cap"] = round(p_exec * (1 - fee_side) ** 2, 2)
                st["pos"] = "geparkt"
                st["entry"] = None
                executed = "SELL"
            bot_log = {"bot": r, "sage": reply["sage"], "llm_action": a,
                       "reason": reply["reason"], "executed": executed,
                       "raw": (raw or "")[:1500], "error": err,
                       "user_prompt": user}
            moment_log["bots"].append(bot_log)
            heard.append((r, reply["sage"], a))
            new_calls += 1
            with open(os.path.join(CALLS_DIR, f"c{call_i:04d}_{t}_{r}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(bot_log, f, ensure_ascii=False, indent=1)
        forum.append(moment_log)
        acts = " ".join(f"{x['bot'][-1]}:{x['llm_action'][0]}" for x in moment_log["bots"])
        print(f"   [{mi+1}/{len(moments)}] {fmt_utc(t)} | {acts} "
              f"(parse_fail={parse_fail}, {time.time()-t_start:.0f}s)", flush=True)
        # Abort-Guard auf die NEUEN Calls: > 30 % Parse-Fails = Studio-Problem
        if new_calls >= 9 and (parse_fail - parse_fail_existing) / new_calls > 0.30:
            raise RuntimeError(f"Abort: > 30 % Parse-Fails in neuen Calls — Studio-Problem?")
        # Fortschritt-Sicherung je Moment
        with open(fj_path, "w", encoding="utf-8") as f:
            json.dump(forum, f, ensure_ascii=False, indent=1)

    # --- 6. Report (Original-Format + Split-Hinweis) ---
    p_end = p_exec_at(t_hi)
    out = {}
    for r in V3_BOTS:
        acc = accs[r]
        out[r] = {"end_usdt": round(acc.value_usdt(p_end), 2),
                  "trades": acc.n_trades, "fees_usdt": round(acc.fees_paid_usdt, 4)}
    rows = sorted(out.items(), key=lambda kv: kv[1]["end_usdt"], reverse=True)
    with open(fj_path, "w", encoding="utf-8") as f:
        json.dump(forum, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"manifest": {"version": "robo-v5b-llm-forum-sequenziell",
                                "lm": {"base": LM_BASE, "model": MODEL, "temperature": 0},
                                "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
                                "moments": len(moments), "llm_calls": call_i,
                                "parse_fail": parse_fail,
                                "principle": "P-1/P-2/P-3 (WP-026 §13)",
                                "split_run": {
                                    "part1": f"{9*n_done} Calls aus dem Volllauf 2026-11-26 "
                                             f"(abgebrochen nach Moment {n_done}, unangetastet)",
                                    "part2": f"{new_calls} Calls resumed 2026-11-26 "
                                             f"(robo_v5b_resume.py, D-4)",
                                    "replay_verification": f"Prompt-Identität {9*n_done}/{9*n_done} · "
                                                          f"executed-Identität {9*n_done}/{9*n_done}"}},
                   "robots": dict(rows)}, f, ensure_ascii=False, indent=1)

    lines = ["# Roboter-Austausch v5b — sequenzielles LLM-Forum (WP-026 §13.4)", "",
             f"**LM Studio:** {LM_BASE} · {MODEL} · temperature 0 · "
             f"**Momente:** {len(moments)} · **LLM-Calls:** {call_i} · "
             f"**Parse-Fails:** {parse_fail} · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)}", "",
             "> **Split-Run (D-4):** Teil 1 = 882 Calls des Volllaufs (abgebrochen nach "
             "Moment 98, unangetastet) · Teil 2 = 135 Calls resumed (Zustand per "
             "Engine-Replay rekonstruiert, Prompt- + executed-Identität 882/882 verifiziert).", "",
             "## Ergebnis (Score = End-USDT)", "",
             "| Rang | Bot | End-USDT | Trades | Fees |", "|---|---|---|---|---|"]
    for k, (r, res) in enumerate(rows, 1):
        lines.append(f"| {k} | {r} | {res['end_usdt']:,.2f} | {res['trades']} | {res['fees_usdt']:.2f} |")
    try:
        v3 = json.load(open(os.path.join(TPF_ROOT, "out", "robo", "robo_report_v3.json")))["robots"]
        lines += ["", "## Vergleich v3 (mechanisch, gleiches Modell, gleiche Grid)"]
        for r in V3_BOTS:
            d = out[r]["end_usdt"] - v3[r]["end_value_usdt"]
            lines.append(f"- **{r}:** v3 {v3[r]['end_value_usdt']:,.2f} $ → v5b {out[r]['end_usdt']:,.2f} $ "
                         f"({d:+,.2f} $)")
    except Exception:
        pass
    lines += ["", "## Forum-Auszug (Transkripte: `forum.json` / `calls/`)", ""]
    for ml in forum[:5]:
        lines.append(f"**{fmt_utc(ml['t'])}** · Kurs {ml['price']:,.0f} · "
                     f"Modell: {ml['model_state']['bein']} "
                     f"{('%.2f%%' % ml['model_state']['amp_pct']) if ml['model_state']['amp_pct'] is not None else ''}")
        for b in ml["bots"]:
            ex = f" → **{b['executed']}**" if b["executed"] else " (nicht ausgeführt)"
            lines.append(f"- {b['bot']}: „{b['sage']}“ → {b['llm_action']} ({b['reason']}){ex}")
        lines.append("")
    lines += ["> Jede LLM-Antwort + Prompt: `out/robo/forum_v5b/calls/` (voll auditierbar) · "
              "LLM = Medium + Geist des Austauschs · Engine = Kapital-Regeln (Verlust-Verbot, "
              "Deckel, Fee, volle USDT)."]
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[resume] FERTIG in {time.time()-t_start:.0f}s "
          f"(calls gesamt={call_i}, neu={new_calls}, parse_fail={parse_fail}) "
          f"→ {os.path.join(OUT_DIR, 'summary.md')}", flush=True)
    return {"summary": os.path.join(OUT_DIR, "summary.md")}


if __name__ == "__main__":
    main()
