#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v5b_llm.py — v5b: LLM-vermittelter Roboter-Austausch (WP-026 §13.4; NUTZER 2026-11-26)

„im grunde müssen die roboter sich austauschen können. das wäre ein versuch."

DESIGN (sequenzielles Forum):
  - Entscheidungs-Grid = v5a-Momente (113 Augenblicke, in denen ein Mechanik-Bot
    BUY/SELL-Intention bildet) — identisches Grid für alle 9 Bots.
  - JE Moment: die 9 Bots sprechen in fixer Reihenfolge (G1-H → … → G3-0).
    Jeder Bot HÖRT, was die Bots vor ihm gesagt haben (sage + Entscheidung),
    und trifft dann seine eigene Entscheidung:
        {"sage": "max 15 Wörter", "action": "BUY|SELL|HOLD", "reason": "max 8 Wörter"}
  - LLM = Medium + Geist: LM Studio @ 127.0.0.1:1234, qwen/qwen3.8-27b, temperature 0.
  - ENTSCHEIDUNGS-BASIS (strenge, P-1): NUR die gegebene Modell-Lesart (12h-Bein,
    amp, dur) + eigene Persönlichkeit + das Gehörte. Externe Markt-Regeln verboten.
  - AUSFÜHRUNG: identische Engine (Account, Fee 0,4 % RT, Verlust-Verbot, Deckel,
    volle USDT, 1m-Fill) — das LLM entscheidet, die Engine erzwingt die Kapital-Regeln.
  - Audit: jeder LLM-Call unter forum_v5b/calls/ · Forum-Transkript: forum.json/.md

OUT: out/robo/forum_v5b/{report.json, summary.md, forum.json, forum.md, calls/*.json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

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
from robo_v5_forum import bot_decision_path  # noqa: E402
import phase_d_modeling as pdm  # noqa: E402

LM_BASE = os.environ.get("LM_BASE", "http://127.0.0.1:1234")
LM_URL = LM_BASE.rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("LM_MODEL", "qwen/qwen3.8-27b")
OUT_DIR = os.path.join(TPF_ROOT, "out", "robo", "forum_v5b")
CALLS_DIR = os.path.join(OUT_DIR, "calls")

PERSONA = {
    "H": "reaktiv — Schwelle 0,4 % Restweg",
    "M": "ausgewogen — Schwelle 0,8 % Restweg",
    "0": "geduldig — Schwelle 1,6 % Restweg, und ich handle nur Moves mit Restdauer ≥ 7 Tage",
}
SYSTEM = (
    "Du bist EINS von 9 autonomen Handels-Bots (BTC/USDT) in einem Forum, das bei jedem "
    "Entscheidungs-Moment zusammentritt. Die Bots sprechen in fester Reihenfolge; du hörst, "
    "was die Bots vor dir gesagt haben, und dann triffst DU deine eigene, unabhängige "
    "Entscheidung.\n\n"
    "DEINE PERSONA-SEMANTIK (gilt für alle Bots):\n"
    "- SCHWELLE = deine Confidence: die MINIMALE Restweg-amp des Modells, die du für ein "
    "Signal hältst. Amp unter deiner Schwelle = kein Signal.\n"
    "- GEDULD = deine AUSSTIEGS-Geduld: wieviele konsekutive abwärts-Bars du tolerierst, "
    "bevor du verkaufst. (Geduld betrifft NUR den Ausstieg — sie gilt NICHT für den "
    "Einstieg! Wer bei Signal kauft, kauft sofort.)\n"
    "- Spalte 0 zusätzlich: nur Moves mit Restdauer ≥ 7 Tage.\n\n"
    "ENTSCHEIDUNGS-BASIS (STRENG): NUR die gegebene Modell-Lesart (12h-Bein, Restweg-amp, "
    "Restdauer-dur) + deine eigene Persönlichkeit. VERBOTEN: externe Markt-Regeln "
    "(MA-Gates, Support/Resistance, News, Kursprognosen jenseits der Modell-Lesart).\n"
    "Das Gehörte ist KONTEXT, kein Befehl — du entscheidest unabhängig, nicht nach "
    "Mehrheit. Ein Bot, der im Markt ist, kann nur SELL oder HOLD wählen.\n\n"
    "KAPITAL-REGELN (alle Bots, von der Engine erzwungen): Start 1.000 USDT · "
    "Verlust-Verbot (kein Verkauf unter Break-Even) · Deckel (Re-Entry nur ≤ Sale × 0,996) "
    "· volle USDT je Kauf.\n\n"
    "AUSGABE (STRENG, reines JSON, kein Markdown): "
    '{"sage": "max 15 Wörter: deine Einschätzung", '
    '"action": "BUY|SELL|HOLD", "reason": "max 8 Wörter"}'
)


def llm_call(system: str, user: str, timeout: int = 120) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "temperature": 0, "max_tokens": 3000,
                       "thinking": {"type": "disabled"}}).encode("utf-8")
    req = urllib.request.Request(LM_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    ch = data["choices"][0]
    content = ch["message"].get("content") or ""
    if not content.strip():
        raise ValueError(f"leere Antwort (finish_reason={ch.get('finish_reason')}, "
                         f"usage={data.get('usage', {})})")
    return content


def parse_bot_reply(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e <= s:
        raise ValueError(f"kein JSON in Antwort: {text[:200]!r}")
    obj = json.loads(t[s:e + 1])
    a = str(obj.get("action", "HOLD")).upper()
    return {"sage": str(obj.get("sage", ""))[:300],
            "action": a if a in ("BUY", "SELL", "HOLD") else "HOLD",
            "reason": str(obj.get("reason", ""))[:200]}


def model_state_at(sig, t: int) -> dict:
    T12, tt12, dirb, amp, dur = sig
    j = int(np.searchsorted(tt12, t, side="right")) - 1
    if j < 0:
        return {"bein": "—", "amp_pct": None, "dur_min": None}
    return {"bein": ("aufwärts" if dirb[j] == 1.0 else "abwärts"),
            "amp_pct": round(float(amp[j]) * 100, 3) if np.isfinite(amp[j]) else None,
            "dur_min": round(float(dur[j]), 1) if np.isfinite(dur[j]) else None}


def main(fee_side: float, t_hi: int | None = None, limit: int | None = None) -> dict:
    os.makedirs(CALLS_DIR, exist_ok=True)
    t_start = time.time()
    print(f"[robo_v5b] LM Studio @ {LM_URL} · Modell {MODEL} · sequenzielles Forum",
          flush=True)
    mk = Market()
    sig = build_signal(mk)
    if t_hi is None:
        t_hi = mk.t1_end

    all_records = {}
    for r in V3_BOTS:
        _, records = bot_decision_path(mk, sig, r, fee_side, t_hi)
        all_records[r] = records
    moments = sorted({rec["t"] for recs in all_records.values() for rec in recs})
    if limit:
        moments = moments[:limit]
    n_calls = len(moments) * len(V3_BOTS)
    print(f"[robo_v5b] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · "
          f"Momente: {len(moments)} · LLM-Calls: {n_calls}", flush=True)

    exec_t = mk.exec_t

    def p_exec_at(t: int) -> float:
        return float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])

    states = {r: {"pos": "geparkt", "entry": None, "cap": None} for r in V3_BOTS}
    accs = {r: Account(r, fee_side) for r in V3_BOTS}
    forum = []
    parse_fail = 0
    call_i = 0

    for mi, t in enumerate(moments, 1):
        ms = model_state_at(sig, t)
        p_exec = p_exec_at(t)
        heard = []
        moment_log = {"t": t, "model_state": ms, "price": round(p_exec, 2), "bots": []}
        for r in V3_BOTS:
            call_i += 1
            st = states[r]
            heard_line = "\n".join(
                f"- {hr}: {hs} → {ha}" for hr, hs, ha in heard) or "(du bist der Erste)"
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
            # Ausführung (Engine erzwingt Kapital-Regeln)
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
            with open(os.path.join(CALLS_DIR, f"c{call_i:04d}_{t}_{r}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(bot_log, f, ensure_ascii=False, indent=1)
        forum.append(moment_log)
        acts = " ".join(f"{x['bot'][-1]}:{x['llm_action'][0]}" for x in moment_log["bots"])
        print(f"   [{mi}/{len(moments)}] {fmt_utc(t)} | {acts} "
              f"(parse_fail={parse_fail})", flush=True)
        # Fortschritt-Sicherung (alle 20 Momente)
        if mi % 20 == 0:
            with open(os.path.join(OUT_DIR, "forum.json"), "w", encoding="utf-8") as f:
                json.dump(forum, f, ensure_ascii=False, indent=1)
        # Abort-Guard: > 30 % Parse-Fails = Studio-Problem
        if call_i >= 27 and parse_fail / call_i > 0.30:
            raise RuntimeError(f"Abort: {parse_fail}/{call_i} Parse-Fails (> 30 %) — Studio-Problem?")

    # Auswertung
    p_end = p_exec_at(t_hi)
    out = {}
    for r in V3_BOTS:
        acc = accs[r]
        out[r] = {"end_usdt": round(acc.value_usdt(p_end), 2),
                  "trades": acc.n_trades, "fees_usdt": round(acc.fees_paid_usdt, 4)}
    rows = sorted(out.items(), key=lambda kv: kv[1]["end_usdt"], reverse=True)
    with open(os.path.join(OUT_DIR, "forum.json"), "w", encoding="utf-8") as f:
        json.dump(forum, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"manifest": {"version": "robo-v5b-llm-forum-sequenziell",
                                "lm": {"base": LM_BASE, "model": MODEL, "temperature": 0},
                                "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
                                "moments": len(moments), "llm_calls": call_i,
                                "parse_fail": parse_fail,
                                "principle": "P-1/P-2/P-3 (WP-026 §13)"},
                   "robots": dict(rows)}, f, ensure_ascii=False, indent=1)

    lines = ["# Roboter-Austausch v5b — sequenzielles LLM-Forum (WP-026 §13.4)", "",
             f"**LM Studio:** {LM_BASE} · {MODEL} · temperature 0 · "
             f"**Momente:** {len(moments)} · **LLM-Calls:** {call_i} · "
             f"**Parse-Fails:** {parse_fail} · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)}", "",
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
    print(f"[robo_v5b] fertig in {time.time()-t_start:.0f}s "
          f"(calls={call_i}, parse_fail={parse_fail}) → {os.path.join(OUT_DIR, 'summary.md')}",
          flush=True)
    return {"summary": os.path.join(OUT_DIR, "summary.md")}


def selftest() -> bool:
    print("=== robo_v5b SELFTEST ===", flush=True)
    ok = True
    t1 = '```json\n{"sage": "Modell aufwärts, Restweg reicht", "action": "buy", ' \
         '"reason": "Restweg über Schwelle"}\n```'
    d1 = parse_bot_reply(t1)
    st = "s1_parse_fences", d1["action"] == "BUY" and "Restweg" in d1["sage"]
    ok &= st[1]; print(f"  [{'OK' if st[1] else 'FAIL'}] {st[0]}", flush=True)
    d2 = parse_bot_reply('Text. {"action": "FUNKY", "sage": "x", "reason": "y"} Text.')
    st = "s2_unknown_action", d2["action"] == "HOLD"
    ok &= st[1]; print(f"  [{'OK' if st[1] else 'FAIL'}] {st[0]}", flush=True)
    try:
        parse_bot_reply("kein json")
        st = "s3_parse_fail_raises", False
    except ValueError:
        st = "s3_parse_fail_raises", True
    ok &= st[1]; print(f"  [{'OK' if st[1] else 'FAIL'}] {st[0]}", flush=True)
    try:
        with urllib.request.urlopen(LM_BASE + "/v1/models", timeout=5) as r:
            models = json.loads(r.read())["data"]
        st = "s4_lm_studio", any(m["id"] == MODEL for m in models), f"({len(models)} Modelle)"
    except Exception as ex:
        st = "s4_lm_studio", False, f"(nicht erreichbar: {ex})"
    ok &= st[1]
    print(f"  [{'OK' if st[1] else 'FAIL'}] {st[0]} {st[2]}", flush=True)
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V3)
    ap.add_argument("--limit", type=int, default=0, help="nur die ersten N Momente (Test)")
    ap.add_argument("--limit-days", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(probe[0]) + a.limit_days * 24 * 3_600_000
        del probe
    main(a.fee_side, hi, a.limit or None)
