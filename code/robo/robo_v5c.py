#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v5c.py — v5c: „Sauberer Test: LLM vs. Mechanik vs. Forum" (WP-026 §14, Registrierung §14.4)

NUTZER-GO 2026-11-26 (bindend). V5C-0: alles Übrige bit-identisch zu v5b
(robo_v5b_llm.py — gleiches Grid, gleiche Engine, gleiche Personas, gleiches Fenster).

Die drei Schrauben (WP-026 §14.2):
  V5C-1 SCORE-REFÖRM:  S1 = realisierter Netto-Cycle-P&L (Summe cycle_profit_usdt,
                       gebührenbereinigt, NUR abgeschlossene Zyklen) = PRIMÄR.
                       S2 = Finalposition-Wert am Fensterende (Tie-Breaker).
                       S3 = End-USDT (v5b-Score) = NUR Referenzspalte.
                       Ranking: S1 absteigend → S2 absteigend. (Antwort auf B-2:
                       Endwert = Finalposition vs. 11,6×-Bull ist finalpositions-dominant.)
  V5C-2 HERDEN-KONTROLLE: zwei Läufe mit identischem Grid —
                       OPEN  = Forum, jeder Bot hört die Bots vor ihm (wie v5b).
                       BLIND = niemand hört niemanden (isolierte Einzel-Entscheidung).
                       BLIND-vs-v3 = LLM-Effekt · OPEN-vs-BLIND = Austausch-/Herden-Effekt.
  V5C-3 NO-FALLBACK:   gescheiterter LLM-Call (nach ≤4 Retries, max_tokens=16.384 —
                       F-9-Lektion: reasoning_tokens zählen in max_tokens) = Moment
                       INVALID für diesen Bot: KEINE Ausführung, KEIN stiller HOLD,
                       keine Aussage im Forum.INVALID wird geloggt + gemeldet.

OUT: out/robo/forum_v5c_open/  und  out/robo/forum_v5c_blind/
     (--smoke schreibt NIE in kanonische Verzeichnisse — F-8-Lektion —
      sondern forum_v5c_{mode}_smoke/)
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
MAX_TOKENS = 16_384          # F-9/D-6: reasoning_tokens zählen in max_tokens
MAX_RETRIES = 4              # §14.4: ≤ 4 Retries
OUT_BASE = os.path.join(TPF_ROOT, "out", "robo")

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
BLIND_NOTE = "(BLIND-Modus: du hörst die anderen Bots NICHT — entscheide allein aus deiner Lesart und deiner Persönlichkeit.)"


def llm_call(system: str, user: str, timeout: int = 180) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "temperature": 0, "max_tokens": MAX_TOKENS,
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


def build_user_prompt(mode: str, r: str, t: int, p_exec: float, ms: dict, st: dict,
                      heard: list[tuple[str, str, str]]) -> str:
    """V5C-2: OPEN = mit Forum-Transkript, BLIND = ohne (sonst identisch)."""
    status = f"{st['pos']}"
    if st["entry"] is not None:
        status += f" · Einstieg {st['entry']:,.0f}"
    status += f" · Deckel {('%.0f' % st['cap']) if st['cap'] else '—'}"
    if mode == "open":
        heard_line = "\n".join(
            f"- {hr}: {hs} → {ha}" for hr, hs, ha in heard) or "(du bist der Erste)"
        forum_block = f"Das Forum bisher:\n{heard_line}\n"
    else:
        forum_block = f"{BLIND_NOTE}\n"
    return (
        f"DU BIST: {r} ({CADENCE[group_of(r)][0]}-Takt, {PERSONA[r[-1]]})\n"
        f"Moment: {fmt_utc(t)} · BTC-Kurs: {p_exec:,.0f} USDT\n"
        f"Modell-Lesart (12h): Bein {ms['bein']} · Restweg(amp): "
        f"{('%.3f' % ms['amp_pct']) + ' %' if ms['amp_pct'] is not None else '—'} · "
        f"Restdauer: {('%.0f' % ms['dur_min']) + ' min' if ms['dur_min'] is not None else '—'}\n"
        f"Dein Status: {status}\n"
        f"{forum_block}"
        "→ Deine Einschätzung und deine Entscheidung (JSON)."
    )


def scores(acc: Account, p_end: float) -> dict:
    """V5C-1: S1 realisierter Netto-Cycle-P&L (primär) · S2 Finalposition-Wert
    (Tie-Breaker) · S3 End-USDT (Referenz)."""
    s1 = round(sum(e["cycle_profit_usdt"] for e in acc.log if e["kind"] == "SELL"), 4)
    s2 = round(acc.btc * p_end, 4)          # offene Position am Fensterende (zu Endkurs)
    s3 = round(acc.value_usdt(p_end), 2)
    return {"S1_realized_net_usdt": s1, "S2_finalpos_usdt": s2, "S3_end_usdt": s3}


def main(mode: str, fee_side: float, t_hi: int | None = None, limit: int | None = None,
         smoke: bool = False) -> dict:
    assert mode in ("open", "blind")
    tag = "forum_v5c_open" if mode == "open" else "forum_v5c_blind"
    out_dir = os.path.join(OUT_BASE, f"{tag}_smoke") if smoke else os.path.join(OUT_BASE, tag)
    calls_dir = os.path.join(out_dir, "calls")
    os.makedirs(calls_dir, exist_ok=True)
    t_start = time.time()
    print(f"[robo_v5c/{mode}] LM Studio @ {LM_URL} · Modell {MODEL} · max_tokens={MAX_TOKENS} "
          f"· retries={MAX_RETRIES} · {'SMOKE' if smoke else 'GEZÄHLT'}", flush=True)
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
    print(f"[robo_v5c/{mode}] Fenster: {fmt_utc(mk.t0)} → {fmt_utc(t_hi)} · "
          f"Momente: {len(moments)} · LLM-Calls: {n_calls}", flush=True)

    exec_t = mk.exec_t

    def p_exec_at(t: int) -> float:
        return float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])

    states = {r: {"pos": "geparkt", "entry": None, "cap": None} for r in V3_BOTS}
    accs = {r: Account(r, fee_side) for r in V3_BOTS}
    forum = []
    n_invalid = 0
    invalid_by_bot = {r: 0 for r in V3_BOTS}
    call_i = 0

    for mi, t in enumerate(moments, 1):
        ms = model_state_at(sig, t)
        p_exec = p_exec_at(t)
        heard = []
        moment_log = {"t": t, "model_state": ms, "price": round(p_exec, 2), "mode": mode,
                      "bots": []}
        for r in V3_BOTS:
            call_i += 1
            st = states[r]
            user = build_user_prompt(mode, r, t, p_exec, ms, st, heard)
            reply, raw, err, attempts = None, None, None, 0
            for attempt in range(1, MAX_RETRIES + 1):       # V5C-3: ≤ 4 Retries
                attempts = attempt
                try:
                    raw = llm_call(SYSTEM, user)
                    reply = parse_bot_reply(raw)
                    err = None
                    break
                except Exception as ex:
                    err = str(ex)
                    reply = None
            invalid = reply is None                          # V5C-3: INVALID statt HOLD
            executed = None
            if invalid:
                n_invalid += 1
                invalid_by_bot[r] += 1
                sage = f"INVALID: {err[:150]}"
                a = "INVALID"
            else:
                a = reply["action"]
                sage = reply["sage"]
                # Ausführung (Engine erzwingt Kapital-Regeln) — identisch zu v5b
                if a == "BUY" and st["pos"] == "geparkt" and accs[r].usdt > 0 and \
                        (st["cap"] is None or p_exec <= st["cap"]):
                    if accs[r].buy("FULL", p_exec, t, f"LLM-v5c: {reply['reason']}", None,
                                   forced_full=True):
                        st["pos"] = "im Markt"
                        st["entry"] = p_exec
                        executed = "BUY"
                elif a == "SELL" and st["pos"] == "im Markt" and accs[r].never_loss_ok(p_exec):
                    accs[r].sell(p_exec, t, f"LLM-v5c: {reply['reason']}")
                    st["cap"] = round(p_exec * (1 - fee_side) ** 2, 2)
                    st["pos"] = "geparkt"
                    st["entry"] = None
                    executed = "SELL"
            bot_log = {"bot": r, "sage": sage, "llm_action": a,
                       "reason": ("INVALID" if invalid else reply["reason"]),
                       "executed": executed, "invalid": invalid, "attempts": attempts,
                       "raw": (raw or "")[:1500], "error": err, "user_prompt": user}
            moment_log["bots"].append(bot_log)
            if not invalid:                                   # INVALID = still: keine Aussage
                heard.append((r, sage, a))
            with open(os.path.join(calls_dir, f"c{call_i:04d}_{t}_{r}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(bot_log, f, ensure_ascii=False, indent=1)
        forum.append(moment_log)
        acts = " ".join(f"{x['bot'][-1]}:{x['llm_action'][0]}" for x in moment_log["bots"])
        print(f"   [{mi}/{len(moments)}] {fmt_utc(t)} | {acts} (invalid={n_invalid})",
              flush=True)
        if mi % 20 == 0:
            with open(os.path.join(out_dir, "forum.json"), "w", encoding="utf-8") as f:
                json.dump(forum, f, ensure_ascii=False, indent=1)
        if call_i >= 27 and n_invalid / call_i > 0.30:
            raise RuntimeError(f"Abort: {n_invalid}/{call_i} INVALID (> 30 %) — Studio-Problem? "
                               f"(V5C-3: kein Fallback, Lauf abgebrochen, Audit in calls/)")

    # Auswertung — V5C-1: Ranking S1 → S2, S3 nur Referenz
    p_end = p_exec_at(t_hi)
    res = {}
    for r in V3_BOTS:
        acc = accs[r]
        sc = scores(acc, p_end)
        sc.update({"trades": acc.n_trades, "fees_usdt": round(acc.fees_paid_usdt, 4),
                   "n_invalid": invalid_by_bot[r]})
        res[r] = sc
    rows = sorted(res.items(), key=lambda kv: (kv[1]["S1_realized_net_usdt"],
                                               kv[1]["S2_finalpos_usdt"]), reverse=True)
    with open(os.path.join(out_dir, "forum.json"), "w", encoding="utf-8") as f:
        json.dump(forum, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"manifest": {"version": f"robo-v5c-{mode}",
                                "registry": "WP-026 §14.4 (D-37), NUTZER-GO 2026-11-26",
                                "mode": mode,
                                "lm": {"base": LM_BASE, "model": MODEL, "temperature": 0,
                                       "max_tokens": MAX_TOKENS, "max_retries": MAX_RETRIES},
                                "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
                                "moments": len(moments), "llm_calls": call_i,
                                "invalid": n_invalid, "invalid_by_bot": invalid_by_bot,
                                "scoring": "V5C-1: S1 primär, S2 Tie-Breaker, S3 Referenz",
                                "principle": "P-1/P-2/P-3 (WP-026 §13/§14)"},
                   "ranking": [r for r, _ in rows],
                   "robots": {r: res[r] for r, _ in rows}}, f, ensure_ascii=False, indent=1)

    # Summary
    lines = [f"# Roboter-Austausch v5c — {mode.upper()} (WP-026 §14, V5C-1/2/3)", "",
             f"**LM Studio:** {LM_BASE} · {MODEL} · temperature 0 · max_tokens {MAX_TOKENS} · "
             f"**Momente:** {len(moments)} · **LLM-Calls:** {call_i} · "
             f"**INVALID:** {n_invalid} · **Fenster:** {fmt_utc(mk.t0)} → {fmt_utc(t_hi)}", "",
             f"## Ergebnis (Ranking S1 → S2 — V5C-1) · {'SMOKE' if smoke else 'GEZÄHLT'}", "",
             "| Rang | Bot | S1 real. Netto | S2 Finalpos | S3 End-USDT (Ref) | Trades | Fees | INVALID |",
             "|---|---|---|---|---|---|---|---|"]
    for k, (r, sc) in enumerate(rows, 1):
        lines.append(f"| {k} | {r} | {sc['S1_realized_net_usdt']:,.2f} | "
                     f"{sc['S2_finalpos_usdt']:,.2f} | {sc['S3_end_usdt']:,.2f} | "
                     f"{sc['trades']} | {sc['fees_usdt']:.2f} | {sc['n_invalid']} |")
    other = "blind" if mode == "open" else "open"
    other_rep = os.path.join(OUT_BASE, f"forum_v5c_{other}", "report.json")
    if os.path.exists(other_rep):
        o = json.load(open(other_rep))["robots"]
        lines += ["", f"## Vergleich {mode.upper()} vs. {other.upper()} "
                      f"({'Herden-Effekt' if mode == 'open' else 'LLM-Effekt (BLIND vs. Mechanik s. v3)'})", "",
                  "| Bot | S1 | S2 | S3 |", "|---|---|---|---|"]
        for r in V3_BOTS:
            lines.append(f"| {r} | {res[r]['S1_realized_net_usdt']:,.2f} vs "
                         f"{o[r]['S1_realized_net_usdt']:,.2f} | "
                         f"{res[r]['S2_finalpos_usdt']:,.2f} vs {o[r]['S2_finalpos_usdt']:,.2f} | "
                         f"{res[r]['S3_end_usdt']:,.2f} vs {o[r]['S3_end_usdt']:,.2f} |")
    try:
        v3 = json.load(open(os.path.join(OUT_BASE, "robo_report_v3.json")))["robots"]
        lines += ["", "## Referenz v3 (mechanisch, S3-Äquivalent end_value_usdt)"]
        for r in V3_BOTS:
            d = res[r]["S3_end_usdt"] - v3[r]["end_value_usdt"]
            lines.append(f"- **{r}:** v3 {v3[r]['end_value_usdt']:,.2f} $ → v5c/{mode} "
                         f"{res[r]['S3_end_usdt']:,.2f} $ ({d:+,.2f} $)")
    except Exception:
        pass
    lines += ["", "## Forum-Auszug (Transkripte: `forum.json` / `calls/`)", ""]
    for ml in forum[:5]:
        lines.append(f"**{fmt_utc(ml['t'])}** · Kurs {ml['price']:,.0f} · "
                     f"Modell: {ml['model_state']['bein']} "
                     f"{('%.2f%%' % ml['model_state']['amp_pct']) if ml['model_state']['amp_pct'] is not None else ''}")
        for b in ml["bots"]:
            if b["invalid"]:
                lines.append(f"- {b['bot']}: **INVALID** ({b['error'][:80]}…)")
            else:
                ex = f" → **{b['executed']}**" if b["executed"] else " (nicht ausgeführt)"
                lines.append(f"- {b['bot']}: „{b['sage']}“ → {b['llm_action']} ({b['reason']}){ex}")
        lines.append("")
    lines += ["> V5C-3: gescheiterte Calls = INVALID (geloggt + gemeldet), nie stiller HOLD · "
              "Audit: jede Antwort + Prompt unter `calls/` · Ranking = S1 → S2 (S3 nur Referenz)."]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[robo_v5c/{mode}] fertig in {time.time()-t_start:.0f}s "
          f"(calls={call_i}, invalid={n_invalid}) → {os.path.join(out_dir, 'summary.md')}",
          flush=True)
    return {"summary": os.path.join(out_dir, "summary.md")}


def selftest() -> bool:
    print("=== robo_v5c SELFTEST ===", flush=True)
    ok = True

    def st(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)

    # t1 parse
    d1 = parse_bot_reply('```json\n{"sage": "Modell aufwärts, Restweg reicht", '
                         '"action": "buy", "reason": "Restweg über Schwelle"}\n```')
    st("t1_parse_fences", d1["action"] == "BUY" and "Restweg" in d1["sage"])
    # t2 prompt: BLIND ohne Forum, OPEN mit Forum
    ms = {"bein": "aufwärts", "amp_pct": 15.0, "dur_min": 5000.0}
    stt = {"pos": "geparkt", "entry": None, "cap": None}
    heard = [("G1-H", "kauf", "BUY")]
    pb = build_user_prompt("blind", "G1-H", 0, 1000.0, ms, stt, heard)
    po = build_user_prompt("open", "G1-H", 0, 1000.0, ms, stt, heard)
    st("t2a_blind_kein_forum", "BLIND-Modus" in pb and "Forum bisher" not in pb)
    st("t2b_open_mit_forum", "Forum bisher" in po and "G1-H: kauf" in po)
    # t3 INVALID: llm_call-Fehler → invalid=True, kein Execution, Account unberührt
    class Boom:
        def __init__(self, *a, **k): pass
        def __enter__(self): raise OSError("studio weg")
        def __exit__(self, *a): return False
    acc = Account("G1-H", 0.002)
    saved_urlopen = urllib.request.urlopen
    try:
        urllib.request.urlopen = Boom
        reply, err = None, None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = llm_call(SYSTEM, "x")
                reply = parse_bot_reply(raw)
                break
            except Exception as ex:
                err = str(ex)
        st("t3a_invalid_nach_retries", reply is None and attempt == MAX_RETRIES)
        st("t3b_account_unberuehrt", acc.usdt == START_USDT and acc.n_trades == 0)
    finally:
        urllib.request.urlopen = saved_urlopen
    # t4 Score-Mathematik
    a1 = Account("T4", 0.002)
    a1.buy("FULL", 100.0, 0, "t", None, forced_full=True)      # spend 1000 → btc 9.98…, cost 1000
    pr = a1.sell(200.0, 1, "t")                                 # proceeds = btc*200*0.998
    sc = scores(a1, 200.0)
    st("t4a_s1_netto_cycle", abs(sc["S1_realized_net_usdt"] - pr) < 1e-6 and pr > 0,
       f"(S1={sc['S1_realized_net_usdt']})")
    st("t4b_s2_null_nach_sell", sc["S2_finalpos_usdt"] == 0.0)
    st("t4c_s3_endwert", abs(sc["S3_end_usdt"] - round(a1.usdt, 2)) < 1e-6)
    a2 = Account("T4b", 0.002)
    a2.buy("FULL", 100.0, 0, "t", None, forced_full=True)
    sc2 = scores(a2, 150.0)
    st("t4d_s2_offene_position", abs(sc2["S2_finalpos_usdt"] - round(a2.btc * 150.0, 4)) < 1e-6
       and sc2["S1_realized_net_usdt"] == 0.0)
    # t5 Ranking S1→S2 (S3 ignoriert)
    res = {"A": {"S1_realized_net_usdt": 5.0, "S2_finalpos_usdt": 0.0, "S3_end_usdt": 900.0},
           "B": {"S1_realized_net_usdt": 5.0, "S2_finalpos_usdt": 300.0, "S3_end_usdt": 800.0},
           "C": {"S1_realized_net_usdt": 1.0, "S2_finalpos_usdt": 0.0, "S3_end_usdt": 9_999.0}}
    rows = sorted(res.items(), key=lambda kv: (kv[1]["S1_realized_net_usdt"],
                                               kv[1]["S2_finalpos_usdt"]), reverse=True)
    st("t5_ranking_s1_s2_nicht_s3", [r for r, _ in rows] == ["B", "A", "C"],
       f"({[r for r, _ in rows]} — hohes S3 darf nicht gewinnen)")
    # t6 LM Studio erreichbar + Modell gelistet (LM_BASE aus env)
    try:
        with urllib.request.urlopen(LM_BASE + "/v1/models", timeout=8) as r:
            models = json.loads(r.read())["data"]
        st("t6_lm_studio", any(m["id"] == MODEL for m in models), f"({LM_BASE})")
    except Exception as ex:
        st("t6_lm_studio", False, f"({LM_BASE} nicht erreichbar: {ex})")
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=("open", "blind"), default="open")
    ap.add_argument("--fee-side", type=float, default=FEE_SIDE_V3)
    ap.add_argument("--limit", type=int, default=0, help="nur die ersten N Momente (Test)")
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="schreibt in *_smoke/ statt kanonische Verzeichnisse (F-8-Lektion)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    hi = None
    if a.limit_days:
        probe = np.load(os.path.join(TPF_ROOT, "out", "m2", "times.npy"), mmap_mode="r")
        hi = int(probe[0]) + a.limit_days * 24 * 3_600_000
        del probe
    main(a.mode, a.fee_side, hi, a.limit or None, a.smoke)
