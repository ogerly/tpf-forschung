#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_v5b_repair.py — v5b-REPAIR-PASS (WP-026 §13.5 F-9/D-6; 2026-11-26)

PROBLEM (F-9): 274/1.017 v5b-Calls (26.9 %) = PARSE-FAIL → HOLD-Fallback, keine echte LLM-Entscheidung:
  246× „HTTP Error 400: Bad Request" (transient, heute nicht reproduzierbar) + 28× „leere Antwort
  (finish_reason=length)". WURZEL-URSACHE: qwen3.8-27b erzeugt trotz `thinking:{type:disabled}`
  1.000–5.700 reasoning_tokens/Call (zählen in max_tokens) — mit max_tokens=3.000 (Original) = leere
  Antwort, wenn das Thinking-Budget > ~3.000.

REPAIR (D-6):
  1. ALLE fehlgeschlagenen Calls (Original-Prompts erhalten in calls/*.json) erneut fahren mit
     max_tokens=16.384, bis 4 Retries. Audit: calls/repaired/<Name> (Originals bleiben UNANGESTOSST).
     Idempotent: vorhandene gültige Repair-Files werden übersprungen (Abort-sicher).
  2. VOLL-REPLAY 1 (Verifikation): Engine über ALLE 1.017 ORIGINALEN Aktionen (inkl. PARSE-FAIL-HOLD)
     → executed muss 1017/1017 mit den aufgezeichneten executed-Werten übereinstimmen
     (beweist: Engine + Zustand + Sequenz exakt rekonstruiert).
  3. VOLL-REPLAY 2 (Ergebnis): Engine über 1.017 Aktionen mit den REPARIERTEN Ersatzaktionen
     (repariert wo möglich, sonst Original-HOLD) → finaler Wert je Bot.
  4. REPORT neu: forum.json (113 Momente, reparierte Bots mit Flag `repaired`), report.json
     (Manifest: Split- + Repair-Hinweis), summary.md (Scoreboard + v3-Vergleich + Repair-Statistik).

BESONDERHEIT (Audit-Integrität): Folgebots im selben Moment behalten ihre ORIGINALEN Aktionen —
sie sind echte LLM-Entscheidungen unter dem tatsächlich aufgetretenen Kontext (PARSE-FAIL-Hör-Effekt;
ihre Prompt-Files beweisen es). Nur die fehlgeschlagenen Calls (keine echte Entscheidung existierte)
werden ersetzt.

OUT: out/robo/forum_v5b/{calls/repaired/*, forum.json, report.json, summary.md}
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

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
    parse_bot_reply, model_state_at,
)

MAX_TOKENS = 16384
MAX_RETRIES = 4
REPAIR_DIR = os.path.join(CALLS_DIR, "repaired")


def llm_call_mt(system: str, user: str, max_tokens: int = MAX_TOKENS,
                timeout: int = 300) -> tuple[str, dict]:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                       "temperature": 0, "max_tokens": max_tokens,
                       "thinking": {"type": "disabled"}}).encode("utf-8")
    req = urllib.request.Request(LM_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    ch = data["choices"][0]
    content = ch["message"].get("content") or ""
    usage = data.get("usage", {})
    if not content.strip():
        raise ValueError(f"leere Antwort (finish_reason={ch.get('finish_reason')}, "
                         f"usage={usage})")
    return content, usage


def is_failed(d: dict) -> bool:
    return d.get("error") is not None or str(d.get("sage", "")).startswith("PARSE-FAIL")


def engine_replay(mk, sig, moments, actions: list[tuple[str, str, str]],
                  fee_side: float) -> tuple[dict, list[str | None]]:
    """Engine über eine Aktions-Liste (je Call: (bot, action, reason)) im Moment-Grid.
    Returns (accs, executed_je_Call). EXAKTE Engine-Logik von robo_v5b_llm.main."""
    exec_t = mk.exec_t
    states = {r: {"pos": "geparkt", "entry": None, "cap": None} for r in V3_BOTS}
    accs = {r: Account(r, fee_side) for r in V3_BOTS}
    executed = []
    for i, (r, action, reason) in enumerate(actions):
        t = moments[i // 9]
        p_exec = float(mk.c1[min(int(np.searchsorted(exec_t, t, side="right")), len(mk.c1) - 1)])
        st = states[r]
        ex = None
        if action == "BUY" and st["pos"] == "geparkt" and accs[r].usdt > 0 and \
                (st["cap"] is None or p_exec <= st["cap"]):
            if accs[r].buy("FULL", p_exec, t, f"LLM-Forum: {reason}", None, forced_full=True):
                st["pos"] = "im Markt"
                st["entry"] = p_exec
                ex = "BUY"
        elif action == "SELL" and st["pos"] == "im Markt" and accs[r].never_loss_ok(p_exec):
            accs[r].sell(p_exec, t, f"LLM-Forum: {reason}")
            st["cap"] = round(p_exec * (1 - fee_side) ** 2, 2)
            st["pos"] = "geparkt"
            st["entry"] = None
            ex = "SELL"
        executed.append(ex)
    return accs, executed


def main(fee_side: float = FEE_SIDE_V3) -> dict:
    t_start = time.time()
    print(f"[repair] lade Markt + Frozen-Modell … ({time.time()-t_start:.0f}s)", flush=True)
    mk = Market()
    sig = build_signal(mk)
    t_hi = mk.t1_end

    all_records = {}
    for r in V3_BOTS:
        _, records = bot_decision_path(mk, sig, r, fee_side, t_hi)
        all_records[r] = records
    moments = sorted({rec["t"] for recs in all_records.values() for rec in recs})
    n_calls = len(moments) * 9
    print(f"[repair] Grid: {len(moments)} Momente · {n_calls} Calls", flush=True)

    # --- Alle Calls laden ---
    files = []
    for i in range(1, n_calls + 1):
        cands = [f for f in os.listdir(CALLS_DIR)
                 if f.startswith(f"c{i:04d}_") and f.endswith(".json")]
        assert len(cands) == 1, f"Call {i:04d}: {cands}"
        files.append(os.path.join(CALLS_DIR, cands[0]))
    calls = [json.load(open(f, encoding="utf-8")) for f in files]
    failed_idx = [i for i, c in enumerate(calls) if is_failed(c)]
    print(f"[repair] fehlgeschlagene Calls: {len(failed_idx)}/{n_calls}", flush=True)

    # --- 1. Repair (idempotent) ---
    os.makedirs(REPAIR_DIR, exist_ok=True)
    repairs: dict[int, dict] = {}
    for i in failed_idx:
        name = os.path.basename(files[i])
        rpath = os.path.join(REPAIR_DIR, name)
        if os.path.exists(rpath):
            try:
                rp = json.load(open(rpath, encoding="utf-8"))
                if rp.get("sage") and rp.get("action") in ("BUY", "SELL", "HOLD"):
                    repairs[i] = rp
                    continue
            except Exception:
                pass
        user_prompt = calls[i].get("user_prompt", "")
        ok = False
        last_err = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw, usage = llm_call_mt(SYSTEM, user_prompt)
                reply = parse_bot_reply(raw)
                rec = {"call": name, "original_error": calls[i].get("error") or calls[i].get("sage"),
                       "attempts": attempt, "max_tokens": MAX_TOKENS, "model": MODEL,
                       "usage": usage,
                       "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       "sage": reply["sage"], "action": reply["action"], "reason": reply["reason"],
                       "raw": raw[:1500],
                       "repaired_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
                with open(rpath, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=1)
                repairs[i] = rec
                ok = True
                break
            except Exception as e:
                last_err = str(e)
        if not ok:
            print(f"   ⚠ {os.path.basename(files[i])}: {MAX_RETRIES} Versuche fehlgeschlagen "
                  f"(letzter: {last_err[:100]}) → bleibt HOLD-Fallback", flush=True)
        if len(repairs) % 10 == 0 or ok:
            print(f"   repaired {len(repairs)}/{len(failed_idx)} ({time.time()-t_start:.0f}s)", flush=True)
    residual = len(failed_idx) - len(repairs)
    print(f"[repair] ERGEBNIS: {len(repairs)}/{len(failed_idx)} repariert · {residual} verbleibend",
          flush=True)

    # --- 2. Voll-Replay 1: ORIGINALE Aktionen (Verifikation) ---
    orig_actions = []
    for i in range(n_calls):
        c = calls[i]
        orig_actions.append((V3_BOTS[i % 9], c["llm_action"], c["reason"]))
    _, executed_orig = engine_replay(mk, sig, moments, orig_actions, fee_side)
    match = sum(1 for i in range(n_calls) if executed_orig[i] == calls[i].get("executed"))
    print(f"[repair] VOLL-REPLAY 1 (Original-Aktionen): executed-Identität {match}/{n_calls} "
          f"{'✅' if match == n_calls else '⚠'}", flush=True)
    if match != n_calls:
        bad = [i for i in range(n_calls) if executed_orig[i] != calls[i].get("executed")]
        raise RuntimeError(f"Replay-Verifikation schlägt fehl bei {len(bad)} Calls (erste: {bad[:5]})")

    # --- 3. Voll-Replay 2: REPARIERTES Ergebnis ---
    final_actions = []
    for i in range(n_calls):
        if i in repairs:
            final_actions.append((V3_BOTS[i % 9], repairs[i]["action"], repairs[i]["reason"]))
        else:
            final_actions.append((V3_BOTS[i % 9], calls[i]["llm_action"], calls[i]["reason"]))
    accs, executed_final = engine_replay(mk, sig, moments, final_actions, fee_side)
    p_end = float(mk.c1[min(int(np.searchsorted(mk.exec_t, t_hi, side="right")), len(mk.c1) - 1)])
    out = {r: {"end_usdt": round(accs[r].value_usdt(p_end), 2),
               "trades": accs[r].n_trades, "fees_usdt": round(accs[r].fees_paid_usdt, 4)}
           for r in V3_BOTS}
    rows = sorted(out.items(), key=lambda kv: kv[1]["end_usdt"], reverse=True)
    print("[repair] ERGEBNIS (repariert):",
          " · ".join(f"{r} {v['end_usdt']:,.0f}$" for r, v in rows), flush=True)

    # --- 4. Report ---
    # forum.json: 113 Momente, reparierte Bots mit Flag
    forum = []
    for mi, t in enumerate(moments):
        j = int(np.searchsorted(mk.exec_t, t, side="right"))
        p_exec = float(mk.c1[min(j, len(mk.c1) - 1)])
        bots = []
        for k in range(9):
            i = mi * 9 + k
            c = calls[i]
            b = {"bot": c["bot"], "sage": c["sage"], "llm_action": c["llm_action"],
                 "reason": c["reason"], "executed": executed_final[i],
                 "raw": c.get("raw", ""), "error": c.get("error"),
                 "user_prompt": c.get("user_prompt", "")}
            if i in repairs:
                rp = repairs[i]
                b["repaired"] = True
                b["repaired_sage"] = rp["sage"]
                b["repaired_action"] = rp["action"]
                b["repaired_reason"] = rp["reason"]
                b["original_error"] = rp["original_error"]
            bots.append(b)
        # model_state aus dem Original-forum.json wo vorhanden, sonst neu
        forum.append({"t": t, "price": round(p_exec, 2), "bots": bots})
    # model_state anreichern (aus Original-forum.json, Momente 1-80; sonst neu berechnen)
    fj_path = os.path.join(OUT_DIR, "forum.json")
    try:
        old = json.load(open(fj_path, encoding="utf-8"))
        if isinstance(old, list):
            for m_old, m_new in zip(old, forum):
                if m_old["t"] == m_new["t"] and "model_state" in m_old:
                    m_new["model_state"] = m_old["model_state"]
    except Exception:
        pass
    for m in forum:
        if "model_state" not in m:
            m["model_state"] = model_state_at(sig, m["t"])
    with open(fj_path, "w", encoding="utf-8") as f:
        json.dump(forum, f, ensure_ascii=False, indent=1)

    manifest = {
        "version": "robo-v5b-llm-forum-sequenziell",
        "lm": {"base": LM_BASE, "model": MODEL, "temperature": 0,
               "note": "Thinking-Modell: reasoning_tokens zählen in max_tokens (F-9); "
                       "Repair mit max_tokens=16384"},
        "window": [fmt_utc(mk.t0), fmt_utc(t_hi)],
        "moments": len(moments), "llm_calls": n_calls,
        "principle": "P-1/P-2/P-3 (WP-026 §13)",
        "split_run": {
            "part1": "882 Calls aus dem Volllauf 2026-11-26 (abgebrochen nach Moment 98)",
            "part2": "135 Calls resumed (robo_v5b_resume.py, D-4)"},
        "repair": {
            "failed_total": len(failed_idx),
            "repaired": len(repairs),
            "residual_hold_fallback": residual,
            "method": f"max_tokens={MAX_TOKENS}, ≤{MAX_RETRIES} Retries, idempotent "
                      f"(Audit: calls/repaired/)",
            "root_cause": "F-9: reasoning_tokens (1.000–5.700/Call) > max_tokens=3.000 "
                          "→ leere Antwort; + 246× transient HTTP 400 im Original-Lauf",
            "verification": f"Voll-Replay 1 (Original-Aktionen): executed-Identität {match}/{n_calls}"},
    }
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "robots": dict(rows)}, f, ensure_ascii=False, indent=1)

    lines = ["# Roboter-Austausch v5b — sequenzielles LLM-Forum (WP-026 §13.4, REPARIERT)", "",
             f"**LM Studio:** {LM_BASE} · {MODEL} · temperature 0 · "
             f"**Momente:** {len(moments)} · **LLM-Calls:** {n_calls} · **Fenster:** "
             f"{fmt_utc(mk.t0)} → {fmt_utc(t_hi)}", "",
             f"> **Provenanz:** Teil 1 = 882 Calls Original-Volllauf · Teil 2 = 135 Calls resumed "
             f"(D-4) · **Repair (D-6/F-9):** {len(failed_idx)}/{n_calls} Calls waren "
             f"PARSE-FAIL→HOLD-Fallback (246× HTTP 400 transient + 28× Thinking-Budget > max_tokens) "
             f"→ **{len(repairs)} repariert** (max_tokens=16384, ≤4 Retries; Audit `calls/repaired/`) "
             f"· {residual} verbleibend (HOLD-Fallback) · Voll-Replay-Verifikation "
             f"executed-Identität {match}/{n_calls}.", "",
             "## Ergebnis (Score = End-USDT, REPARIERT)", "",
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
    lines += ["", "## Forum-Auszug (Transkripte: `forum.json` / `calls/` / `calls/repaired/`)", ""]
    for ml in forum[:5]:
        ms = ml.get("model_state", {})
        lines.append(f"**{fmt_utc(ml['t'])}** · Kurs {ml['price']:,.0f} · "
                     f"Modell: {ms.get('bein','—')} "
                     f"{('%.2f%%' % ms['amp_pct']) if ms.get('amp_pct') is not None else ''}")
        for b in ml["bots"]:
            ex = f" → **{b['executed']}**" if b["executed"] else " (nicht ausgeführt)"
            tag = " [REPARIERT]" if b.get("repaired") else ""
            lines.append(f"- {b['bot']}: „{b['sage']}“ → {b['llm_action']} ({b['reason']}){ex}{tag}")
        lines.append("")
    lines += ["> Jede LLM-Antwort + Prompt: `out/robo/forum_v5b/calls/` (voll auditierbar) · "
              "Reparaturen: `calls/repaired/` · LLM = Medium + Geist des Austauschs · "
              "Engine = Kapital-Regeln (Verlust-Verbot, Deckel, Fee, volle USDT)."]
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[repair] FERTIG in {time.time()-t_start:.0f}s → "
          f"{os.path.join(OUT_DIR, 'summary.md')}", flush=True)
    return {"summary": os.path.join(OUT_DIR, "summary.md"),
            "repaired": len(repairs), "residual": residual, "verification": f"{match}/{n_calls}"}


if __name__ == "__main__":
    main()
