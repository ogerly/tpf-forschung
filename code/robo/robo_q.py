#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_q.py — Robot Q: Qwen-Agent im Robo-Trader-Wettkampf (WP-026 §6d; Ebene 4, WH-002).

Q ist der Ebene-4-Agent: Er liest den TPF-Zustand + die Frozen-Modell-Quantile, äußert ein
strukturiertes ZUKUNTSBILD (Richtung, erwarteter Restweg, Dauer, Sicherheit) und entscheidet
über Aktion + Dosis — lokal über LM Studio (D-5: kein Cloud-LLM, Nutzer-Entscheid 2026-11-23).

Regeln identisch zum Feld (WP-026 §6d): Start 1000 USDT · Gebühren 0,2 % je Seite ·
Long-only · Verlust-Verbot (nie mit Verlust schließen; Wiedereinstieg nur unter
Ausstiegspreis × (1−f)²) — die Engine ERZWINGT die Guards, der Agent kann sie nicht umgehen.
Jede Entscheidung wird geloggt (Zukunftsbild + Begründung) — Rohstoff für die Auswertung
und das nächste Trainingslauf-Design.

Grid (registriert): 1×/Tag (1d-Close, 00:00 UTC) — MA200-Statuswechsel liegen im Tagesgrid.
Budget: ~3.300 LLM-Calls für die volle Historie (2018-03-11 → 2026-11-11).

ENV: LM_BASE (Default http://127.0.0.1:1234/v1) · LM_MODEL (Default qwen/qwen3.6-35b-a3b)
IN : identisch robo_sim.py (Klines, S_total, Frozen-Modelle) + erreichbares LM Studio
OUT: out/robo/decisions/Q-Qwen.jsonl · out/robo/robo_report_{tag}-qwen.json

STATUS: Labor-Experiment (I-7) — kein Handelssignal-Beleg.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from robo_sim import (  # noqa: E402
    Market, Account, START_USDT, SEED, fmt_utc, DEC_DIR, OUT_ROBO, AMP_MIN_ENTRY,
)

LM_BASE = os.environ.get("LM_BASE", "http://127.0.0.1:1234/v1")
LM_MODEL = os.environ.get("LM_MODEL", "qwen/qwen3.6-35b-a3b")

PROMPT = """Du bist Robot Q, ein Handels-Agent im TPF-Experiment (BTC/USDT, Long-only, Gebühr 0,2 % je Seite).
Dein Konto: {konto}. Markt {datum} (UTC):
- Kurs: {preis:.2f} USDT
- Abstand zum 1d-SMA200: {d200:+.2f} % (p90-Historie-Referenz: {d200_p90:.2f} %)
- Kausale Bein-Richtung (12h, D-53): {richtung}
- Modell (Frozen, WP-024): erwarteter Restweg {amp:.2f} %, erwartete Restdauer {dur:.1f} Tage
- Letzte 14 Tages-Closes: {closes}
- Regel-Lage: Fan aus MA2>MA5>MA9>MA20>MA50 auf 12h: {faecher}

Antworte NUR mit JSON (kein weiterer Text):
{{"richtung": "up|down|seitwaerts", "erwarteter_restweg_prozent": <Zahl>,
  "erwartete_dauer_tage": <Zahl>, "sicherheit": <0..1>,
  "aktion": "KAUFEN|VERKAUFEN|HALTEN", "dosis_prozent": <0..100>, "begruendung": "<ein Satz>"}}
Hinweise: VERKAUFEN wird nur ausgeführt, wenn es KEINEN Verlust realisiert (sonst wird gewartet).
KAUFEN nach einem VERKAUFEN geht nur zu Kurs ≤ letzter Ausstieg × 0,996² (BTC-Ziel).
"""

def lm_chat(prompt: str, timeout: int = 120) -> str | None:
    body = json.dumps({
        "model": LM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 300,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        LM_BASE + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode("utf-8"))
        return out["choices"][0]["message"]["content"]
    except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  [Q] LM-Fehler: {e}", flush=True)
        return None

def parse_json(text: str) -> dict | None:
    if not text:
        return None
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fee-side", type=float, default=0.002)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--probe", action="store_true", help="nur Verbindungstest (1 Call)")
    a = ap.parse_args()

    print("[Q] lade Markt …", flush=True)
    mk = Market()

    if a.probe:
        txt = lm_chat("Antworte nur mit JSON: {\"ok\": true}")
        print("[Q] Probe:", "ERREICHBAR" if parse_json(txt) is not None else f"KEINE ANTWORT ({txt!r})", flush=True)
        return

    acc = Account("Q-Qwen", a.fee_side)
    t_hi = mk.t1_end if not a.limit_days else mk.t0 + a.limit_days * 86_400_000
    t1d_close = mk.T1d + 86_400_000
    days = [int(t) for t in t1d_close if mk.t0 <= t <= t_hi]
    print(f"[Q] {len(days)} Tagesentscheidungen → {LM_BASE} ({LM_MODEL})", flush=True)

    from robo_sim import DOSE  # noqa: E402
    n_calls = 0
    for k, t_dec in enumerate(days):
        i = int(np.where(mk.T1d + 86_400_000 == t_dec)[0][0])
        p_close = float(mk.C1d[i])
        row = mk.row_for(t_dec)
        dirn = "up" if mk.dir_grid[row] == 1.0 else ("down" if mk.dir_grid[row] == -1.0 else "unbekannt")
        amp, dur = mk.predict(np.array([t_dec]))
        amp_v, dur_v = float(amp[0]), float(dur[0])
        d200 = (p_close / float(mk.sma200_1d[i]) - 1.0) * 100.0
        d90 = float(mk.d200_p90_1d[i]) * 100.0
        closes = ", ".join(f"{float(x):.0f}" for x in mk.C1d[max(0, i - 13):i + 1])
        fa = mk.ma12
        ii = int(np.searchsorted(mk.T12b, t_dec, "right") - 1)
        faecher = "JA" if (ii >= 0 and fa[2][ii] > fa[5][ii] > fa[9][ii] > fa[20][ii] > fa[50][ii]) else "NEIN"
        nl_ok = acc.never_loss_ok(p_close) if acc.btc > 0 else None
        konto = (f"{acc.btc:.6f} BTC + {acc.usdt:.2f} USDT (Einstieg {acc.avg_cost:.2f}, "
                 f"Verkauf jetzt {('erlaubt, Gewinn ' + format(acc.proceeds_now(p_close) - acc.cost_basis, '.2f')) if nl_ok else ('VERBOTEN (Verlust-Verbot)') if acc.btc > 0 else '—'}, "
                 f"Wiedereinstieg-Deckel {acc.cap:.2f})")
        prompt = PROMPT.format(
            konto=konto, datum=fmt_utc(t_dec), preis=p_close, d200=d200, d200_p90=d90,
            richtung=dirn, amp=amp_v * 100, dur=dur_v / 1440.0, closes=closes, faecher=faecher)
        txt = lm_chat(prompt)
        n_calls += 1
        js = parse_json(txt)
        if js is None:
            txt2 = lm_chat(prompt)
            n_calls += 1
            js = parse_json(txt2)
        if js is None:
            acc.log.append({"t": t_dec, "kind": "NO_PARSE", "reason": "LLM-Antwort unlesbar",
                            "roh": (txt or "")[:200]})
            continue
        aktion = str(js.get("aktion", "HALTEN")).upper()
        fc = {"dir": js.get("richtung"), "restweg_pct": js.get("erwarteter_restweg_prozent"),
              "restdauer_min": round(float(js.get("erwartete_dauer_tage", 0)) * 1440, 1),
              "sicherheit": js.get("sicherheit"), "begruendung": js.get("begruendung")}
        p_exec = mk.exec_price(t_dec)
        if aktion == "KAUFEN" and acc.btc == 0 and acc.usdt > 0:
            if p_close <= acc.cap:
                dose_pct = max(0.0, min(100.0, float(js.get("dosis_prozent", 100))))
                spend = acc.usdt * dose_pct / 100.0
                btc_new = spend * (1.0 - acc.fee) / p_exec
                acc.avg_cost = (acc.cost_basis + spend) / (acc.btc + btc_new)
                acc.btc += btc_new
                acc.usdt -= spend
                acc.cost_basis += spend
                acc.n_trades += 1
                acc.fees_paid_usdt += spend * acc.fee
                acc.log.append({"t": t_dec, "kind": "BUY", "dose": f"{dose_pct:.0f}%",
                                "p_exec": round(p_exec, 2), "spend_usdt": round(spend, 4),
                                "btc_bought": round(btc_new, 8), "reason": "Q-KAUFEN",
                                "forecast": fc})
            else:
                acc.log.append({"t": t_dec, "kind": "PARK_BLOCKED", "p_exec": round(p_exec, 2),
                                "reason": f"Deckel {acc.cap:.2f} (Verlust-Verbot §6b.1)",
                                "forecast": fc})
        elif aktion == "VERKAUFEN" and acc.btc > 0:
            if acc.never_loss_ok(p_exec):
                proceeds = acc.btc * p_exec * (1.0 - acc.fee)
                profit = proceeds - acc.cost_basis
                acc.usdt += proceeds
                acc.fees_paid_usdt += acc.btc * p_exec * acc.fee
                acc.log.append({"t": t_dec, "kind": "SELL", "p_exec": round(p_exec, 2),
                                "btc_sold": round(acc.btc, 8), "proceeds_usdt": round(proceeds, 4),
                                "reason": "Q-VERKAUFEN", "cycle_profit_usdt": round(profit, 4),
                                "forecast": fc})
                acc.btc = 0.0; acc.cost_basis = 0.0; acc.avg_cost = 0.0
                acc.cap = p_exec * (1.0 - acc.fee) ** 2
                acc.n_trades += 1
            else:
                acc.log.append({"t": t_dec, "kind": "HOLD_BLOCKED", "p_exec": round(p_exec, 2),
                                "reason": "Verlust-Verbot (Q wollte VERKAUFEN)", "forecast": fc})
        else:
            acc.log.append({"t": t_dec, "kind": "HOLD", "p_exec": round(p_exec, 2),
                            "reason": f"Q-{aktion}", "forecast": fc})
        if (k + 1) % 250 == 0:
            print(f"  [Q] {k + 1}/{len(days)} Tagesentscheidungen ({n_calls} Calls) …", flush=True)

    with open(os.path.join(DEC_DIR, "Q-Qwen.jsonl"), "w", encoding="utf-8") as f:
        for e in acc.log:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    p_end = float(mk.C1d[np.where((mk.T1d + 86_400_000) <= t_hi)[0][-1]])
    out = {
        "manifest": {
            "robot": "Q-Qwen", "endpoint": LM_BASE, "model": LM_MODEL,
            "calls": n_calls, "fee_side": a.fee_side, "seed_engine": SEED,
            "window": {"start": fmt_utc(mk.t0), "end": fmt_utc(t_hi)},
            "guards": "Verlust-Verbot + Deckel erzwungen (Engine); Agent-Wünsche werden gefiltert",
            "i7": "Labor-Experiment — kein Handelssignal-Beleg (WP-026 §6d)"},
        "konto": {"end_btc": acc.btc, "end_usdt": acc.usdt,
                  "end_value_btc": acc.value_btc(p_end), "end_value_usdt": acc.value_usdt(p_end),
                  "n_trades": acc.n_trades, "fees_usdt": round(acc.fees_paid_usdt, 4)},
    }
    path = os.path.join(OUT_ROBO, f"robo_report_{a.tag}-qwen.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[Q] fertig: {path} ({n_calls} Calls, {acc.n_trades} Trades)", flush=True)

def pdm_dt_ms():
    import phase_d_modeling as pdm  # noqa: F401
    return pdm.DT_MS["1d"]

if __name__ == "__main__":
    main()
