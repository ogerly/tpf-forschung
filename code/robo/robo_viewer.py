#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_viewer.py — Nachvollziehbarkeits-Viewer für den Robo-Trader-Wettkampf (WP-026 §6f, Runde 5).

NUTZER-FORDERUNG (2026-11-25, bindend): Auf einen Blick sehen — (1) was hat jeder Roboter
(BTC/USDT-Stand), (2) WIE hat er entschieden (Datum, Grund, ZUKUNFTSBILD: warum hielt er es für
weiter nach oben), (3) WARUM hat er aufgehört (Deckel-Aussperrung). Der v1-Lauf war als
Entscheidungs-Nachvollzug unlesbar (JSONL) — dieser Viewer macht die Logs zum Auge.

Backfill (kausal, verlustfrei): Der v1-Log fehlt der TPF-Zustandsschnappschuss je Entscheidung
(§6b.2 sah ihn vor) — ABER t ist geloggt und S_total ist deterministisch/kausal: der Zustand wird
hier NACHTRÄGLICH rekonstruiert (Zeile = searchsorted(S_t, t)), plus MA200-Abstand (1d) und
Bein-Richtung (D-53). Der Viewer zeigt damit: Zustand → Erwartung → Aktion → Ergebnis.

IN : out/robo/robo_report_{tag}.json · out/robo/decisions/*.jsonl · out/m2/S_total.npy+times.npy
     · data/klines (1d für MA200) · m4-Modelle (nur für die Erwartungsspalte — kommt aus dem Log)
OUT: out/robo/robo_viewer_{tag}.html (selbstausliefernd, DE-UI, kein Backend)
STATUS: Labor-Experiment (I-7) — kein Handelssignal-Beleg.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions")
DEC_DIR_V2 = os.path.join(OUT_ROBO, "decisions_v2")
DEC_DIR_V3 = os.path.join(OUT_ROBO, "decisions_v3")
DEC_DIR_V4 = os.path.join(OUT_ROBO, "decisions_v4")

def fmt_utc(ms: float, day_only: bool = False) -> str:
    f = "%Y-%m-%d" if day_only else "%Y-%m-%d %H:%M"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(f)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    # Tag → Entscheidungs-Log-Verzeichnis (v1: decisions/, v2: decisions_v2/, v3: decisions_v3/, v4: decisions_v4/)
    if a.tag.startswith("v4"):
        dec = DEC_DIR_V4
    elif a.tag.startswith("v3"):
        dec = DEC_DIR_V3
    elif a.tag.startswith("v2"):
        dec = DEC_DIR_V2
    else:
        dec = DEC_DIR

    sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS"))
    sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "robo"))
    sys.path.insert(0, os.path.join(TPF_ROOT, "WORKING", "TOOLS", "phase_d"))
    from robo_sim import Market  # noqa: E402
    import phase_d_modeling as pdm  # noqa: E402

    print("[viewer] lade Markt (S_total + 1d) …", flush=True)
    mk = Market()
    # 1d-Referenzen für den Backfill: SMA200 + Abstand + Close, kausal je Entscheidungszeit
    t1d_close = mk.T1d + pdm.DT_MS["1d"]
    sma200 = mk.sma200_1d

    def ctx_at(t: int) -> dict:
        i = int(np.searchsorted(t1d_close, t, side="right") - 1)
        if i < 0 or not np.isfinite(sma200[i]):
            return {}
        p = float(mk.C1d[i])
        row = mk.row_for(t)
        d = mk.dir_grid[row] if row >= 0 else np.nan
        return {"d200_pct": round((p / float(sma200[i]) - 1.0) * 100.0, 2),
                "bein": ("aufwärts" if d == 1.0 else "abwärts" if d == -1.0 else "—")}

    rep = json.load(open(os.path.join(OUT_ROBO, f"robo_report_{a.tag}.json")))
    fee = rep["manifest"]["fee_side"]
    robots = list(rep["robots"].keys())

    overview, tables = [], {}
    for r in robots:
        path = os.path.join(dec, f"{r}.jsonl")
        if not os.path.exists(path):
            continue
        ev = [json.loads(l) for l in open(path, encoding="utf-8")]
        trades = [e for e in ev if e["kind"] in ("BUY", "SELL")]
        buys = [e for e in trades if e["kind"] == "BUY"]
        sells = [e for e in trades if e["kind"] == "SELL"]
        av = rep["robots"][r]
        # Status + „Warum hörte es auf?"
        if buys and (not sells or buys[-1]["t"] > sells[-1]["t"]):
            status = f"IM MARKT seit {fmt_utc(buys[-1]['t'], True)}"
            why = ("hielt bis zum Lauf-Ende" if not sells else
                   "letzte Runde offen (Position im Markt)")
            lock = None
        elif sells:
            cap = sells[-1]["p_exec"] * (1.0 - fee) ** 2
            # erste 1d-Close NACH dem Verkauf, ab der der Kurs nie wieder ≤ Deckel war
            after = [(int(t), float(p)) for t, p in zip(t1d_close, mk.C1d)
                     if t > sells[-1]["t"]]
            over = None
            for k in range(len(after)):
                if all(p > cap for _, p in after[k:]):
                    over = after[k][0]
                    break
            status = (f"GEPARKT seit {fmt_utc(sells[-1]['t'], True)}"
                      + (f" — Deckel {cap:,.0f} $ (Kurs drüber seit {fmt_utc(over, True)})" if over
                         else f" — Deckel {cap:,.0f} $"))
            why = (f"Nach dem letzten Verkauf ({fmt_utc(sells[-1]['t'])} @ "
                   f"{sells[-1]['p_exec']:,.0f} $) darf der Roboter nur UNTER "
                   f"{cap:,.0f} $ wieder einsteigen (Verlust-Verbot, BTC-Ziel). "
                   + (f"Der Kurs war ab {fmt_utc(over, True)} nie wieder darunter — "
                      "deshalb ruht er seitdem." if over else
                      "Wiedereinstieg-Bedingung seither nie erfüllt."))
            lock = cap
        else:
            status = "niemals eingestiegen"
            why = "keine Einstiegsbedingung erfüllt"
            lock = None
        overview.append({
            "robot": r, "status": status, "btc": round(av["end_btc"], 8),
            "usdt": round(av["end_usdt"], 2), "v_usdt": round(av["end_value_usdt"], 2),
            "v_btc": round(av["end_value_btc"], 6), "trades": av["n_trades"],
            "lock": lock, "why": why})

        rows = []
        open_cycle = None
        for e in trades:
            c = ctx_at(e["t"]) if e["kind"] == "BUY" else {}
            fc = e.get("forecast") or {}
            if e["kind"] == "BUY":
                erwartung = (f"{fc.get('dir', '—')} · Restweg ~{fc.get('restweg_pct', '—')} % · "
                             f"Dauer ~{round(fc.get('restdauer_min', 0) / 1440.0, 1) if fc.get('restdauer_min') else '—'} d"
                             if fc else "—")
                rows.append({"d": fmt_utc(e["t"]), "k": "KAUF", "p": e["p_exec"],
                             "grund": e.get("reason", ""), "erwartung": erwartung,
                             "d200": c.get("d200_pct"), "bein": c.get("bein"),
                             "ergebnis": None})
                open_cycle = len(rows) - 1
            else:
                prof = e.get("cycle_profit_usdt")
                ergebnis = (f"{prof:+,.2f} $" if prof is not None else None)
                rows.append({"d": fmt_utc(e["t"]), "k": "VERKAUF", "p": e["p_exec"],
                             "grund": e.get("reason", ""), "erwartung": None,
                             "d200": None, "bein": None, "ergebnis": ergebnis})
        for e in ev:
            if e["kind"] in ("HOLD_BLOCKED", "PARK_BLOCKED"):
                rows.append({"d": fmt_utc(e["t"]), "k": "BLOCKIERT", "p": e.get("p_exec"),
                             "grund": e.get("reason", ""), "erwartung": None,
                             "d200": None, "bein": None, "ergebnis": None})
        tables[r] = rows

    payload = json.dumps({"fee": fee, "overview": overview, "tables": tables,
                          "fenster": rep["manifest"]["window"]}, ensure_ascii=False)
    html = HTML.replace("__PAYLOAD__", payload).replace("__TAG__", a.tag)
    out = os.path.join(OUT_ROBO, f"robo_viewer_{a.tag}.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viewer] {out} ({len(overview)} Roboter)", flush=True)

HTML = """<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<title>TPF Robo-Inbox __TAG__ — Stand + Entscheidungen</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}
 header{padding:12px 18px;border-bottom:1px solid #333}
 h1{font-size:18px;margin:0 0 4px} .sub{color:#9a9a9a;font-size:12px}
 #bar{padding:8px 18px;display:flex;flex-wrap:wrap;gap:6px}
 button{background:#222;color:#eee;border:1px solid #444;border-radius:4px;padding:4px 8px;cursor:pointer;font-size:12px}
 button.on{background:#3a6ea5;border-color:#3a6ea5}
 table{border-collapse:collapse;width:calc(100% - 36px);margin:10px 18px;font-size:13px}
 th{background:#1e1e1e;color:#bbb;text-align:left;padding:6px 8px;border:1px solid #333;font-weight:600}
 td{padding:6px 8px;border:1px solid #2a2a2a;vertical-align:top}
 tr.kauf td{background:rgba(76,175,80,.08)} tr.verkauf td{background:rgba(224,82,82,.08)}
 tr.block td{background:rgba(224,165,82,.06);color:#c8a86a}
 .ok{color:#7fd47f} .bad{color:#e07a7a} .muted{color:#9a9a9a}
 #why{margin:10px 18px;padding:10px 14px;background:#1a1a1a;border:1px solid #333;border-radius:6px;font-size:13px}
 footer{padding:8px 18px;color:#9a9a9a;font-size:11px;border-top:1px solid #333}
</style></head><body>
<header><h1>Robo-Inbox __TAG__ — Stand &amp; Entscheidungen</h1>
<div class="sub">TPF-Testcase (WP-026 §6f) · Start je 1.000 USDT · Score = End-BTC · Erwartung = das Zukunftsbild im Entscheidungszeitpunkt (kausal) · MA200-Abstand/Bein = nachträglich rekonstruiert (kausal)</div></header>
<div id="bar"></div>
<div id="tbl"></div>
<div id="why"></div>
<footer>Labor-Experiment (I-7): kein Handelssignal, keine Anlageberatung · Freeze v1.0 (af72229d…) ·_fee: <span id="fee"></span> % Round-Trip · Fenster: <span id="win"></span></footer>
<script>
const D = __PAYLOAD__;
document.getElementById("fee").textContent = (D.fee*200).toFixed(1);
document.getElementById("win").textContent = D.fenster.start + " → " + D.fenster.end;
const bar = document.getElementById("bar"), tbl = document.getElementById("tbl"), why = document.getElementById("why");
// Übersichtstabelle
let t = "<table><tr><th>Roboter</th><th>Status</th><th>BTC</th><th>USDT</th><th>Wert (USDT)</th><th>Wert (BTC)</th><th>Trades</th></tr>";
D.overview.forEach(o=>{
  t += `<tr><td>${o.robot}</td><td>${o.status}</td><td>${o.btc.toFixed(8)}</td><td>${o.usdt.toLocaleString("de-DE")}</td><td>${o.v_usdt.toLocaleString("de-DE")}</td><td>${o.v_btc.toFixed(6)}</td><td>${o.trades}</td></tr>`;
});
tbl.innerHTML = t + "</table><div id='dec'></div>";
// Robot-Buttons
const cur = {r: D.overview[0].robot};
D.overview.forEach(o=>{
  const b=document.createElement("button"); b.textContent=o.robot; b.dataset.r=o.robot;
  b.onclick=()=>{cur.r=o.robot; show();}; bar.appendChild(b);
});
function show(){
  [...bar.children].forEach(b=>b.classList.toggle("on", b.dataset.r===cur.r));
  const rows = D.tables[cur.r]||[];
  let h = "<table><tr><th>Datum</th><th>Aktion</th><th>Kurs</th><th>Grund</th><th>Zukunftsbild (Erwartung)</th><th>MA200-Abstand</th><th>Bein 12h</th><th>Runde</th></tr>";
  rows.forEach(r=>{
    const cls = r.k==="KAUF"?"kauf":(r.k==="VERKAUF"?"verkauf":"block");
    h += `<tr class="${cls}"><td>${r.d}</td><td>${r.k}</td><td>${r.p?r.p.toLocaleString("de-DE"):"—"}</td>`+
         `<td>${r.grund||"—"}</td><td>${r.erwartung||"—"}</td>`+
         `<td>${r.d200!=null?r.d200+" %":"—"}</td><td>${r.bein||"—"}</td>`+
         `<td class="${r.ergebnis&&r.ergebnis.startsWith("+")?"ok":(r.ergebnis?"bad":"")}">${r.ergebnis||"—"}</td></tr>`;
  });
  document.getElementById("dec").innerHTML = h + "</table>";
  const o = D.overview.find(x=>x.robot===cur.r);
  why.innerHTML = "<b>Warum hörte " + cur.r + " auf?</b><br>" + o.why;
}
show();
</script></body></html>
"""

if __name__ == "__main__":
    main()
