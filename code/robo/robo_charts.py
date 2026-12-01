#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_charts.py — Entscheidungs-Charts für den Robo-Trader-Wettkampf (WP-026 §6b.3, D-38-Spiegel).

Baut EINE selbstausliefernde HTML-Datei (file://, kein Backend, DE-UI — Projekt-DNA): Tages-
Closes als Linie +BUY/SELL/HOLD_BLOCKED-Marker je Roboter. Wir sehen mit eigenen Augen, ob eine
Entscheidung „cool war oder nicht" — während der Roboter beim Entscheiden nur bis zum
Entscheidungszeitpunkt sehen durfte (D-4). Damals (D-38) hat der Mensch markiert, um die
Maschine zu kalibrieren — jetzt markiert die Maschine, und der Mensch richtet.

IN : out/robo/robo_report_{tag}.json (+ -qwen.json falls vorhanden) · out/robo/decisions/*.jsonl
     · data/klines/BTCUSDT_1m_full.npy (nur 1d-Closes → Tageslinie)
OUT: out/robo/entscheidungs-charts_{tag}.html
STATUS: Labor-Experiment (I-7) — kein Handelssignal-Beleg.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_ROBO = os.path.join(TPF_ROOT, "out", "robo")
DEC_DIR = os.path.join(OUT_ROBO, "decisions")

def fmt_utc(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()

    rep = json.load(open(os.path.join(OUT_ROBO, f"robo_report_{a.tag}.json")))
    robots = dict(rep["robots"])
    qpath = os.path.join(OUT_ROBO, f"robo_report_{a.tag}-qwen.json")
    if os.path.exists(qpath):
        q = json.load(open(qpath))
        robots["Q-Qwen"] = {**q["konto"], "grade": {}}

    # Tages-Closes (1d-Resample aus den Voll-Klines, kausal — identisch robo_sim)
    K = np.load(os.path.join(TPF_ROOT, "data", "klines", "BTCUSDT_1m_full.npy"), mmap_mode="r")
    t1 = K[:, 0].astype(np.int64)
    c1 = K[:, 4]
    dt = 86_400_000
    bucket = (t1 // dt) * dt
    uniq, start = np.unique(bucket, return_index=True)
    ends = np.append(start[1:], len(bucket))
    T = uniq.astype(np.int64)
    C = c1[ends - 1]
    # Downsampling fürs HTML (~2500 Punkte)
    step = max(1, len(T) // 2500)
    Td, Cd = T[::step], C[::step]
    dates = [fmt_utc(t) for t in Td]

    series = []
    for robot, res in robots.items():
        path = os.path.join(DEC_DIR, f"{robot}.jsonl")
        if robot == "Q-Qwen":
            path = os.path.join(DEC_DIR, "Q-Qwen.jsonl")
        marks = []
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                e = json.loads(line)
                kind = e.get("kind")
                if kind not in ("BUY", "SELL", "HOLD_BLOCKED", "PARK_BLOCKED"):
                    continue
                d = fmt_utc(e["t"])
                marks.append({"d": d, "k": kind, "p": e.get("p_exec"),
                              "r": e.get("reason", "")})
        series.append({"name": robot, "end_value_btc": res.get("end_value_btc"),
                       "end_value_usdt": res.get("end_value_usdt"),
                       "n_trades": res.get("n_trades"), "marks": marks})

    payload = json.dumps({"dates": dates, "prices": [round(float(x), 2) for x in Cd],
                          "series": series}, ensure_ascii=False)
    html = HTML.replace("__PAYLOAD__", payload).replace("__TAG__", a.tag)
    out = os.path.join(OUT_ROBO, f"entscheidungs-charts_{a.tag}.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[charts] {out} ({len(series)} Roboter, {len(dates)} Tagespunkte)", flush=True)

HTML = """<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<title>TPF Robo-Trader-Wettkampf __TAG__ — Entscheidungs-Charts</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}
 header{padding:12px 18px;border-bottom:1px solid #333}
 h1{font-size:18px;margin:0 0 4px} .sub{color:#9a9a9a;font-size:12px}
 #robotBar{padding:8px 18px;display:flex;flex-wrap:wrap;gap:6px}
 button{background:#222;color:#eee;border:1px solid #444;border-radius:4px;padding:4px 8px;
        cursor:pointer;font-size:12px}
 button.on{background:#3a6ea5;border-color:#3a6ea5}
 .ref{opacity:.75}
 canvas{display:block;width:100%;height:62vh;background:#161616}
 footer{padding:8px 18px;color:#9a9a9a;font-size:11px;border-top:1px solid #333}
 #legend{padding:0 18px 4px;font-size:12px;color:#bbb}
 .lg{display:inline-block;margin-right:14px} .dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
</style></head><body>
<header><h1>Robo-Trader-Wettkampf __TAG__ — Entscheidungs-Charts</h1>
<div class="sub">TPF-Testcase (WP-026 §6d) · Start je 1000 USDT · Score = End-BTC · Roboter kannten den Kurs nur BIS zum Marker (D-4, kausal)</div></header>
<div id="robotBar"></div>
<div id="legend">
 <span class="lg"><span class="dot" style="background:#4caf50"></span>KAUF</span>
 <span class="lg"><span class="dot" style="background:#e05252"></span>VERKAUF</span>
 <span class="lg"><span class="dot" style="background:none;border:2px solid #e0a52"></span>VERLUST-VERBOT blockt (wartet)</span>
</div>
<canvas id="cv"></canvas>
<footer>Labor-Experiment (I-7): kein Handelssignal, keine Anlageberatung · Tiefpassfilter-Ansatz (Strang 3) · Freeze v1.0, af72229d… · Fenster 2018-03-11 → 2026-11-11</footer>
<script>
const DATA = __PAYLOAD__;
const on = new Set([DATA.series[0].name]);
const bar = document.getElementById("robotBar");
DATA.series.forEach((s,i)=>{
  const b=document.createElement("button");
  b.textContent=s.name;
  b.className = i===0 ? "on"+(s.name.startsWith("R-")?" ref":"") : (s.name.startsWith("R-")?" ref":"");
  b.onclick=()=>{ on.has(s.name)?on.delete(s.name):on.add(s.name); b.classList.toggle("on"); draw(); };
  bar.appendChild(b);
});
const cv=document.getElementById("cv"), ctx=cv.getContext("2d");
function draw(){
  const W=cv.width=cv.clientWidth*devicePixelRatio, H=cv.height=cv.clientHeight*devicePixelRatio;
  const P={l:64*devicePixelRatio,r:16*devicePixelRatio,t:16*devicePixelRatio,b:34*devicePixelRatio};
  ctx.fillStyle="#161616"; ctx.fillRect(0,0,W,H);
  const lo=Math.min(...DATA.prices), hi=Math.max(...DATA.prices);
  const X=i=>P.l+(W-P.l-P.r)*i/(DATA.prices.length-1);
  const Y=p=>P.t+(H-P.t-P.b)*(1-(p-lo)/(hi-lo));
  // Grid + Preisachse
  ctx.strokeStyle="#2a2a2a"; ctx.fillStyle="#888"; ctx.font=(11*devicePixelRatio)+"px sans-serif";
  for(let g=0;g<=4;g++){ const p=lo+(hi-lo)*g/4, y=Y(p);
    ctx.beginPath(); ctx.moveTo(P.l,y); ctx.lineTo(W-P.r,y); ctx.stroke();
    ctx.fillText(p.toLocaleString("de-DE"), 6, y+4); }
  // Kurslinie
  ctx.strokeStyle="#8888aa"; ctx.lineWidth=1.2*devicePixelRatio; ctx.beginPath();
  DATA.prices.forEach((p,i)=>{ i?ctx.lineTo(X(i),Y(p)):ctx.moveTo(X(i),Y(p)); }); ctx.stroke();
  // Marker der gewählten Roboter ( vertikal leicht versetzt, mehrere Robots sichtbar )
  const sel=DATA.series.filter(s=>on.has(s.name));
  sel.forEach((s,si)=>{ s.marks.forEach(m=>{
    const i=DATA.dates.indexOf(m.d); if(i<0)return;
    const x=X(i), y=Y(DATA.prices[i])+((si%3)-1)*7*devicePixelRatio;
    if(m.k==="BUY"){ ctx.fillStyle="#4caf50"; tri(x,y, 1); }
    else if(m.k==="SELL"){ ctx.fillStyle="#e05252"; tri(x,y,-1); }
    else { ctx.strokeStyle="#e0a552"; ctx.lineWidth=1.5*devicePixelRatio; ctx.strokeRect(x-3*devicePixelRatio,y-3*devicePixelRatio,6*devicePixelRatio,6*devicePixelRatio); }
  });});
  function tri(x,y,dir){ ctx.beginPath(); ctx.moveTo(x,y+dir*5*devicePixelRatio);
    ctx.lineTo(x-4*devicePixelRatio,y-dir*4*devicePixelRatio);
    ctx.lineTo(x+4*devicePixelRatio,y-dir*4*devicePixelRatio); ctx.closePath(); ctx.fill(); }
  // Datumsachse
  ctx.fillStyle="#888"; ctx.font=(11*devicePixelRatio)+"px sans-serif";
  const step=Math.floor(DATA.dates.length/6);
  for(let i=0;i<DATA.dates.length;i+=step){ ctx.fillText(DATA.dates[i], X(i)-30, H-8); }
}
window.addEventListener("resize",draw); draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
