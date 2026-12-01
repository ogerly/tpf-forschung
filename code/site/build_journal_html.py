#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_journal_html.py — generiert das self-contained HTML des TPF-Forschungstagebuchs
für den STATIC-Space `ogerl/tpf-forschungstagebuch` (WP-030).

Quelle : site/forschungstagebuch.md  (die kuratierte Story — D-1)
Ausgabe: WORKING/TOOLS/hf/space_tagebuch/index.html (+ README.md für den Space)

Deterministisch, stdlib + `markdown` (venv). Kanonik wird nie angetastet.
Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/site/build_journal_html.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPF = HERE.parents[2]
SRC = TPF / "site" / "forschungstagebuch.md"
OUT_DIR = HERE.parent / "hf" / "space_tagebuch"
VENDOR = HERE / "vendor"
SCENE_JSON = OUT_DIR / "scene_s1.json"
SCENE_ANCHOR = "Visual-Anhang A"          # Canvas wird direkt hinter dieser Überschrift injiziert

CSS = """
:root { --bg:#0d1117; --card:#161b22; --ink:#e6edf3; --mut:#8b949e;
        --acc:#58a6ff; --gold:#d29922; --grn:#3fb950; --red:#f85149; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:16px/1.7 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
main { max-width:860px; margin:0 auto; padding:2.2rem 1.2rem 5rem; }
h1 { font-size:2rem; line-height:1.25; }
h2 { font-size:1.45rem; margin-top:2.8rem; padding-top:1.2rem;
     border-top:1px solid #21262d; }
h2,h3 { color:var(--acc); }
a { color:var(--acc); }
blockquote { margin:1.2rem 0; padding:.9rem 1.2rem; background:var(--card);
             border-left:4px solid var(--gold); border-radius:0 8px 8px 0; }
blockquote p { margin:.2rem 0; color:var(--ink); }
code { background:#21262d; padding:.15em .4em; border-radius:6px; font-size:.9em; }
li { margin:.35rem 0; }
.badge { display:inline-block; background:var(--card); border:1px solid #21262d;
         color:var(--mut); border-radius:999px; padding:.2rem .8rem;
         font-size:.8rem; margin-right:.4rem; }
.goal { background:linear-gradient(160deg,#12203a,#0d1117); border:1px solid #1f3a5f;
        border-radius:12px; padding:1.2rem 1.4rem; margin:1.6rem 0; }
.goal b { color:var(--gold); }
footer { margin-top:3rem; padding-top:1.2rem; border-top:1px solid #21262d;
         color:var(--mut); font-size:.85rem; }
hr { border:0; border-top:1px solid #21262d; margin:2.5rem 0; }
.scene-frame { position:relative; background:var(--card); border:1px solid #21262d;
               border-radius:12px; overflow:hidden; margin:1.4rem 0; }
.scene-frame canvas { display:block; width:100%; height:520px; }
.scene-hint { position:absolute; top:.6rem; right:.8rem; color:var(--mut);
              font-size:.78rem; background:rgba(13,17,23,.7); padding:.15rem .6rem;
              border-radius:999px; }
.scene-legend { position:absolute; left:.8rem; bottom:.6rem; display:flex; flex-wrap:wrap;
                gap:.9rem; color:var(--mut); font-size:.78rem;
                background:rgba(13,17,23,.7); padding:.25rem .7rem; border-radius:8px; }
.scene-legend i { display:inline-block; width:.7em; height:.7em; border-radius:2px;
                  margin-right:.35em; vertical-align:-.05em; }
.scene-err { position:absolute; inset:0; display:flex; align-items:center;
             justify-content:center; color:var(--red); font-size:.9rem; padding:1rem;
             text-align:center; }
.scene-toggle { position:absolute; top:.6rem; left:.8rem; display:flex; gap:.4rem; }
.scene-toggle button { background:rgba(13,17,23,.75); color:var(--mut);
                       border:1px solid #21262d; border-radius:999px; padding:.2rem .7rem;
                       font-size:.75rem; cursor:pointer; font-family:inherit; }
.scene-toggle button.on { color:var(--gold); border-color:var(--gold); }
"""


def _safe_js(code: str, what: str) -> str:
    """Letzter Zaun (D-J3): eingebettetes JS darf kein </script> enthalten."""
    if "</script" in code.lower():
        raise SystemExit(f"FEHLER: {what} enthält '</script>' — Bündelung verweigert")
    return code


def _scene_scripts() -> str:
    """S1 (three.js) inline bündeln, wenn scene_s1.json existiert (WH-004 D-J2/D-J3)."""
    if not SCENE_JSON.exists():
        return ""
    three = _safe_js((VENDOR / "three.min.js").read_text(encoding="utf-8"), "three.min.js")
    orbit = _safe_js((VENDOR / "OrbitControls.js").read_text(encoding="utf-8"), "OrbitControls.js")
    data = SCENE_JSON.read_text(encoding="utf-8").replace("</", "<\\/")
    init = _safe_js(_INIT_JS, "scene-init")
    return (
        f"<script>{three}</script>\n<script>{orbit}</script>\n"
        f'<script type="application/json" id="s1-data">{data}</script>\n'
        f"<script>{init}</script>"
    )


_INIT_JS = r"""
(function () {
  var wrap = document.getElementById('s1-wrap');
  if (!wrap) return;
  var started = false, visible = false;
  function fail(msg) {
    var el = document.getElementById('s1-err');
    if (el) { el.style.display = 'flex'; el.textContent = '3D-Szene nicht verfügbar: ' + msg; }
  }
  function init() {
    if (started) return; started = true;
    try {
      if (typeof THREE === 'undefined') throw new Error('three.js nicht geladen');
      var canvas = document.getElementById('s1-canvas');
      var renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0x0d1117);
      var scene = new THREE.Scene();
      var camera = new THREE.PerspectiveCamera(50, wrap.clientWidth / 520, 0.1, 500);
      camera.position.set(38, 15, 34);
      var controls = new THREE.OrbitControls(camera, canvas);
      controls.enableDamping = true; controls.dampingFactor = 0.06;
      controls.autoRotate = true; controls.autoRotateSpeed = 0.5;
      controls.addEventListener('start', function () { controls.autoRotate = false; });
      var gClassic = new THREE.Group(), gGlow = new THREE.Group();
      scene.add(gClassic); scene.add(gGlow);
      var D = JSON.parse(document.getElementById('s1-data').textContent);
      var P = D.points, V = D.pivots;
      var t0 = P[0][0], t1 = P[P.length - 1][0];
      var lmin = Math.log10(P[0][1]), lmax = lmin, i, l;
      for (i = 0; i < P.length; i++) { l = Math.log10(P[i][1]); if (l < lmin) lmin = l; if (l > lmax) lmax = l; }
      function X(t) { return ((t - t0) / (t1 - t0) - 0.5) * 60; }
      function Y(p) { return ((Math.log10(p) - lmin) / (lmax - lmin) - 0.3) * 16; }
      function Z(d) { var c = Math.max(-80, Math.min(80, d)); return (c / 80) * 11; }
      var pos = new Float32Array(P.length * 3);
      for (i = 0; i < P.length; i++) { pos[i * 3] = X(P[i][0]); pos[i * 3 + 1] = Y(P[i][1]); pos[i * 3 + 2] = Z(P[i][2]); }
      var gLine = new THREE.BufferGeometry();
      gLine.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      gClassic.add(new THREE.Line(gLine, new THREE.LineBasicMaterial({ color: 0x8b949e, transparent: true, opacity: 0.3 })));
      var cols = new Float32Array(P.length * 3);
      var cUp = new THREE.Color(0x3fb950), cDn = new THREE.Color(0xf85149), c;
      for (i = 0; i < P.length; i++) { c = (P[i][3] === 1 ? cUp : cDn); cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b; }
      var gPts = new THREE.BufferGeometry();
      gPts.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      gPts.setAttribute('color', new THREE.BufferAttribute(cols, 3));
      gClassic.add(new THREE.Points(gPts, new THREE.PointsMaterial({ size: 2.2, vertexColors: true, transparent: true, opacity: 0.95 })));
      var pv = new Float32Array(V.length * 3);
      for (i = 0; i < V.length; i++) { pv[i * 3] = X(V[i][0]); pv[i * 3 + 1] = Y(V[i][1]); pv[i * 3 + 2] = 0; }
      var gPv = new THREE.BufferGeometry();
      gPv.setAttribute('position', new THREE.BufferAttribute(pv, 3));
      gClassic.add(new THREE.Points(gPv, new THREE.PointsMaterial({ size: 3.6, color: 0xd29922 })));
      var axMat = new THREE.LineBasicMaterial({ color: 0x30363d });
      function axis(a, b) {
        var g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([a[0], a[1], a[2], b[0], b[1], b[2]]), 3));
        scene.add(new THREE.Line(g, axMat));
      }
      axis([-30, -7, -11], [30, -7, -11]);
      axis([-30, -7, -11], [-30, 11, -11]);
      axis([-30, -7, -11], [-30, -7, 11]);
      // --- Modus „Kaskaden-Glow“ (Bild-Stil): additive Sprites, MA200-Goldstrom, Pivot-Lichtsäulen ---
      function glowTex() {
        var c = document.createElement('canvas'); c.width = c.height = 64;
        var g2 = c.getContext('2d');
        var gr = g2.createRadialGradient(32, 32, 0, 32, 32, 32);
        gr.addColorStop(0, 'rgba(255,255,255,1)');
        gr.addColorStop(0.35, 'rgba(255,255,255,0.45)');
        gr.addColorStop(1, 'rgba(255,255,255,0)');
        g2.fillStyle = gr; g2.fillRect(0, 0, 64, 64);
        return new THREE.CanvasTexture(c);
      }
      var tex = glowTex();
      // Modus „Kaskaden-Glow“: additive Sprites, MA200-Goldstrom, Pivot-Lichtsäulen
      var glowMat = new THREE.PointsMaterial({ size: 7.5, map: tex, vertexColors: true, transparent: true,
        opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false });
      gGlow.add(new THREE.Points(gPts, glowMat));
      // MA200-Goldstrom: ma = p / (1 + dist/100) — kausal abgeleitet aus demselben Datenfeld
      var maPos = new Float32Array(P.length * 3);
      for (i = 0; i < P.length; i++) {
        var ma = P[i][1] / (1.0 + P[i][2] / 100.0);
        maPos[i * 3] = X(P[i][0]); maPos[i * 3 + 1] = Y(ma); maPos[i * 3 + 2] = 0;
      }
      var gMa = new THREE.BufferGeometry();
      gMa.setAttribute('position', new THREE.BufferAttribute(maPos, 3));
      gGlow.add(new THREE.Line(gMa, new THREE.LineBasicMaterial({ color: 0xd29922, transparent: true,
        opacity: 0.85, blending: THREE.AdditiveBlending })));
      // Lichtsäulen: Kurs ↔ MA200 (die Länge der Säule IST der MA200-Abstand)
      var pil = new Float32Array(P.length * 6);
      for (i = 0; i < P.length; i++) {
        pil[i * 6] = pos[i * 3]; pil[i * 6 + 1] = maPos[i * 3 + 1]; pil[i * 6 + 2] = 0;
        pil[i * 6 + 3] = pos[i * 3]; pil[i * 6 + 4] = pos[i * 3 + 1]; pil[i * 6 + 5] = pos[i * 3 + 2];
      }
      var gPil = new THREE.BufferGeometry();
      gPil.setAttribute('position', new THREE.BufferAttribute(pil, 3));
      gGlow.add(new THREE.LineSegments(gPil, new THREE.LineBasicMaterial({ color: 0x58a6ff, transparent: true,
        opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false })));
      // Pivot-Bursts: Lichtsäulen bis zum bestätigten Hoch/Tief
      var beam = new Float32Array(V.length * 6);
      for (i = 0; i < V.length; i++) {
        beam[i * 6] = X(V[i][0]); beam[i * 6 + 1] = -7; beam[i * 6 + 2] = 0;
        beam[i * 6 + 3] = X(V[i][0]); beam[i * 6 + 4] = Y(V[i][1]); beam[i * 6 + 5] = 0;
      }
      var gBeam = new THREE.BufferGeometry();
      gBeam.setAttribute('position', new THREE.BufferAttribute(beam, 3));
      gGlow.add(new THREE.LineSegments(gBeam, new THREE.LineBasicMaterial({ color: 0xd29922, transparent: true,
        opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false })));
      gGlow.add(new THREE.Points(gPv, new THREE.PointsMaterial({ size: 9, map: tex, color: 0xffd97a,
        transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false })));
      var btnGlow = document.getElementById('s1-btn-glow');
      var btnClassic = document.getElementById('s1-btn-classic');
      function setMode(glow) {
        gGlow.visible = glow; gClassic.visible = !glow;
        if (btnGlow) btnGlow.className = glow ? 'on' : '';
        if (btnClassic) btnClassic.className = glow ? '' : 'on';
      }
      if (btnGlow) btnGlow.onclick = function () { setMode(true); };
      if (btnClassic) btnClassic.onclick = function () { setMode(false); };
      setMode(true);
      function fit() {
        var w = wrap.clientWidth || 860;
        renderer.setSize(w, 520, false);
        camera.aspect = w / 520; camera.updateProjectionMatrix();
      }
      fit();
      window.addEventListener('resize', fit);
      (function loop() {
        requestAnimationFrame(loop);
        if (!visible) return;
        controls.update(); renderer.render(scene, camera);
      })();
    } catch (e) { fail(e && e.message ? e.message : String(e)); }
  }
  if (typeof IntersectionObserver === 'undefined') { init(); visible = true; return; }
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { visible = true; init(); }
      else { visible = false; }
    });
  }, { threshold: 0.05 });
  io.observe(wrap);
})();
"""


def _inject_scene(body: str, scene_scripts: str) -> str:
    """Canvas-Frame direkt hinter der Anhang-Überschrift einfügen."""
    i = body.find(SCENE_ANCHOR)
    if i == -1:
        return body
    h = body.rfind("<h2", 0, i)
    j = body.find("</h2>", h) + len("</h2>")
    frame = (
        '<div class="scene-frame" id="s1-wrap">'
        '<canvas id="s1-canvas"></canvas>'
        '<div class="scene-toggle">'
        '<button id="s1-btn-glow" type="button">Kaskaden-Glow</button>'
        '<button id="s1-btn-classic" type="button">Trajektorie</button>'
        '</div>'
        '<div class="scene-hint">Ziehen: drehen · Scrollen: zoomen · Rechte Maus: verschieben</div>'
        '<div class="scene-legend">'
        '<span><i style="background:#3fb950"></i>Bein aufwärts (D-53)</span>'
        '<span><i style="background:#f85149"></i>Bein abwärts</span>'
        '<span><i style="background:#d29922"></i>bestätigte Pivots</span>'
        '<span>Y = Kurs (log) · Z = MA200-Abstand</span>'
        '</div>'
        '<div class="scene-err" id="s1-err" style="display:none"></div>'
        '</div>'
    )
    return body[:j] + frame + body[j:]


def main() -> int:
    import markdown

    md = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(md, extensions=["extra", "sane_lists", "toc"])
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()[:16]
    scene_scripts = _scene_scripts()
    if scene_scripts:
        body = _inject_scene(body, scene_scripts)

    html = f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TPF-Forschungstagebuch</title>
<style>{CSS}</style></head><body><main>
<span class="badge">🔭 TPF — Tiefpassfilter verschiedener Ordnung</span>
<span class="badge">Begleitender Forschungsbericht</span>
<span class="badge">Build {stamp}</span>
<span class="badge">Quelle-SHA {sha}…</span>
{body}
<footer>I-7: deskriptive Forschung an einer Stichprobe — kein Anlagerat, kein Handelssignal.
Quelle: AAMS-Record (LTM #1–96 · Diary · WH-001 v1.20 · WH-003 E-15…E-18 · WP-INDEX) · Freeze v1.0 <code>af72229d…</code>
· Modell m4-v1.0 · <a href="https://github.com/ogerly/tpf-forschungstagebuch">GitHub-Spiegel</a> ·
<a href="https://huggingface.co/spaces/ogerl/tpf-zustands-explorer">Zustands-Explorer</a> ·
<a href="https://huggingface.co/datasets/ogerl/tpf-trainingsdaten-v1">Trainingsdaten</a> ·
<a href="https://huggingface.co/ogerl/tpf-erstmodell-v1">Erstmodell</a></footer>
</main>{scene_scripts}</body></html>"""

    # D-J9-UX: externe Links in neuem Tab (im Space-Frame fühlt sich Navigation sonst "tot" an)
    import re as _re
    html = _re.sub(r'<a href="(https?://[^"]+)"',
                   r'<a href="\1" target="_blank" rel="noopener">', html)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "---\n"
        "title: TPF Forschungstagebuch\n"
        "emoji: 🔭\n"
        "colorFrom: indigo\n"
        "colorTo: purple\n"
        "sdk: static\n"
        "pinned: false\n"
        "---\n\n"
        "# TPF-Forschungstagebuch\n\n"
        "Die Geschichte unserer Forschung als begleitender Bericht: was wir wann gemacht, "
        "gedacht, probiert und herausgefunden haben — locker erzählt, wissenschaftlich sauber.\n\n"
        f"Quelle: `site/forschungstagebuch.md` (SHA {sha}…) · Build {stamp}\n", encoding="utf-8")
    print(f"OK: {OUT_DIR / 'index.html'} ({len(html):,} Bytes, Quelle-SHA {sha}…)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
