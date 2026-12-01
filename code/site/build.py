#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build.py — generiert die AAMS-Ansichten für die TPF-Site (WH-002 §4: eine Quelle, viele Ansichten).

Deterministisch, stdlib-only. Läuft VOR `mkdocs build`:
  WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/site/build.py
  WORKING/TOOLS/.venv/bin/python -m mkdocs build -f site/mkdocs.yml

Erzeugt in site/generated/:
  zielbild-wh-002.md   = Kopie WH-002 (Zielbild-Whitepaper)
  wh-001.md            = Kopie WH-001 (Spezifikation)
  journal.md           = Zeitindex generiert aus TPF WORKPAPER/INDEX.md + Eltern-LTM (letzte N)
"""
import os, shutil, re, hashlib, json, datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SITE = os.path.join(ROOT, "site")
GEN = os.path.join(SITE, "generated")
LTM = os.path.abspath(os.path.join(ROOT, "..", "WORKING", "MEMORY", "ltm-index.md"))
N_LTM_LINES = 30

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def copy_with_header(src, dst, title, note):
    with open(src, encoding="utf-8") as f:
        body = f.read()
    with open(dst, "w", encoding="utf-8") as f:
        f.write(f"---\ntitle: {title}\n---\n\n> **Generierte Ansicht** — {note}\n"
                f"> Quelle: `{os.path.relpath(src, ROOT)}` · SHA-256 `{sha256_file(src)[:16]}…` · "
                f"Build {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n\n{body}\n")

def build_journal():
    idx_path = os.path.join(ROOT, "WORKING", "WORKPAPER", "INDEX.md")
    with open(idx_path, encoding="utf-8") as f:
        wp_lines = [l for l in f if l.startswith("| WP-")]
    with open(LTM, encoding="utf-8") as f:
        ltm_lines = [l for l in f if re.match(r"^\| \d+ \|", l)][-N_LTM_LINES:]
    link = lambda s: re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)   # Links → Klartext (Repo = Quelle)
    out = ["---", "title: Journal (generiert aus AAMS)", "---", "",
           "> **Generierte Ansicht** des AAMS-Zeitindex: Workpaper-Index (TPF) + System-LTM (letzte "
           f"{N_LTM_LINES} Einträge). Quelle der Wahrheit: `WORKING/WORKPAPER/INDEX.md` + Eltern-`ltm-index.md`.",
           "",
           "## Workpaper-Index (TPF — eine Zeile je Session)", ""]
    out += [link(l) for l in wp_lines]
    out += ["", "## System-LTM (letzte Einträge, Eltern-Workspace)", ""]
    out += [link(l) for l in ltm_lines]
    dst = os.path.join(GEN, "journal.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return dst

def main():
    os.makedirs(GEN, exist_ok=True)
    copy_with_header(os.path.join(ROOT, "WORKING", "WHITEPAPER", "WH-002-ZIELBILD-digitale-intuition-labor.md"),
                     os.path.join(GEN, "zielbild-wh-002.md"), "Zielbild (WH-002)",
                     "stabile Wahrheit, autom. aus dem Whitepaper gerendert")
    copy_with_header(os.path.join(ROOT, "WORKING", "WHITEPAPER", "WH-001-SPEC-tiefpassfilter-konzept.md"),
                     os.path.join(GEN, "wh-001.md"), "Spezifikation (WH-001)",
                     "verbindliche Spec, autom. gerendert")
    j = build_journal()
    print("BUILD OK:", ", ".join(sorted(os.listdir(GEN))))
    print("journal:", j)

if __name__ == "__main__":
    main()
