#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
freeze_v1.py — D-47/O4: Datenprodukt-Freeze v1.0 (additiv, P-1 — friert ein, ändert nichts).

Erzeugt data/freeze/v1.0/FREEZE.json: signiertes (SHA-256) Inventar ALLER kanonischen
Trainingsdaten-Artefakte + Git-Commit (HEAD) + requirements.lock + Known-Issues + Regel-Verweise.

Kanonik v1.0 (Stand 2026-11-22):
  data/*.npy + data/manifest*.json            M1 Kerzen-Bestand BTC/ETH (9 TFs)
  data/klines/*                               D-47 volle Klines (nur fertige/finalisierte Dateien)
  data/macro/*                                M-M1 Supply/Mcap (Halving-Modell)
  out/m2/* + out/eth_m2/*                     M2-Matrizen 388 + times + column_names + Report
  out/phase_c/*                               Phase-C-Labels + Testfamilie-Registry
  out/phase_d/* + out/phase_e/*               kanonische IS/OOS-Reports (Phase D + E)
  out/m3/*.json + out/kaskade/* + out/d38/*   M3/Kaskade/D-38-Kanonik (Reports, die existieren)

Known-Issues werden MITGEFROREN (F-018-1: out/m2/m2_report.json trägt die Flush-Artefakt-SHA
7cf5be38… — kanonische Matrix-SHA = 862bcbd2…, Verifikation WP-003/A6).
Nicht Teil von v1.0 (v1.1): Jahresdateien, M2.5, Ereignis-Index, Makro-Block, kausales-M0-Re-Run.
"""
import hashlib, json, os, subprocess, time, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FDIR = os.path.join(ROOT, "data", "freeze", "v1.0")

CANONICAL = []
def _d(rel): CANONICAL.extend(sorted(glob.glob(os.path.join(ROOT, rel))))
for pat in ["data/*.npy", "data/manifest*.json", "data/klines/*_1m_full.npy",
            "data/klines/*_manifest.json", "data/macro/*.npy", "data/macro/manifest.json",
            "out/m2/S_total.npy", "out/m2/times.npy", "out/m2/column_names.json",
            "out/m2/m2_report.json", "out/m2/tf_features/*.npy", "out/m2/tf_features/*.json",
            "out/eth_m2/S_total.npy", "out/eth_m2/times.npy", "out/eth_m2/column_names.json",
            "out/phase_c/phase_c_label_report.json", "out/phase_c/testfamily_registry.json",
            "out/phase_d/phase_d_report.json", "out/phase_d/phase_d_summary.md",
            "out/phase_d/phase_d_oos_report.json", "out/phase_d/phase_d_oos_summary.md",
            "out/phase_e/phase_d_report.json", "out/phase_e/phase_d_summary.md",
            "out/phase_e/phase_d_oos_report.json", "out/phase_e/phase_d_oos_summary.md",
            "out/phase_e/testfamily_registry.json",
            "out/m3/*.json", "out/kaskade/*.json", "out/d38/d38_eval_report_v3.json"]:
    _d(pat)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return None

def main():
    os.makedirs(FDIR, exist_ok=True)
    arts, missing = [], []
    for p in CANONICAL:
        rel = os.path.relpath(p, ROOT)
        if not os.path.exists(p):
            missing.append(rel)
            continue
        arts.append({"path": rel, "sha256": sha256_file(p), "bytes": os.path.getsize(p)})
    pip = subprocess.check_output([os.path.join(ROOT, "WORKING/TOOLS/.venv/bin/python"), "-m", "pip", "freeze"],
                                  text=True)
    lock = os.path.join(FDIR, "requirements.lock")
    with open(lock, "w") as f:
        f.write(pip)
    freeze = {
        "version": "v1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "artifacts": arts,
        "n_artifacts": len(arts),
        "requirements_lock": "requirements.lock",
        "known_issues": [
            {"id": "F-018-1", "file": "out/m2/m2_report.json",
             "note": "Report trägt Partial-Flush-SHA 7cf5be38… (Artefakt); kanonische Matrix-SHA = "
                     "862bcbd2… (unabhängig re-verifiziert, WP-003/A6). Report nicht in-place "
                     "korrigiert — Records (WH-001/INDEX/LTM) führen die kanonische SHA."},
            {"id": "D-46-DEFECT", "note": "M0-Grundlinie (Lauf-Alter/Zurückstand/Richtung) = leaky "
                     "(finale Zigzag-Pivots, WP-020 §5) — M1-vs-M0-Kontraste werden mit kausalem "
                     "M0 NUR im Selektionsfenster neu gerechnet (D-46-1 = b); OOS 2025/26 bleibt "
                     "verbraucht (D-21); OOS-Bewertung via Live-Shadow-OOS 2027 (D-45a)."},
        ],
        "rules": {"P-1": "nicht-destruktiv — Freeze ändert keine Quelldateien",
                  "D-47": "Reihenfolge Klines → Freeze v1.0 → Makro (v1.1)",
                  "D-21": "OOS 2025/26 verbraucht (BTC + ETH, je genau 1×)",
                  "D-45a": "Live-Shadow-Run = OOS 2027 (BTC/ETH/XRP, ab 2026-11-22)"},
        "not_in_v1": ["Jahresdateien", "M2.5-Persistenzschicht", "Kreuzungs-Ereignis-Index",
                      "Makro-Block (D-48/49)", "kausales-M0-Re-Run-Artefakte"],
        "missing_expected": missing,
    }
    p = os.path.join(FDIR, "FREEZE.json")
    json.dump(freeze, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    freeze["freeze_sha256"] = sha256_file(p)
    json.dump(freeze, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"FREEZE v1.0 OK: {len(arts)} Artefakte signiert, {len(missing)} erwartete fehlen")
    if missing:
        print("  fehlend:", ", ".join(missing[:10]), "…" if len(missing) > 10 else "")
    print(f"Git: {freeze['git_commit']}")
    print(f"Manifest: {p} (freeze_sha256 {freeze['freeze_sha256'][:12]}…)")
    print(f"Env: {lock} ({len(pip.splitlines())} Zeilen)")

if __name__ == "__main__":
    main()
