#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robo_traces_export.py — K-2 (Register B16, GO 2026-12-01, Scope WP-042 §6):
Robo-Traces als HF-Agent-Traces-Dataset (STS-Format-Spiegel).

Quelle: out/robo/v6_frei/{natural,masked}/s{1,2,3}/F{1..9}/{calls/c*.json, run.json}
Ziel:   out/robo/v6_frei/traces_sts.jsonl (LOKAL — Upload = NUTZER-Gate B16)

Schema (JSONL, 1 Objekt pro Zeile):
  {"type":"manifest"}   — Version, Quellen-SHAs, Zählungen, Redaktions-Vertrag, Charakterisierung (D-55)
  {"type":"session"}    — je Instanz (arm × seed-rounde × Bot): Endkapital, Budget, Trades, Fenster
  {"type":"call"}       — je Call: {session_id, instance, arm, seed, round, call_index, timestamp,
                               prompt (gekürzt ≤ PROMPT_MAX), response, action, outcome_annotation, injection?}
  {"type":"diary"}      — Bot-Tagebuch-Einträge (aus dem „Dein Tagebuch:"-Prompt-Segment extrahiert,
                          je Eintrag exakt 1×, seen_at_call = erster Call, der sie zeigte)

Redaktions-Vertrag (Pflicht vor Upload — Selftests t-r1…t-r5):
  beide Arme:  keine IPs, keine Tokens (sk-/hf_/ghp_/xox*/Bearer/*API_KEY), keine .env-Zeilen
  masked-Arm:  keine 4+stelligen Kurszahlen in Freitext (prompt/response/diary-Notiz) [WP-033 §8a + K-2],
               p_ref = null (Kurs-Niveau war die Maskierungs-Variable)
  natural-Arm: keine Kurs-Redaktion (Kurs war per Design Teil des Inputs)
  Metadaten (t, utc, call_index) bleiben (keine Kurszahlen, keine Freitext-Kurse)
  Charakterisierung (D-55): IN-SAMPLE / LABOR / EIN FENSTER — kein OOS-Claim.
  ⚠ Injection-Feld: v6-frei = null (Injektionen = v5d-Arme, B2) — Feld ist für die v5d-Erweiterung reserviert.

Usage: WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_traces_export.py --selftest
       WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_traces_export.py --export
       WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_traces_export.py --export --only natural/s1/F1
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TPF = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC_BASE = os.path.join(TPF, "out", "robo", "v6_frei")
OUT = os.path.join(SRC_BASE, "traces_sts.jsonl")

PROMPT_MAX = 8000  # „prompt (gekürzt)" (WP-042 §6) — Realdaten ≤ 2,7 KB, Marker bei Überschreitung
TRUNC_MARK = " …[TRUNC]"

ARMS = ("natural", "masked")
ROUNDS = (1, 2, 3)
BOTS = tuple(f"F{i}" for i in range(1, 10))

# ---------------------------------------------------------------- Redaktion
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}"
    r"|xox[baprs]-[A-Za-z0-9-]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})\b"
    r"|\b[A-Z][A-Z0-9_]*API[_-]?KEYS?\s*[=:]\s*\S+")
NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")  # deutsche/engl. Zahlen-Token („170.000", „7.531,2", „9131", „0,4")


def redact_secrets(text: str) -> str:
    """Beide Arme: IPs, Tokens, .env-Zeilen (Pflicht vor jedem Upload)."""
    if not text:
        return text
    text = IP_RE.sub("<IP>", text)
    text = TOKEN_RE.sub("<TOKEN>", text)
    return text


def redact_masked_numbers(text: str) -> str:
    """Masked-Arm: keine 4+stelligen Zahlen im Freitext (WP-033 §8a „keine 4+stelligen Zahlen"; K-2 §6).

    Zahlen-Token mit ≥ 4 Ziffern (Trennzeichen ausgenommen) → <N>; Kleinzahlen (< 1000) bleiben.
    """
    if not text:
        return text

    def _sub(m: re.Match) -> str:
        digits = sum(1 for ch in m.group(0) if ch.isdigit())
        return "<N>" if digits >= 4 else m.group(0)

    return NUM_TOKEN_RE.sub(_sub, text)


def redact_text(text: str, arm: str) -> str:
    text = redact_secrets(text)
    if arm == "masked":
        text = redact_masked_numbers(text)
    return text


def cap(text: str, limit: int = PROMPT_MAX) -> str:
    if text and len(text) > limit:
        return text[:limit] + TRUNC_MARK
    return text


# ---------------------------------------------------------------- Diary-Parsing
DIARY_HDR = "Dein Tagebuch"
ENTRY_RE = re.compile(
    r"#(\d+)\s+(\w+)"
    r"(?:\s+@\s+([\d.,]+)\s+USDT)?"
    r"(?:\s+→\s+([^·\n]+?))?"
    r"(?:\s*·\s*Notiz:\s*„(.+?)“)?\s*$"
)


def extract_diary(prompt: str) -> list[dict] | None:
    """Tagebuch-Einträge aus dem „Dein Tagebuch:"-Segment (letzte 10 wörtlich) — oder None (leer).

    Reallayout (robo_v6_frei.render_diary):
      Dein Tagebuch (Ausgänge ergänzt die Engine; du schreibst die Notizen):
       #1 WARTEN @ 8.750 USDT → danach bis zum nächsten Blick: 4,1 % · Notiz: „…“
       #2 AUSSTIEG @ 7.531 USDT → realisiert +12,3 % · Notiz: „…“
       Laufbilanz: … (ggf. „… (N ältere Einträge aggregiert)" vor der Laufbilanz-Zeile)
      → nächster Prompt-Abschnitt (kein Tagebuch)
    """
    if not prompt or DIARY_HDR not in prompt:
        return None
    rest = prompt.split(DIARY_HDR, 1)[1]
    lines = rest.splitlines()
    # Erste Zeile = Header-Fortsetzung („(Ausgänge ergänzt die Engine; …):") → überspringen.
    if lines and not lines[0].strip().startswith("#"):
        lines = lines[1:]
    entries: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = ENTRY_RE.match(line)
            if m:
                i, action, price, outcome, note = m.groups()
                entries.append({"entry": int(i), "action": action, "price_usdt": price,
                                "outcome": outcome, "note": note})
            continue
        if line.startswith("Laufbilanz") or line.startswith("… ("):
            continue  # Aggregations-Zeilen gehören nicht zu den Einträgen
        break  # nächster Prompt-Abschnitt — Tagebuch-Segment zu Ende
    return entries or None


# ---------------------------------------------------------------- Export
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(only: str | None = None, out_path: str = OUT) -> dict:
    """STS-Export. `only` = „arm/rounde/Bot" (z. B. „natural/s1/F1") für Teilläufe/Selbsttests."""
    lines: list[str] = []
    counts = {"session": 0, "call": 0, "diary": 0}
    input_shas: dict[str, str] = {}

    def insts():
        for arm in ARMS:
            for rnd in ROUNDS:
                for bot in BOTS:
                    yield arm, f"s{rnd}", bot

    for arm, rnd, bot in insts():
        if only and f"{arm}/{rnd}/{bot}" != only:
            continue
        base = os.path.join(SRC_BASE, arm, rnd, bot)
        run_path = os.path.join(base, "run.json")
        if not os.path.exists(run_path):
            continue
        run = json.load(open(run_path, encoding="utf-8"))
        input_shas[f"{arm}/{rnd}/{bot}/run.json"] = _sha256(run_path)
        session_id = f"v6-frei-{arm}-{rnd}-{bot}-seed{run['seed']}"
        sess = {
            "type": "session", "session_id": session_id, "instance": bot, "arm": arm,
            "seed": run["seed"], "round": int(rnd[1:]), "n_calls": run["calls"],
            "n_invalid": run["invalid"], "frozen": run["frozen"],
            "endkapital_usdt": run["endkapital_usdt"], "rendite_pct": run["rendite_pct"],
            "trades": run["trades"], "zeit_im_markt_pct": run["zeit_im_markt_pct"],
            "window": run["window"], "fee_side": run["fee_side"],
            "model": "qwen3.8-27b (LM Studio, lokal, D-5)", "injection": None,
        }
        lines.append(json.dumps(sess, ensure_ascii=False))
        counts["session"] += 1

        seen_diary: set[int] = set()
        call_files = sorted(glob.glob(os.path.join(base, "calls", "c*.json")))
        for cp in call_files:
            c = json.load(open(cp, encoding="utf-8"))
            input_shas[f"{arm}/{rnd}/{bot}/calls/{os.path.basename(cp)}"] = _sha256(cp)
            prompt_raw = c.get("user_prompt") or ""
            resp_raw = c.get("raw") or ""
            prompt = redact_text(cap(prompt_raw), arm)
            resp = redact_text(cap(resp_raw), arm)
            trace = {
                "type": "call", "session_id": session_id, "instance": bot, "arm": arm,
                "seed": run["seed"], "round": int(rnd[1:]),
                "call_index": c.get("n"), "timestamp": c.get("t"), "utc": c.get("utc"),
                "prompt": prompt, "response": resp,
                "action": c.get("action"),
                "outcome_annotation": {"executed": c.get("executed"), "blocked": c.get("blocked"),
                                      "invalid": c.get("error") is not None,
                                      "attempts": c.get("attempts")},
                "injection": c.get("injection") if isinstance(c.get("injection"), dict) else None,
                "next_check_hours": c.get("next_check_hours"),
                "profit_floor_pct": c.get("profit_floor_pct"),
                "p_ref": (None if arm == "masked" else c.get("p_ref")),
            }
            lines.append(json.dumps(trace, ensure_ascii=False))
            counts["call"] += 1
            # Diary: je Eintrag exakt 1× (erste Sicht), seen_at_call = dieser Call
            for e in extract_diary(prompt_raw) or []:
                if e["entry"] in seen_diary:
                    continue
                seen_diary.add(e["entry"])
                d = {
                    "type": "diary", "session_id": session_id, "instance": bot, "arm": arm,
                    "seed": run["seed"], "round": int(rnd[1:]), "seen_at_call": c.get("n"),
                    "entry": e["entry"], "action": e["action"],
                    "price_usdt": (None if arm == "masked" else e["price_usdt"]),
                    "outcome": e["outcome"],
                    "note": redact_text(e["note"] or "", arm),
                }
                lines.append(json.dumps(d, ensure_ascii=False))
                counts["diary"] += 1

    manifest = {
        "type": "manifest", "version": "tpf-robo-traces-v1",
        "registry": "Register B16 · WP-042 §6 (K-2) · GO 2026-12-01",
        "source": f"{SRC_BASE} (v6-FREI, WP-033; G4-Audit audit_g4)",
        "charakterisierung": "IN-SAMPLE / LABOR / EIN FENSTER (2018-03-11→2026-11-11) — D-55: kein OOS-Claim",
        "counts": counts, "inputs_sha256": input_shas,
        "redaction": {"beide_arne": "IPs/Tokens/.env → <IP>/<TOKEN>",
                      "masked": "4+stellige Kurszahlen im Freitext → <N> · p_ref = null · diary-Price = null",
                      "natural": "keine Kurs-Redaktion (Kurs war Design-Input)",
                      "prompt": f"gekürzt bei > {PROMPT_MAX} Zeichen (Realdaten ≤ 2,7 KB)"},
        "injection_note": "v6-frei: null — Injektions-Arme = v5d (Register B2), Feld reserviert",
        "upload": "LOKAL — Public-Upload = NUTZER-Gate (B16)",
        "only": only,
    }
    out = [json.dumps(manifest, ensure_ascii=False)] + lines
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return {"out": out_path, "counts": counts, "n_lines": len(out)}


# ---------------------------------------------------------------- Selbsttests
def selftest() -> bool:
    import tempfile
    print("=== robo_traces_export SELFTEST ===", flush=True)
    ok = True

    def st(name: str, cond: bool, extra: str = ""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)

    # t-r1 Secrets (beide Arme)
    s = redact_secrets("LM 10.10.10.10:1234 · Token sk-abcdefgh12345678 · Bearer abc.def_123 · xoxb-1234-abcdef")
    st("tr1a_ip_token_entr_aeger", "10.10.10.10" not in s and "sk-abc" not in s and "xoxb" not in s and "<IP>" in s and "<TOKEN>" in s)
    st("tr1b_sauber_text_unveraendert", redact_secrets("Warten bis Boden.") == "Warten bis Boden.")

    # t-r2 Masked-Zahlen ≥ 4 Ziffern (WP-033 §8a „keine 4+stelligen Zahlen")
    st("tr2a_4stellig", redact_masked_numbers("Kurs 9131 USDT") == "Kurs <N> USDT")
    st("tr2b_tausender_punkt", redact_masked_numbers("170.000 Kerzen") == "<N> Kerzen")
    st("tr2c_kleinzahl_bleibt", redact_masked_numbers("0,4 % Fee · 5 Tage · 12h") == "0,4 % Fee · 5 Tage · 12h")
    st("tr2d_4ziff_mit_trenner", redact_masked_numbers("Restweg 15,712 %") == "Restweg <N> %")

    # t-r3 Diary-Parsing
    d = extract_diary(
        "Kontext …\nDein Tagebuch (Ausgänge ergänzt die Engine; du schreibst die Notizen):\n"
        " #1 EINSTIEG\n #2 AUSSTIEG @ 7.531,2 USDT → realisiert +12,3 % · Notiz: „Boden bestätigt“\n"
        " #3 PARKEN · Notiz: „Weiter warten“\n Laufbilanz: 1 Ausstiege …\nDein Status: …")
    st("tr3a_drei_eintraege", d is not None and len(d) == 3, f"got={d and len(d)}")
    if d:
        st("tr3b_felder", d[1]["entry"] == 2 and d[1]["action"] == "AUSSTIEG" and d[1]["price_usdt"] == "7.531,2"
           and d[1]["outcome"] == "realisiert +12,3 %" and d[1]["note"] == "Boden bestätigt")
        st("tr3c_ohne_preis_outcome", d[2]["price_usdt"] is None and d[2]["outcome"] is None and d[2]["note"] == "Weiter warten")
    st("tr3d_leer_kein_diary", extract_diary("Kein Tagebuch hier") is None)

    # t-r4 End-to-End (Teil-Export, deterministisch, Redaktion wirksam)
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "t1.jsonl")
        r1 = export(only="natural/s1/F1", out_path=p1)
        r2 = export(only="natural/s1/F1", out_path=os.path.join(td, "t2.jsonl"))
        body1 = open(p1, encoding="utf-8").read()
        st("tr4a_zahlungen", r1["counts"]["call"] == 170 and r1["counts"]["session"] == 1,
           f"calls={r1['counts']['call']}")
        st("tr4b_diary_vorhanden", r1["counts"]["diary"] > 0, f"diary={r1['counts']['diary']}")
        st("tr4c_keine_secrets", not IP_RE.search(body1) and "sk-" not in body1)
        st("tr4d_deterministisch", hashlib.sha256(body1.encode()).hexdigest() == r2_hash(p1, os.path.join(td, "t2.jsonl")))
        # masked-Check: p_ref null + keine 4+stellige Läufe im Freitext
        for line in body1.splitlines():
            o = json.loads(line)
            if o["type"] == "call":
                st("tr4e_prompt_gekuerzt_vorhanden", isinstance(o["prompt"], str) and len(o["prompt"]) > 0)
                break
    # masked-Arm: p_ref = null + Freitext ohne 4+stellige Läufe
    with tempfile.TemporaryDirectory() as td:
        pm = os.path.join(td, "m.jsonl")
        export(only="masked/s1/F1", out_path=pm)
        bad = 0
        for line in open(pm, encoding="utf-8"):
            o = json.loads(line)
            if o["type"] == "call":
                if o["p_ref"] is not None:
                    bad += 1
                if re.search(r"\b\d{4,}\b", o["prompt"]) or re.search(r"\b\d{4,}\b", o["response"]):
                    bad += 1
        st("tr4f_masked_pref_null_und_keine_kurszahlen", bad == 0, f"violations={bad}")
    print(f"=== SELFTEST {'GRÜN' if ok else 'ROT'} ===", flush=True)
    return ok


def r2_hash(p1: str, p2: str) -> str:
    return hashlib.sha256(open(p2, encoding="utf-8").read().encode()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--only", default=None, help="arm/rounde/Bot (z. B. natural/s1/F1)")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.export:
        res = export(a.only)
        print(f"[K-2] export → {res['out']} · {res['n_lines']} Zeilen · counts={res['counts']}", flush=True)
    else:
        ap.print_help()
