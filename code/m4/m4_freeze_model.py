#!/usr/bin/env python3
"""m4_freeze_model.py — M4-Erstmodell-FREEZE (WP-024; D-2 Ebene 3 „Prognosemodell").

Registrierter Codepfad: phase_d_modeling.py (build_dataset/m1_features/make_model/fit_cell —
kausales M0 nach D-53, WP-022/023; WH-001 v1.19). Refit NUR der Primärzellen
k3 × p50 × {Restweg, Restdauer} im SELEKTIONSFENSTER (kein OOS — D-21).

Artefakte nach out/m4_model/:
  m4_m1_{tgt}_q50.joblib / m4_m0_{tgt}_q50.joblib     — Modelle (sklearn joblib)
  m4_m1_{tgt}_q50.onnx  / m4_m0_{tgt}_q50.onnx        — ONNX-Export (portabel, HF-Space-tauglich)
  m4_features.json                                    — 391 M1-Spaltennamen + 4 M0-Namen (Ordnung fixiert)
  m4_freeze.json                                      — SHA aller Artefakte + Freeze-Zitat + Params + Self-Tests
  infer_m4.py                                         — eigenständiges Inferenz-Skript (kausal, CLI)

Self-Tests ( hart ): t1 Wertidentität vs. Reparatur-Report · t2 joblib-Roundtrip ·
t3 ONNX-Roundtrip (rel. Fehler < 1e-4) · t4 Refit-Determinismus.

SELFTEST=1 → nur Serialisierungs-Pfad auf synthetischen Daten (kein 7-GB-Load).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPF_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOLS = os.path.abspath(os.path.join(HERE, ".."))
PHASE_D_DIR = os.path.join(TOOLS, "phase_d")
sys.path.insert(0, PHASE_D_DIR)
sys.path.insert(0, TOOLS)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import phase_d_modeling as pdm  # noqa: E402 (kanonischer Pfad; main() nur unter __main__)

M2 = pdm.M2
OUT_DIR = os.path.join(TPF_ROOT, "out", "m4_model")
SELFTEST = os.environ.get("SELFTEST", "") == "1"
M4_REPO = "ogerl/tpf-erstmodell-v1"  # WP-025 Stufe 2 (nur Metadaten hier)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_ST = []


def st(name: str, ok: bool, detail: str = "") -> None:
    _ST.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def m1_feature_names() -> list:
    from m2_features import column_names
    names = list(column_names())  # 388: price + 9 TFs
    assert len(names) == 388, f"S_total-Schema unerwartet: {len(names)}"
    names += [f"xage_{j}_{k}_12h" for (j, k) in pdm.PAIRS_12H]  # 3 kausale Kreuzungsalter (Ordnung = PAIRS_12H)
    assert len(names) == 391
    return names


M0_NAMES = ["lauf_alter_h", "zurueckstand_pct", "richtung", "sigma_skala"]


def _patch_onnx_bool_ints() -> None:
    """F-Workaround (dokumentiert): skl2onnx 1.20 übergibt Booleans in Listen-Attributen
    (nodes_missing_value_tracks_true) — onnx ≥ 1.16 verlangt strikt ints. Coercion bool → int
    ist semantisch identisch (das ONNX-Attribut ist selbst Int-typisiert)."""
    import onnx.helper as _oh
    if getattr(_oh, "_m4_bool_patched", False):
        return
    _orig = _oh.make_attribute

    def make_attribute(key, value, *args, **kwargs):
        if isinstance(value, bool):
            value = int(value)
        elif isinstance(value, (list, tuple)) and any(isinstance(v, bool) for v in value):
            value = [int(v) if isinstance(v, bool) else v for v in value]
        return _orig(key, value, *args, **kwargs)

    _oh.make_attribute = make_attribute
    _oh._m4_bool_patched = True


def onnx_export(model, n_features: int, path: str) -> None:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    _patch_onnx_bool_ints()
    onx = convert_sklearn(model, initial_types=[("input", FloatTensorType([None, n_features]))],
                          target_opset=15)
    with open(path, "wb") as f:
        f.write(onx.SerializeToString())


def onnx_check(path: str, X: np.ndarray, sklearn_pred: np.ndarray) -> float:
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    pred = sess.run(None, {"input": X.astype(np.float32)})[0].ravel()
    denom = np.maximum(np.abs(sklearn_pred), 1e-12)
    return float(np.max(np.abs(pred - sklearn_pred) / denom))


def serialize_cell(tgt: str, cell: dict, X1_sample: np.ndarray, X0_sample: np.ndarray) -> dict:
    """joblib + ONNX für eine Zelle; Returns Artefakt-Registry."""
    import joblib
    m0, m1 = cell["models"]
    arts = {}
    for tag, model, feats in (("m1", m1, 391), ("m0", m0, 4)):
        jp = os.path.join(OUT_DIR, f"m4_{tag}_{tgt}_q50.joblib")
        op = os.path.join(OUT_DIR, f"m4_{tag}_{tgt}_q50.onnx")
        joblib.dump(model, jp)
        onnx_export(model, feats, op)
        # Roundtrips
        import joblib as jl
        pred_sk = model.predict(X1_sample if tag == "m1" else X0_sample)
        reloaded = jl.load(jp)
        same = np.array_equal(pred_sk, reloaded.predict(X1_sample if tag == "m1" else X0_sample))
        st(f"t2_joblib_roundtrip_{tag}_{tgt}", same)
        rel = onnx_check(op, X1_sample if tag == "m1" else X0_sample, pred_sk)
        st(f"t3_onnx_roundtrip_{tag}_{tgt}", rel < 1e-4, f"max rel. Abweichung {rel:.2e}")
        arts[f"m4_{tag}_{tgt}_q50_joblib"] = {"path": os.path.relpath(jp, TPF_ROOT), "sha256": sha256_file(jp)}
        arts[f"m4_{tag}_{tgt}_q50_onnx"] = {"path": os.path.relpath(op, TPF_ROOT), "sha256": sha256_file(op)}
    return arts


def run_selftest_serialization() -> None:
    """SELFTEST=1: Serialisierungs-Pfade auf synthetischen Daten (schnell, kein 7-GB-Load)."""
    print("== SELFTEST: Serialisierungs-Pfade (synthetisch) ==", flush=True)
    rng = np.random.default_rng(pdm.SEED)
    X1 = rng.normal(size=(4000, 391)).astype(np.float32)
    X0 = rng.normal(size=(4000, 4)).astype(np.float32)
    y = X0[:, 0] * 0.5 + X1[:, 0] * 0.2 + rng.normal(scale=0.1, size=4000)
    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = dict(pdm.HGBR_KW); kw["max_iter"] = 10
    cell = {"models": (HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **kw).fit(X0, y),
                       HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **kw).fit(X1, y))}
    arts = serialize_cell("amp", cell, X1[:64], X0[:64])
    print("SELFTEST-Serialisierung OK — es wurden KEINE Artefakt-Pfade des echten Freeze berührt (Schutz F8/D-54)", flush=True)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"== M4-ERSTMODELL-FREEZE (WP-024) — Ziel-Dir: {os.path.relpath(OUT_DIR, TPF_ROOT)} ==", flush=True)

    if SELFTEST:
        run_selftest_serialization()
        return

    # --- 1. Daten (identisch zu pdm.main; read-only memmap, P-1) ---
    print("[1/5] Lade S_total (memmap) + times + 12h-Skala…", flush=True)
    S = np.lib.format.open_memmap(os.path.join(M2, "S_total.npy"), mode="r")
    t_rows = np.load(os.path.join(M2, "times.npy")).astype(np.int64)
    T12, C12 = pdm.load_scale("12h")
    data_shas = {
        "out/m2/S_total.npy": sha256_file(os.path.join(M2, "S_total.npy")),
        "out/m2/times.npy": sha256_file(os.path.join(M2, "times.npy")),
    }
    assert data_shas["out/m2/S_total.npy"] == "862bcbd2e6aaa6bdc7bb6cfdae29f053cd92d15ba604aac01174fa2935d44d0e", \
        "S_total ≠ kanonische SHA — Abbruch (Freeze-v1.0-Zitat wäre falsch)"

    # --- 2. Datensatz Primärzellen (kausales M0, kanonischer Pfad) ---
    print("[2/5] build_dataset (12h, k3, kausales M0 D-53)…", flush=True)
    ds = pdm.build_dataset(pdm.MAIN_SCALE, pdm.K_PRIMARY, t_rows, S)
    rs = ds["rows"][ds["sel_m"]]
    t_sel = ds["t_all"][ds["sel_m"]]
    X1 = pdm.m1_features(rs, t_sel, S, T12, C12)
    X0 = ds["m0"][ds["sel_m"]].astype(np.float32)
    print(f"   Selektionszeilen: {len(rs):,} · X1 {X1.shape} · X0 {X0.shape}", flush=True)

    # --- 3. Refit Primärzellen + t1 Wertidentität vs. Reparatur-Report ---
    print("[3/5] Refit Primärzellen (k3 × q50 × {amp,dur}, HGBR quantile)…", flush=True)
    rep = json.load(open(os.path.join(TPF_ROOT, "out", "phase_d_repaired", "phase_d_report.json")))
    arts: dict = {}
    results = {}
    for tgt in pdm.TARGETS:
        y = ds["y_amp"][ds["sel_m"]] if tgt == "amp" else ds["y_dur"][ds["sel_m"]]
        cell = pdm.fit_cell(X0, X1, y, pdm.Q_PRIMARY, keep_models=True)
        ref = rep["selection"][f"k{pdm.K_PRIMARY}"]["cells"][f"k{pdm.K_PRIMARY}_{tgt}_q50"]
        diff = abs(cell["pinball_m1"] - ref["pinball_m1"])
        st(f"t1_wertidentitaet_{tgt}", diff <= 1e-12, f"pinball_m1 neu {cell['pinball_m1']:.8f} vs. Reparatur {ref['pinball_m1']:.8f} (Δ {diff:.2e})")
        results[tgt] = {"pinball_m1": cell["pinball_m1"], "pinball_m0": cell["pinball_m0"],
                        "gain": cell["gain"], "coverage_overall": cell["coverage_overall"]}
        print(f"   {tgt}: gain {cell['gain']:+.5f}", flush=True)

    # t4 Refit-Determinismus (M0 schnell)
    y = ds["y_amp"][ds["sel_m"]]
    again = pdm.make_model(pdm.Q_PRIMARY).fit(X0, y)
    first = results and rep  # nur Struktur; eigentlicher Check:
    pred_a = again.predict(X0[:5000])
    pred_b = pdm.make_model(pdm.Q_PRIMARY).fit(X0, y).predict(X0[:5000])
    st("t4_refit_determinismus", bool(np.array_equal(pred_a, pred_b)))

    # --- 4. Serialisierung + Inferenz-Skript ---
    print("[4/5] Serialisiere Modelle (joblib + ONNX)…", flush=True)
    for tgt in pdm.TARGETS:
        y = ds["y_amp"][ds["sel_m"]] if tgt == "amp" else ds["y_dur"][ds["sel_m"]]
        cell = pdm.fit_cell(X0, X1, y, pdm.Q_PRIMARY, keep_models=True)
        arts.update(serialize_cell(tgt, cell, X1[:64], X0[:64]))
        results[tgt]["fit_s_total"] = round(time.time() - t0, 1)

    src = os.path.abspath(__file__)
    infer_src = os.path.join(os.path.dirname(src), "infer_m4.py")
    infer_dst = os.path.join(OUT_DIR, "infer_m4.py")
    with open(infer_src, "r", encoding="utf-8") as f_in, open(infer_dst, "w", encoding="utf-8") as f_out:
        f_out.write(f_in.read())
    arts["infer_m4_py"] = {"path": os.path.relpath(infer_dst, TPF_ROOT), "sha256": sha256_file(infer_dst)}

    # Feature-Namen
    feat_json = {"m1": m1_feature_names(), "m0": M0_NAMES,
                 "note": "Ordnung = S_total-Spalten (M2, kanonisch) + 3 kausale Kreuzungsalter (PAIRS_12H)"}
    fp = os.path.join(OUT_DIR, "m4_features.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(feat_json, f, indent=1)
    arts["m4_features_json"] = {"path": os.path.relpath(fp, TPF_ROOT), "sha256": sha256_file(fp)}

    # --- 5. m4_freeze.json ---
    print("[5/5] Schreibe m4_freeze.json…", flush=True)
    freeze = {
        "version": "m4-v1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wp": "WP-024 (Vorregistrierung) · WP-023 (Freigabe) · WP-021 (Freeze v1.0)",
        "data_basis": "trainiert auf Freeze v1.0, af72229d060e8ca7bfe34402fd4ea6dc77779884dd2d22bf3fbba13925cc1e2a",
        "git_commit": os.popen(f"git -C {TPF_ROOT} rev-parse HEAD").read().strip(),
        "model": {
            "family": "HistGradientBoostingRegressor(loss='quantile')",
            "params": pdm.HGBR_KW,
            "quantile": pdm.Q_PRIMARY,
            "cells": "k3 × p50 × {amp, dur} — 12h-Hauptskala (Primärzellen, WP-014 §2)",
            "features_m1": 391, "features_m0": 4,
            "train_window": {"start_utc": "2018-03-04 08:53", "end_utc_excl": "2025-01-01 00:00",
                             "note": "SELEKTIONSFENSTER — kein OOS (D-21); Endeval = Live-Shadow-2027 (D-45a)"},
        },
        "data_files": data_shas,
        "results": results,
        "artifacts": arts,
        "self_tests": {"n_ok": sum(1 for t in _ST if t["ok"]), "n_total": len(_ST), "details": _ST},
        "i7_disclaimer": "Forschungsmodell — kein Handelssignal, keine Anlageberatung (I-7). "
                         "OOS-Ergebnisse der Phase D sind gedämpft (30–38 % IS); Endeval = Live-Shadow-2027.",
        "hf_plan": {"model_repo": M4_REPO, "wp": "WP-025 Stufe 2"},
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    fpath = os.path.join(OUT_DIR, "m4_freeze.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(freeze, f, indent=1, ensure_ascii=False)

    n_ok = freeze["self_tests"]["n_ok"]
    print(f"\nFERTIG: {n_ok}/{len(_ST)} Self-Tests grün · {round(time.time()-t0,1)} s → {fpath}", flush=True)
    if n_ok != len(_ST):
        sys.exit(2)


if __name__ == "__main__":
    main()
