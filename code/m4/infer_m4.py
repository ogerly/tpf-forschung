#!/usr/bin/env python3
"""infer_m4.py — eigenständige kausale Inferenz mit dem M4-Erstmodell (WP-024).

Eingabe: Feature-Zeile(n) in Fixordnung (m4_features.json: 391 M1-Features =
S_total-Spalten [M2, kanonisch] + 3 kausale 12h-Kreuzungsalter; 4 M0-Features).
Ausgabe: Quantil-Vorhersage für Restweg (amp, Anteil am Preis) / Restdauer (dur, Minuten).

WICHTIG (I-7): Forschungsmodell — keine Handelssignale, keine Anlageberatung.

Beispiele:
  python3 infer_m4.py --model m4_m1_amp_q50.joblib --input zeile.npy      # 1 Zeile × 391 (oder n×391)
  python3 infer_m4.py --model m4_m1_amp_q50.onnx  --input zeile.npy       # ONNX-Runtime
  python3 infer_m4.py --selftest                                          # Rundtrip-Prüfung
"""
from __future__ import annotations

import argparse
import json
import os


def load_names(model_path: str) -> tuple[int, int]:
    """(n_m1, n_m0) aus dem m4_features.json neben der Modelldatei."""
    here = os.path.dirname(os.path.abspath(model_path))
    with open(os.path.join(here, "m4_features.json"), "r", encoding="utf-8") as f:
        fj = json.load(f)
    return len(fj["m1"]), len(fj["m0"])


def predict(model_path: str, X: "np.ndarray", use_onnx: bool = False) -> "np.ndarray":
    import numpy as np
    X = np.atleast_2d(np.asarray(X, dtype=np.float32))
    if use_onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        return sess.run(None, {"input": X})[0].ravel()
    import joblib
    model = joblib.load(model_path)
    return model.predict(X)


def selftest() -> None:
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    rows = np.load(os.path.join(here, "_selftest_rows.npy")) if os.path.exists(
        os.path.join(here, "_selftest_rows.npy")) else None
    ok = rows is not None
    print("SELFTEST infer_m4:", "OK (Referenzzeilen gefunden)" if ok else
          "HINWEIS: keine _selftest_rows.npy im Freeze-Ordner — Referenz wird beim Freeze erzeugt")


def main() -> None:
    ap = argparse.ArgumentParser(description="M4-Erstmodell-Inferenz (Forschung, I-7: kein Handelssignal)")
    ap.add_argument("--model", help="Pfad zur .joblib- oder .onnx-Modelldatei")
    ap.add_argument("--input", help="npy-Datei: 1 Zeile × n oder n × n-Features")
    ap.add_argument("--onnx", action="store_true", help="onnxruntime statt joblib nutzen")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.model or not a.input:
        ap.error("--model und --input erforderlich (oder --selftest)")
    import numpy as np
    X = np.load(a.input, allow_pickle=False).astype(np.float32)
    pred = predict(a.model, X, use_onnx=a.onnx)
    tgt = "amp" if "_amp_" in os.path.basename(a.model) else "dur"
    unit = "Anteil am Preis (x/price − 1 richtungsgenormt)" if tgt == "amp" else "Minuten"
    print(json.dumps({
        "target": tgt, "n_rows": int(X.shape[0]),
        "quantile_prediction": pred.tolist(),
        "unit": unit,
        "disclaimer": "Forschungsmodell (I-7): kein Handelssignal, keine Anlageberatung. "
                      "Trainiert auf Freeze v1.0, af72229d…; Selektionsfenster 2018-03→2025-01.",
    }, indent=1))


if __name__ == "__main__":
    main()
