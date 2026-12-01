# REPLICATION.md — die kanonische Matrix in 3 Kommandos

**Prinzip (WH-002 v1.1):** Die 1m-Rohdaten brauchen **keinen Dump** — sie sind bei Binance öffentlich.
Publiziert werden **Pipeline + SHA + Manifest**: jeder kann die kanonische Zustands-Matrix regenerieren
und gegen die SHA prüfen. Alle Schritte deterministisch (Seed 42, 1 Thread, SHA ohne Zeitstempel).

## Voraussetzungen

- Python 3.12 · `numpy` · `scikit-learn` (Phase D/E nur) — `pip install numpy scikit-learn`
- Internet (nur Schritt 1: Binance **Public** Data-API `data-api.binance.vision` — kein API-Key)
- ~1 GB Disk (Rohkerzen) · ~8 GB (S_total-Build, temporär)

## Die 3 Kommandos (BTCUSDT, Default)

```bash
# 1) Rohkerzen 1m aus der Binance-Public-API holen + finalisieren
#    (append-only Fetch mit Checkpoint, Resume-fähig; BTC: 2017-08-17 → heute)
python3 code/klines/phase_f_klines.py fetch    --symbol BTCUSDT
python3 code/klines/phase_f_klines.py finalize --symbol BTCUSDT
python3 code/klines/phase_f_klines.py verify   --symbol BTCUSDT   # ms-Einheit, Monotonie, Lücken

# 2) Datenbasis-Verifikation: 9 Timeframes, 1m-Synthese, Cross-Check, Manifest
python3 code/m1_verify_data.py
#    → out/m1-verify-report.json + data/manifest.json (SHA-256, Zeilen, Zeitraum)

# 3) Kanonische M2-Zustands-Matrix bauen + SHA prüfen
python3 code/m2_features.py
#    → out/m2/S_total.npy
sha256sum out/m2/S_total.npy
```

**Erwartete SHA-256 (Kanonik, `S_total.npy`):**

| Asset | SHA-256 |
|---|---|
| **BTCUSDT** | `862bcbd2e6aaa6bdc7bb6cfdae29f053cd92d15ba604aac01174fa2935d44d0e` |
| **ETHUSDT** | `f860b6dafc7bb42c6337a2f61a66460c12da02f34a573884529add9cbc7e1bb6` |

ETH-Variante: `TPF_SYMBOL=ETHUSDT TPF_M2_OUT=$PWD/out/eth_m2 python3 code/m2_features.py`

> **Hinweis Datenstand:** Die SHA ist an den **Datenstand** gebunden (Fetch-Zeitpunkt). Für die
> exakt kanonischen Bytes = Freeze v1.0 (2026-11-22):
> `data/FREEZE.json` (dieses Repo) = Signatur über **70 Artefakte**,
> freeze-SHA `af72229d060e8ca7bfe34402fd4ea6dc77779884dd2d22bf3fbba13925cc1e2a`,
> Git-Commit `78b5453285dca620b7eb392ab1c25361e2766497`.
> Ein späterer Fetch (neue Kerzen) liefert eine **andere** SHA — das ist korrekt, kein Defekt:
> die SHA ist der Beweis der Reproduzierbarkeit *für einen festen Datenstand*.

## Was `S_total` ist (WH-001 §5.2)

Zeilen = letzte abgeschlossene Kerze ≤ t (datenkausal). Features je TF (MA-Satz {2, 5, 9, 20, 50, 100, 200}):

- `d_k` = (MA_k − MA200)/MA200 · 100 % (Abstand zur Referenzachse MA200, d200 ≡ 0)
- `C` = mittlere Spreizung der MAs um ihr Mittel · 100 % (klein = enge Verdichtung)
- `v_k` = Steigung (%/Stunde) · `a_k` = Beschleunigung (Δv)
- `Δ_j,k` = (MA_j − MA_k)/MA200 · 100 % (Kreuzungs-Abstände)

## Nach der Matrix

```bash
# Phase C: Lauf-Labels (Zigzag, 12h-Hauptskala, k1/k2/k3, NUR Selektion 2018-03→2025-01, D-21)
python3 code/phase_c/phase_c_labeling.py

# Phase D: M1-vs-M0-Kontrast + Dual-Null (In-Sample, gezählte 30 Zellen)
python3 code/phase_d/phase_d_modeling.py

# M4-Modell: Freeze-Check + Inferenz (joblib/ONNX, Self-Tests 11/11)
python3 code/m4/infer_m4.py --selftest
```

## Ehrlichkeits-Rahmen (I-7/D-55 — gehört zur Replikation)

- Alle In-Sample-Zahlen der Reports in `data/` = **Selektionsfenster 2018-03 → 2024-12** (BTC) bzw.
  analog (ETH) — **In-Sample-Charakterisierung, kein OOS-Beleg**.
- OOS-Pässe: BTC/ETH je genau 1× (2025-01 → Datenende) — **verbraucht** (D-21). OOS-Befund: Signal
  vorzeichenstabil, stark gedämpft (≈2,5–15× In-Sample-Überschätzung); ETH-amp überlebt OOS **nicht**.
- Kein Handelssignal-Beleg (I-7).
