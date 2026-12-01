# PBO-E1 — Backtesting Overfitting (Bailey/López de Pedraza 2014), E1–E4

| Feld | Wert |
|---|---|
| **ID** | PBO-E1 (K-1, TPF-WP-042 §4) |
| **Registriert** | 2026-12-01 (VOR E1) · publiziert im Public-Repo (A5, 2026-12-01) |
| **Status** | **VORREGISTRIERT** — wird bei E1 (2027-03-31) ausgeführt; **keine Varianten nach E1** |

## Definition

**PBO** = Anteil der (vorab gezählten) Strategien/Varianten, deren **OOS-Performance unter ihrer
IS-Performance** bleibt (Bailey & López de Pedraza 2014). PBO ∈ [0,1]; PBO > 0.5 = „mehr als die
Hälfte der Varianten verfehlt ihre In-Sample-Leistung out-of-sample“ — Maß für
Overfitting-Risiko **bei gezählter n**.

> **Grenze (ehrlich, D-55):** n = 18 gezählte Varianten → PBO-Verteilung ist **breit**.
> Interpretation = **Richtung**, nicht Signifikanz. PBO ersetzt nicht die Dual-Null (D-37);
> es ergänzt sie um die **Selektions-Breite** (wie viel gewählt wurde).

## E1 (Termin 2027-03-31)

| Feld | Wert |
|---|---|
| **Fenster** | Shadow-Predictions **2026-11-27 → 2027-03-31** (erstes OOS-Fenster) |
| **Variante** | **m4-v1.0** (Freeze `af72229d060e…`) — **unverändert** (D-21: kein Retraining vor E4) |
| **Metrik** | Pinball-Loss (amp & dur), **IS-Selektion (2018-03→2024-12) vs. OOS-Fenster (Shadow)** |
| **Zellen** | je Skala **k3 × p50** (Primärzelle, D-38) + je Skala deskriptiv |
| **PBO** | Anteil der Skalen-Varianten (9 TF × {amp, dur} = **gezählt: 18**), deren **OOS-Pinball > IS-Pinball** |
| **Regel** | **wird VOR E1 in diesem File fixiert** — gezählt, nicht gewählt (D-37) |

## E2 – E4 (2027-06-30 / 2027-09-30 / 2027-12-31)

- Gleiche Definition, **längeres Fenster** (akkumulierende Shadow-Predictions).
- **Keine neuen Varianten nach E1** (Selektions-Breite eingefroren).
- E4 = End-Evaluation: PBO über das gesamte 2027-Schattenjahr.

## Befundstatus (I-7)

- **PBO ≈ 0.5** = Erwartungsniveau (Zufall bei gezählter n) — **kein Befund**, kein Defekt.
- **PBO < 0.5** = Varianten überleben die IS→OOS-Übersetzung besser als Zufall — **Stütze** (mit n-Caveat).
- **PBO > 0.5** = Mehrzahl der Varianten verfehlt IS-Leistung OOS — **Overfitting-Signal** (mit n-Caveat).
- **Immer berichten:** n (gezählt), PBO-Intervall, Fenster-Datum, Variante (SHA), Metrik, IS- und OOS-Pinball je Zelle.

## Verweise

- TPF-WP-042 §4 (K-1: PBO + Deflated Sharpe + Multi-Testing) · K-1-Artefakt `out/robo/v6_frei/k1_pbo_dsr.json` (T3)
- TPF-WP-029 (Shadow-Run E1–E4) · WH-001 v1.21 (D-21, D-37, D-45a) · `data/m4_freeze.json` (m4-v1.0)
- Bailey, D. & López de Pedraza, P. (2014): *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality* — Journal of Portfolio Management.
