# phase_d/ — Phase-D-Modellierung (WP-014 §2)

**Verteilungsvorhersage vs. Preis-Grundlinie** (M4-Primärachse, WH-001 §4.6):
„Gegeben Zustand über alle TFs bei t: pro Skala — wie weit (%), wie lange, welche Richtung
bis zum nächsten signifikanten Wendepunkt, **als Verteilung**." Phase D = **Kontrast-Test**:
trägt der Multi-TF-Zustand (M1, 391 Features) ÜBER die Preis-Grundlinie (M0, 4 Features) hinaus?
Ausgeführt nach **Grünlicht des Nutzers (2026-11-17, WP-014 §4.4)** — OOS-Pass = **separates Grünlicht (D-21)**.

## Aufruf

```bash
cd Tiefpassfilter-verschiedener-Ordnung
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/phase_d/phase_d_modeling.py            # full: dev(1h) + selection(12h) + dual-null
# Modi:
PHASE_D_MODE=selftests  …    # nur Self-Tests + Report (schnellster Gate)
PHASE_D_MODE=dev      …      # Self-Tests + 1h-Dev (Pipeline-Smoke, NICHT gezählt)
PHASE_D_MODE=selection …     # + Selektionslauf 12h (30 gezählte Zellen + 15 Grundlinien)
PHASE_D_MODE=nulls    …      # + Dual-Null (B_block=20, B_garch=10; Primärzelle k3×p50)
PHASE_D_MODE=oos      …      # OOS-GENAU-1× (D-21) — NUR mit separatem Nutzer-Grünlicht!
```

## IN / OUT

| | Pfad (relativ zum TPF-Root) |
|---|---|
| IN | `out/m2/S_total.npy` (4.554.937 × 388, SHA `862bcbd2…`, **unverändert P-1**) + `times.npy` |
| IN | `data/BTCUSDT_{1h,12h,1m}.npy` (1m nur für GARCH-Null-Synthese) |
| IN | `WORKING/TOOLS/kaskade_a0a.py` → `zigzag`, `SEL_START/SEL_END`, `fit_garch11`, `sim_garch11` (kanonisch, F-R4-2) |
| IN | `WORKING/TOOLS/m2_features.py` → `resample_completed`, `sma`, `tf_feature_block` (Gleichwertigkeit M2-Pfad für GARCH-Null) |
| IN | `out/phase_c/testfamily_registry.json` (**FIXIERT Phase D, 2026-11-17**) |
| OUT | `out/phase_d/phase_d_report.json` (vollständig, Self-Tests, SHAs, Null-Gains, empirische p) |
| OUT | `out/phase_d/phase_d_summary.md` (deutsche Zusammenfassung + Tabellen) |

## Design (präregistriert, WP-014 §2)

- **Einheit = Zeile t** (1m-Master-Takt) in geschlossenen Läufen der **12h-Skala** (k = 1/2/3×σ_sel,
  Zigzag auf der VOLLSTÄNDIGEN Close-Serie 2017-08 → 2026-11, kanonisch F-R4-2).
- **Labels:** Richtung (Lauf) · **Y_amp (Restweg %)** = up `p_end/p_t−1` · down `1−p_end/p_t` ·
  **Y_dur (Restdauer)** = `t_end−t` (Minuten). Offene Beine = zensiert (n dokumentiert).
- **M0 Grundlinie (NICHT gezählt, LTM #48-1):** Lauf-Alter h · Zurückstand vom laufenden Extrem ·
  Richtung · σ_12h (Std ddof=1 der letzten 30 12h-Retours, kausal).
- **M1 getestet (gezählt):** S_total 388 + 3 kausale Kreuzungsalter (2-20/5-20/9-50 auf 12h-SMA,
  D-39; LTM #48-2: NICHT in der Grundlinie) = **391 Features**.
- **Modell (4.2):** `HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=100,
  max_leaf_nodes=31, max_bins=255, random_state=42, early_stopping=False)` — M1 und M0 gleiche Familie
  (saubere Feature-Gain-Kontrast). M2 lineares Quantil + M3 k-NN = präregistriert ausgeschlossen (Benchmark).
- **Gezählt (4.1/4.3):** 5 Quantile (p10/25/50/75/90) × k 1/2/3 × 2 Zielgrößen × 1 Modell = **30 Zellen**;
  **Primärzelle k3×p50×{Restweg,Restdauer}×M1** (Claim nur hier, VOR OOS fixiert).
- **Metriken (kein AUC):** Pinball-Loss · **Gain = Pinball(M0) − Pinball(M1)** · Abdeckung je Jahr
  (2018–2024) + je Regime (Vol-Tertile σ, Grenzen nur aus Selektion, D-21) ·
  Gebühren-Überstiegsrate am Restweg 0,4 % (D-36) · Basisraten je Richtung · Outlier-Beine separat.
- **Dual-Null (D-37, Primärzelle, je Zielgröße):** (1) Block-Permutation der Labels ≤ 6h (360 Zeilen),
  Features bleiben, M0+M1 neu; (2) GARCH(1,1)-synthetische 12h-Preise → Läufe/Labels/M0/Kreuzungsalter/
  M2-Features von Grund auf neu. Empirisches p = Anteil Null-Ziehungen mit Gain ≥ beobachtetem Gain.
  Budget B_block = 20, B_garch = 10 (1 Ziehung = 4 ML-Refits ≈ 12 min; Spreizung p10–p90 = Null-Sensitivität).
- **OOS (D-21):** 2025-01-01 → Datenende, **genau 1×**, ein Pass über alle Zellen, Claim nur Primärzelle,
  **separates Grünlicht** (`PHASE_D_MODE=oos`).
- **1h = Entwicklungsskala** (Pipeline-Debug; NICHT gezählt, kein Claim; Transferfähigkeit 1h→12h = Prüffrage).
- **Deterministisch:** OMP=1, Seed 42, kein RNG im Datenpfad; Self-Tests inkl. Anker k3
  (12h 208 · 1h 2109, D-38 v3) + Determinismus-Doppel-Lauf.
