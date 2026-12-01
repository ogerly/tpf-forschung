# phase_c/ — Phase-C-Label-Generator (WP-013 §3)

**Label-Generator für die Lauf-Labels (Zigzag-Beine)** auf den Skalen **4h/12h/1d** + **1h**
(Entwicklungsskala), Schwellen **k × σ_sel** (k = 1/2/3; **k3 primär**, D-38-kalibriert).
Ausgeführt nach **Grünlicht des Nutzers (2026-11-16)** — WP-013 §4.3.

## Aufruf

```bash
cd Tiefpassfilter-verschiedener-Ordnung
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/phase_c/phase_c_labeling.py
```

## IN / OUT

| | Pfad (relativ zum TPF-Root) |
|---|---|
| IN | `data/BTCUSDT_{1h,4h,12h,1d}.npy` (kanonische M1/M2-Daten) |
| IN | `WORKING/TOOLS/kaskade_a0a.py` → `zigzag()`, `SEL_START/SEL_END` (kanonisch, F-R4-2) |
| OUT | `out/phase_c/phase_c_label_report.json` (vollständig, Self-Tests, SHA der Daten) |
| OUT | `out/phase_c/phase_c_label_summary.md` (deutsche Zusammenfassung + Tabellen) |
| OUT | `out/phase_c/testfamily_registry.json` / `.md` (präregistrierte gezählte Testfamilie) |

## Regeln (vorab fixiert, WP-013 §3)

- **Selektion:** 2018-03-04 08:53 → 2025-01-01 UTC (exkl., SEL_START/SEL_END kanonisch) · **OOS 2025/26 unangetastet (D-21)**
- **Läufe = Beine** zwischen aufeinanderfolgenden Wendepunkten (Kettengrenzen zählen mit); offene Beine (Fensterkanten) separat, nicht in den Pflicht-Kennzahlen
- **Pflicht-Kennzahlen je Skala/k:** Laufzahl · Median + IQR der Amplitude · Anteil über Gebühr 0,4 % (D-36)
- **Outlier:** Amplitude > p99 ODER Dauer > 3× Median → separat (Stichprobe von eins, analog #18/#22)
- **Deterministisch:** kein RNG, OMP=1, 11/11 Self-Tests inkl. Anker-Check gegen die registrierten D-38-Werte (k3: 1h 2109 · 4h 598 · 12h 208 · 1d 112)

## Entscheidungen (Nutzer 2026-11-16, WP-013 §4)

| # | Entscheidung |
|---|---|
| 1 | **12h Hauptskala, 4h + 1d Rahmen** (Beschreibung + Grundlinie) |
| 2 | **Mindestzahl unabhängiger Läufe für D = 150** (unter Grenze → D-40-Behandlung) |
| 3 | **Grünlicht Phase-C-Ausführung** (dieses Tool) |

**Ergebnis (k3):** 4h 597 Läufe · 12h 207 Läufe (≥ 150 ✓ → Hauptskala) · 1d 111 Läufe (< 150 → bleibt Beschreibung) · 1h 2108 (Entwicklung)
