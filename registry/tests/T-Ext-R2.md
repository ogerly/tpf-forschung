# T-Ext-R2 — Power-Abgrenzung für den Live-Shadow-Run (E1 2027-03-31)

| Feld | Wert |
|---|---|
| **ID** | T-Ext-R2 (I-Ext-Konvention, externe Test-Kandidaten) |
| **Ursprung** | Rolf Hafner, Korrespondenz-Runde 1 (2026-11-28), Frage #2 (zweiter Teil) |
| **Registriert** | 2026-11-28 (TPF-WP-037 §7 + §13.4) · hier publiziert 2026-12-01 (A5) |
| **Status** | **ANGENOMMEN (2026-11-28)** — Vorab-Registrierung **vor E1 (2027-03-31)**; Ausführung = Rolf, **ohne Shadow-Daten** (Methode + Kriterien zuerst) |

## Zweck

**Welche Effektgröße erkennt der Live-Shadow-Run bei welcher Bein-Stichprobe?** — eine ehrliche
Power-Abgrenzung VOR dem OOS-Fenster, damit das E1-Ergebnis (bestätigt / nicht bestätigt)
interpretierbar ist: „nicht bestätigt“ bei n = 8 Beinen ist eine Aussage über **Power**, nicht über
Effekt.

## Basis (Phase-C-Zählung, BTC 12h k3)

- **207 Beine** im Selektionsfenster (2018-03 → 2024-12) ≈ **8,8 Beine/Jahr** ≈ **~24/Jahr**
  (Phase-C-Report, `data/phase_c_label_report.json`) — OOS-Schätzung ≈ 56 Läufe / 1,86 J.
- Erwartete Stichproben (linear): **~7–8 Beine bis E1 (2027-03-31)** · **~21–26 bis Ende 2027** (E4).
- Varianz-Basis: Phase-C (Lauf-Medians Amp 15,1 % IQR 10,7–22,8 · Dauer 7,0 d IQR 3,5–15,2 d)
  + Phase-D/E-Varianzen (`data/phase_d_report.json`, `data/phase_d_oos_report.json`).

## Design (vorab zu fixieren, VOR E1)

- **Methode:** Power-Analyse je Zielgröße (amp, dur) × Skala (12h primär) — aus den o. A.
  Varianzen + Effektgrößen-Hypothesen (z. B. OOS-Verfall 2,5–15× IS, gemessen in Phase D/E).
- **Kriterien:** minimal erkennbare Effektgröße (MDE) bei α = 0,05, Power = 0.8, n ∈ {8, 24} —
  als **Intervall** (Breite der Beinstichprobe), nicht als Punkt.
- **Ausführung:** Rolf arbeitet **ohne Zugang zu Shadow-Daten** (Unabhängigkeit) —
  Methode + Kriterien = dieses Registry-File + 1 Replikations-PR (Seed + Kommando + Report-JSON).
- **Termin:** Registrierung + MDE-Report **vor E1 (2027-03-31)**; E2–E4 = 2027-06-30 / 09-30 / 12-31
  (gleiche Definition, längere Fenster — vgl. `PBO-E1.md`).

## Befundstatus (I-7)

- **Bestätigt:** OOS-Effekt ≥ MDE mit p < α (Dual-Null wie D-37).
- **Unter-Power (erwartet bei n < 24):** „nicht bestätigt“ wird **als Power-Grenze** berichtet,
  nicht als Effekt-Abwesenheit — die MDE-Zahl ist dann der Befund.
- **Gültig auch:** „zu klein, um es mit n = 8 zu sehen“ = ehrlicher Befund (I-7).

## Verweise

- TPF-WP-037 §7 + §13.4 (Annahme, 2026-11-28) · TPF-WP-029 (Shadow-Run D-45a, E1–E4-Termine)
- WH-001 v1.21 (D-21, D-37, D-45a) · `data/phase_c_label_report.json` · `data/phase_d_oos_report.json`
