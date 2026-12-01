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

---

## Eingang Rolf-Lieferung + Review (2026-12-01, TPF)

> **Charakterisierung (D-55):** Review einer EXTERNEN Power-Analyse; deskriptiv, kein Edge-Claim (I-7).

**Lieferung (2026-11-29/30, Rolf, mit KI-Unterstützung):** Entwurf zur Vorregistrierung der
Live-Shadow-Run-Abgrenzung + `power_ergebnisse.json` + `verluste_je_bein` (414 Beine:
`ziel, bein, zeilen, verlust_m0, verlust_m1`) + Skripte `tpf_power.py`/`tpf_replik.py`
(Nachrechnen-Anleitung in der Analyse).

**Kongruenz mit der o. A. Vorregistrierung:**

| Check | Befund |
|---|---|
| Unabhängigkeit (keine Shadow-Daten) | ✅ eingehalten — Daten NUR 2018-03 → 2024-12 |
| Beinzahl vs. Phase-C-Kanonik | ✅ 207 Beine im Selektionsfenster — konsistent |
| Strenge | ✅ strikter als vorgeschrieben (einseitig 2,5 %/1,25 % statt α = 0,05; MDE-Tabellen bis 2031; Rauschen-Sensitivität explizit) |
| Rauschen-Basis | ⚠ am 4-TF-Nachbau gemessen, **nicht** an m4-v1.0 (von Rolf selbst als Grenze benannt = sein Vorschlag 6) |

**Befund (deskriptiv):**

- **E1 (2027-03-31):** ~9 Beine (Median; bei 2025/26-Rate ~6) → Fehlalarm-Rate 8,2 % (Soll 2,5 %) —
  **der Test ist bei n < 24 nicht kalibriert; ein „nicht bestätigt" wäre eine Power-Aussage, keine
  Effekt-Abwesenheit.**
- **Skill 20 %:** erst ~Ende 2029 mit ~86 % Erkennungsrate (Restdauer, einseitig 2,5 %) — unter der
  Annahme des Nachbau-Rauschens; bei doppeltem Rauschen sinkt die Erkennung auf ~25–45 %.
- **Rauschen entscheidet** (Rolf): halbes Rauschen → 74 % (Skill 20 %, 2027-12-31, α = 1,25 %);
  doppeltes → 13 %.

**Offene Punkte (vor finaler Registrierung):**

1. **Rolf-Vorschlag 6 (Voraussetzung):** Rechnung mit m4-v1.0-Verlustwerten aus der Purged-CV (D-43)
   wiederholen → dann Hauptziel, Termin und 20-%-Marke endgültig festlegen; Fehlalarm > 2,5 % →
   Testschwelle nachkalibrieren.
2. Regel „Vorteil ab 20 % unwahrscheinlich" noch **nicht** simuliert (nachkalibrierter Test ausstehend).
3. **Rolf-Vorschlag 1–5** (Hauptziel nur Restdauer; 2027-Termine nur beschreibend; EINER
   Entscheidungstest am 2029-12-31; Bein erst bei kausal bestätigtem End-Wendepunkt; 3 Ausgänge,
   einseitig je 2,5 %) = **Antrag zur Annahme — Entscheidung: NUTZER (Merge-Autorität, A5)**.
   Bis dahin gilt der o. A. Vorregistrierungs-Rahmen unverändert.
