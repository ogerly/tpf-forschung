# T-Ext-R1 — Restdauer auf allen 9 TFs (vorab registrierter Test)

| Feld | Wert |
|---|---|
| **ID** | T-Ext-R1 (I-Ext-Konvention, externe Test-Kandidaten) |
| **Ursprung** | Rolf Hafner, Korrespondenz-Runde 1 (2026-11-28), Frage #3 |
| **Registriert** | 2026-11-28 (TPF-WP-037 §7) · hier publiziert 2026-12-01 (A5) |
| **Status** | **Kandidat — NUTZER-GO ausstehend** (GO → eigener Vorregistrierungs-Lauf) |

## Zweck

Die Projekt-Klaims laufen auf der **12h-Hauptskala** (k3, D-38). Rolf #3 fragt: wie sieht es auf
**allen 9 Timeframes** aus (1m … 1d)? — Restdauer (und Restweg) als kalibrierte Verteilung,
je TF als gezählte Zelle.

## Design (vorab zu fixieren, VOR dem Lauf)

- **Skalen-Grid:** alle 9 TFs (1m, 5m, 15m, 1h, 4h, 12h, 1d — + die zwei Projekt-TFs je M2-Definition),
  k = 1/2/3×σ_sel wie Phase C (k3 primär, D-38), Quantile p10/p25/p50/p75/p90.
- **Primärzelle:** k3 × p50 (wie BTC/ETH-Kanonik) — Claim nur hier; alle anderen Zellen = Sensitivität.
- **Nullen (Dual-Null, D-37):** Block-Bootstrap (B=20) + GARCH(1,1)-Synthese (B=10) — gleiche
  Definition wie Phase-D/E (Reproduzierbarkeit).
- **TOST-Option (D-44a):** Äquivalenzmarge Δ = 90 % des M1-Gains als Intervalltest über Beine
  (absorbiert/überlegen/unterlegen/indeterminat) — falls Rolf Äquivalenz statt Überlegenheit will.
- **Fenster:** **NUR Selektion 2018-03 → 2024-12 (BTC)**. ⚠ **OOS-Kontingent beachten (D-21):**
  BTC/ETH-OOS 2025/26 ist **verbraucht** (je 1×) → OOS-Absage dieses Tests ist nur über
  **Shadow-2027** (E1–E4) oder ein **3. Asset** (XRP/PAXG-Kandidat, D-45-Selektionsregel) möglich.

## Gezählt (D-37)

Je Zelle = 1 TF × k × Quantile × Zielgröße (Restdauer|Restweg) × Modell = **1 gezählte Variante**.
Vollgrid 9 TF × 3 k × 5 q × 2 Ziele = **270 Varianten** (vorab gezählt, keine nachträgliche Auswahl).

## Falsifikation / Befundstatus (I-7)

- Bestätigt: Primärzelle-Claim auf ≥ n TFs mit p < α in **beiden** Nullen (Block + GARCH).
- Nicht bestätigt: p ≥ α in ≥ 1 Null, oder In-Sample-only ohne Null-Robustheit.
- **Gültig auch:** „kein Effekt auf feinen/groben TFs“ = Befund, kein Defekt.

## Verweise

- TPF-WP-037 §7 (Kandidaten-Registrierung) · §13.4 (Runde-2-Antwort)
- WH-001 v1.21 §4.7 (Phase C/D, D-38, D-21) · `code/phase_c/phase_c_labeling.py` · `code/phase_d/`
