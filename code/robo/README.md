# robo/ — Robo-Trader-Wettkampf v1 (WP-026 §6d)

**Testcase:** Robots handeln anhand des TPF-Modells auf der BTC-Historie — alle starten mit
1000 USDT, Score = **End-BTC-Bestand** (BTC ist das absolute Ziel, Nutzer 2026-11-24).
Registriert vor dem Erstlauf (D-37-Disziplin), Nutzer-GO 2026-11-25.

## Komponenten

| Datei | Was |
|---|---|
| `robo_sim.py` | Engine: 21 Robots (9 Modell + 9 Regel-Zwillinge + 3 Referenzen), Selbsttests t1–t8, Report + Summary + Entscheidungslogs |
| `robo_q.py` | Robot Q: Qwen-Agent (lokal LM Studio, D-5) — Zukunftsbild + Entscheidung je Tag, Guards werden von der Engine erzwungen |
| `robo_charts.py` | Selbstausliefernde HTML-Entscheidungs-Charts (D-38-Spiegel: die Maschine markiert, der Mensch richtet) |

## Nutzung (Venv: `WORKING/TOOLS/.venv`)

```bash
cd Tiefpassfilter-verschiedener-Ordnung
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_sim.py --selftest          # t1–t8
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_sim.py --tag v1            # Erstlauf (~10–15 min)
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_sim.py --tag v1-fee02 --fee-side 0.001   # Sensitivität 0,2 % RT
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_q.py --probe               # LM Studio erreichbar?
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_q.py --tag v1              # Q-Lauf (~3.300 Calls, Stunden)
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_charts.py --tag v1         # Charts
```

## v6-FREI (WP-033, G1'-GO 2026-11-27) — `robo_v6_frei.py`

9 **freie** Bots (F1–F9, identisches Setup — keine Persönlichkeiten, keine Schwellen, keine Rollen) mit
**persistentem Tagebuch** (eigene Entscheidungen + kausale Ausgänge + Freitext-Selbstreflexion) und
**Selbstwahl des Wiedersehens** (`next_check_hours`, Klemme 1–720 h; Call-Budget 170 je Instanz = 1,5 × 113
v5c-Basiscalls). Verlust-Verbot = Engine-Floor (AUSSTIEG nur ≥ Break-even inkl. Gebühr); Re-Entry sofort
(D-V6-7, kein Deckel). Zwei Arme: `natural` (Datum + absolute Preise) und `masked` (ohne Datum/Preis-Achse —
Kontrolle gegen Trainings-Vorwissen; Selbsttest erzwingt Sauberkeit). INVALID zählt gegen das Budget, nie
stiller Fallback (V5C-3-Erbe). Details + Registrierung: WP-033 §8a (VOR G3 registriert).

```bash
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_frei.py --selftest [--market]   # 21/21 (G2)
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_frei.py --probe                 # LM-Kette testen
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_frei.py --arm both --seeds 1,2,3          # G3 (Stunden)
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_frei.py --smoke --arm natural \
    --seeds 1 --bots F1,F2 --limit-days 500 --limit-calls 4                               # Smoke → *_smoke/
WORKING/TOOLS/.venv/bin/python WORKING/TOOLS/robo/robo_v6_frei.py --report-only --arm natural \
    --seeds 1,2,3                                                                          # Report-Rebuild
```

- **IN:** identisch v5c (`data/klines/BTCUSDT_1m_full.npy` D-47 · `out/m2/S_total.npy`+`times.npy`
  Kanonik `862bcbd2…` · `out/m4_model/*` Freeze v1.0 `af72229d…`)
- **OUT:** `out/robo/v6_frei/{natural,masked}/s{1,2,3}/{F1…F9}/{run.json, calls/*.json}` +
  `report_{arm}.json` + `summary_{arm}.md`; Smoke NIE kanonisch (`v6_frei_{arm}_smoke/`, F-8)
- **LM:** `LM_BASE` env, Default `http://127.0.0.1:1234` (WSL-Gateway — localhost allein funktioniert
  von WSL nicht) · `LM_MODEL` env, Default `qwen/qwen3.8-27b` · Temperatur = Modell-Default (nicht gesetzt) ·
  thinking disabled (F-9) · seed je Instanz eindeutig (Runde × 100 + Bot-Index)
- **Audit (kein Turnier):** Endkapital (realisiert/gebunden, Unter-Wasser-Flag) · Zeit im Markt ·
  Zyklen-Gewinne · Gebühren · INVALID-Rate · Selbst-Wiedersehen · Aktions-Mix · deklarierte
  Gewinnschwellen (F4) · Lernkurve 1./3. vs. 3./3. Drittel (F2) · Maßstab B&H/DCA/Zufalls-Band/Seed-Streuung
- **Status:** Labor (I-7) — kein OOS-Claim (D-21/D-45a; echter Test = E1–E4 2027)

## Ein-/Ausgaben

- **IN:** `data/klines/BTCUSDT_1m_full.npy` (D-47) · `out/m2/S_total.npy`+`times.npy`
  (Kanonik `862bcbd2…`) · `out/m4_model/*` (Frozen-Modell WP-024, 11/11 grün) ·
  `WORKING/TOOLS/phase_d/phase_d_modeling.py` (kanonische Features/Kreuzungsalter/D-53-Richtung)
- **OUT:** `out/robo/robo_report_{tag}.json` · `robo_summary_{tag}.md` ·
  `decisions/{robot}.jsonl` (kausal + mit ausgeführten Beträgen — Trainings-Rohstoff
  für die nächste Generation) · `entscheidungs-charts_{tag}.html`

## Registrierte Regeln (Auszug — verbindlich: WP-026 §6d)

- Gebühren 0,4 % Round-Trip (0,2 % je Seite); Sensitivität 0,2 % RT
- **Verlust-Verbot:** nie mit Verlust schließen; Wiedereinstieg nur ≤ Ausstieg × (1−f)²;
  Verbot hat Vorrang vor Zyklus-Länge (G1 wartet ggf. — registrierter Zielkonflikt)
- Dosen: H 100 % · M 50 % · 0 = 25 % gestaffelt (2 × 12,5 % nur zu besseren Kursen)
- G3: Spitzen-Ausstieg bei MA200-Abstand > p90 (730 d) + Modell-Restweg ≤ 1 %;
  Nachkauf erst bei −15/−25/−35 %
- Modell-Semantik (§6d.1): amp = Restweg-**Magnitude** (≥ 0, richtungsgenormt); Richtung
  = kausaler Bein-Zustand D-53 (zigzag_confirm 12h, k3×σ_sel = 0,071839)
- Ausführung: erste 1m-Close STRENG nach der Entscheidungszeit (kein Look-Ahead, D-4)

## Einordnung (I-7)

Labor-Experiment — kein OOS-Claim, kein Handelssignal-Beleg. Ehrlicher OOS-Test jeder
Generation = Live-Shadow-2027 (D-45a). Erstlauf-Fenster = S_total-Kanonik
2018-03-11 → 2026-11-11; Brücke „bis heute" (Shadow-Daten) = v1.1 nach M2-Verlängerung.
