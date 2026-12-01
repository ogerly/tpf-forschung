# D-38-Markierung — Kursdaten für das lokale Werkzeug

> **Zweck:** Datenbasis für das kleine lokale D-38-Markierungswerkzeug (einzige HTML-Datei, nackter
> Kurschart OHNE MAs und OHNE automatische Wendepunkte, Zoomstufen, Klicks Start/Mitte/Ende,
> JSON-Export im Template-Format). **Nur Selektionsfenster** 2018-03 → 2024-12 (D-38: nie OOS 2025/26).
> Angelegt 2026-11-14 (Nutzer-Angebot Markierungswerkzeug; Record WP-011 F-R4b-7).

## Dateien

| Datei | Inhalt | Punkte |
|---|---|---|
| `d38_price_1d.json` | `[ts_open_ms, close]` Tageskerzen | 2.494 |
| `d38_price_4h.json` | `[ts_open_ms, close]` 4h-Kerzen | 14.958 |
| `d38_price_1h.json` | `[ts_open_ms, close]` 1h-Kerzen | 59.783 |

`manifest.json` = Fenster, Quellen, SHA-256 je Datei. `ts_open_ms` = Kerzen-Öffnung (UTC, epoch ms),
`close` = Schlusskurs der Kerze (BTCUSDT ≈ USD).

## Erwartetes Export-Format (Template `WORKING/WORKPAPER/d38-markings-template.md`)

Eine JSON-Liste von Markierungen, Felder 1:1 zur Template-Tabelle:

```json
[
  {"nr": 1, "skala": "1h",  "start": "2019-03-14 08:00", "mitte": null,             "ende": "2019-03-16 14:00", "notiz": "optional"},
  {"nr": 2, "skala": "15m", "start": "2021-05-02 13:30", "mitte": "2021-05-02 16:15", "ende": "2021-05-04 09:00", "notiz": null}
]
```

- **Zeitformat:** `JJJJ-MM-TT HH:MM` (UTC, Binance-Basis) — exakt wie im Template.
- **skala ∈ {5m, 15m, 1h, 1d}** (Vergleichs-Skala des Auto-Wendepunkts; frei wählbar je Markierung).
- **mitte** optional (Höhepunkt des Laufs, falls erkennbar) — `null` wenn nicht angegeben.
- **Anzahl:** 10–20 Läufe, je Skala frei wählbar.
- **Bedeutung:** Start = Lauf beginnt (Richtung erkennbar wird); Ende = Lauf vorbei (Kurs gegenläuft
  oder seitwärts); Kontrolle ≠ Trainingsset (D-38, D-21).
- **Übereinstimmung (vorab fixiert, X = 1,0 %):** Ende zählt als „übereinstimmend", wenn es innerhalb
  **±1,0 % Preisabstand UND ±24 h** eines Auto-Wendepunkts derselben Skala liegt
  (Zigzag 3 × Bar-Std je Skala; Sensitivität 2× im Report).

## Werkzeug-Anforderungen (Nutzer-Skizze 2026-11-14)

- Einzelne HTML-Datei, lokal, **kein Backend**, kein Netzwerk (deutsches UI — Projekt-Pattern wie
  `code-example-1.html`).
- Nackter Kurschart **ohne MAs und ohne automatische Wendepunkte** (Unabhängigkeit, D-38).
- Zoomstufen zum Umschalten (1d → 4h → 1h aus den drei Dateien; innerhalb 2018-03 → 2024-12).
- Klicks für **Start, Mitte (optional), Ende** eines Laufs; Skala je Markierung wählbar; Liste editierbar.
- **Export als JSON** im obigen Format (Template-konform).
- Hinweis im UI: Zeiten UTC, Format `JJJJ-MM-TT HH:MM`; 10–20 Läufe.

## ✅ Gebaut (Agent, 2026-11-14 — Nutzer-Entscheidung „Agent baut es")

**Datei: `d38-marking-tool.html`** (1,87 MB, self-contained — alle 3 Kurs-Serien inline eingebettet,
läuft via `file://` ohne Backend/Netzwerk). Aufruf: Datei im Browser öffnen (Doppelklick / Drag & Drop).

Ablauf:
1. **Ansicht** wählen (1d/4h/1h) → Pan (Ziehen), Zeit-Zoom (Rad / ± / „Gesamt").
2. **Markiere** = Start/Mitte/Ende → Klick auf den Chart setzt das aktive Feld auf den
   nächsten Punkt der *angezeigten* Serie (feinste Auflösung = 1h).
3. **Skala des Laufs** wählen (5m/15m/1h/1d) → **„Lauf hinzufügen"**.
4. Liste editierbar (Zeiten/Skala/Notiz), localStorage speichert automatisch.
5. **JSON exportieren** (Download `d38-markings.json`) oder **JSON kopieren** → Format 1:1 Template
   (Feldreihenfolge `nr,skala,start,mitte,ende,notiz`). Import (JSON laden) für Weiterarbeiten.

Rebuild aus Template: `_tool_template.html` + `python3` (JSON-Injektion an `__DATA__`) →
`d38-marking-tool.html`.

**Tests:** `node --check` (Syntax) OK · DATA = valide JSON, manifest-Konsistent ·
15/15 Logik-Tests (nearestIdx inkl. Tie-Break, fmtUTC/parseUTC, Export-Format) ·
**9/9 headless-Regressionstests** (Klick → Marke gesetzt, Pan → keine Marke, Mode-Wechsel,
addRun, Import inkl. „mitte“, Draw mit gelaufenen Läufen, JSON-Format) — alle bestanden.

**Defekt-Fixes 2026-11-14 (Nutzer-Feedback „zeichnen kann ich da nichts“):**
- **F-W1 (Hauptdefekt):** Klick-Handling — `mousedown` setzte bei jedem Klick `dragging=true`,
  `mouseup` brach danach immer früh ab („Pan“) → **Klicks wurden nie markiert.** Fix: Pan vs. Klick
  wird über `moved` (Bewegung) unterschieden, reines Down/Up = Markierung.
- **F-W2:** gelaufene Läufe mit „Mitte“ → `ReferenceError` (`s` undefiniert) im Draw → Chart crashte.
- **F-W3:** nach Klick wurde nicht neu gezeichnet → Marke war unsichtbar. Fix: `draw()` in `placeMark`.
- **F-W4:** `draw()` übergab Lauf-Zeiten als **Strings** an `nearestIdx` (numerische Binärsuche) →
  Crash beim ersten gelaufenen Lauf. Fix: `parseUTC` je Marke vor dem Zeichnen.
