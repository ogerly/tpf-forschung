# TPF-Forschung — Moving Averages als Tiefpassfilter verschiedener Ordnung

**Forschungsprojekt** (Strang 3 des Monorepos `BTC-MA-SPEC-FUTURE`, AAMS-Kontrakt): Was sagt der
**Zustand von Moving-Average-Kaskaden** (Abstand, Spreizung, Steigung, Beschleunigung, Kreuzungsalter
je Timeframe) über die **Restweg- und Restdauer-Verteilungen** bis zum nächsten signifikanten Wendepunkt
aus? — als kalibrierte Verteilungen, nicht als Punktprognosen.

> **⚠ Ehrlichkeits-Disclaimer (I-7, bindend):** Die Projekt-Reviews zeigen: In-Sample-Effekte sind
> messbar, out-of-sample stark gedämpft — die Datenbasis hat **keinen belegten Richtungs-Edge** (I-7:
> „MA-Zustand allein ist kein Edge“). **Forschung — kein Handelssignal, keine Anlageberatung.**
> Jede Zahl trägt ihre Charakterisierung (In-Sample / CV / OOS / explorativ) als Teil der Zahl (D-55).

## Zielbild

Digitale Intuition = **verdient oder keine**: präregistrierte Tests, Dual-Null (Block-Bootstrap +
GARCH-Synthese), ehrliche FAZITs. Das Projekt unterscheidet sich von Backtest-Folklore durch die
Ehrlichkeitskultur selbst: 5+ Review-Runden, Defekt-Korrekturen (z. B. D-46: leaky Grundlinie entdeckt
und repariert), OOS-Verbrauch offengelegt (D-21: BTC/ETH je genau 1×), Live-Shadow-Run 2027 als
echte OOS-Evaluation.

## Kanonik (SHA-signiert)

| Artefakt | SHA-256 (Vollwert in `REPLICATION.md`) |
|---|---|
| BTC M2-Matrix `S_total.npy` | `862bcbd2e6aa…` |
| ETH M2-Matrix `S_total.npy` | `f860b6dafc7b…` |
| Freeze v1.0 (70 signierte Artefakte) | `af72229d060e…` |

## Repo-Inhalt

| Pfad | Inhalt |
|---|---|
| `spec/` | Stabile Spezifikation: WH-001 (Konzept v1.21) · WH-002 (Zielbild „Digitale Intuition“) · WH-003 (Robo-Trader-Entscheidungskette) · WH-004 (Journal/Doku-Publikation) |
| `code/` | Pipeline-Skripte (Klines-Fetch → M1-Verify → M2-Features → Phase-C/D/E → M4-Modell → Robo-Trader-Experimente → Shadow-Run → Site-Builder) — **Secret-scrubbed**, nur Public-Daten-Quellen |
| `data/` | **Manifeste + SHA nur** (FREEZE.json, M2-/Phase-C/D/E-Reports, M4-Freeze) — keine Rohdaten-Dumps (WH-002: Pipelines statt Roh-Daten) |
| `registry/tests/` | **Gemeinsame Test-Registry**: vorab registrierte externe Tests (T-Ext-R1, T-Ext-R2) + PBO-Protokoll E1–E4 |
| `site/` | `forschungstagebuch.md` = Quell-Text des Forschungstagebuchs (Cross-Link zu Space/Spiegel, keine Duplikat-Pflege) |
| `REPLICATION.md` | 3 Kommandos + erwartete SHAs — jeder kann die Matrix regenerieren und prüfen |
| `CONTRIBUTING.md` | GitHub-Agentenaustausch: Issues = Hypothesen/Reviews · PRs = Replikations-Läufe |

## Links

| | |
|---|---|
| 🔬 **Forschungstagebuch** (Space) | [huggingface.co/spaces/ogerl/tpf-forschungstagebuch](https://huggingface.co/spaces/ogerl/tpf-forschungstagebuch) |
| 📓 **Journal-GitHub-Spiegel** | [github.com/ogerly/tpf-forschungstagebuch](https://github.com/ogerly/tpf-forschungstagebuch) |
| 🗺 **Zustands-Explorer** (Space) | [huggingface.co/spaces/ogerl/tpf-zustands-explorer](https://huggingface.co/spaces/ogerl/tpf-zustands-explorer) |
| 📦 **Trainingsdaten** (HF-Dataset) | [huggingface.co/datasets/ogerl/tpf-trainingsdaten-v1](https://huggingface.co/datasets/ogerl/tpf-trainingsdaten-v1) |
| 🤖 **Erstmodell m4-v1.0** (HF) | [huggingface.co/ogerl/tpf-erstmodell-v1](https://huggingface.co/ogerl/tpf-erstmodell-v1) |

## Disziplinen (Kurzform — Details in `spec/`)

- **I-7:** kein Edge-Claim — „kein Edge“ wäre ein gleich valides Ergebnis; jede Aussage trägt ihren
  Befundstatus.
- **D-21:** OOS-Fenster werden gezählt und verbraucht (BTC/ETH je 1×) — danach nur Selektion oder
  der Live-Shadow-Run (OOS 2027, Auswertungstermine vorab fixiert: E1 2027-03-31 … E4 2027-12-31).
- **D-37/D-39:** gezählte Testfamilien + Dual-Null vor jedem gezählten Lauf.
- **D-55:** Charakterisierung ist Teil der Zahl — keine Umetikettierung (In-Sample ≠ OOS).
- **Secrets:** keine Tokens/Endpoints in diesem Repo; Daten = Binance-Public-API (Pipeline + SHA).

## Lizenz

Code: **MIT** · Doku (spec/, registry/, site/, README, CONTRIBUTING, REPLICATION): **CC BY 4.0** —
siehe `LICENSE`. Wie das HF-Dataset.
