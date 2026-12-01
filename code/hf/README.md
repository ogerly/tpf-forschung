# WORKING/TOOLS/hf — HuggingFace-Publikations-Tooling

> Gehört zu **WP-025** (HuggingFace-Publikation, TPF-Root). Stufe 0 = Token-Verifikation.

## Sicherheitsregeln (AAMS-Safety, non-negotiable)

1. Token liegt **ausschließlich** in der Monorepo-Root-`.env` (`HUGGINGFACE_API_KEY`). Diese Datei ist gitignored.
2. Das Skript gibt **nie** den Token aus — nur Username, Account-Typ, Token-Rolle/Display-Name.
3. Kein Hardcoding, kein Echo in Logs, keine Token-Kopien in anderem Format.
4. Uploads starten immer **private** (Public-Gate nur mit Nutzer-Freigabe, WP-025 §6).

## Nutzung

```bash
python3 WORKING/TOOLS/hf/hf_verify.py            # nutzt Root-.env (Default-Anker)
python3 WORKING/TOOLS/hf/hf_verify.py /pfad/.env # expliziter Pfad
```

Erwartete Ausgabe: `name`, `type`, `token_role`, `token_displayName` (plus `env_fingerprint` = erste 3 Zeichen der Umgebungsvariable **als Prefix-Prüfung**, kein Vollwert).

## Root-Anker (AGENTS.md-Offset-Regel)

`hf_verify.py` löst den Pfad über `Path(__file__).resolve().parents[3]` = `Tiefpassfilter-verschiedener-Ordnung/` auf und liest von dort `../.env` (Monorepo-Root). Bei Verschiebung des Skripts: Pfad prüfen oder explizit übergeben.

## Stand (Stufe 0, 2026-11-23)

- ✅ Verifiziert: Account **ogerl** (type: user, persönlich), Token-Rolle **write**, HTTP 200.
- ✅ `huggingface_hub` 1.15.0 installiert.
- ⏳ Stufe 1 (Space „tpf-zustands-explorer"): wartet auf Nutzer-Vorschau-Gate.
