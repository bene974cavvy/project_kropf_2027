# project-kropf-2027

Stündliche Prognose von Stromverbrauch, Wasserbedarf und PV-Erzeugung für eine
Metallverarbeitungslinie, mit NeuralForecast (NBEATS, NBEATSx, NHITS).

> **Hinweis:** Der Datensatz ist **synthetisch** (`erzeuge_synthetische_daten.py`).
> Betriebswerte sind simuliert, das Wetter ist ein einfaches Klimamodell für Ingolstadt.
> Messwerte gibt es bis 27.11.2026 23:00 (Ortszeit), danach nur vorab bekannte Spalten.

## Setup

Benötigt Python 3.14 und [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Daten erzeugen (schreibt die CSV ins aktuelle Verzeichnis, danach nach `data/raw/` verschieben):

```bash
uv run python src/project_kropf_2027/erzeuge_synthetische_daten.py
```

## Ausführen

```bash
# Backtesting, Training und Prognose bis Ende Juli 2027
uv run python -m project_kropf_2027.main

# Datensatz prüfen und Prognose mit dem Vorjahr vergleichen
uv run python -m project_kropf_2027.validate
```

## Ablauf (`main.py`)

1. **Daten laden und prüfen** (`data_pipeline.py`): lückenloses Stundenraster in UTC,
   keine NaN oder negativen Werte in der Historie, Kalender- und Zyklusfeatures,
   Umbau ins Long-Format (`unique_id`, `ds`, `y`).
2. **Backtesting:** Rolling-Window-Cross-Validation, 4 Fenster à 168 h. Bestes Modell
   je Zielgröße nach MAE.
3. **Finales Training** auf der gesamten Historie.
4. **Rollout:** Wochenweise rekursive Prognose bis 31.07.2027. Wetter und Auslastung
   werden für die Zukunft aus Klimatologie bzw. Schichtprofil geschätzt.
5. **Plots und Monatssummen.**

## Ordner

| Pfad | Inhalt |
|---|---|
| `src/project_kropf_2027/` | Code: `data_pipeline.py`, `main.py`, `validate.py`, Datengenerator |
| `src/project_kropf_2027/ai.ipynb` | Explorative Analyse der Historie |
| `data/raw/` | Rohdaten-CSV (nicht in Git) |
| `data/processed/` | Parquet-Cache aus der Pipeline (nicht in Git) |
| `outputs/` | CV-Metriken, Prognosen (CSV/Parquet), Plots |
| `lightning_logs/` | Trainingslogs von PyTorch Lightning (nicht in Git) |

## Zielgrößen

| `unique_id` | Einheit | Beschreibung |
|---|---|---|
| `strom_kwh` | kWh/h | Stromverbrauch |
| `wasser_m3` | m³/h | Wasserbedarf |
| `pv_kwh` | kWh/h | PV-Erzeugung |

## Bekannte Schwächen

- Der rekursive Rollout über ~35 Wochen sammelt Fehler auf. `validate.py` zeigt starke
  Abweichungen zum Vorjahr (z. B. Strom bis +49 %, Wasser bis −73 %).
- NBEATS nutzt keine Kalenderdaten und erkennt deshalb Feiertage und Betriebsferien
  in der Zukunft nicht.
- Die Modellwahl basiert nur auf 4 Novemberwochen.
