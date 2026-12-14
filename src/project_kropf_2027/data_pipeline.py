import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["strom_kwh", "wasser_m3", "pv_kwh"]

# Zeitraster der Rohdaten: ein Wert je Viertelstunde (ds = Beginn des Intervalls)
FREQ = "15min"
STEP = pd.Timedelta(FREQ)
STEPS_PER_HOUR = int(pd.Timedelta(hours=1) / STEP)   # 4
STEPS_PER_DAY = 24 * STEPS_PER_HOUR                  # 96

# Rohdaten in data/raw/. Mit der Umgebungsvariable KROPF_CSV lässt sich eine andere Datei wählen,
# z. B. KROPF_CSV=zenon_messwerte_15min.csv für die echten Messwerte aus sql_import.py
DEFAULT_CSV_NAME = os.environ.get("KROPF_CSV", "synthetical_metallverarbeitung_15min_2024_2027.csv")

BASE_FUTR_EXOG = [  # • futr_exog ("future exogenous") sind Zusatzinfos, die man schon im Voraus kennt: Feiertage, Ferien, Schichtplan, Wochentag
    "feiertag_by",
    "betriebsferien",
    "produktionsstunde",
    "urlaubsanteil",
    "wochentag",
]

BASE_HIST_EXOG = [  # • hist_exog ("historical exogenous") sind Zusatzinfos, die man nur für die Vergangenheit kennt: gemessene Auslastung und Wetter
    "auslastung",
    "temperatur_c",
    "bewoelkung_anteil",
    "globalstrahlung_wm2",
]

def ziele_fuer(csv_path: str | Path) -> list[str]:
    """Zielgrößen einer Rohdaten-CSV.

    sql_import.py legt neben die CSV eine gleichnamige .json-Datei mit den Zielgrößen
    (z. B. Strom je Pumpe, Strom gesamt, Wasser). Fehlt sie, gelten die drei Zielgrößen
    der synthetischen Daten.
    """
    begleit = Path(csv_path).with_suffix(".json")
    if begleit.exists():
        ziele = json.loads(begleit.read_text(encoding="utf-8")).get("ziele")
        if ziele:
            return list(ziele)
    return list(TARGETS)


@dataclass(frozen=True)
class Dataset:
    y_df: pd.DataFrame  # Vergangenheit: echte Werte + alle Zusatzinfos
    futr_df: pd.DataFrame # Zukunft: nur die vorab bekannten Zusatzinfos
    futr_exog_cols: list[str]   # Namen der futr_exog-Spalten
    hist_exog_cols: list[str]   # Namen der hist_exog-Spalten
    targets: tuple[str, ...] = tuple(TARGETS)   # Zielgrößen (unique_id im Long-Format)


def acquire_raw_data(csv_path: str | Path, targets: list[str] | None = None) -> pd.DataFrame:
    """ Lädt die raw daten, normalisiert time zones und prüft die Datenintegrität"""
    targets = list(targets or TARGETS)
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {path.resolve()}")

    df = pd.read_csv(path)

    # hist_exog-Spalten sind optional: ohne Messung (z. B. kein Wetter) fehlen sie im Modell
    required_cols = {"ds", "phase", *targets, *BASE_FUTR_EXOG}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Fehlende required spalten in CSV: {sorted(missing)}")

    # UTC-Timestamp normieren; lokale Zeit zuverlässig aus UTC ableiten (vermeidet CET/CEST-Mischtypen)
    ds_utc = pd.to_datetime(df["ds"], utc=True)
    df["ds_utc"] = ds_utc
    df["zeit_lokal_dt"] = ds_utc.dt.tz_convert("Europe/Berlin")
    df["ds"] = ds_utc.dt.tz_localize(None)
    df = df.sort_values("ds").reset_index(drop=True)

    # 1. Raster- & Duplikatsprüfung
    if df["ds"].duplicated().any():
        raise ValueError("Doppelte Zeitstempel in 'ds' gefunden.")

    expected_steps = int((df["ds"].iloc[-1] - df["ds"].iloc[0]) / STEP) + 1
    if len(df) != expected_steps:
        raise ValueError(
            f"Zeitreihe nicht lückenlos im {FREQ}-Raster: {len(df)} Zeilen vs. "
            f"{expected_steps} erwartete Zeitschritte. Ist das die richtige CSV ({DEFAULT_CSV_NAME})?"
        )

    # 2. Phasen- und Plausibilitätsprüfung
    hist_mask = df["phase"] == "historisch"
    if not hist_mask.any():
        raise ValueError("Keine Zeilen mit phase == 'historisch' vorhanden.")

    if df.loc[hist_mask, targets].isna().any().any():
        raise ValueError("Fehlende Werte (NaN) in historischen Zielgrößen entdeckt.")

    if (df.loc[hist_mask, targets] < 0).any().any():
        raise ValueError("Negative Werte in den Zielgrößen der Historie entdeckt.")

    return df


def engineer_features(df: pd.DataFrame, targets: list[str] | None = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Erzeugt Kalender- und Zyklusfeatures und bereinigt die historischen Sensordaten."""
    out = df.copy()
    lokal = out["zeit_lokal_dt"]

    # Lokale Zeitmerkmale (für Schichten & Sonnenstand entscheidend)
    stunde_lokal = lokal.dt.hour + lokal.dt.minute / 60.0   # Tageszeit in Stunden, z. B. 9.25
    wochentag = lokal.dt.dayofweek
    tag_im_jahr = lokal.dt.dayofyear

    out["wochentag"] = wochentag.astype("float32")
    out["ist_wochenende"] = (wochentag >= 5).astype("float32")

    # Zyklische Kodierung (futr_exog)
    out["stunde_sin"] = np.sin(2 * np.pi * stunde_lokal / 24.0).astype("float32")
    out["stunde_cos"] = np.cos(2 * np.pi * stunde_lokal / 24.0).astype("float32")
    out["wochentag_sin"] = np.sin(2 * np.pi * wochentag / 7.0).astype("float32")
    out["wochentag_cos"] = np.cos(2 * np.pi * wochentag / 7.0).astype("float32")
    out["jahr_sin"] = np.sin(2 * np.pi * tag_im_jahr / 365.25).astype("float32")
    out["jahr_cos"] = np.cos(2 * np.pi * tag_im_jahr / 365.25).astype("float32")

    futr_exog_cols = [
        *BASE_FUTR_EXOG,
        "ist_wochenende",
        "stunde_sin",
        "stunde_cos",
        "wochentag_sin",
        "wochentag_cos",
        "jahr_sin",
        "jahr_cos",
    ]

    # Historische Sensordaten bereinigen (Sensorlücken bis 3 Stunden linear schließen)
    # Nur hist_exog-Spalten verwenden, die in der Historie Werte haben
    hist_mask = out["phase"] == "historisch"
    hist_exog_cols = [
        c for c in BASE_HIST_EXOG if c in out.columns and out.loc[hist_mask, c].notna().any()
    ]
    if hist_exog_cols:
        out.loc[hist_mask, hist_exog_cols] = (
            out.loc[hist_mask, hist_exog_cols]
            .interpolate(method="linear", limit=3 * STEPS_PER_HOUR)
            .bfill()
            .ffill()
        )

    # Konsistente Float32-Typen für PyTorch / NeuralForecast
    for col in [*(targets or TARGETS), *futr_exog_cols, *hist_exog_cols]:
        out[col] = out[col].astype("float32")

    return out, futr_exog_cols, hist_exog_cols


def build_neuralforecast_tables(
    df: pd.DataFrame,
    futr_exog_cols: list[str],
    hist_exog_cols: list[str],
    targets: list[str] = TARGETS,
) -> Dataset:
    """Überführt die aufbereiteten Daten ins Long-Format für NeuralForecast."""
    hist_df = df[df["phase"] == "historisch"]
    futr_raw_df = df[df["phase"] == "zukunft"]

    if hist_df[futr_exog_cols + hist_exog_cols].isna().any().any():
        raise ValueError("NaN-Werte in historischen Exogenen nach Preprocessing verblieben.")

    if not futr_raw_df.empty and futr_raw_df[futr_exog_cols].isna().any().any():
        raise ValueError("Fehlende Werte in zukünftigen Exogenen (futr_exog_cols) entdeckt.")

    y_df = (
        hist_df.melt(
            id_vars=["ds", *futr_exog_cols, *hist_exog_cols],
            value_vars=targets,
            var_name="unique_id",
            value_name="y",
        )
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    # Kreuzprodukt aus Zukunftszeitstempeln und Ziel-IDs erzeugen
    futr_parts = []
    base_futr = futr_raw_df[["ds", *futr_exog_cols]]
    for uid in targets:
        part = base_futr.copy()
        part["unique_id"] = uid
        futr_parts.append(part)

    futr_df = (
        pd.concat(futr_parts, ignore_index=True)
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    return Dataset(
        y_df=y_df,
        futr_df=futr_df,
        futr_exog_cols=futr_exog_cols,
        hist_exog_cols=hist_exog_cols,
        targets=tuple(targets),
    )


def prepare_dataset(
    csv_path: str | Path = DEFAULT_CSV_NAME,
    cache_dir: str | Path | None = None,
) -> Dataset:
    """Komplette Pipeline: Laden -> Validieren -> Features -> Long-Format (+ optionales Parquet-Caching)."""
    targets = ziele_fuer(csv_path)
    raw_df = acquire_raw_data(csv_path, targets)
    feat_df, futr_cols, hist_cols = engineer_features(raw_df, targets)
    dataset = build_neuralforecast_tables(feat_df, futr_cols, hist_cols, targets)

    if cache_dir is not None:
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset.y_df.to_parquet(out_dir / "y_df.parquet", index=False)
        dataset.futr_df.to_parquet(out_dir / "futr_df.parquet", index=False)

    return dataset