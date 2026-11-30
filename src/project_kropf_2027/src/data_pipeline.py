from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["strom_kwh", "wasser_m3", "pv_kwh"]

BASE_FUTR_EXOG = [
    "feiertag_by",
    "betriebsferien",
    "produktionsstunde",
    "urlaubsanteil",
    "wochentag",
]

BASE_HIST_EXOG = [
    "auslastung",
    "temperatur_c",
    "bewoelkung_anteil",
    "globalstrahlung_wm2",
]


@dataclass(frozen=True)
class ForecastDataset:
    y_df: pd.DataFrame
    futr_df: pd.DataFrame
    futr_exog_cols: list[str]
    hist_exog_cols: list[str]


def acquire_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Lädt die Rohdaten, normalisiert Zeitzonen und prüft die Datenintegrität."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {path.resolve()}")

    df = pd.read_csv(path)

    required_cols = {"ds", "phase", *TARGETS, *BASE_FUTR_EXOG, *BASE_HIST_EXOG}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Fehlende Pflichtspalten in CSV: {sorted(missing)}")

    # UTC-Zeitstempel normieren; lokale Zeit zuverlässig aus UTC ableiten (vermeidet CET/CEST-Mischtypen)
    ds_utc = pd.to_datetime(df["ds"], utc=True)
    df["ds_utc"] = ds_utc
    df["zeit_lokal_dt"] = ds_utc.dt.tz_convert("Europe/Berlin")
    df["ds"] = ds_utc.dt.tz_localize(None)

    df = df.sort_values("ds").reset_index(drop=True)

    # 1. Raster- & Duplikatsprüfung
    if df["ds"].duplicated().any():
        raise ValueError("Doppelte Zeitstempel in 'ds' gefunden.")

    expected_steps = int((df["ds"].iloc[-1] - df["ds"].iloc[0]) / pd.Timedelta(hours=1)) + 1
    if len(df) != expected_steps:
        raise ValueError(
            f"Zeitreihe nicht lückenlos stündlich: {len(df)} Zeilen vs. {expected_steps} erwartete Stunden."
        )

    # 2. Phasen- und Plausibilitätsprüfung
    hist_mask = df["phase"] == "historisch"
    if not hist_mask.any():
        raise ValueError("Keine Zeilen mit phase == 'historisch' vorhanden.")

    if df.loc[hist_mask, TARGETS].isna().any().any():
        raise ValueError("Fehlende Werte (NaN) in historischen Zielgrößen entdeckt.")

    if (df.loc[hist_mask, ["strom_kwh", "wasser_m3", "pv_kwh"]] < 0).any().any():
        raise ValueError("Negative Verbrauchswerte oder PV-Erzeugung in Historie entdeckt.")

    return df


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Erzeugt Kalender-, Zyklus- und physikalische Interaktionsfeatures."""
    out = df.copy()
    lokal = out["zeit_lokal_dt"]

    # Lokale Zeitmerkmale (für Schichten & Sonnenstand entscheidend)
    stunde_lokal = lokal.dt.hour
    wochentag = lokal.dt.dayofweek
    tag_im_jahr = lokal.dt.dayofyear

    out["stunde_lokal"] = stunde_lokal.astype("float32")
    out["wochentag"] = wochentag.astype("float32")
    out["ist_wochenende"] = (wochentag >= 5).astype("float32")
    out["betriebsruhe"] = (
        (out["feiertag_by"] > 0) | (out["betriebsferien"] > 0) | (wochentag >= 5)
    ).astype("float32")

    # Zyklische Kodierung (futr_exog)
    out["stunde_sin"] = np.sin(2 * np.pi * stunde_lokal / 24.0).astype("float32")
    out["stunde_cos"] = np.cos(2 * np.pi * stunde_lokal / 24.0).astype("float32")
    out["wochentag_sin"] = np.sin(2 * np.pi * wochentag / 7.0).astype("float32")
    out["wochentag_cos"] = np.cos(2 * np.pi * wochentag / 7.0).astype("float32")
    out["jahr_sin"] = np.sin(2 * np.pi * tag_im_jahr / 365.25).astype("float32")
    out["jahr_cos"] = np.cos(2 * np.pi * tag_im_jahr / 365.25).astype("float32")

    futr_exog_cols = [
        *BASE_FUTR_EXOG,
        "stunde_lokal",
        "ist_wochenende",
        "betriebsruhe",
        "stunde_sin",
        "stunde_cos",
        "wochentag_sin",
        "wochentag_cos",
        "jahr_sin",
        "jahr_cos",
    ]

    # Historische Sensordaten bereinigen (kleine Sensorlücken linear schließen)
    hist_mask = out["phase"] == "historisch"
    out.loc[hist_mask, BASE_HIST_EXOG] = (
        out.loc[hist_mask, BASE_HIST_EXOG]
        .interpolate(method="linear", limit=3)
        .bfill()
        .ffill()
    )

    # Historische Interaktionsfeatures (nur auf historischem Bereich berechnet)
    out["effektive_strahlung"] = (
        out["globalstrahlung_wm2"] * (1.0 - out["bewoelkung_anteil"].clip(0.0, 1.0))
    ).astype("float32")
    out["kuehlgrad_indikator"] = np.maximum(0.0, out["temperatur_c"] - 20.0).astype("float32")

    hist_exog_cols = [
        *BASE_HIST_EXOG,
        "effektive_strahlung",
        "kuehlgrad_indikator",
    ]

    # Konsistente Float32-Typen für PyTorch / NeuralForecast
    for col in [*TARGETS, *futr_exog_cols, *hist_exog_cols]:
        out[col] = out[col].astype("float32")

    return out, futr_exog_cols, hist_exog_cols


def build_neuralforecast_tables(
    df: pd.DataFrame,
    futr_exog_cols: list[str],
    hist_exog_cols: list[str],
    targets: list[str] = TARGETS,
) -> ForecastDataset:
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

    return ForecastDataset(
        y_df=y_df,
        futr_df=futr_df,
        futr_exog_cols=futr_exog_cols,
        hist_exog_cols=hist_exog_cols,
    )


def prepare_dataset(
    csv_path: str | Path = "SYNTHETISCH_metallverarbeitung_stunden_2024_2027.csv",
    cache_dir: str | Path | None = None,
) -> ForecastDataset:
    """Komplette Pipeline: Laden -> Validieren -> Features -> Long-Format (+ optionales Parquet-Caching)."""
    raw_df = acquire_raw_data(csv_path)
    feat_df, futr_cols, hist_cols = engineer_features(raw_df)
    dataset = build_neuralforecast_tables(feat_df, futr_cols, hist_cols)

    if cache_dir is not None:
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset.y_df.to_parquet(out_dir / "y_df.parquet", index=False)
        dataset.futr_df.to_parquet(out_dir / "futr_df.parquet", index=False)

    return dataset