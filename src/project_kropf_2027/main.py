# Terminal command
# uv run python -m project_kropf_2027.main

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NBEATS, NBEATSx, NHITS
from utilsforecast.evaluation import evaluate
from utilsforecast.plotting import plot_series
from utilsforecast.losses import mae, rmse, smape
from project_kropf_2027.data_pipeline import (
    DEFAULT_CSV_NAME,
    FREQ,
    STEPS_PER_DAY,
    STEPS_PER_HOUR,
    Dataset,
    prepare_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / DEFAULT_CSV_NAME
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Prognose-, Backtesting- und Rollout-Parameter (15-Minuten-Raster, Angaben in Zeitschritten)
HORIZON = 7 * STEPS_PER_DAY                       # 7 Tage = 672 Viertelstunden
INPUT_SIZE = 14 * STEPS_PER_DAY                   # 14 Tage = 1344 Viertelstunden (2 Wochenzyklen)
STEP_SIZE = HORIZON                               # Nicht-überlappende 7-Tage-Testfenster
N_WINDOWS = 4                                     # 4 Wochen Backtesting
MAX_STEPS = 500
SEED = 42
ROLLOUT_END = pd.Timestamp("2027-07-31 23:45:00") # Zielhorizont: Ende Juli 2027

def build_models(dataset: Dataset) -> list:
    """Initialisiert NBEATS, NBEATSx und geglättetes NHITS mit MAE-Loss"""
    common_kwargs = dict(
        input_size=INPUT_SIZE,
        h=HORIZON,
        loss=MAE(),
        max_steps=MAX_STEPS,
        scaler_type="standard",
        random_seed=SEED,
        enable_progress_bar=False,
    )
    return [
        NBEATS(**common_kwargs),
        NBEATSx(
            futr_exog_list=dataset.futr_exog_cols,
            hist_exog_list=dataset.hist_exog_cols,
            **common_kwargs,
        ),
        NHITS(
            futr_exog_list=dataset.futr_exog_cols,
            hist_exog_list=dataset.hist_exog_cols,
            # Gleiche zeitliche Auflösung wie im Stundenmodell: Tag, halber Tag, 2 Stunden
            n_freq_downsample=[24 * STEPS_PER_HOUR, 12 * STEPS_PER_HOUR, 2 * STEPS_PER_HOUR],
            n_pool_kernel_size=[2 * STEPS_PER_HOUR, 2 * STEPS_PER_HOUR, STEPS_PER_HOUR],
            **common_kwargs,
        ),
    ]

def clip_predictions(df: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    """Begrenzt physikalisch nicht-negative Zielgrößen (Strom, Wasser, PV) auf >= 0"""
    out = df.copy()
    for col in model_names:
        if col in out.columns:
            out[col] = out[col].clip(lower=0.0)
    return out

def evaluate_cross_validation(cv_df: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    """Berechnet MAE, RMSE und sMAPE je Zielgröße über alle CV-Fenster"""
    if 'unique_id' not in cv_df.columns:
        cv_df = cv_df.reset_index()

    cv_clean = clip_predictions(cv_df, model_names)
    evaL_input = cv_clean.drop(columns=["cutoff"], errors="ignore")

    metrics_df = evaluate(
        df=evaL_input,
        metrics=[mae, rmse, smape],
        models=model_names,
        id_col='unique_id',
        time_col='ds',
        target_col='y',
    )

    # Bestes Modell pro Zielgröße anhand des MAE bestimmen
    mae_rows = metrics_df[metrics_df["metric"] == "mae"].copy()
    mae_rows["best_model_mae"] = mae_rows[model_names].idxmin(axis=1)

    metrics_df = metrics_df.merge(
        mae_rows[["unique_id", "best_model_mae"]],
        on="unique_id",
        how="left",
    )
    return metrics_df.sort_values(["unique_id", "metric"]).reset_index(drop=True)

def attach_best_forecast(y_hat_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Ergänzt pro unique_id die Prognose des Modells mit dem niedrigsten CV-MAE"""
    best_map = (
        metrics_df[metrics_df["metric"] == "mae"]
        .set_index("unique_id")["best_model_mae"]
        .to_dict()
    )
    out = y_hat_df.copy()
    out["best_model"] = out["unique_id"].map(best_map)
    out["best_forecast"] = [
        row[model] for row, model in zip(out.to_dict("records"), out["best_model"])
    ]
    return out

def build_future_hist_exog_proxy(dataset: Dataset) -> pd.DataFrame:
    """
    Schätzt erwartete historische Kovariaten (Betriebsauslastung & saisonale Klimatologie)
    für den Zukunftszeitraum, damit der rekursive Rollout bis Juli 2027 saisonal skaliert
    """
    if not dataset.hist_exog_cols:
        return dataset.futr_df.copy()

    first_uid = dataset.y_df["unique_id"].iloc[0]
    hist_base = (
        dataset.y_df[dataset.y_df["unique_id"] == first_uid][
            ["ds", *dataset.futr_exog_cols, *dataset.hist_exog_cols]
        ]
        .copy()
        .reset_index(drop=True)
    )
    futr_base = (
        dataset.futr_df[dataset.futr_df["unique_id"] == first_uid][
            ["ds", *dataset.futr_exog_cols]
        ]
        .copy()
        .reset_index(drop=True)
    )

    for frame in (hist_base, futr_base):
        frame["_month"] = frame["ds"].dt.month
        frame["_dekade"] = (frame["ds"].dt.day - 1) // 10
        frame["_tageszeit"] = frame["ds"].dt.hour * 60 + frame["ds"].dt.minute   # Minute des Tages

    # 1. Betriebsauslastung über Schicht- und Kalenderstatus schätzen
    ops_cols = [c for c in dataset.hist_exog_cols if c == "auslastung"]
    if ops_cols:
        ops_keys = [
            c for c in ["produktionsstunde", "ist_wochenende"]
            if c in dataset.futr_exog_cols
        ] + ["_tageszeit"]
        ops_profile = hist_base.groupby(ops_keys, as_index=False)[ops_cols].median()
        futr_base = futr_base.merge(ops_profile, on=ops_keys, how="left")

    # 2. Wetter- und Strahlungsmerkmale über 10-Tages-Dekaden & Stunde (Klimatologie)
    weather_cols = [c for c in dataset.hist_exog_cols if c not in ops_cols]
    if weather_cols:
        clim_keys = ["_month", "_dekade", "_tageszeit"]
        clim_profile = hist_base.groupby(clim_keys, as_index=False)[weather_cols].mean()
        futr_base = futr_base.merge(clim_profile, on=clim_keys, how="left")

    futr_base = futr_base.sort_values("ds").reset_index(drop=True)
    for col in dataset.hist_exog_cols:
        futr_base[col] = futr_base[col].ffill().bfill().astype("float32")

    proxy_cols = ["ds", *dataset.hist_exog_cols]
    return dataset.futr_df.merge(futr_base[proxy_cols], on="ds", how="left")

def run_backtesting(dataset: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Führt Rolling-Window-Cross-Validation auf den historischen Daten durch"""
    nf_cv = NeuralForecast(models=build_models(dataset), freq=FREQ)
    cv_df = nf_cv.cross_validation(
        df=dataset.y_df,
        n_windows=N_WINDOWS,
        step_size=STEP_SIZE,
        val_size=HORIZON,
    )
    if "unique_id" not in cv_df.columns:
        cv_df = cv_df.reset_index()

    model_names = [repr(m) for m in nf_cv.models]
    metrics_df = evaluate_cross_validation(cv_df, model_names)
    return cv_df, metrics_df

def train_final_models(dataset: Dataset) -> tuple[NeuralForecast, list[str]]:
    """Trainiert alle Modelle auf 100 % der historischen Daten"""
    nf = NeuralForecast(models=build_models(dataset), freq=FREQ)
    nf.fit(df=dataset.y_df)
    model_names = [repr(m) for m in nf.models]
    return nf, model_names

def rollout_forecast_until(
    nf: NeuralForecast,
    dataset: Dataset,
    metrics_df: pd.DataFrame,
    model_names: list[str],
    target_end: pd.Timestamp = ROLLOUT_END,
) -> pd.DataFrame:
    """
    Rollt die 7-Tage-Prognose wochenweise rekursiv bis `target_end` (Ende Juli 2027) aus
    """
    futr_enriched = build_future_hist_exog_proxy(dataset)
    max_available_ds = futr_enriched["ds"].max()
    effective_end = min(target_end, max_available_ds)

    history_cols = ["unique_id", "ds", "y", *dataset.futr_exog_cols, *dataset.hist_exog_cols]
    history_df = (
        dataset.y_df[history_cols]
        .sort_values(["unique_id", "ds"])
        .groupby("unique_id", as_index=False)
        .tail(INPUT_SIZE * 2)
        .reset_index(drop=True)
    )

    current_max_ds = history_df["ds"].max()
    rollout_chunks: list[pd.DataFrame] = []

    while current_max_ds < effective_end:
        step_futr = (
            futr_enriched[futr_enriched["ds"] > current_max_ds]
            .sort_values(["unique_id", "ds"])
            .groupby("unique_id", as_index=False)
            .head(HORIZON)
            .reset_index(drop=True)
        )
        steps_per_uid = step_futr.groupby("unique_id")["ds"].count().min()
        if pd.isna(steps_per_uid) or steps_per_uid < HORIZON:
            break

        futr_input = step_futr[["unique_id", "ds", *dataset.futr_exog_cols]]
        step_hat = nf.predict(df=history_df, futr_df=futr_input)
        if "unique_id" not in step_hat.columns:
            step_hat = step_hat.reset_index()

        step_hat = clip_predictions(step_hat, model_names)
        step_hat = attach_best_forecast(step_hat, metrics_df)
        rollout_chunks.append(step_hat)

        # Prognostizierte Woche als neue Historie für den nächsten Schritt anhängen
        next_hist = step_futr.merge(
            step_hat[["unique_id", "ds", "best_forecast"]],
            on=["unique_id", "ds"],
            how="inner",
        ).rename(columns={"best_forecast": "y"})
        next_hist["y"] = next_hist["y"].astype("float32")
        next_hist = next_hist[history_cols]

        history_df = (
            pd.concat([history_df, next_hist], ignore_index=True)
            .sort_values(["unique_id", "ds"])
            .groupby("unique_id", as_index=False)
            .tail(INPUT_SIZE * 2)
            .reset_index(drop=True)
        )
        current_max_ds = history_df["ds"].max()

    if not rollout_chunks:
        raise ValueError("Rollout konnte keine Zukunftszeitschritte erzeugen")

    full_rollout = (
        pd.concat(rollout_chunks, ignore_index=True)
        .query("ds <= @effective_end")
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )
    return full_rollout


def summarize_monthly_rollout(rollout_df: pd.DataFrame) -> pd.DataFrame:
    """Erstellt eine monatliche Summen- und Mittelwert-Auswertung bis Juli 2027.

    Die Viertelstundenwerte werden vorher zu Stundensummen addiert, damit
    `stunden`, `mittelwert_h` und `maximum_h` weiterhin pro Stunde gelten.
    """
    keys = ["monat", "unique_id", "best_model"]
    df = rollout_df.copy()
    df["monat"] = df["ds"].dt.to_period("M").astype(str)
    df["stunde"] = df["ds"].dt.floor("h")

    stuendlich = df.groupby([*keys, "stunde"], as_index=False)["best_forecast"].sum()
    maximum = stuendlich.groupby(keys, as_index=False).agg(maximum_h=("best_forecast", "max"))

    summary = df.groupby(keys, as_index=False).agg(
        werte=("best_forecast", "count"),
        summe_best=("best_forecast", "sum"),
    )
    summary["stunden"] = summary.pop("werte") / STEPS_PER_HOUR
    summary["mittelwert_h"] = summary["summe_best"] / summary["stunden"]

    return (
        summary.merge(maximum, on=keys)
        [[*keys, "stunden", "summe_best", "mittelwert_h", "maximum_h"]]
        .sort_values(["monat", "unique_id"])
        .reset_index(drop=True)
    )

def save_short_horizon_plot(
    y_df: pd.DataFrame,
    y_hat_df: pd.DataFrame,
    model_names: list[str],
    output_path: Path,
) -> None:
    """Speichert die Detailansicht der letzten 14 historischen Tage + ersten 7 Prognosetage"""
    hist_tail = (
        y_df.groupby("unique_id", as_index=False)
        .tail(INPUT_SIZE)
        .reset_index(drop=True)
    )
    first_week = (
        y_hat_df.groupby("unique_id", as_index=False)
        .head(HORIZON)
        .reset_index(drop=True)
    )
    fig = plot_series(
        df=hist_tail,
        forecasts_df=first_week,
        models=model_names,
        plot_random=False,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def save_rollout_plot(
    y_df: pd.DataFrame,
    rollout_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Visualisiert den Verlauf (Tagessummen): 3 Monate Historie vor dem Prognosestart + kompletter Rollout"""
    titles = {
        "strom_kwh": "Stromverbrauch (Tagessumme in kWh)",
        "wasser_m3": "Wasserbedarf (Tagessumme in m³)",
        "pv_kwh": "PV-Erzeugung (Tagessumme in kWh)",
    }
    # Bekannte Zielgrößen in fester Reihenfolge, weitere (z. B. Pumpen) alphabetisch dahinter
    vorhanden = set(rollout_df["unique_id"])
    targets = [t for t in titles if t in vorhanden] + sorted(vorhanden - set(titles))
    forecast_start = rollout_df["ds"].min()
    history_start = (forecast_start - pd.DateOffset(months=3)).floor("D")

    hist_recent = y_df[y_df["ds"] >= history_start].copy()
    hist_recent["tag"] = hist_recent["ds"].dt.floor("D")
    hist_daily = hist_recent.groupby(["unique_id", "tag"], as_index=False)["y"].sum()

    fc_daily = rollout_df.copy()
    fc_daily["tag"] = fc_daily["ds"].dt.floor("D")
    fc_daily = fc_daily.groupby(["unique_id", "tag", "best_model"], as_index=False)[
        "best_forecast"
    ].sum()

    fig, axes = plt.subplots(len(targets), 1, figsize=(14, 3.4 * len(targets)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, uid in zip(axes, targets):
        h_sub = hist_daily[hist_daily["unique_id"] == uid]
        f_sub = fc_daily[fc_daily["unique_id"] == uid]
        best_name = f_sub["best_model"].iloc[0] if not f_sub.empty else "best_forecast"

        ax.plot(h_sub["tag"], h_sub["y"], label="Historie (Ist)", color="#1f77b4", linewidth=1.2)
        ax.plot(
            f_sub["tag"],
            f_sub["best_forecast"],
            label=f"Prognose ({best_name})",
            color="#d62728",
            linewidth=1.2,
        )
        ax.axvline(
            forecast_start,
            color="black",
            linestyle="--",
            alpha=0.6,
            label="Prognosestart" if ax is axes[0] else None,
        )
        ax.set_title(titles.get(uid, f"{uid} (Tagessumme)"), loc="left", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Lade und verarbeite Datensatz ...")
    dataset = prepare_dataset(csv_path=RAW_CSV_PATH, cache_dir=PROCESSED_DIR)
    print(
        f"    Historie: {len(dataset.y_df):,} Zeilen | "
        f"Zukunft: {len(dataset.futr_df):,} Zeilen | "
        f"futr_exog: {len(dataset.futr_exog_cols)} | hist_exog: {len(dataset.hist_exog_cols)}"
    )

    print(
        f"2/5 Starte Rolling-Window-Cross-Validation "
        f"({N_WINDOWS} Fenster à {HORIZON} Schritte = {HORIZON // STEPS_PER_DAY} Tage) ..."
    )
    cv_df, metrics_df = run_backtesting(dataset)
    cv_df.to_parquet(OUTPUT_DIR / "cv_predictions.parquet", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "cv_metrics.csv", index=False)

    print("\n--- Backtesting-Ergebnisse (über alle CV-Fenster) ---")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n3/5 Trainiere finale Modelle auf der gesamten Historie ...")
    nf, model_names = train_final_models(dataset)

    print(f"4/5 Rolle Prognose wochenweise bis {ROLLOUT_END:%Y-%m-%d %H:%M} aus ...")
    rollout_df = rollout_forecast_until(
        nf=nf,
        dataset=dataset,
        metrics_df=metrics_df,
        model_names=model_names,
        target_end=ROLLOUT_END,
    )

    # Erste Woche weiterhin separat speichern + kompletter Rollout bis Juli 2027
    first_horizon_df = (
        rollout_df.groupby("unique_id", as_index=False)
        .head(HORIZON)
        .reset_index(drop=True)
    )
    first_horizon_df.to_parquet(OUTPUT_DIR / "forecast_next_horizon.parquet", index=False)
    rollout_df.to_parquet(OUTPUT_DIR / "forecast_bis_juli_2027.parquet", index=False)
    rollout_df.to_csv(OUTPUT_DIR / "forecast_bis_juli_2027.csv", index=False)

    monthly_df = summarize_monthly_rollout(rollout_df)
    monthly_df.to_csv(OUTPUT_DIR / "forecast_bis_juli_2027_monatssummen.csv", index=False)

    print("\n--- Monatssummen bis Juli 2027 (Best-of-Breed-Prognose) ---")
    print(monthly_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n5/5 Erstelle Visualisierungen ...")
    save_short_horizon_plot(
        dataset.y_df, rollout_df, model_names, OUTPUT_DIR / "forecast_overview.png"
    )
    save_rollout_plot(
        dataset.y_df, rollout_df, OUTPUT_DIR / "forecast_bis_juli_2027.png"
    )
    print(f"Fertig. Alle Dateien gespeichert unter: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()