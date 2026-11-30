# Terminal command
# uv run python -m project_kropf_2027.main

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NBEATS, NBEATSx, NHITS
from utilsforecast.evaluation import evaluate
from utilsforecast.plotting import plot_series
from src.data_pipeline import prepare_dataset, ForecastDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "SYNTHETISCH_metallverarbeitung_stunden_2024_2027.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Prognose- & Backtesting-Parameter (Stundenbasis)
HORIZON = 168       # 7 Tage = 168 Stunden
INPUT_SIZE = 336    # 14 Tage = 336 Stunden (2 volle Wochenzyklen)
STEP_SIZE = 168     # Nicht-überlappende 7-Tage-Testfenster in der CV
N_WINDOWS = 4       # 4 Wochen Backtesting am Ende der Historie (672 Stunden)
MAX_STEPS = 500
SEED = 42

def build_models(dataset: ForecastDataset) -> list:
    # dataset = prepare_dataset(
    #    csv_path="../data/raw/SYNTHETISCH_metallverarbeitung_stunden_2024_2027.csv",
    #    cache_dir="data/processed",)

    #horizon = 168
    #input_size = 336

    """Initialisiert NBEATS (Baseline), NBEATSx und NHITS mit einheitlichem MAE-Loss."""
    return [
            NBEATS(
                input_size=INPUT_SIZE,
                h=HORIZON,
                loss=MAE(),
                max_steps=MAX_STEPS,
                scaler_type='standard',
                random_state=SEED,
                enable_progress_bar=False,
            ),
            NBEATSx(
                input_size=INPUT_SIZE,
                h=HORIZON,
                loss=MAE(),
                futr_exog_list=dataset.futr_exog_cols,
                hist_exog_list=dataset.hist_exog_cols,
                max_steps=MAX_STEPS,
                scaler_type='standard',
                random_state=SEED,
                enable_progress_bar=False,
            ),
            NHITS(
                input_size=INPUT_SIZE,
                h=HORIZON,
                loss=MAE(),
                futr_exog_list=dataset.futr_exog_cols,
                hist_exog_list=dataset.hist_exog_cols,
                n_freq_downsample=[24, 12, 1],
                max_steps=MAX_STEPS,
                scaler_type='standard',
                random_state=SEED,
                enable_progress_bar=False,
            ),
    ]

def evaluate_cross_validation(cv_df: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    """Berechnet MAE, RMSE und sMAPE je Zielgröße über alle CV-Fenster."""
    # if 'unique_id' in cv_df.columns:

    evaL_input = cv_df.drop(columns=["cutoff"], errors="ignore")
    metrics_df = evaluate(
        df=evaL_input,
        metrics=[mae, rmse, smape],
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

def run_backtesting(dataset: ForecastDataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Führt Rolling-Window-Cross-Validation auf den historischen Daten durch."""
    nf_cv = NeuralForecast(models=build_models(dataset), freq="h")
    cv_df = nf_cv.cross_validation(
        df=dataset.y_df,
        n_windows=N_WINDOWS,
        step_size=STEP_SIZE,
    )
    if "unique_id" not in cv_df.columns:
        cv_df = cv_df.reset_index()

    model_names = [repr(m) for m in nf_cv.models]
    metrics_df = evaluate_cross_validation(cv_df, model_names)
    return cv_df, metrics_df


def run_final_forecast(dataset: ForecastDataset) -> tuple[pd.DataFrame, list[str]]:
    """Trainiert auf der kompletten Historie und prognostiziert den nächsten Horizont."""
    nf = NeuralForecast(models=build_models(dataset), freq="h")
    nf.fit(df=dataset.y_df)

    # nf.predict erwartet exakt `HORIZON` zukünftige Zeitschritte pro unique_id
    futr_horizon_df = (
        dataset.futr_df.groupby("unique_id", as_index=False)
        .head(HORIZON)
        .reset_index(drop=True)
    )
    if len(futr_horizon_df) == 0:
        raise ValueError("Keine Zukunftsdaten (phase == 'zukunft') für die Prognose vorhanden.")

    y_hat_df = nf.predict(futr_df=futr_horizon_df)
    if "unique_id" not in y_hat_df.columns:
        y_hat_df = y_hat_df.reset_index()

    model_names = [repr(m) for m in nf.models]
    return y_hat_df, model_names


def save_forecast_plot(
    y_df: pd.DataFrame,
    y_hat_df: pd.DataFrame,
    model_names: list[str],
    output_path: Path,
) -> None:
    """Speichert eine Übersicht der letzten 14 historischen Tage + 7-Tage-Prognose."""
    hist_tail = (
        y_df.groupby("unique_id", as_index=False)
        .tail(INPUT_SIZE)
        .reset_index(drop=True)
    )
    fig = plot_series(
        df=hist_tail,
        forecasts_df=y_hat_df,
        models=model_names,
        plot_random=False,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Lade und verarbeite Datensatz ...")
    dataset = prepare_dataset(csv_path=RAW_CSV_PATH, cache_dir=PROCESSED_DIR)
    print(
        f"    Historie: {len(dataset.y_df):,} Zeilen | "
        f"Zukunft: {len(dataset.futr_df):,} Zeilen | "
        f"futr_exog: {len(dataset.futr_exog_cols)} | hist_exog: {len(dataset.hist_exog_cols)}"
    )

    print(f"2/4 Starte Rolling-Window-Cross-Validation ({N_WINDOWS} Fenster à {HORIZON}h) ...")
    cv_df, metrics_df = run_backtesting(dataset)
    cv_df.to_parquet(OUTPUT_DIR / "cv_predictions.parquet", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "cv_metrics.csv", index=False)

    print("\n--- Backtesting-Ergebnisse (über alle CV-Fenster) ---")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n3/4 Trainiere finale Modelle und prognostiziere nächste {HORIZON} Stunden ...")
    y_hat_df, model_names = run_final_forecast(dataset)
    y_hat_df.to_parquet(OUTPUT_DIR / "forecast_next_horizon.parquet", index=False)

    print("4/4 Erstelle Prognose-Visualisierung ...")
    plot_path = OUTPUT_DIR / "forecast_overview.png"
    save_forecast_plot(dataset.y_df, y_hat_df, model_names, plot_path)
    print(f"Fertig. Ergebnisse gespeichert unter: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()