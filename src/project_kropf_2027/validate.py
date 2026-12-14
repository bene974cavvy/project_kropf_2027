# Terminal command
# uv run python -m project_kropf_2027.validate

"""
Plausibilitätsprüfung für Daten und Prognose.

1. Prüft den Rohdatensatz (lückenloses 15-Minuten-Raster, keine NaN/negativen Werte,
   alle Pflichtspalten) über dieselbe Pipeline wie main.py.
2. Vergleicht die Monatsprognose (outputs/forecast_bis_juli_2027_monatssummen.csv)
   mit dem gleichen Monat des Vorjahres und markiert starke Abweichungen.

Verglichen wird der Stundenmittelwert, damit angebrochene Monate (z. B. der
Prognosestart im Dezember) fair mit vollen Vorjahresmonaten verglichen werden.
Die Historie liegt im 15-Minuten-Raster vor; ihr Mittel wird auf eine Stunde hochgerechnet.
"""

import sys
from pathlib import Path

import pandas as pd

from project_kropf_2027.data_pipeline import (
    DEFAULT_CSV_NAME,
    STEPS_PER_HOUR,
    prepare_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / DEFAULT_CSV_NAME
MONTHLY_FORECAST_PATH = PROJECT_ROOT / "outputs" / "forecast_bis_juli_2027_monatssummen.csv"

MAX_ABWEICHUNG = 0.25  # ab 25 % Abweichung zum Vorjahresmonat wird gewarnt


def check_dataset() -> pd.DataFrame:
    """Lädt und validiert den Datensatz; gibt die Historie im Long-Format zurück."""
    dataset = prepare_dataset(csv_path=RAW_CSV_PATH)
    y_df = dataset.y_df
    futr_df = dataset.futr_df

    print("Datensatz OK")
    print(f"  Historie: {y_df['ds'].min()} bis {y_df['ds'].max()} (UTC)")
    if not futr_df.empty:
        print(f"  Zukunft:  {futr_df['ds'].min()} bis {futr_df['ds'].max()} (UTC)")
    print(f"  Zielgrößen: {', '.join(sorted(y_df['unique_id'].unique()))}")
    print(f"  futr_exog: {len(dataset.futr_exog_cols)} | hist_exog: {len(dataset.hist_exog_cols)}")
    return y_df


def compare_with_previous_year(y_df: pd.DataFrame, monthly_path: Path) -> pd.DataFrame:
    """Stellt Prognose-Stundenmittel dem Ist-Stundenmittel des Vorjahresmonats gegenüber."""
    forecast = pd.read_csv(monthly_path)

    hist = y_df[["unique_id", "ds", "y"]].copy()
    hist["monat"] = hist["ds"].dt.to_period("M")
    ist = (
        hist.groupby(["unique_id", "monat"], as_index=False)["y"]
        .mean()
        .rename(columns={"y": "vorjahr_mittel_h"})
    )
    # Mittel je Viertelstunde -> Mittel je Stunde (wie in der Monatsprognose)
    ist["vorjahr_mittel_h"] *= STEPS_PER_HOUR

    forecast["monat"] = pd.PeriodIndex(forecast["monat"], freq="M")
    forecast["vorjahr"] = forecast["monat"] - 12
    merged = forecast.merge(
        ist,
        left_on=["unique_id", "vorjahr"],
        right_on=["unique_id", "monat"],
        how="left",
        suffixes=("", "_ist"),
    )
    merged["abweichung"] = merged["mittelwert_h"] / merged["vorjahr_mittel_h"] - 1.0
    merged["warnung"] = merged["abweichung"].abs() > MAX_ABWEICHUNG

    return merged[
        ["monat", "unique_id", "best_model", "mittelwert_h", "vorjahr_mittel_h", "abweichung", "warnung"]
    ].sort_values(["unique_id", "monat"]).reset_index(drop=True)


def main() -> int:
    try:
        y_df = check_dataset()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Datensatz FEHLER: {exc}")
        return 1

    if not MONTHLY_FORECAST_PATH.exists():
        print(f"\nKeine Monatsprognose gefunden ({MONTHLY_FORECAST_PATH.name}). Erst main.py ausführen.")
        return 0

    report = compare_with_previous_year(y_df, MONTHLY_FORECAST_PATH)
    missing = sorted(set(y_df["unique_id"]) - set(report["unique_id"]))
    if missing:
        print(f"\nWarnung: keine Prognose für {', '.join(missing)}")

    print(f"\nPrognose vs. Vorjahresmonat (Stundenmittel, Warnung ab ±{MAX_ABWEICHUNG:.0%}):")
    print(
        report.to_string(
            index=False,
            formatters={
                "mittelwert_h": "{:,.2f}".format,
                "vorjahr_mittel_h": "{:,.2f}".format,
                "abweichung": "{:+.0%}".format,
                "warnung": lambda w: "!!" if w else "",
            },
        )
    )
    n_warn = int(report["warnung"].sum())
    print(f"\n{n_warn} von {len(report)} Monatswerten weichen um mehr als {MAX_ABWEICHUNG:.0%} vom Vorjahr ab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
