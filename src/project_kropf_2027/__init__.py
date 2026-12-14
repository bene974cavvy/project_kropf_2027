from project_kropf_2027.data_pipeline import Dataset, prepare_dataset


def main() -> None:
    """Startet die Prognose aus main.py. torch und neuralforecast werden erst hier geladen,
    damit leichte Module wie db.py oder shelly_bridge.py schnell starten."""
    from project_kropf_2027.main import main as _main

    _main()


__all__ = ["Dataset", "main", "prepare_dataset"]
__version__ = "0.1.0"
