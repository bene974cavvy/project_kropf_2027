from data_pipeline import prepare_dataset
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NBEATS, NBEATSx, NHITS

dataset = prepare_dataset(
    csv_path="SYNTHETISCH_metallverarbeitung_stunden_2024_2027.csv",
    cache_dir="data/processed",
)

horizon = 168
input_size = 336

models = [
    NBEATS(input_size=input_size, h=horizon, loss=MAE(), max_steps=500),
    NBEATSx(
        input_size=input_size,
        h=horizon,
        loss=MAE(),
        futr_exog_list=dataset.futr_exog_cols,
        hist_exog_list=dataset.hist_exog_cols,
        max_steps=500,
    ),
    NHITS(
        input_size=input_size,
        h=horizon,
        loss=MAE(),
        futr_exog_list=dataset.futr_exog_cols,
        hist_exog_list=dataset.hist_exog_cols,
        n_freq_downsample=[24, 12, 1],
        max_steps=500,
    ),
]

nf = NeuralForecast(models=models, freq="h")
nf.fit(df=dataset.y_df)