from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NHITS, NBEATSx
from neuralforecast.utils import AirPassengersDF
from neuralforecast.losses.pytorch import MAE
import matplotlib.pyplot as plt

from utilsforecast.plotting import plot_series

def main() -> None:

    Y_df = AirPassengersDF
    print(Y_df.head())

    horizon = 12
    models = [
        NBEATS(
            input_size=2 * horizon,             # Length of input sequence
            h=horizon,              # Forecast horizon
            max_steps=500,              # Number of steps to train
            scaler_type='standard',             # Type of scaler to normalize data
            enable_progress_bar=False                # Downsampling factors for each stack input
        ),
        NHITS(
            input_size=2 * horizon,
            h=horizon,
            max_steps=100,
            n_freq_downsample=[2, 1, 1],
            enable_progress_bar=False
        ),
    ]

    nf = NeuralForecast(models=models, freq=freq)
    nf.fit(df=Y_df)
    Y_hat_df=nf.predict()
    print(Y_hat_df.head())

    plot_series(Y_df, Y_hat_df)
    plt.show()