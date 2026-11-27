from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NHITS, NBEATSx
from neuralforecast.losses.pytorch import MAE
from neuralforecast.utils import AirPassengersDF

from utilsforecast.plotting import plot_series

Y_df = AirPassengersDF
Y_df.head()

horizon = 12
models = [NBEATS(
            input_size=2 * horizon,             # Length of input sequence
            h=horizon,              # Forecast horizon
            max_steps=500,              # Number of steps to train
            scaler_type='standard',             # Type of scaler to normalize data
            enable_progress_bar=False),               # Downsampling factors for each stack input
        NHITS(
            input_size=2 * horizon,
            h=horizon,
            max_steps=100,
            enable_progress_bar=False,
            n_freq_downsample=[2, 1, 1])
]

nf = NeuralForecast(models=models, freq='ME')
nf.fit(df=Y_df)
Y_hat_df=nf.predict()
Y_hat_df.head()


plot_series(Y_df, Y_hat_df)