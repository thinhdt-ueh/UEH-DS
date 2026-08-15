"""Deep learning for time series: RNN, LSTM and 1D-CNN forecasters, built
directly on PyTorch (custom architectures — no off-the-shelf sklearn
equivalent exists for these). Trains a sequence-window forecaster on the
uploaded series and reports standard regression evaluation metrics plus the
training loss curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from core.model_result import ModelResult


class _RNNForecaster(nn.Module):
    def __init__(self, hidden_size: int = 32, cell: str = "LSTM"):
        super().__init__()
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM}[cell]
        self.rnn = rnn_cls(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


class _CNNForecaster(nn.Module):
    def __init__(self, window_size: int, n_filters: int = 16, kernel_size: int = 3):
        super().__init__()
        kernel_size = min(kernel_size, window_size)
        self.conv1 = nn.Conv1d(1, n_filters, kernel_size)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        x = x.transpose(1, 2)  # (batch, 1, seq_len)
        x = self.relu(self.conv1(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


def _make_windows(series: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i : i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)


def run_deep_learning_forecast(
    df: pd.DataFrame,
    series_col: str,
    method: str = "LSTM",
    window_size: int = 10,
    hidden_size: int = 32,
    n_epochs: int = 100,
    learning_rate: float = 0.01,
    test_size: float = 0.2,
    forecast_steps: int = 10,
) -> ModelResult:
    series_raw = df[series_col].dropna().to_numpy(dtype=float)
    if len(series_raw) < window_size + 10:
        raise ValueError(f"Series too short for window_size={window_size} — need at least {window_size + 10} observations.")

    mean, std = series_raw.mean(), series_raw.std() + 1e-8
    series = (series_raw - mean) / std

    X, y = _make_windows(series, window_size)
    n_test = max(int(len(X) * test_size), 1)
    X_train, X_test = X[:-n_test], X[-n_test:]
    y_train, y_test = y[:-n_test], y[-n_test:]

    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)

    torch.manual_seed(42)
    model = _CNNForecaster(window_size) if method == "1D-CNN" else _RNNForecaster(hidden_size=hidden_size, cell=method)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    train_losses, val_losses = [], []
    for _ in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_test_t), y_test_t)
            val_losses.append(val_loss.item())

    model.eval()
    with torch.no_grad():
        test_pred = model(X_test_t).squeeze(-1).numpy()
    test_pred_orig = test_pred * std + mean
    y_test_orig = y_test * std + mean

    test_rmse = float(np.sqrt(mean_squared_error(y_test_orig, test_pred_orig)))
    test_mae = float(mean_absolute_error(y_test_orig, test_pred_orig))
    test_r2 = float(r2_score(y_test_orig, test_pred_orig))

    # Recursive multi-step forecast beyond the observed series (each
    # prediction feeds back in as input for the next step).
    window = series[-window_size:].copy()
    forecasts = []
    with torch.no_grad():
        for _ in range(forecast_steps):
            x_in = torch.tensor(window, dtype=torch.float32).view(1, window_size, 1)
            next_val = model(x_in).item()
            forecasts.append(next_val)
            window = np.append(window[1:], next_val)
    forecasts_orig = np.array(forecasts) * std + mean

    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(y=train_losses, mode="lines", name="Train loss"))
    fig_loss.add_trace(go.Scatter(y=val_losses, mode="lines", name="Test loss"))
    fig_loss.update_layout(title="Training curve (MSE loss, standardized scale)", xaxis_title="Epoch", yaxis_title="MSE")

    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(x=list(range(len(series_raw))), y=series_raw, mode="lines", name="Observed"))
    forecast_idx = list(range(len(series_raw), len(series_raw) + forecast_steps))
    fig_forecast.add_trace(go.Scatter(x=forecast_idx, y=forecasts_orig, mode="lines", name="Forecast", line=dict(dash="dash")))
    fig_forecast.update_layout(title=f"{method} forecast", xaxis_title="Time", yaxis_title=series_col)

    return ModelResult(
        title=f"{method} (Deep Learning) Forecast",
        summary_text=(
            f"Custom PyTorch {method} model — window_size={window_size}, {n_epochs} training epochs, "
            f"learning_rate={learning_rate}. Trained on standardized values; the forecast is recursive "
            "(each prediction feeds back in as the next step's input, so errors compound over the horizon)."
        ),
        stats={
            "Test RMSE": test_rmse,
            "Test MAE": test_mae,
            "Test R2": test_r2,
            "N train windows": len(X_train),
            "N test windows": len(X_test),
        },
        fitted_model=model,
        plots={"Training curve": fig_loss, "Forecast": fig_forecast},
        is_custom_implementation=True,
    )
