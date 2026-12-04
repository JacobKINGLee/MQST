"""Run MQST-Net on synthetic inputs and check the forecast tensor."""

from model import MQSTNet

import torch


def main():
    batch_size = 2
    history, horizon = 24, 5
    num_nodes = 5
    input_features, output_features = 2, 2
    steps_per_day = 8

    model = MQSTNet(
        history=history,
        horizon=horizon,
        num_nodes=num_nodes,
        input_features=input_features,
        output_features=output_features,
        width=12,
        wavelet="db2",
        wavelet_level=2,
        wavelet_mode="periodization",
        dependency_width=7,
        neighbor_capacity=3,
        recent_steps=4,
        attention_heads=3,
        mask_epsilon=1e-5,
        steps_per_day=steps_per_day,
        trend_layers=2,
        event_kernel_sizes=(4, 2),
        diffusion_steps=1,
        dropout=0.0,
    ).eval()

    observations = torch.randn(batch_size, input_features, num_nodes, history)
    steps = torch.arange(history)
    daily_slot = steps.remainder(steps_per_day) / steps_per_day
    weekday = (steps // steps_per_day).remainder(7)
    calendar = torch.stack((daily_slot, weekday), dim=-1)[None, :, None, :]
    calendar = calendar.expand(batch_size, history, num_nodes, 2)

    with torch.inference_mode():
        forecast = model(observations, calendar)

    expected_shape = (batch_size, horizon, num_nodes, output_features)
    if forecast.shape != expected_shape:
        raise RuntimeError(f"Expected shape {expected_shape}, got {tuple(forecast.shape)}")
    if not torch.isfinite(forecast).all():
        raise RuntimeError("Forecast contains non-finite values")
    print(f"Synthetic inference passed with forecast shape {tuple(forecast.shape)}.")


if __name__ == "__main__":
    main()
