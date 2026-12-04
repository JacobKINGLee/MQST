# MQST-Net

## Synthetic example

From the repository root, install the dependencies and run the example.

```bash
python -m pip install -r requirements.txt
python example_synthetic.py
```

The script runs a CPU forward pass with generated tensors and checks the forecast shape and finite values. Its settings are specific to this synthetic example.

## Usage

Install the dependencies with `python -m pip install -r requirements.txt`. From the repository root, import `MQSTNet` with `from model import MQSTNet`.

```python
from model import MQSTNet

model = MQSTNet(**settings)
predictions = model(observations, calendar)
```

Provide these keys in your `settings` dictionary.

| Keys | Meaning |
| --- | --- |
| `history`, `horizon`, `num_nodes`, `input_features`, `output_features` | Input and forecast dimensions. History must be at least two steps. |
| `width`, `dependency_width`, `attention_heads` | Hidden width, dependency scoring width, and spatial attention head count. Hidden width must be divisible by the head count. |
| `neighbor_capacity`, `recent_steps`, `mask_epsilon` | Neighborhood cap, recent-window length, and log-mask constant. The window must be shorter than the history, and the constant must be strictly between zero and one. |
| `wavelet`, `wavelet_level`, `wavelet_mode` | PyWavelets wavelet name, decomposition level, and boundary mode compatible with the history length. |
| `steps_per_day`, `trend_layers`, `event_kernel_sizes`, `diffusion_steps`, `dropout` | Daily calendar bins, trend residual blocks, a pair of temporal kernel widths, diffusion order, and dropout probability. |

Use floating-point `observations` shaped `[batch, input_features, nodes, history]` and `calendar` shaped `[batch, history, nodes, 2]` on the same device as the model. The calendar channels store the zero-based daily slot divided by `steps_per_day` and the integer day-of-week in `[0, 6]`. The prediction tensor has shape `[batch, horizon, nodes, output_features]`.

The neighborhood indices and mask are discrete, so forecasting-loss gradients do not reach the dependency scoring projections.

## Reproducing the repeated evaluation

See the [reproduction guide](reproduce/README.md) for dataset verification, preprocessing, model and baseline settings, training, frozen evaluation, and result aggregation. The guide records the provenance of the reconstructed Version C protocol.

## License

Released under the [MIT License](LICENSE).
