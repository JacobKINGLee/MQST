# MQST-Net

**MQST-Net: A Multi-Scale Four-Quadrant Spatio-Temporal Factorization Network for Multivariate Time Series Forecasting**

MQST-Net separates multivariate time series into low- and high-frequency components, propagates each component through input-dependent local and global graphs, and fuses the four resulting branches with attention.

- **[Model implementation](#model-implementation)** provides the PyTorch model, its input interface, and a runnable synthetic example.
- **[Experimental reproduction](#experimental-reproduction)** provides preprocessing, baseline configurations, and training and evaluation scripts.

## Model implementation

### Synthetic example

From the repository root, install the dependencies and run the example.

```bash
python -m pip install -r requirements.txt
python example_synthetic.py
```


### Usage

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

## Experimental reproduction

The [MQST-Net v1.0.1 release](https://github.com/JacobKINGLee/MQST/releases/tag/v1.0.1) provides the code and configurations for the five-seed experiments. Long-term tasks standardize each variable using its training mean and standard deviation. Traffic and wave-height tasks use one shared pair of training statistics per dataset.

The [reproduction guide](reproduce/README.md) covers dataset verification, [normalization and evaluation](reproduce/README.md#normalization-and-evaluation), model and baseline settings, random seeds, early stopping, training, checkpoint selection, and result aggregation.

## License

Released under the [MIT License](LICENSE).
