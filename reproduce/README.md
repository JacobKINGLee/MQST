# MQST-Net reproduction protocol

This guide documents the settings and commands for the five-seed evaluation.

## Environment and upstream baselines

Start in the `reproduce` directory and use Python 3.11. For an NVIDIA system with a driver compatible with CUDA 12.4, run `bash setup_linux.sh` to install the dependencies, check out the baselines, and run the small CPU checks. For a CPU check, use the commands below in an isolated environment.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python fetch_baselines.py
python preflight.py --smoke
python verify.py
```

The [baseline manifest](configs/sources.json) specifies the upstream versions for the repeated evaluation. [STIDGCN](https://github.com/Aoyu-Liu/STIDGCN) handles the short-term comparison. The five long-term baselines use [Time-Series-Library](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e). The installer checks out both repositories locally at the recorded commits. The training code records source hashes, input SHA-256, effective settings, and environment information for each run.

## Input files and preprocessing

Place the input files at the relative paths in the [data manifest](configs/data_manifest.json). The manifest records the audited files from the preparation package. Traffic benchmarks originate from [Caltrans PeMS](https://pems.dot.ca.gov/), and [STSGCN](https://github.com/Davidham3/STSGCN) provides acquisition references for the four benchmark subsets. The four ETT files are pinned to [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07). Use the [Time-Series-Library dataset instructions](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e#prepare-data) for the long-term benchmark collection. The manifest checks the exact files expected by this package.

The two wave-height inputs were derived from [ECMWF ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5). The preprocessing scripts take the prepared wave-height arrays identified in the data manifest as inputs.

The loader selects channel zero for traffic and wave-height inputs and all numeric series for the long-term tasks. It splits rows chronologically, reserving `floor(0.2L)` rows each for validation and test. History and forecast windows stay inside their respective segments. Available timestamps supply day and weekday indices. Files without timestamps use a relative Monday-midnight origin. The loader preserves the row order and reports duplicate timestamps and nonstandard intervals.

```bash
python configure_server.py --data-root /path/to/data --output-root results --device cuda:0
python preflight.py --data
python prepare_data.py --id M002
```

The preflight checks all 13 input hashes, shapes, and nonempty windows. `prepare_data.py` uses the training loader to report split boundaries, window counts, normalization, and clock metadata for one setting. Use `--report path.json` to save the metadata. Use `--device cpu` when configuring a CPU workstation.

## Normalization and evaluation

Version 1.0.1 corrects the scaling of the seven long-term datasets in the released code. Version 1.0.0 applied global scaling to all datasets. Use a fresh output directory for the corrected workflow. Checkpoints and statistics from different preprocessing protocols are incompatible.

- Traffic and wave height use one global mean and standard deviation per dataset, fitted across training times and nodes.
- ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Weather and Solar use per-variable z-scores. Each column uses its own training mean and population standard deviation. Validation and test reuse those statistics in the original column order. A zero standard deviation uses a divisor of one. Calendar features remain separate.
- The dataset manifest selects the mode with `column_wise`. The loader fits the statistics before creating windows. The preflight report, data preparation report and run records store a scalar for each short-term statistic and one value per variable for each long-term statistic.
- MQST-Net and STIDGCN optimize original-scale MAE. For standardized predictions and targets, multiply the absolute difference at each node by its training scale before averaging over samples, steps and nodes. The five long-term baselines optimize standardized MSE. Validation uses the corresponding training objective.
- Long-term test MSE and MAE use per-variable standardized values. Short-term test metrics use original units. Inverse transformation broadcasts the scale and offset along the node dimension. The evaluator exports per-origin losses on the task's reporting scale.

Run `python test_normalization.py` for CPU regression checks on generated data. For a real-data check, run `python prepare_data.py --id M011` with the configured inputs. ETTm1 should report seven means and seven scales. PeMSD4 (`M002`) should report one of each.

## Forecasting configurations

The [protocol](configs/protocol.json) holds common settings, and the [experiment manifest](configs/experiments.json) gives each dataset, horizon, variant, seed list, and override. The following table shows how the Full configuration varies by dataset. Native sampling defines the steps per day. Neighborhood capacity is capped at the node count.

| Datasets | History | Forecast steps | Capacity | Wavelet |
| --- | ---: | --- | ---: | --- |
| PeMSD3, PeMSD4, PeMSD7 | 12 | 12 | 20 | db1 |
| PeMSD8 | 12 | 12 | 20 | sym2 |
| East China Sea wave height | 12 | 1, 4, 8 | 10 | sym2 |
| South China Sea wave height | 12 | 1, 4, 8 | 10 | coif1 |
| ETTh1, ETTh2, ETTm1, ETTm2, Weather, Solar, Electricity | 96 | 96, 192, 336, 720 | 20 | db1 |

Full uses hidden width 32, four LGCA heads, dependency width 32, one recent step, one wavelet level with symmetric extension, diffusion order 2, event kernels 5 and 3, three trend residual layers, dropout 0.3, and mask constant `1e-12`. DEKND selects discrete indices and Boolean masks. The forecasting loss supplies no gradient to its dependency scoring projections.

| Model group | Adam objective | Initial LR | Micro-batch | Effective batch | Validation rule |
| --- | --- | ---: | ---: | ---: | --- |
| MQST-Net and STIDGCN | Original-scale MAE | `1e-3` | 2 | 64 | 200 epochs. Reduce LR by 0.3 after 25 plateaus. Early stopping disabled. |
| Five Time-Series-Library baselines | Standardized MSE | `1e-4` | 16 | 16 | Up to 100 epochs. Reduce LR by 0.5 after five plateaus and stop after ten. |

The five seeds are 2021, 2022, 2023, 2024, and 2025. Adam uses zero weight decay. Sample-weighted accumulation includes the final partial group. The lowest validation objective selects the checkpoint. The run sets FP32, disables TF32 and cuDNN benchmarking, and requests deterministic cuDNN behavior.

### Baseline adaptations and overrides

- STIDGCN uses hidden widths 48, 32, 48, and 128 on PeMSD3, PeMSD4, PeMSD7, and PeMSD8, respectively. Its width is 32 on both wave-height datasets. Dropout is 0.1. The wave-height adapter resizes the forecast head to the requested horizon.
- The five long-term configs share model width 512, feed-forward width 2048, eight heads, two encoder layers, one decoder layer, dropout 0.1, GELU, and a decoder label length of 48 wherever the implementation uses them. Crossformer overrides the widths to 256 and 512. TimesNet uses widths 32 and 32, selects five periods, and uses six convolution kernels. Autoformer uses a moving-average width of 25. The pinned FEDformer implementation selects up to 32 Fourier modes at random.
- Comparisons use the same chronological partitions, training-only normalization, and test origins. The Time-Series-Library adapter encodes sine and cosine of time of day and day of week, including known future time features where applicable. Future targets are zeroed in the decoder input. The baseline code receives the settings in the manifest through the adapter.

## Training and held-out evaluation

Commands print the requested runs by default. Add `--execute` to train or evaluate after data and baseline verification. The following example runs one of the configured seeds for PeMSD4 in a dedicated output directory. CPU execution can be slow at real dataset sizes.

```bash
python configure_server.py --data-root /path/to/data --output-root results/pems04-seed2021 --device cuda:0 --force
python run.py train --ids M002 --seeds 2021 --execute
python control.py freeze --ids M002 --seeds 2021
python run.py evaluate --ids M002 --seeds 2021 --execute
```

For the full configured forecasting sweep, set a fresh output directory. `launch.py` accepts `main`, `competitor`, `baseline`, `ablation`, and `direction` for training. Train all five seeds per setting before `python control.py freeze`. Then run `python launch.py evaluate --execute`, `python analyze.py collect`, and `python analyze.py stats`. Branch masks use the corresponding frozen Full checkpoint. Long-term significance uses the prespecified iTransformer comparison. Short-term significance compares MAE with STIDGCN. The statistical routine requires the complete five-seed paired files over all 38 comparisons.

Short-term tables use original-scale MAE, RMSE, and percentage MAPE. Long-term tables use standardized MSE and MAE. Metrics weight forecast origins, steps, and nodes equally. MAE, MSE, and RMSE include zero targets. MAPE excludes original-scale zero targets.

The package also includes the synthetic factor experiment (`synthetic.py`), its DWT-only control (`python dwt_only_control.py synthetic.py output.json`), frozen-checkpoint attention diagnostics (`diagnostics.py`), and a CUDA timing and memory benchmark (`efficiency.py`).

## Auditing run records

Run `python audit_run_records.py /path/to/runs --report audit.json` against an export containing per-run `config.json` and `selection.json` files. The audit reports missing or duplicate runs, differences in settings or input hashes, and absent source or checkpoint selection records.
