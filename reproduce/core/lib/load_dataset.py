"""Paper datasets and defaults; explicit command-line values take precedence."""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd


DATASET_REGISTRY = {
    "PEMS03": dict(paths=["data/PEMS03/pems03.npz"], wave="db1", steps_per_day=288, K=20, feature_index=0),
    "PEMS04": dict(paths=["data/PEMS04/pems04.npz"], wave="db1", steps_per_day=288, K=20, feature_index=0),
    "PEMS07": dict(paths=["data/PEMS07/pems07.npz"], wave="db1", steps_per_day=288, K=20, feature_index=0),
    "PEMS08": dict(paths=["data/PEMS08/pems08.npz"], wave="sym2", steps_per_day=288, K=20, feature_index=0),
    "wave_DongHai": dict(paths=["data/ocean/wave_DongHai.npz"], wave="sym2", steps_per_day=4, K=10, feature_index=0),
    "wave_NanHai": dict(paths=["data/ocean/wave_NanHai.npz"], wave="coif1", steps_per_day=4, K=10, feature_index=0),
    "weather": dict(paths=["data/weather/weather.csv", "data/weather.csv"], steps_per_day=144),
    "electricity": dict(paths=["data/electricity/electricity.csv", "data/electricity.csv"], steps_per_day=24),
    "solar": dict(paths=["data/solar/solar_AL.txt", "data/solar/solar.csv", "data/solar/solar.npy", "data/solar.npy"], steps_per_day=144),
}
for _name, _period in (("ETTh1", 24), ("ETTh2", 24), ("ETTm1", 96), ("ETTm2", 96)):
    DATASET_REGISTRY[_name] = dict(
        paths=[f"data/ETT/{_name}.csv", f"data/{_name}/{_name}.csv", f"data/{_name}.csv"],
        steps_per_day=_period,
    )


def get_dataset_config(dataset):
    config = dict(wave="db1", K=20, steps_per_day=288, feature_index=None)
    config.update(DATASET_REGISTRY.get(dataset, dict(paths=[f"data/{dataset}/{dataset}.csv", f"data/{dataset}.csv"])))
    return config


def configure_dataset_args(args):
    config = get_dataset_config(args.data)
    if not getattr(args, "data_path", None):
        args.data_path = next((p for p in config["paths"] if os.path.exists(p)), config["paths"][0])
    for key in ("wave", "steps_per_day", "K"):
        if getattr(args, key, None) is None:
            setattr(args, key, config[key])
    if args.steps_per_day < 1 or args.K < 1:
        raise ValueError("steps_per_day and K must be positive")
    return args


def _load_table_data(path, args):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npy":
        return np.load(path, allow_pickle=False)
    if extension == ".npz":
        with np.load(path, allow_pickle=False) as loaded:
            return loaded["data"] if "data" in loaded else loaded[loaded.files[0]]
    frame = pd.read_csv(path, header=None if extension == ".txt" else "infer")
    for name in ("date", "datetime", "timestamp", "time"):
        if name in frame.columns:
            args.timestamps = pd.DatetimeIndex(pd.to_datetime(frame.pop(name), errors="raise"))
            break
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        raise ValueError("Dataset has no numeric feature columns")
    return numeric.to_numpy(dtype=np.float32)


def load_st_dataset(dataset_or_args):
    args = SimpleNamespace(data=dataset_or_args) if isinstance(dataset_or_args, str) else dataset_or_args
    configure_dataset_args(args)
    if not os.path.isfile(args.data_path):
        raise FileNotFoundError(f"Dataset not found: {args.data_path}. Supply --data_path.")
    data = np.asarray(_load_table_data(args.data_path, args), dtype=np.float32)
    index = get_dataset_config(args.data)["feature_index"]
    if data.ndim == 3 and index is not None:
        data = data[..., index:index + 1]
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim == 2:
        data = data[..., None]
    if data.ndim != 3 or data.shape[-1] != 1:
        raise ValueError("The scalar-target training CLI expects [time,node] or [time,node,1]")
    if not np.isfinite(data).all():
        raise ValueError("Input has NaN/inf. Supply an explicitly preprocessed finite dataset.")
    args.num_nodes = data.shape[1]
    return data
