"""Chronological 6:2:2 splits, training-only normalization, and real time features."""

import warnings

import numpy as np
import pandas as pd
import torch

from lib.add_window import WindowDataset
from lib.load_dataset import configure_dataset_args, load_st_dataset
from lib.normalization import StandardScaler


def _make_time_features(length, num_nodes, steps_per_day, timestamps=None, start_time=None):
    if timestamps is None and start_time:
        timestamps = pd.date_range(start=start_time, periods=length, freq=pd.Timedelta(days=1) / steps_per_day)
    if timestamps is not None:
        if len(timestamps) != length or not timestamps.is_monotonic_increasing or timestamps.hasnans:
            raise ValueError("Timestamps must match the data, be finite, and not run backwards")
        if timestamps.has_duplicates:
            warnings.warn("Repeated dataset timestamps are retained in their original row order; no rows were dropped.")
        seconds = timestamps.hour * 3600 + timestamps.minute * 60 + timestamps.second
        time_in_day = np.asarray(seconds / 86400, dtype=np.float32)
        day_in_week = np.asarray(timestamps.dayofweek, dtype=np.float32)
    else:
        warnings.warn("No timestamps/start_time: calendar features use a relative Monday-midnight origin.")
        time_in_day = (np.arange(length) % steps_per_day / steps_per_day).astype(np.float32)
        day_in_week = ((np.arange(length) // steps_per_day) % 7).astype(np.float32)
    features = np.stack((time_in_day, day_in_week), axis=-1)
    return np.broadcast_to(features[:, None], (length, num_nodes, 2))


def get_dataloader_stamp(args, normalizer="std", single=False):
    if normalizer != "std" or single:
        raise ValueError("The paper protocol uses z-score and all forecast steps")
    configure_dataset_args(args)
    if not (0 < args.val_ratio < 1 and 0 < args.test_ratio < 1 and args.val_ratio + args.test_ratio < 1):
        raise ValueError("Require positive val/test fractions with sum < 1")
    raw = load_st_dataset(args)
    length, nodes, _ = raw.shape
    timestamps = getattr(args, "timestamps", None)
    if timestamps is not None:
        intervals = np.diff(timestamps.asi8)
        expected = int(pd.Timedelta(days=1).value / args.steps_per_day)
        args.timestamp_metadata = dict(duplicate_rows=int(timestamps.duplicated().sum()),
                                       nonstandard_intervals=int((intervals != expected).sum()),
                                       first=str(timestamps[0]), last=str(timestamps[-1]))
    # Floor validation/test sizes and assign the remainder to training.
    train_end = length - int(length * args.val_ratio) - int(length * args.test_ratio)
    val_end = length - int(length * args.test_ratio)
    axes = (0, 2) if args.column_wise else None
    training = raw[:train_end]
    scaler = StandardScaler(training.mean(axis=axes), training.std(axis=axes))
    normalized = scaler.transform(raw)
    stamps = _make_time_features(
        length, nodes, args.steps_per_day, timestamps, getattr(args, "start_time", None)
    )
    data = np.concatenate((normalized, stamps), axis=-1)
    datasets = [
        WindowDataset(data[:train_end], args.lag, args.horizon, 0),
        WindowDataset(data[train_end:val_end], args.lag, args.horizon, train_end),
        WindowDataset(data[val_end:], args.lag, args.horizon, val_end),
    ]
    loaders = [torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=index == 0, drop_last=False,
        num_workers=0,
    ) for index, dataset in enumerate(datasets)]
    args.split_boundaries = [0, train_end, val_end, length]
    args.time_origin = "dataset_timestamps" if getattr(args, "timestamps", None) is not None else (getattr(args, "start_time", None) or "relative_Monday_00:00")
    return *loaders, scaler
