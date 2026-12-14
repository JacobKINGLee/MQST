"""Training-only z-score statistics; node dimension is always the penultimate axis."""

import numpy as np
import torch


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.std = np.where(self.std == 0, np.float32(1), self.std)

    @classmethod
    def fit(cls, training, column_wise):
        """Fit to [time, node, 1] training observations only."""
        if training.ndim != 3 or training.shape[-1] != 1 or not len(training):
            raise ValueError("Expected a nonempty scalar-target training split")
        axes = (0, 2) if column_wise else None
        return cls(training.mean(axis=axes), training.std(axis=axes, ddof=0))

    def metadata(self):
        """JSON numbers for global scaling and node-ordered arrays otherwise."""
        return dict(mode="per_variable" if self.mean.ndim else "global",
                    mean=self.mean.tolist(), std=self.std.tolist())

    def _statistics(self, data):
        if self.mean.ndim and (data.ndim < 2 or data.shape[-2] != self.mean.size):
            raise ValueError("Node dimension does not match the fitted variable scales")
        shape = (1,) * (data.ndim - 2) + (-1, 1) if self.mean.ndim else ()
        mean, std = self.mean.reshape(shape), self.std.reshape(shape)
        if isinstance(data, torch.Tensor):
            mean = torch.as_tensor(mean, device=data.device, dtype=data.dtype)
            std = torch.as_tensor(std, device=data.device, dtype=data.dtype)
        return mean, std

    def original_mae(self, prediction, target):
        """Rescale differences before reduction. The offset cancels."""
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target must have identical shapes")
        if not self.std.ndim:
            return (prediction - target).abs().mean() * float(self.std)
        _, scale = self._statistics(prediction)
        return ((prediction - target).abs() * scale).mean()

    def transform(self, data):
        mean, std = self._statistics(data)
        return (data - mean) / std

    def inverse_transform(self, data):
        mean, std = self._statistics(data)
        return data * std + mean
