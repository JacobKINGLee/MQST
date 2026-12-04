"""Training-only z-score statistics; node dimension is always the penultimate axis."""

import numpy as np
import torch


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.std = np.where(self.std == 0, 1, self.std)

    def _statistics(self, data):
        shape = (1,) * (data.ndim - 2) + (-1, 1) if self.mean.size > 1 else ()
        mean, std = self.mean.reshape(shape), self.std.reshape(shape)
        if isinstance(data, torch.Tensor):
            mean = torch.as_tensor(mean, device=data.device, dtype=data.dtype)
            std = torch.as_tensor(std, device=data.device, dtype=data.dtype)
        return mean, std

    def transform(self, data):
        mean, std = self._statistics(data)
        return (data - mean) / std

    def inverse_transform(self, data):
        mean, std = self._statistics(data)
        return data * std + mean
