"""Lazy windows, with no history or targets crossing split boundaries."""

import torch


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, data, history, horizon, start_offset=0):
        self.data = torch.as_tensor(data, dtype=torch.float32)
        self.history, self.horizon, self.start_offset = history, horizon, start_offset
        self.samples = len(data) - history - horizon + 1
        if self.samples < 1:
            raise ValueError("Each temporal split must contain at least history+horizon rows")

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        if not 0 <= index < self.samples:
            raise IndexError(index)
        boundary = index + self.history
        return self.data[index:boundary], self.data[boundary:boundary + self.horizon]
