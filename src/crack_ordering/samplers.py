import numpy as np
import torch
from torch.utils.data import Sampler

REGIMES = {
    "random_full": {"balanced": False, "mode": "random", "decay": True},
    "surface_wpd": {"balanced": False, "mode": "surface", "order": ("W", "P", "D"), "decay": True},
    "surface_dpw": {"balanced": False, "mode": "surface", "order": ("D", "P", "W"), "decay": True},
    "class_u_to_c": {"balanced": False, "mode": "class", "order": (1, 0), "decay": True},
    "class_c_to_u": {"balanced": False, "mode": "class", "order": (0, 1), "decay": True},
    "balanced_random": {"balanced": True, "mode": "random", "decay": True},
    "balanced_c_to_u": {"balanced": True, "mode": "class", "order": (0, 1), "decay": True},
    "balanced_u_to_c": {"balanced": True, "mode": "class", "order": (1, 0), "decay": True},
    "balanced_c_to_u_no_decay": {"balanced": True, "mode": "class", "order": (0, 1), "decay": False},
}


def _perm(indices, generator):
    if len(indices) <= 1:
        return list(indices)
    p = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[i] for i in p]


def build_epoch_order(df, regime_name, seed, epoch):
    if regime_name not in REGIMES:
        raise ValueError(f"Unknown regime: {regime_name}")
    spec = REGIMES[regime_name]
    g = torch.Generator()
    g.manual_seed(int(seed) * 100003 + int(epoch))

    mode = spec["mode"]
    if mode == "random":
        return _perm(list(range(len(df))), g)

    if mode == "class":
        labels = df["label"].to_numpy()
        out = []
        for cls in spec["order"]:
            idx = np.flatnonzero(labels == cls).tolist()
            out.extend(_perm(idx, g))
        return out

    if mode == "surface":
        surfaces = df["surface"].to_numpy()
        out = []
        for surf in spec["order"]:
            idx = np.flatnonzero(surfaces == surf).tolist()
            out.extend(_perm(idx, g))
        return out

    raise ValueError(f"Unsupported mode: {mode}")


class ExplicitOrderSampler(Sampler):
    def __init__(self, df, regime_name, seed):
        self.df = df.reset_index(drop=True)
        self.regime_name = regime_name
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(build_epoch_order(self.df, self.regime_name, self.seed, self.epoch))

    def __len__(self):
        return len(self.df)
