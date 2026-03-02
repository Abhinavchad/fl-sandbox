import numpy as np
from typing import List, Dict

def iid_partition(n_samples: int, num_clients: int, seed: int = 0) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n_samples)
    rng.shuffle(idx)
    return np.array_split(idx, num_clients)

def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int = 0) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    n_classes = int(labels.max() + 1)
    idx_by_class = [np.where(labels == c)[0] for c in range(n_classes)]
    for c in range(n_classes):
        rng.shuffle(idx_by_class[c])

    client_indices = [[] for _ in range(num_clients)]
    for c in range(n_classes):
        proportions = rng.dirichlet([alpha] * num_clients)
        splits = (proportions * len(idx_by_class[c])).astype(int)
        # fix rounding
        while splits.sum() < len(idx_by_class[c]):
            splits[rng.integers(0, num_clients)] += 1
        while splits.sum() > len(idx_by_class[c]):
            j = rng.integers(0, num_clients)
            if splits[j] > 0:
                splits[j] -= 1

        start = 0
        for j in range(num_clients):
            take = splits[j]
            if take > 0:
                client_indices[j].extend(idx_by_class[c][start:start+take].tolist())
            start += take

    return [np.array(ci, dtype=np.int64) for ci in client_indices]
