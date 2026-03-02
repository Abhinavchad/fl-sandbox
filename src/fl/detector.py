import torch
import numpy as np
from typing import List, Dict, Any
from src.utils.torchops import state_dict_to_vector

@torch.no_grad()
def predict_malicious(deltas: List[Dict[str, torch.Tensor]],
                      agg_info: Dict[str, Any],
                      f: int,
                      mode: str = "distance_top_f"):
    """
    Returns binary predictions per client in THIS ROUND (1=malicious,0=benign).
    Simple detector: compute distance from agg center, mark top-f as malicious.
    """
    n = len(deltas)
    if f <= 0:
        return np.zeros(n, dtype=np.int64)

    center = agg_info.get("center_vec", None)
    if center is None:
        # fallback: mean center
        mat = torch.stack([state_dict_to_vector(d) for d in deltas], dim=0)
        center = mat.mean(dim=0)

    mat = torch.stack([state_dict_to_vector(d) for d in deltas], dim=0)
    d2 = ((mat - center) ** 2).sum(dim=1)  # squared euclidean
    order = torch.argsort(d2, descending=True)
    pred = np.zeros(n, dtype=np.int64)
    for i in order[:f]:
        pred[int(i.item())] = 1
    return pred
