import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from src.utils.torchops import state_dict_to_vector, vector_to_state_dict

def mean_aggregate(deltas: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = deltas[0].keys()
    out = {k: torch.zeros_like(deltas[0][k]) for k in keys}
    for d in deltas:
        for k in keys:
            out[k] += d[k]
    for k in keys:
        out[k] /= len(deltas)
    return out

def pairwise_distances(mat: torch.Tensor) -> torch.Tensor:
    # mat: (n, d)
    # returns (n, n) squared euclidean
    norms = (mat**2).sum(dim=1, keepdim=True)
    d2 = norms + norms.t() - 2 * (mat @ mat.t())
    d2 = torch.clamp(d2, min=0.0)
    return d2

def krum(mat: torch.Tensor, f: int) -> Tuple[int, torch.Tensor]:
    """
    Krum selects the update with minimal sum of distances to closest (n-f-2) others.
    """
    n = mat.shape[0]
    d2 = pairwise_distances(mat)
    scores = []
    m = max(1, n - f - 2)
    for i in range(n):
        vals, _ = torch.sort(d2[i])
        # vals[0] is 0 (self); take next m
        score = vals[1:1+m].sum()
        scores.append(score)
    scores = torch.stack(scores)
    idx = int(torch.argmin(scores).item())
    return idx, scores

def multi_krum(mat: torch.Tensor, f: int, m_select: int) -> Tuple[List[int], torch.Tensor]:
    n = mat.shape[0]
    d2 = pairwise_distances(mat)
    scores = []
    m = max(1, n - f - 2)
    for i in range(n):
        vals, _ = torch.sort(d2[i])
        score = vals[1:1+m].sum()
        scores.append(score)
    scores = torch.stack(scores)
    order = torch.argsort(scores)
    selected = [int(i.item()) for i in order[:m_select]]
    return selected, scores

def trimmed_mean(mat: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Coordinate-wise trimmed mean. Trims beta fraction on each side.
    """
    n, d = mat.shape
    k = int(beta * n)
    # sort per coordinate
    sorted_vals, _ = torch.sort(mat, dim=0)
    trimmed = sorted_vals[k:n-k] if (n - 2*k) > 0 else sorted_vals
    return trimmed.mean(dim=0)

def secure_agg_sum_vectors(vectors: List[torch.Tensor], rng: np.random.Generator) -> torch.Tensor:
    """
    Privacy simulation: add masks that sum to zero.
    """
    n = len(vectors)
    d = vectors[0].numel()
    masks = []
    for _ in range(n - 1):
        m = torch.from_numpy(rng.normal(0, 1.0, size=(d,)).astype(np.float32)).to(vectors[0].device)
        masks.append(m)
    last = -torch.stack(masks).sum(dim=0) if masks else torch.zeros(d, device=vectors[0].device)
    masks.append(last)
    masked = [v + m for v, m in zip(vectors, masks)]
    summed = torch.stack(masked).sum(dim=0)  # masks cancel
    return summed

def aggregate(agg_name: str,
              deltas: List[Dict[str, torch.Tensor]],
              assumed_f: int,
              multi_krum_m: Optional[int],
              trimmed_beta: float,
              rng: np.random.Generator):
    like = deltas[0]
    vecs = torch.stack([state_dict_to_vector(d) for d in deltas], dim=0)  # (n,d)

    info = {}
    if agg_name == "mean":
        out_sd = mean_aggregate(deltas)
        center = state_dict_to_vector(out_sd)
        info.update({"selected": None, "center_vec": center})
        return out_sd, info

    if agg_name == "krum":
        idx, scores = krum(vecs, assumed_f)
        out_vec = vecs[idx]
        out_sd = vector_to_state_dict(out_vec, like)
        info.update({"selected": [idx], "scores": scores.detach().cpu(), "center_vec": out_vec.detach()})
        return out_sd, info

    if agg_name == "multi_krum":
        n = vecs.shape[0]
        m_select = multi_krum_m if multi_krum_m is not None else max(1, n - assumed_f)
        selected, scores = multi_krum(vecs, assumed_f, m_select)
        out_vec = vecs[selected].mean(dim=0)
        out_sd = vector_to_state_dict(out_vec, like)
        info.update({"selected": selected, "scores": scores.detach().cpu(), "center_vec": out_vec.detach()})
        return out_sd, info

    if agg_name == "trimmed_mean":
        out_vec = trimmed_mean(vecs, trimmed_beta)
        out_sd = vector_to_state_dict(out_vec, like)
        info.update({"selected": None, "center_vec": out_vec.detach()})
        return out_sd, info

    if agg_name == "secure_agg":
        # Server sees only SUM (masked), then divides by n for mean.
        summed = secure_agg_sum_vectors([v for v in vecs], rng=rng)
        out_vec = summed / vecs.shape[0]
        out_sd = vector_to_state_dict(out_vec, like)
        info.update({"selected": None, "center_vec": out_vec.detach()})
        return out_sd, info

    raise ValueError(f"Unknown aggregator: {agg_name}")
