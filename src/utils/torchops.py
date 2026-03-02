import torch
from typing import Dict

@torch.no_grad()
def state_dict_to_vector(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    flat = []
    for k in sd.keys():
        flat.append(sd[k].detach().reshape(-1))
    return torch.cat(flat, dim=0)

@torch.no_grad()
def vector_to_state_dict(vec: torch.Tensor, like_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    idx = 0
    for k, t in like_sd.items():
        n = t.numel()
        out[k] = vec[idx:idx+n].view_as(t).type_as(t)
        idx += n
    return out

@torch.no_grad()
def sub_state_dict(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: a[k] - b[k] for k in a.keys()}

@torch.no_grad()
def add_state_dict(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], alpha: float = 1.0) -> Dict[str, torch.Tensor]:
    return {k: a[k] + alpha * b[k] for k in a.keys()}

@torch.no_grad()
def scale_state_dict(a: Dict[str, torch.Tensor], s: float) -> Dict[str, torch.Tensor]:
    return {k: a[k] * s for k in a.keys()}
