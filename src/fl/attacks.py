import numpy as np
import torch
from typing import Dict, Any, Tuple
from src.utils.torchops import scale_state_dict

def pick_attack(attack_pool, rng: np.random.Generator):
    if not attack_pool:
        return None
    return rng.choice(attack_pool).item() if hasattr(rng.choice(attack_pool), "item") else rng.choice(attack_pool)

@torch.no_grad()
def apply_update_attack(delta_sd: Dict[str, torch.Tensor], attack: str, params: Dict[str, Any], rng) -> Dict[str, torch.Tensor]:
    if attack == "scaling":
        s = rng.uniform(params["min"], params["max"])
        return scale_state_dict(delta_sd, float(s))
    if attack == "signflip":
        s = rng.uniform(params["min"], params["max"])
        return scale_state_dict(delta_sd, float(-s))
    return delta_sd  # label_flip/backdoor happen at data/training time

def maybe_label_flip(y: torch.Tensor, num_classes: int, prob: float, rng) -> torch.Tensor:
    if prob <= 0:
        return y
    # flip all labels with probability prob
    if rng.random() < prob:
        # simple mapping: y -> (y+1) % C
        return (y + 1) % num_classes
    return y

def add_backdoor_trigger(x: torch.Tensor, trigger: str, value: float = 1.0) -> torch.Tensor:
    # x: (B,C,H,W)
    x2 = x.clone()
    if trigger == "corner_pixel":
        x2[..., -1, -1] = value
    elif trigger == "square":
        x2[..., -4:, -4:] = value
    else:
        x2[..., -1, -1] = value
    return x2
