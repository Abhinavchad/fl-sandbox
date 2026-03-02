from dataclasses import dataclass
from typing import Optional, List, Dict, Any

@dataclass
class FLConfig:
    # Experiment
    seed: int = 123
    device: str = "cuda"   # or "cpu"
    out_dir: str = "runs"

    # Dataset / model
    dataset: str = "mnist"   # mnist | emnist | cifar10 | cifar100
    model: str = "auto"      # auto | mnist_cnn | cifar_cnn
    num_classes: int = 10

    # Federated setup
    num_clients: int = 20
    clients_per_round: int = 10
    rounds: int = 20
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.01
    weight_decay: float = 0.0

    # Data partition
    partition: str = "dirichlet"  # iid | dirichlet
    dirichlet_alpha: float = 0.5

    # Aggregation
    aggregator: str = "mean"  # mean | krum | multi_krum | trimmed_mean | secure_agg
    assumed_malicious: int = 0  # "f" used by krum/multi-krum/detection helper
    multi_krum_m: Optional[int] = None  # if None, choose automatically
    trimmed_mean_beta: float = 0.2      # trim fraction on each side

    # Attacks
    malicious_frac: float = 0.0
    attack_pool: List[str] = None  # e.g., ["scaling","signflip","label_flip","backdoor"]
    attack_params: Dict[str, Any] = None

    # Backdoor
    backdoor_target: int = 0
    backdoor_trigger: str = "corner_pixel"  # corner_pixel | square

    # Detection settings
    detection_mode: str = "distance_top_f"  # simple: pick top-f farthest from agg center

def default_attack_params():
    return {
        "scaling": {"min": 1.5, "max": 3.0},
        "signflip": {"min": 1.5, "max": 3.0},
        "label_flip": {"prob": 1.0},
        "backdoor": {"poison_frac": 0.3, "trigger_value": 1.0},
    }
