import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Tuple

from src.utils.torchops import sub_state_dict
from src.fl.attacks import maybe_label_flip, add_backdoor_trigger

class Client:
    def __init__(self, cid: int, loader: DataLoader, num_classes: int, device: str):
        self.cid = cid
        self.loader = loader
        self.num_classes = num_classes
        self.device = device

    def local_train(self,
                    global_model: nn.Module,
                    epochs: int,
                    lr: float,
                    weight_decay: float,
                    malicious: bool,
                    attack: Optional[str],
                    attack_params: Dict[str, Any],
                    rng: np.random.Generator,
                    backdoor_target: int,
                    backdoor_trigger: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        loss_fn = nn.CrossEntropyLoss()

        for _ in range(epochs):
            for x, y in self.loader:
                x = x.to(self.device)
                y = y.to(self.device)

                # data-time attacks
                if malicious and attack == "label_flip":
                    y = maybe_label_flip(y, self.num_classes, float(attack_params.get("prob", 1.0)), rng)

                if malicious and attack == "backdoor":
                    poison_frac = float(attack_params.get("poison_frac", 0.3))
                    trigger_value = float(attack_params.get("trigger_value", 1.0))

                    # poison subset of batch
                    mask = torch.rand(x.size(0), device=self.device) < poison_frac
                    if mask.any():
                        x[mask] = add_backdoor_trigger(x[mask], backdoor_trigger, trigger_value)
                        y[mask] = backdoor_target

                opt.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()

        # delta = local - global
        delta = sub_state_dict(model.state_dict(), global_model.state_dict())
        stats = {"loss": float(loss.detach().cpu().item())}
        return delta, stats
