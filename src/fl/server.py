import os
import numpy as np
import torch
from torch import nn
from typing import List, Dict, Any
import csv


from src.fl.aggregators import aggregate
from src.fl.attacks import pick_attack, apply_update_attack
from src.fl.detector import predict_malicious
from src.utils.torchops import add_state_dict
from src.utils.metrics import evaluate_classifier, detection_metrics

class Server:
    def __init__(self, model: nn.Module, clients: List, test_loader, cfg, rng: np.random.Generator):
        self.model = model
        self.clients = clients
        self.test_loader = test_loader
        self.cfg = cfg
        self.rng = rng

        self.malicious_ids = set()
        self._init_malicious_set()

    def _init_malicious_set(self):
        m = int(round(self.cfg.malicious_frac * self.cfg.num_clients))
        all_ids = np.arange(self.cfg.num_clients)
        self.rng.shuffle(all_ids)
        self.malicious_ids = set(map(int, all_ids[:m]))

    def run(self):
        os.makedirs(self.cfg.out_dir, exist_ok=True)

        history = []
        for r in range(1, self.cfg.rounds + 1):
            # sample clients
            chosen = self.rng.choice(self.cfg.num_clients, size=self.cfg.clients_per_round, replace=False)
            chosen = [int(x) for x in chosen]

            deltas = []
            true_labels = []  # 1 malicious, 0 benign (for THIS ROUND)
            chosen_ids = []

            for cid in chosen:
                client = self.clients[cid]
                is_mal = cid in self.malicious_ids

                attack = None
                if is_mal:
                    attack = pick_attack(self.cfg.attack_pool, self.rng)

                per_attack_params = {}
                if is_mal and attack is not None:
                    per_attack_params = (self.cfg.attack_params or {}).get(attack, {})

                delta, _ = client.local_train(
                    global_model=self.model,
                    epochs=self.cfg.local_epochs,
                    lr=self.cfg.lr,
                    weight_decay=self.cfg.weight_decay,
                    malicious=is_mal,
                    attack=attack,
                    attack_params=per_attack_params,   # ✅ pass only params for the chosen attack
                    rng=self.rng,
                    backdoor_target=self.cfg.backdoor_target,
                    backdoor_trigger=self.cfg.backdoor_trigger,
                )


                # update-time attacks
                if is_mal and attack in ["scaling", "signflip"]:
                    delta = apply_update_attack(delta, attack, self.cfg.attack_params[attack], self.rng)

                deltas.append(delta)
                true_labels.append(1 if is_mal else 0)
                chosen_ids.append(cid)

            # aggregate
            agg_sd, agg_info = aggregate(
                agg_name=self.cfg.aggregator,
                deltas=deltas,
                assumed_f=self.cfg.assumed_malicious,
                multi_krum_m=self.cfg.multi_krum_m,
                trimmed_beta=self.cfg.trimmed_mean_beta,
                rng=self.rng,
            )

            # detection (simple distance-to-center; you can replace with your MGDetector later)
            pred_labels = predict_malicious(
                deltas=deltas,
                agg_info=agg_info,
                f=self.cfg.assumed_malicious,
                mode=self.cfg.detection_mode
            )

            det = detection_metrics(np.array(true_labels), pred_labels)

            # apply global update: w <- w + agg_delta
            self.model.load_state_dict(add_state_dict(self.model.state_dict(), agg_sd, alpha=1.0))

            # evaluate global
            ev = evaluate_classifier(self.model, self.test_loader, self.cfg.device)

            row = {"round": r, **ev, **det,
                   "chosen": chosen_ids,
                   "true_mal_in_round": int(np.sum(true_labels)),
                   "pred_mal_in_round": int(np.sum(pred_labels))}
            history.append(row)

            print(f"[Round {r:03d}] acc={ev['acc']:.4f} f1={ev['f1_macro']:.4f} | "
                  f"detF1={det['det_f1']:.4f} (P={det['det_precision']:.3f}, R={det['det_recall']:.3f})")
        csv_path = os.path.join(self.cfg.out_dir, "history.csv")
        keys = list(history[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history)
        print(f"Saved: {csv_path}")

        return history
