import argparse
import yaml
import numpy as np
import torch

from src.config import FLConfig, default_attack_params
from src.utils.seed import set_seed
from src.data.datasets import get_dataset, make_client_loaders, make_test_loader
from src.models.mnist_cnn import MNISTCNN
from src.models.cifar_cnn import CIFARCNN
from src.fl.client import Client
from src.fl.server import Server

def build_model(cfg: FLConfig):
    ds = cfg.dataset.lower()
    if cfg.model == "auto":
        if ds in ["mnist", "emnist"]:
            return MNISTCNN(cfg.num_classes)
        return CIFARCNN(cfg.num_classes)
    if cfg.model == "mnist_cnn":
        return MNISTCNN(cfg.num_classes)
    if cfg.model == "cifar_cnn":
        return CIFARCNN(cfg.num_classes)
    raise ValueError(f"Unknown model: {cfg.model}")

def load_cfg(path: str) -> FLConfig:
    with open(path, "r") as f:
        d = yaml.safe_load(f)
    cfg = FLConfig(**d)
    if cfg.attack_params is None:
        cfg.attack_params = default_attack_params()
    if cfg.attack_pool is None:
        cfg.attack_pool = []
    return cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    train_ds, test_ds, num_classes, _ = get_dataset(cfg.dataset)
    cfg.num_classes = num_classes

    client_loaders = make_client_loaders(
        train_ds, cfg.num_clients, cfg.batch_size,
        partition=cfg.partition, alpha=cfg.dirichlet_alpha, seed=cfg.seed
    )
    test_loader = make_test_loader(test_ds, batch_size=cfg.batch_size)

    model = build_model(cfg).to(cfg.device)

    clients = [Client(cid=i, loader=client_loaders[i], num_classes=cfg.num_classes, device=cfg.device)
               for i in range(cfg.num_clients)]

    server = Server(model=model, clients=clients, test_loader=test_loader, cfg=cfg, rng=rng)
    server.run()

if __name__ == "__main__":
    main()
