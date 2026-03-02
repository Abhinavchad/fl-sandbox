# FL Sandbox: Robust Federated Learning with Attacks & Detection

A lightweight federated learning sandbox for benchmarking:

-   Robust aggregators (Mean, Krum, Multi-Krum, Trimmed Mean, Secure
    Aggregation)
-   Multiple adversarial attacks (scaling, sign-flip, label-flip,
    backdoor)
-   Simple malicious client detection (distance-based top-f)
-   MNIST / EMNIST / CIFAR10 / CIFAR100 support
-   CSV logging of training + detection metrics
-   Accuracy comparison plotting

This project is built for experimentation, research learning, and
benchmarking robust aggregation methods under adversarial conditions.

------------------------------------------------------------------------

# Project Structure

FL_SANDBOX/ │ ├── src/ │ ├── configs/ \# YAML experiment configs │ ├──
data/ \# Dataset loading + partitioning │ ├── fl/ \# Server, Client,
Aggregators, Attacks, Detector │ ├── models/ \# MNIST & CIFAR CNN models
│ ├── utils/ \# Metrics, seed, tensor utilities │ ├── config.py │ └──
main.py │ ├── tools/ │ └── plot_compare_acc.py │ ├── runs/ \#
(Generated) experiment outputs (ignored in git) ├── data/ \# (Generated)
dataset downloads (ignored in git) ├── requirements.txt └── README.md

------------------------------------------------------------------------

# Installation

## 1. Create Virtual Environment (Recommended)

Windows: python -m venv .venv .venv`\Scripts`{=tex}`\activate`{=tex}

Linux / macOS: python -m venv .venv source .venv/bin/activate

------------------------------------------------------------------------

## 2. Install Dependencies

pip install -r requirements.txt

If you need GPU support, install the correct CUDA version from:
https://pytorch.org/get-started/locally/

------------------------------------------------------------------------

# Running Experiments

Run commands from the project root directory.

## MNIST (Clean Mean, No Attacks)

python src/main.py --config src/configs/mnist_mean.yaml

------------------------------------------------------------------------

## MNIST (With Attacks)

python src/main.py --config src/configs/mnist_mean_attacks.yaml python
src/main.py --config src/configs/mnist_krum_scaling.yaml python
src/main.py --config src/configs/mnist_multi_krum_attacks.yaml python
src/main.py --config src/configs/mnist_trimmed_mean_attacks.yaml python
src/main.py --config src/configs/mnist_secure_agg_attacks.yaml

------------------------------------------------------------------------

## CIFAR10 (10 Clients, 25% Malicious)

python src/main.py --config
src/configs/cifar10_mean_attacks_10c_25m.yaml python src/main.py
--config src/configs/cifar10_krum_attacks_10c_25m.yaml python
src/main.py --config src/configs/cifar10_multi_krum_attacks_10c_25m.yaml
python src/main.py --config
src/configs/cifar10_trimmed_mean_attacks_10c_25m.yaml python src/main.py
--config src/configs/cifar10_secure_agg_attacks_10c_25m.yaml

------------------------------------------------------------------------

## CIFAR10 (10 Clients, 35% Malicious)

python src/main.py --config
src/configs/cifar10_mean_attacks_10c_35m.yaml python src/main.py
--config src/configs/cifar10_krum_attacks_10c_35m.yaml python
src/main.py --config src/configs/cifar10_multi_krum_attacks_10c_35m.yaml
python src/main.py --config
src/configs/cifar10_trimmed_mean_attacks_10c_35m.yaml python src/main.py
--config src/configs/cifar10_secure_agg_attacks_10c_35m.yaml

------------------------------------------------------------------------

# Output

Each experiment generates:

runs/`<experiment_name>`{=html}/history.csv

The CSV file contains:

-   round
-   acc
-   f1_macro
-   det_precision
-   det_recall
-   det_f1
-   Number of true/predicted malicious clients per round

------------------------------------------------------------------------

# Plot Accuracy Comparison

After running multiple experiments, edit the paths inside:

tools/plot_compare_acc.py

Then run:

python tools/plot_compare_acc.py

This generates:

runs/compare_accuracy.png

------------------------------------------------------------------------

# Supported Aggregators

-   Mean
-   Krum
-   Multi-Krum
-   Trimmed Mean
-   Secure Aggregation (mask simulation)

------------------------------------------------------------------------

# Supported Attacks

-   Scaling attack
-   Sign-flip attack
-   Label-flip attack
-   Backdoor attack

------------------------------------------------------------------------

# Configuration

All experiments are controlled using YAML files in:

src/configs/

Key configuration fields:

-   aggregator
-   malicious_frac
-   assumed_malicious
-   attack_pool
-   rounds
-   num_clients
-   partition (iid or dirichlet)

To switch to CPU:

device: "cpu"

------------------------------------------------------------------------

# Notes

-   Datasets are automatically downloaded via torchvision.
-   runs/ and data/ are ignored in Git.
-   Secure aggregation simulates privacy masking.
-   Detection is distance-based (can be extended to graph-based
    methods).

------------------------------------------------------------------------

# License

You may add an MIT License if publishing publicly.

------------------------------------------------------------------------

# Author

Built for experimentation in robust federated learning and adversarial
resilience.
