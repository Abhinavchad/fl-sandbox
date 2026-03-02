import os
import pandas as pd
import matplotlib.pyplot as plt

# Update these if your paths differ
RUNS = {
    "Mean (attacks)": r"runs/mnist_mean_attacks/history.csv",
    "Krum": r"runs/mnist_krum_attacks/history.csv",
    "Multi-Krum": r"runs/mnist_multi_krum_attacks/history.csv",
    "Trimmed Mean": r"runs/mnist_trimmed_mean_attacks/history.csv",
    "Secure Aggregation": r"runs/mnist_secure_agg_attacks/history.csv",
}

def main():
    plt.figure(figsize=(10, 6))

    for label, path in RUNS.items():
        if not os.path.exists(path):
            print(f"[WARN] Missing file: {path} (skipping)")
            continue

        df = pd.read_csv(path)
        if "round" not in df.columns or "acc" not in df.columns:
            print(f"[WARN] {path} missing required columns (round, acc). Found: {list(df.columns)}")
            continue

        plt.plot(df["round"], df["acc"], marker="o", linewidth=2, label=label)

    plt.xlabel("Round")
    plt.ylabel("Test Accuracy")
    plt.title("MNIST: Accuracy vs Round (All Aggregators, Under Attacks)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = r"runs/compare_accuracy.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved plot to: {out_path}")

    plt.show()

if __name__ == "__main__":
    main()
