import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

@torch.no_grad()
def evaluate_classifier(model, dataloader, device: str):
    model.eval()
    ys, yh = [], []
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        ys.append(y.cpu().numpy())
        yh.append(pred.cpu().numpy())
    ys = np.concatenate(ys)
    yh = np.concatenate(yh)
    acc = accuracy_score(ys, yh)
    f1m = f1_score(ys, yh, average="macro")
    return {"acc": float(acc), "f1_macro": float(f1m)}

def detection_metrics(y_true, y_pred):
    # y_true/y_pred: 0 benign, 1 malicious
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"det_precision": float(p), "det_recall": float(r), "det_f1": float(f1)}
