"""Train one model. Example: python src/train.py --model lstm --seed 1"""

import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from common import LABELS, check_test_is_pushed, class_weights, get_device, load_reviews, set_seed
from distilbert import DistilBertClassifier, SubwordTokenizer
from lstm import LSTMClassifier, WordTokenizer

# Starting values. Any change is chosen on validation data and logged.
SETTINGS = {
    "lstm": {"lr": 1e-3, "epochs": 30, "batch_size": 16},
    "distilbert": {"lr": 3e-5, "epochs": 8, "batch_size": 16},
    # Only the new head is trained here, so it needs a larger learning rate.
    "distilbert-frozen": {"lr": 1e-3, "epochs": 20, "batch_size": 16},
}


def build(name, train_texts):
    """Return the tokenizer and the untrained model."""
    if name == "lstm":
        tokenizer = WordTokenizer(train_texts)
        return tokenizer, LSTMClassifier(len(tokenizer.vocab) + 2, len(LABELS))
    return SubwordTokenizer(), DistilBertClassifier(len(LABELS), freeze=name == "distilbert-frozen")


def run_epoch(model, tokenizer, texts, targets, loss_fn, batch_size, device, optimizer=None):
    """One pass over the data. Updates the weights only if an optimizer is given."""
    training = optimizer is not None
    model.train(training)  # turns dropout on for training and off for validation
    order = torch.randperm(len(texts)) if training else torch.arange(len(texts))
    total_loss, predictions = 0.0, torch.empty(len(texts), dtype=torch.long)

    with torch.set_grad_enabled(training):
        for batch in order.split(batch_size):
            ids, mask = tokenizer([texts[i] for i in batch])
            logits = model(ids.to(device), mask.to(device))
            loss = loss_fn(logits, targets[batch].to(device))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(batch)
            predictions[batch] = logits.argmax(dim=1).cpu()
    return total_loss / len(texts), predictions


def train(args, run, out):
    device = args.device or get_device()
    train_df, train_y = load_reviews(f"{args.data}/train.csv")
    val_df, val_y = load_reviews(f"{args.data}/val.csv")
    train_texts, val_texts = train_df["text"].tolist(), val_df["text"].tolist()

    set_seed(args.seed)
    tokenizer, model = build(args.model, train_texts)
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_y).to(device))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    curves, best = [], {"f1": -1.0}
    for epoch in range(1, args.epochs + 1):
        common = (loss_fn, args.batch_size, device)
        train_loss, _ = run_epoch(model, tokenizer, train_texts, train_y, *common, optimizer)
        val_loss, predicted = run_epoch(model, tokenizer, val_texts, val_y, *common)
        f1 = f1_score(val_y, predicted, average="macro")
        curves.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1": f1})
        print(f"epoch {epoch:2d}  train {train_loss:.3f}  val {val_loss:.3f}  macro-F1 {f1:.3f}")
        if f1 > best["f1"]:  # keep the epoch with the best validation macro-F1
            best = {"f1": f1, "epoch": epoch, "predicted": predicted}
            best["weights"] = copy.deepcopy(model.state_dict())

    for folder in ("models", "curves", "val_predictions"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    checkpoint = {"model": args.model, "weights": best["weights"]}
    if args.model == "lstm":
        checkpoint["vocab"] = tokenizer.vocab
    torch.save(checkpoint, out / "models" / f"{run}.pt")
    pd.DataFrame(curves).to_csv(out / "curves" / f"{run}.csv", index=False)
    val_df["predicted"] = [LABELS[i] for i in best["predicted"]]
    val_df.to_csv(out / "val_predictions" / f"{run}.csv", index=False)
    return {
        "train_size": len(train_df),
        "trainable_weights": sum(p.numel() for p in trainable),
        "best_epoch": best["epoch"],
        "val_macro_f1": round(best["f1"], 4),
        "val_accuracy": round(accuracy_score(val_y, best["predicted"]), 4),
        "device": device,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=SETTINGS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    for name, value in SETTINGS[args.model].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.data == "data/train":
        check_test_is_pushed()

    out, start = Path(args.out), time.time()
    run = f"{args.model}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    row = {"run": run, "model": args.model, "seed": args.seed, "lr": args.lr,
           "epochs": args.epochs, "batch_size": args.batch_size, "torch": torch.__version__}
    try:
        row.update(train(args, run, out), status="ok")
    except BaseException as error:  # failed and interrupted runs are logged too
        row["status"] = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        row["seconds"] = round(time.time() - start)
        out.mkdir(parents=True, exist_ok=True)
        log = out / "experiments.csv"
        old = pd.read_csv(log) if log.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])]).to_csv(log, index=False)
    print(f"Best epoch {row['best_epoch']}, validation macro-F1 {row['val_macro_f1']}, run {run}")


if __name__ == "__main__":
    main()
