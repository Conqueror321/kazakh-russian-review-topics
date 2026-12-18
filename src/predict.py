"""Load a trained model and predict topics for new reviews."""

import torch

from common import LABELS, get_device
from distilbert import DistilBertClassifier, SubwordTokenizer
from lstm import LSTMClassifier, WordTokenizer


def load_model(path, device=None):
    """Rebuild the model from a file saved by train.py."""
    device = device or get_device()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["model"] == "lstm":
        tokenizer = WordTokenizer([])
        tokenizer.vocab = checkpoint["vocab"]
        model = LSTMClassifier(len(tokenizer.vocab) + 2, len(LABELS))
    else:
        tokenizer, model = SubwordTokenizer(), DistilBertClassifier(len(LABELS))
    model.load_state_dict(checkpoint["weights"])
    return tokenizer, model.to(device).eval(), device


@torch.no_grad()
def predict(texts, tokenizer, model, device, batch_size=32):
    """Return a tensor (reviews, classes) with probabilities."""
    parts = []
    for start in range(0, len(texts), batch_size):
        ids, mask = tokenizer(texts[start:start + batch_size])
        parts.append(model(ids.to(device), mask.to(device)).softmax(dim=1).cpu())
    return torch.cat(parts)
