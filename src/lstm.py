"""Baseline: a bidirectional LSTM trained from scratch."""

import re
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

PAD, UNK = 0, 1  # numbers for padding and for words that are not in the vocabulary


def split_words(text):
    """Lowercase words; every punctuation mark is a separate token."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


class WordTokenizer:
    """Turns words into numbers. The vocabulary comes from training texts only."""

    def __init__(self, train_texts, min_count=2):
        counts = Counter(word for text in train_texts for word in split_words(text))
        words = sorted(word for word, count in counts.items() if count >= min_count)
        self.vocab = {word: number for number, word in enumerate(words, start=2)}

    def __call__(self, texts):
        rows = [[self.vocab.get(w, UNK) for w in split_words(t)] or [UNK] for t in texts]
        ids = pad_sequence([torch.tensor(r) for r in rows], batch_first=True, padding_value=PAD)
        return ids, (ids != PAD).long()


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding=128, hidden=128, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden, num_classes)

    def forward(self, ids, mask):
        vectors = self.dropout(self.embedding(ids))  # (batch, words, embedding)
        # Packing makes the LSTM stop at the last real word instead of reading padding.
        lengths = mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(vectors, lengths, batch_first=True, enforce_sorted=False)
        _, (last_hidden, _) = self.lstm(packed)  # (2 directions, batch, hidden)
        review = torch.cat([last_hidden[0], last_hidden[1]], dim=1)  # (batch, 2 * hidden)
        return self.output(self.dropout(review))  # (batch, classes), no softmax
