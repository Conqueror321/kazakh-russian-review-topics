"""Main model: a pretrained multilingual DistilBERT with a new classification head."""

from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging

logging.set_verbosity_error()  # hide the notice that the new head is not trained yet
logging.disable_progress_bar()

MODEL_NAME = "distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"  # fixed version of the weights
MAX_TOKENS = 128


class SubwordTokenizer:
    """Splits rare words into known pieces, so there are almost no unknown words."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)

    def __call__(self, texts):
        batch = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        )
        return batch["input_ids"], batch["attention_mask"]


class DistilBertClassifier(nn.Module):
    def __init__(self, num_classes, freeze=False):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, revision=REVISION, num_labels=num_classes
        )
        if freeze:  # train only the new head, keep the pretrained layers as they are
            for parameter in self.model.distilbert.parameters():
                parameter.requires_grad = False

    def forward(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask).logits  # (batch, classes)
