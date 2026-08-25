"""
Model architectures for Text Classification:
1. Classical Baseline: TF-IDF + Logistic Regression / Linear SVM
2. From-scratch Deep Baseline: Word Embedding + BiLSTM + Attention Pooling
3. Full Fine-Tuning DistilBERT
4. Parameter-Efficient LoRA DistilBERT (Original Contribution)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from lora import apply_lora_to_distilbert, count_parameters


class ClassicalTFIDFClassifier:
    """
    Classical Machine Learning baseline using N-gram TF-IDF and regularized Logistic Regression.
    """
    def __init__(self, max_features: int = 20000, ngram_range=(1, 2), C: float = 1.0):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, sublinear_tf=True)),
            ('clf', LogisticRegression(C=C, max_iter=1000, random_state=42))
        ])

    def fit(self, texts, labels):
        self.pipeline.fit(texts, labels)

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(texts)


# Alias
TFIDFClassifier = ClassicalTFIDFClassifier


class BiLSTMTextClassifier(nn.Module):
    """
    From-scratch neural baseline: Learned embeddings + Bi-directional LSTM + Attention Pooling.
    """
    def __init__(self, vocab_size: int = 30000, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, input_ids, attention_mask=None):
        embeds = self.embedding(input_ids)
        lstm_out, _ = self.lstm(embeds)
        attn_scores = self.attn(lstm_out)
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.sum(lstm_out * attn_weights, dim=1)
        logits = self.fc(pooled)
        return logits


class DistilBERTForSequenceClassification(nn.Module):
    """
    Stand-alone PyTorch Transformer text classifier fallback.
    """
    def __init__(self, num_classes: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, dim_feedforward=512, batch_first=True),
            num_layers=3
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(h[:, 0])


DistilBERTLoRAClassifier = DistilBERTForSequenceClassification


def get_transformer_classifier(model_type: str = "lora", num_classes: int = 4, lora_r: int = 8, lora_alpha: float = 16.0):
    if HAS_TRANSFORMERS:
        base_model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=num_classes
        )
        if model_type == "full":
            for param in base_model.parameters():
                param.requires_grad = True
            return base_model
        elif model_type == "lora":
            model = apply_lora_to_distilbert(base_model, r=lora_r, lora_alpha=lora_alpha)
            return model
    return DistilBERTForSequenceClassification(num_classes=num_classes)
