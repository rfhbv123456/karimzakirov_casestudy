"""Training loop for POS-tagging on top of a chosen tokenizer."""
from __future__ import annotations

import logging
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .model import BiLSTMTagger, build_tag_vocab, build_token_vocab, collate, encode_sentence

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_pos_tagger(tokenizer, train_sents: List[Dict], dev_sents: List[Dict],
                     test_sents: List[Dict], device: str = "cpu",
                     epochs: int = 5, batch_size: int = 32, lr: float = 1e-3,
                     emb_dim: int = 64, hidden_dim: int = 128) -> Dict[str, float]:
    set_seed(42)
    tok_vocab = build_token_vocab(tokenizer, train_sents)
    tag_vocab = build_tag_vocab(train_sents)
    inv_tag = {v: k for k, v in tag_vocab.items()}

    def encode_dataset(sents):
        out = []
        for s in sents:
            ids, tags = encode_sentence(tokenizer, s["tokens"], s["upos"],
                                        tok_vocab, tag_vocab)
            if ids:
                out.append((ids, tags))
        return out

    train_ds = encode_dataset(train_sents)
    dev_ds = encode_dataset(dev_sents)
    test_ds = encode_dataset(test_sents)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    vocab_size = max(max(tok_vocab.values()) + 1, tokenizer.vocab_size)
    model = BiLSTMTagger(vocab_size, len(tag_vocab), emb_dim, hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xs, ys, lens in train_loader:
            xs, ys, lens = xs.to(device), ys.to(device), lens.to(device)
            opt.zero_grad()
            logits = model(xs, lens)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), ys.reshape(-1))
            loss.backward()
            opt.step()
            total += loss.item()
        logger.info("epoch %d loss=%.4f", ep + 1, total / max(1, len(train_loader)))

    # eval on test
    model.eval()
    preds_all, trues_all = [], []
    with torch.no_grad():
        for xs, ys, lens in test_loader:
            xs, ys, lens = xs.to(device), ys.to(device), lens.to(device)
            logits = model(xs, lens)
            preds = logits.argmax(-1)
            for i, L in enumerate(lens.tolist()):
                preds_all.extend(preds[i, :L].cpu().tolist())
                trues_all.extend(ys[i, :L].cpu().tolist())
    # mask pad
    pairs = [(p, t) for p, t in zip(preds_all, trues_all) if t != 0]
    if not pairs:
        return {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}
    p, t = zip(*pairs)
    return {
        "accuracy": float(accuracy_score(t, p)),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(t, p, average="weighted", zero_division=0)),
    }
