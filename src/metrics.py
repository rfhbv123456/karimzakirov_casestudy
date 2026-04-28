"""Tokenization quality metrics."""
from __future__ import annotations

from statistics import mean, median
from typing import Dict, List

import numpy as np


def compute_metrics(tokenizer, train_sents: List[Dict],
                    eval_sents: List[Dict]) -> Dict[str, float]:
    """Compute vocab size, sequence length stats, fertility, OOV rate."""
    # build train word vocab to compute OOV against word tokenizer
    train_words = set(w for s in train_sents for w in s["tokens"])

    seq_lens: List[int] = []
    fert_per_word: List[float] = []
    char_count = 0
    token_count = 0
    oov_words = 0
    total_words = 0
    unk_subtokens = 0

    for s in eval_sents:
        words = s["tokens"]
        # tokenize each word individually for fertility
        sub_tokens_per_word = tokenizer.encode_pretokenized(words)
        n_sub_tot = 0
        for w, subs in zip(words, sub_tokens_per_word):
            fert_per_word.append(len(subs))
            n_sub_tot += len(subs)
            unk_subtokens += sum(1 for t in subs if t == "<unk>")
            total_words += 1
            if w not in train_words:
                oov_words += 1
            char_count += len(w)
            token_count += len(subs)
        seq_lens.append(n_sub_tot)

    seq_arr = np.array(seq_lens) if seq_lens else np.array([0])
    return {
        "vocab_size": tokenizer.vocab_size,
        "avg_seq_len": float(seq_arr.mean()),
        "median_seq_len": float(np.median(seq_arr)),
        "max_seq_len": int(seq_arr.max()),
        "p95_seq_len": float(np.percentile(seq_arr, 95)),
        "fertility": float(mean(fert_per_word)) if fert_per_word else 0.0,
        "oov_rate_words": oov_words / total_words if total_words else 0.0,
        "unk_subtoken_rate": unk_subtokens / token_count if token_count else 0.0,
        "compression_chars_per_token": char_count / token_count if token_count else 0.0,
        "tokens_per_word": token_count / total_words if total_words else 0.0,
    }
