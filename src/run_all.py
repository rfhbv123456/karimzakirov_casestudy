"""End-to-end pipeline: train tokenizers, compute metrics, train POS-taggers."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch

from .data_utils import LANGUAGES, load_jsonl
from .metrics import compute_metrics
from .tokenizer_utils import TOKENIZER_TYPES, train_all_tokenizers
from .train import train_pos_tagger

logger = logging.getLogger(__name__)

VOCAB_SIZE = 8000
EPOCHS = 3
MAX_TRAIN_SENTS = 5000  # cap for tractable runtime
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TOKDIR = ROOT / "tokenizers"
RESULTS = ROOT / "results"


def main(epochs: int = EPOCHS, vocab_size: int = VOCAB_SIZE) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device=%s", device)

    metrics_rows = []
    pos_rows = []
    examples_rows = []
    sample_words = {
        "english":   ["unbelievable", "running", "internationalization", "books"],
        "finnish":   ["taloissamme", "kirjoittaa", "ymmärtämättömyydessään", "kirjat"],
        "turkish":   ["evlerimizden", "okuyorum", "kitaplarımızda", "anlaşılmaz"],
        "hungarian": ["megérthetetlenségében", "olvasok", "házainkban", "könyveket"],
        "chinese":   ["自然语言处理", "我喜欢", "北京大学", "机器学习"],
    }

    for lang in LANGUAGES:
        logger.info("=== %s ===", lang)
        train_sents = load_jsonl(PROCESSED / f"{lang}_train.jsonl")[:MAX_TRAIN_SENTS]
        dev_sents = load_jsonl(PROCESSED / f"{lang}_dev.jsonl")
        test_sents = load_jsonl(PROCESSED / f"{lang}_test.jsonl")

        # cap training sentences for tokenizer training (keep behavior tractable)
        toks = train_all_tokenizers(lang, train_sents, vocab_size, TOKDIR)

        for tname in TOKENIZER_TYPES:
            tk = toks[tname]
            m = compute_metrics(tk, train_sents, test_sents)
            m.update({"language": lang, "tokenizer": tname})
            metrics_rows.append(m)
            logger.info("[%s/%s] %s", lang, tname,
                        {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()
                         if k not in ("language", "tokenizer")})

            # collect tokenization examples
            for w in sample_words[lang]:
                ex = "|".join(tk.encode_word(w))
                examples_rows.append({"language": lang, "tokenizer": tname,
                                      "word": w, "subtokens": ex,
                                      "n_subtokens": len(tk.encode_word(w))})

            t0 = time.time()
            pos = train_pos_tagger(tk, train_sents, dev_sents, test_sents,
                                   device=device, epochs=epochs)
            pos.update({"language": lang, "tokenizer": tname,
                        "vocab_size": tk.vocab_size,
                        "train_time_s": round(time.time() - t0, 1)})
            pos_rows.append(pos)
            logger.info("[%s/%s] pos=%s", lang, tname,
                        {k: round(v, 3) if isinstance(v, float) else v for k, v in pos.items()
                         if k not in ("language", "tokenizer")})

    df_metrics = pd.DataFrame(metrics_rows)
    df_pos = pd.DataFrame(pos_rows)
    df_ex = pd.DataFrame(examples_rows)
    df_metrics.to_csv(RESULTS / "tokenization_metrics.csv", index=False)
    df_pos.to_csv(RESULTS / "pos_tagging_results.csv", index=False)
    df_ex.to_csv(RESULTS / "tokenization_examples.csv", index=False)
    logger.info("Saved CSVs to %s", RESULTS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
