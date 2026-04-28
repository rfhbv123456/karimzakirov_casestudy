"""Utilities for downloading and parsing Universal Dependencies treebanks."""
from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import conllu

logger = logging.getLogger(__name__)

# UD v2.17 treebank base URL on GitHub raw
UD_BASE = "https://raw.githubusercontent.com/UniversalDependencies"

# (language_name, repo, file_prefix)
LANGUAGES: Dict[str, Dict[str, str]] = {
    "english":   {"repo": "UD_English-EWT",     "prefix": "en_ewt-ud"},
    "finnish":   {"repo": "UD_Finnish-TDT",     "prefix": "fi_tdt-ud"},
    "turkish":   {"repo": "UD_Turkish-IMST",    "prefix": "tr_imst-ud"},
    "hungarian": {"repo": "UD_Hungarian-Szeged","prefix": "hu_szeged-ud"},
    "chinese":   {"repo": "UD_Chinese-GSD",     "prefix": "zh_gsd-ud"},
}

SPLITS = ("train", "dev", "test")


def download_treebank(language: str, raw_dir: Path) -> Dict[str, Path]:
    """Download train/dev/test conllu files for a language. Returns paths."""
    info = LANGUAGES[language]
    out: Dict[str, Path] = {}
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        fname = f"{info['prefix']}-{split}.conllu"
        url = f"{UD_BASE}/{info['repo']}/master/{fname}"
        local = raw_dir / f"{language}_{split}.conllu"
        if not local.exists():
            logger.info("Downloading %s -> %s", url, local)
            urllib.request.urlretrieve(url, local)
        out[split] = local
    return out


def parse_conllu(path: Path) -> List[Dict]:
    """Parse a conllu file. Returns list of {tokens, upos, text}."""
    text = path.read_text(encoding="utf-8")
    sentences = []
    for tokenlist in conllu.parse(text):
        tokens, upos = [], []
        for tok in tokenlist:
            # skip multiword tokens (id is tuple) and empty nodes (id is tuple with .)
            if not isinstance(tok["id"], int):
                continue
            tokens.append(tok["form"])
            upos.append(tok["upos"] or "X")
        if not tokens:
            continue
        sent_text = tokenlist.metadata.get("text") or " ".join(tokens)
        sentences.append({"tokens": tokens, "upos": upos, "text": sent_text})
    return sentences


def prepare_language(language: str, raw_dir: Path, processed_dir: Path) -> Dict[str, Path]:
    """Download and parse a language; save jsonl per split."""
    paths = download_treebank(language, raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for split, p in paths.items():
        sents = parse_conllu(p)
        out_path = processed_dir / f"{language}_{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for s in sents:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        out[split] = out_path
        logger.info("[%s/%s] %d sentences", language, split, len(sents))
    return out


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dataset_stats(sents: List[Dict]) -> Dict[str, float]:
    n = len(sents)
    n_tok = sum(len(s["tokens"]) for s in sents)
    vocab = {t for s in sents for t in s["tokens"]}
    avg_len = n_tok / n if n else 0.0
    return {
        "num_sentences": n,
        "num_tokens": n_tok,
        "unique_words": len(vocab),
        "avg_sentence_len": avg_len,
    }
