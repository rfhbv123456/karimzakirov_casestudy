"""Train and apply tokenizers: word, char, BPE, WordPiece, Unigram."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

logger = logging.getLogger(__name__)

TOKENIZER_TYPES = ("word", "char", "bpe", "wordpiece", "unigram")
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def _iter_text(sentences: List[Dict]) -> List[str]:
    return [s["text"] for s in sentences]


@dataclass
class TokenizationOutput:
    ids: List[List[int]]
    tokens: List[List[str]]


class BaseTok:
    """Common interface."""
    name: str
    vocab_size: int
    def encode_text(self, text: str) -> List[str]: ...
    def encode_word(self, word: str) -> List[str]: ...


class WordTok(BaseTok):
    name = "word"
    def __init__(self, train_sents: List[Dict]):
        vocab: Dict[str, int] = {tok: 0 for tok in SPECIAL_TOKENS}
        for s in train_sents:
            for w in s["tokens"]:
                if w not in vocab:
                    vocab[w] = len(vocab)
        self.vocab = vocab
        self.vocab_size = len(vocab)
    def encode_word(self, word: str) -> List[str]:
        return [word] if word in self.vocab else ["<unk>"]
    def encode_text(self, text: str) -> List[str]:
        # whitespace split fallback for raw text
        return [w if w in self.vocab else "<unk>" for w in text.split()]
    def encode_pretokenized(self, words: List[str]) -> List[List[str]]:
        return [[w if w in self.vocab else "<unk>"] for w in words]


class CharTok(BaseTok):
    name = "char"
    def __init__(self, train_sents: List[Dict]):
        chars = set()
        for s in train_sents:
            for w in s["tokens"]:
                chars.update(w)
        vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for c in sorted(chars):
            vocab[c] = len(vocab)
        self.vocab = vocab
        self.vocab_size = len(vocab)
    def encode_word(self, word: str) -> List[str]:
        return [c if c in self.vocab else "<unk>" for c in word]
    def encode_text(self, text: str) -> List[str]:
        return [c if c in self.vocab else "<unk>" for c in text]
    def encode_pretokenized(self, words: List[str]) -> List[List[str]]:
        return [self.encode_word(w) for w in words]


class HFTok(BaseTok):
    """Wrapper for HuggingFace tokenizers (BPE/WordPiece/Unigram)."""
    def __init__(self, name: str, tok: Tokenizer):
        self.name = name
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
    def encode_word(self, word: str) -> List[str]:
        return self.tok.encode(word, add_special_tokens=False).tokens
    def encode_text(self, text: str) -> List[str]:
        return self.tok.encode(text, add_special_tokens=False).tokens
    def encode_pretokenized(self, words: List[str]) -> List[List[str]]:
        return [self.encode_word(w) for w in words]


def _train_hf(name: str, train_sents: List[Dict], vocab_size: int, language: str) -> HFTok:
    if name == "bpe":
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
                                      show_progress=False)
    elif name == "wordpiece":
        tok = Tokenizer(models.WordPiece(unk_token="<unk>"))
        trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
                                            show_progress=False)
    elif name == "unigram":
        tok = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
                                          unk_token="<unk>", show_progress=False)
    else:
        raise ValueError(name)
    # Pre-tokenizer: whitespace for most, but for Chinese keep characters as base
    if language == "chinese":
        # split into individual chars before subword merging
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Whitespace(),
        ])
    else:
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
    if name == "wordpiece":
        tok.decoder = decoders.WordPiece(prefix="##")
    elif name == "bpe":
        tok.decoder = decoders.BPEDecoder()
    tok.train_from_iterator(_iter_text(train_sents), trainer=trainer)
    return HFTok(name, tok)


def train_all_tokenizers(language: str, train_sents: List[Dict],
                         vocab_size: int, save_dir: Path) -> Dict[str, BaseTok]:
    save_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, BaseTok] = {}
    out["word"] = WordTok(train_sents)
    out["char"] = CharTok(train_sents)
    for sub in ("bpe", "wordpiece", "unigram"):
        out[sub] = _train_hf(sub, train_sents, vocab_size, language)
        out[sub].tok.save(str(save_dir / f"{language}_{sub}.json"))
    # save vocab sizes
    sizes = {n: t.vocab_size for n, t in out.items()}
    (save_dir / f"{language}_sizes.json").write_text(json.dumps(sizes, indent=2))
    logger.info("[%s] tokenizer sizes: %s", language, sizes)
    return out


def load_hf_tokenizer(language: str, name: str, save_dir: Path) -> HFTok:
    path = save_dir / f"{language}_{name}.json"
    return HFTok(name, Tokenizer.from_file(str(path)))
