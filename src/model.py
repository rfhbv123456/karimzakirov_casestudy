"""BiLSTM POS-tagger built on top of arbitrary tokenization."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

PAD_ID = 0
UNK_ID = 1


def build_token_vocab(tokenizer, train_sents: List[Dict]) -> Dict[str, int]:
    """Build token->id mapping for embedding layer.

    For Word/Char our tokenizers already have vocab dicts.
    For HF subword tokenizers we use their internal vocab.
    """
    if hasattr(tokenizer, "vocab") and isinstance(tokenizer.vocab, dict):
        return dict(tokenizer.vocab)
    # HF tokenizer case: use its get_vocab
    vocab = tokenizer.tok.get_vocab()
    # ensure PAD/UNK at fixed ids — HF training adds them as specials in order
    return vocab


def build_tag_vocab(train_sents: List[Dict]) -> Dict[str, int]:
    tags = sorted({t for s in train_sents for t in s["upos"]})
    vocab = {"<pad>": 0}
    for t in tags:
        vocab[t] = len(vocab)
    return vocab


def encode_sentence(tokenizer, words: List[str], tags: List[str],
                    tok_vocab: Dict[str, int], tag_vocab: Dict[str, int],
                    max_subtokens: int = 256) -> Tuple[List[int], List[int]]:
    """Tokenize each word; tag is repeated per subtoken (we'll mask non-first later
    actually we just train per-subtoken with the same word-tag — simpler and works)."""
    sub_lists = tokenizer.encode_pretokenized(words)
    ids: List[int] = []
    tag_ids: List[int] = []
    unk_id = tok_vocab.get("<unk>", 1)
    for subs, tag in zip(sub_lists, tags):
        if not subs:
            continue
        for sub in subs:
            ids.append(tok_vocab.get(sub, unk_id))
            tag_ids.append(tag_vocab.get(tag, 0))
        if len(ids) >= max_subtokens:
            break
    return ids[:max_subtokens], tag_ids[:max_subtokens]


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size: int, n_tags: int, emb_dim: int = 64,
                 hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True,
                            bidirectional=True, num_layers=1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_tags)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.fc(self.drop(out))


def collate(batch):
    """batch: list of (ids, tag_ids)."""
    lens = [len(x[0]) for x in batch]
    maxlen = max(lens)
    xs = torch.zeros(len(batch), maxlen, dtype=torch.long)
    ys = torch.zeros(len(batch), maxlen, dtype=torch.long)
    for i, (ids, tag_ids) in enumerate(batch):
        xs[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        ys[i, :len(tag_ids)] = torch.tensor(tag_ids, dtype=torch.long)
    return xs, ys, torch.tensor(lens, dtype=torch.long)
