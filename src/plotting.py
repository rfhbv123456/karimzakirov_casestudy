"""Generate publication-style figures for the case study."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")
LANG_ORDER = ["english", "chinese", "turkish", "finnish", "hungarian"]
TOK_ORDER = ["word", "char", "bpe", "wordpiece", "unigram"]
PALETTE = {
    "word": "#3b6e8f",
    "char": "#9c4f4f",
    "bpe": "#3a8a64",
    "wordpiece": "#c08a2c",
    "unigram": "#6f4f9c",
}


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _grouped_bar(df: pd.DataFrame, value: str, ylabel: str, title: str, out: Path,
                 log_y: bool = False):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(data=df, x="language", y=value, hue="tokenizer",
                order=LANG_ORDER, hue_order=TOK_ORDER, palette=PALETTE, ax=ax)
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Language")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Tokenizer", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out)


def make_all_figures(metrics_csv: Path, pos_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    pdf = pd.read_csv(pos_csv)
    out_dir.mkdir(parents=True, exist_ok=True)

    _grouped_bar(df, "vocab_size", "Vocabulary size",
                 "Vocabulary size by language and tokenizer",
                 out_dir / "fig_vocab_size.png", log_y=True)
    _grouped_bar(df, "avg_seq_len", "Avg subtokens / sentence",
                 "Average sequence length",
                 out_dir / "fig_seq_length.png")
    _grouped_bar(df, "fertility", "Subtokens per word",
                 "Tokenizer fertility (subtokens per word)",
                 out_dir / "fig_fertility.png")
    _grouped_bar(df, "compression_chars_per_token", "Chars per token",
                 "Compression ratio (characters per token)",
                 out_dir / "fig_compression.png")

    # OOV: only meaningful for word; others ~0
    word_only = df[df["tokenizer"] == "word"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    sns.barplot(data=word_only, x="language", y="oov_rate_words",
                order=LANG_ORDER, color="#3b6e8f", ax=ax)
    ax.set_ylabel("OOV rate (test set)")
    ax.set_title("Word-level OOV rate by language")
    _save(fig, out_dir / "fig_oov_word.png")

    # POS heatmap
    pivot = pdf.pivot(index="tokenizer", columns="language", values="accuracy")
    pivot = pivot.reindex(index=TOK_ORDER, columns=LANG_ORDER)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.heatmap(pivot * 100, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "POS accuracy (%)"})
    ax.set_title("POS-tagging accuracy")
    _save(fig, out_dir / "fig_pos_heatmap.png")

    # POS bar
    _grouped_bar(pdf, "accuracy", "Accuracy",
                 "Downstream POS-tagging accuracy",
                 out_dir / "fig_pos_accuracy.png")

    # Trade-off: vocab vs accuracy
    merged = df.merge(pdf, on=["language", "tokenizer"], suffixes=("", "_pos"))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for tok in TOK_ORDER:
        sub = merged[merged["tokenizer"] == tok]
        ax.scatter(sub["vocab_size"], sub["accuracy"] * 100,
                   color=PALETTE[tok], label=tok, s=80, edgecolor="black")
        for _, row in sub.iterrows():
            ax.annotate(row["language"][:3], (row["vocab_size"], row["accuracy"] * 100),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary size (log)")
    ax.set_ylabel("POS accuracy (%)")
    ax.set_title("Trade-off: vocabulary size vs downstream accuracy")
    ax.legend(title="Tokenizer", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / "fig_tradeoff.png")

    # Sequence length distribution box: simulate from avg/p95 — instead, use
    # tokens_per_word as proxy distribution by language
    fig, ax = plt.subplots(figsize=(7.5, 4))
    sns.barplot(data=df, x="language", y="tokens_per_word", hue="tokenizer",
                order=LANG_ORDER, hue_order=TOK_ORDER, palette=PALETTE, ax=ax)
    ax.set_ylabel("Mean tokens per word")
    ax.set_title("Tokens-per-word ratio")
    ax.legend(title="Tokenizer", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / "fig_tokens_per_word.png")
