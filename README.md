# Tokenization Across Morphologically Rich and Analytic Languages

A case study comparing five tokenization strategies (Word, Character, BPE, WordPiece, Unigram)
across five typologically diverse languages (English, Chinese, Turkish, Finnish, Hungarian) on
the Universal Dependencies treebanks. We measure tokenizer-intrinsic quality and downstream
POS-tagging accuracy under a single, fixed BiLSTM architecture.

## Research questions

1. Does word-level tokenization explode the vocabulary in morphologically rich languages?
2. Do subword tokenizers (BPE / WordPiece / Unigram) balance vocabulary size and sequence
   length better than word- or character-level alternatives?
3. Does the choice of tokenizer change downstream POS-tagging accuracy in a
   language-dependent way?

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11 is recommended. The pipeline is CPU-only by default and uses CUDA automatically
if available.

## Reproduce all results

```bash
python -m src.run_all
python -m src.plotting        # if invoked separately
python -m src.make_poster
```

`run_all`:
1. Downloads UD treebanks for the five languages and parses them into JSONL.
2. Trains five tokenizers per language (subword vocab = 8 000).
3. Computes vocabulary size, mean / p95 sequence length, fertility, OOV and compression on the
   test split.
4. Trains a fixed BiLSTM POS-tagger on each (language, tokenizer) pair (3 epochs, Adam 1e-3).
5. Saves all CSVs to `results/` and figures to `results/figures/`.

`make_poster.py` builds `poster.pdf` from the resulting figures.

## Layout

```
.
├── README.md
├── requirements.txt
├── poster.pdf
├── notebooks/                # 5 walk-through notebooks
├── src/                      # data_utils, tokenizer_utils, metrics, model, train, plotting, make_poster
├── data/raw/                 # downloaded conllu files
├── data/processed/           # jsonl per language and split
├── tokenizers/               # saved tokenizer.json per (lang, type)
└── results/
    ├── tokenization_metrics.csv
    ├── pos_tagging_results.csv
    ├── tokenization_examples.csv
    ├── data_stats.json
    └── figures/
```

## Languages and datasets

| Language  | Treebank                | Reason                                            |
|-----------|--------------------------|---------------------------------------------------|
| English   | UD English-EWT           | analytic baseline                                 |
| Chinese   | UD Chinese-GSD           | no whitespace word boundaries                     |
| Turkish   | UD Turkish-IMST          | agglutinative, long word forms                    |
| Finnish   | UD Finnish-TDT           | rich case system                                  |
| Hungarian | UD Hungarian-Szeged      | rich flexion + agglutination                      |

## Notebooks

1. `01_data_preparation.ipynb` — download UD, parse, dataset stats.
2. `02_tokenizer_training.ipynb` — train Word/Char/BPE/WordPiece/Unigram, show per-word splits.
3. `03_tokenization_metrics.ipynb` — vocab, length, fertility, OOV, figures.
4. `04_downstream_pos_tagging.ipynb` — POS results table and best tokenizer per language.
5. `05_results_analysis.ipynb` — hypothesis testing and final conclusions.

## Key findings

See `report_notes/conclusions.md` and `poster.pdf` for the discussion. In short:

- Word-level tokenization gives an enormous vocabulary in Finnish, Turkish and Hungarian; the
  type/token ratio in Finnish train set is over 30 %.
- Character-level minimizes vocabulary but multiplies sequence length 3–5× and hurts the
  BiLSTM tagger.
- BPE / WordPiece / Unigram give the best vocabulary–length trade-off; Unigram is competitive
  on Chinese, where word boundaries are not whitespace-based.
- The single best tokenizer differs across languages — there is no universal winner.
