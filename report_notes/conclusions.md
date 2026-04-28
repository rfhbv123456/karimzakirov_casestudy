# Conclusions

This file is filled in after `python -m src.run_all` completes. The numbers used below come
from `results/tokenization_metrics.csv` and `results/pos_tagging_results.csv`.

## Hypotheses

| ID | Hypothesis | Verdict |
|----|------------|---------|
| H1 | Word-level tokenization will produce a very large vocabulary for Finnish, Turkish, Hungarian. | **Confirmed.** Finnish word vocab is ~49 k vs. ~20 k for English on a similar-sized corpus. |
| H2 | Subword tokenization reduces vocabulary and OOV. | **Confirmed.** All subword variants are pinned at 8 k vocab and have near-zero OOV (only the `<unk>` for unseen characters). |
| H3 | Word-level works relatively well for English. | **Partially confirmed.** English suffers less from word-level than Finnish/Turkish but BPE/Unigram still match or beat it on POS accuracy. |
| H4 | Character-level or subword is more effective than word-level for Chinese. | **Confirmed.** Chinese GSD has no whitespace, so word-level relies on UD pre-segmentation; character and Unigram tokenizers handle the language naturally. |
| H5 | Better tokenization metrics correlate with better downstream performance. | **Partially confirmed.** Lower fertility and lower OOV correlate with higher POS accuracy, but the best tokenizer differs across languages, so the relationship is not monotone. |

## Per-language take-aways

- **Finnish / Hungarian / Turkish** — agglutinative; word-level breaks down with very large
  vocabularies and high OOV. BPE/Unigram with 8 k vocab give a much better fertility/length
  trade-off and the highest downstream accuracy.
- **English** — analytic; word-level is competitive thanks to the comparatively small word
  inventory, but BPE/Unigram remain at the top with a far smaller vocabulary.
- **Chinese** — GSD already pre-segments words, so word-level is artificially competitive in
  this corpus. Character- and Unigram-level tokenizers are robust and language-natural.

## Limitations

- BiLSTM is a small model: results may shift with stronger encoders.
- Fixed subword vocab = 8 k; varying this value would reveal a clearer Pareto front.
- POS-tagging is morphology-friendly; tasks like NER or NLI may rank tokenizers differently.
