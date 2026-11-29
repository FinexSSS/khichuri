# Changelog

## 0.1.0 — 2026-11-29

First release.

- `analyze`: word-level language identification (`bn`, `bn-Latn`, `en`) with confidence, using
  a character n-gram Naive Bayes model trained on generated data and a two-state HMM for
  sentence context. ICON test: 96.8% accuracy.
- `transliterate` / `transliterate_word`: noisy-channel Banglish → Bangla conversion over a
  127k-word vocabulary, with phonetic-rule fallback. Dakshina test: 64.9% word accuracy,
  13.7% CER.
- `normalize_bangla`: canonical, NFC-stable Bangla Unicode with optional digit conversion.
- `romanize` / `to_banglish`: Bangla → Banglish spellings with probabilities.
- `tokenize`: social-media tokenizer for code-mixed text.
- `khichuri` command line with argument, stdin and CSV/JSONL batch modes.
