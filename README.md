# khichuri

[![CI](https://github.com/FinexSSS/khichuri/actions/workflows/ci.yml/badge.svg)](https://github.com/FinexSSS/khichuri/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/code-MIT-green)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)

**A toolkit for code-mixed Bangla, Banglish and English text**, the way people actually write
on Facebook, YouTube and WhatsApp in Bangladesh and West Bengal.

```python
>>> from khichuri import transliterate, analyze
>>> transliterate("ami tomake valobashi, kmn acho? ajke meeting cancel hoye geche 😂")
'আমি তোমাকে ভালোবাসি, কেমন আছো? আজকে meeting cancel হয়ে গেছে 😂'

>>> [(t.text, t.lang) for t in analyze("2mi ki office e jaba?") if t.lang]
[('2mi', 'bn-Latn'), ('ki', 'bn-Latn'), ('office', 'en'), ('e', 'bn-Latn'), ('jaba', 'bn-Latn')]
```

*Khichuri (খিচুড়ি) is rice and lentils cooked together: everything mixed in one pot, like the text
this library is built for.*

**[Try the live demo →](https://finexsss.github.io/khichuri/)** It runs the real Python package in
your browser through WebAssembly ([Pyodide](https://pyodide.org)), so your text never leaves the
page.

[![khichuri demo: mixed Bangla, Banglish and English text tagged word by word](docs/demo.jpg)](https://finexsss.github.io/khichuri/)

## Why

A single Bangla comment often contains three things at once: Bangla script (আমি), romanized Bangla
or "Banglish" (*ami*), and English (*office*). NLP pipelines built for one language break on
this mix. Before you can classify, search or translate such text, you have to know which words
are which and bring the Bangla back into one script. I found research code for parts of this
problem but no maintained package, so I built one while working on a thesis that labels 107k
bi-script Bangla comments.

| Function | What it does |
|---|---|
| `analyze(text)` | Tags every word as `bn` (Bangla script), `bn-Latn` (Banglish) or `en`, with a confidence, using sentence context |
| `transliterate(text)` | Converts only the Banglish words to Bangla script; English, emoji, URLs, mentions and spacing are kept |
| `normalize_bangla(text)` | Fixes Unicode chaos: precomposed vs. decomposed য়/ড়/ঢ়, old khanda-ta, অা typed for আ, stray zero-width joiners, `:` typed for ঃ, `\|` typed for । |
| `to_banglish(text)` / `romanize(word)` | Bangla script to the spellings people actually type (ভালো → *valo, bhalo, balo*) |
| `tokenize(text)` | Social-media tokenizer that keeps Banglish digit-letters (*2mi*, *a6e*) inside words |

Pure Python, **no runtime dependencies**, models ship inside the package (2 MB).

## Results

### Word-level language identification

ICON 2015/2016 code-mixed Bangla-English social media data, test split as released by
[Dutta (2022)](https://github.com/aparnadutta/code-mixed-lid). Scored on the 5,807 tokens whose
gold label is Bangla (romanized) or English; the BiLSTM row is computed from that paper's
published predictions on exactly the same tokens.

| Model | Trained on ICON data? | Accuracy | Banglish F1 | English F1 |
|---|---|---|---|---|
| **khichuri** | **no** | **96.8%** | **97.0%** | **96.7%** |
| khichuri, context smoothing off | no | 95.8% | 96.0% | 95.6% |
| English dictionary lookup (top 30k words) | no | 82.9% | 81.3% | 84.4% |
| Dutta 2022 BiLSTM + SentencePiece | yes | 94.2% | 95.5% | 95.1% |

khichuri never sees a labelled code-mixed sentence. Its nine hyperparameters were tuned on the
ICON *dev* split; the test split was not used for tuning or model selection.

### Banglish → Bangla transliteration

[Dakshina](https://github.com/google-research-datasets/dakshina) Bengali romanization lexicon,
test split: 9,228 (word, romanization) pairs written by native speakers. Exact match after
Unicode normalization; CER = character error rate.

| System | Word accuracy | CER |
|---|---|---|
| **khichuri** | **64.9%** | **13.7%** |
| khichuri, phonetic rules only | 15.7% | 32.8% |
| Avro Phonetic ([avro.py](https://pypi.org/project/avro.py/)) | 12.7% | 34.3% |

Avro is a keyboard layout with exact typing rules (`ami tomake valobashi` → আমি তমাকে ভালবাশি).
khichuri is built for how people type without those rules (→ আমি তোমাকে ভালোবাসি).

Speed on a laptop CPU (Python 3.12): `analyze` about 160,000 words/s; `transliterate` about
900 words/s on a cold cache.

## Install

```bash
pip install git+https://github.com/FinexSSS/khichuri
```

## Usage

### Python

```python
from khichuri import analyze, normalize_bangla, to_banglish, transliterate

for t in analyze("amar phone e charge nai"):
    print(t.text, t.lang, round(t.confidence, 2))

normalize_bangla("দু:খ পেলাম |")  # 'দুঃখ পেলাম।'
normalize_bangla("২০২৬", digits="ascii")  # '2026'
to_banglish("আমার সোনার বাংলা")  # 'amar sonar bangla'
```

### Command line

```bash
khichuri translit "ami valo achi, tumi?"        # আমি ভালো আছি, তুমি?
khichuri analyze "2mi ki office e jaba?"        # word <tab> language <tab> confidence
khichuri analyze --json "ami valo"              # tokens with spans as JSON
echo "দু:খ পেলাম |" | khichuri normalize        # reads stdin line by line
khichuri banglish "আমার সোনার বাংলা"            # amar sonar bangla
```

### Batch mode for datasets

Add a processed column to every row of a CSV or JSONL file:

```bash
khichuri translit --input comments.csv --column text --output comments_bn.csv
khichuri analyze  --input posts.jsonl  --column body > posts_tagged.jsonl
```

The new column is named `<column>_<command>`, for example `text_translit`. `analyze` writes
compact `word/lang` tags (`ami/bn-Latn phone/en ,/-`).

## How it works

```mermaid
flowchart LR
    A[wordfreq: frequent Bangla words] --> R[romanizer: Bangla to Banglish spellings with probabilities]
    R --> L[character n-gram Naive Bayes: Banglish vs English]
    E[wordfreq: frequent English words] --> L
    L --> H[2-state HMM: sentence context]
    R --> T[noisy-channel transliterator]
    V[Bangla vocabulary indexed by phonetic key] --> T
```

**1. Generate training data instead of labelling it.** `khichuri.romanize` turns a Bangla word
into the Banglish spellings people type, with probabilities. It encodes how Bangla is actually
pronounced and written informally: silent inherent vowels (করছি → *korchi*, not *korochi*),
phala conjuncts (সত্য → *sotto*, *sottyo*), ে as *a* in first syllables (দেখা → *dakha*),
digits as letters (ছ → *6*) and SMS shortenings (*tomar* → *tmr*, *tumi* → *2mi*). Applied to the
30,000 most frequent Bangla words, this produces a weighted Banglish lexicon with no human
annotation.

**2. Language ID.** A character 1-5-gram Naive Bayes model contrasts that lexicon with
frequent English words. Its per-word log-odds feed a two-state hidden Markov model, because
languages switch in runs: an ambiguous word like *to* (তো) or *e* (এ) is resolved by its
neighbours. Bangla-script neighbours are deliberately ignored, since a Latin word inside a
Bangla-script sentence is usually English. The model is a 1.1 MB table of n-gram log-likelihood
ratios.

**3. Transliteration as a noisy channel.** For a Banglish word *s*, khichuri picks the Bangla word
*w* maximizing P(w) · P(s | w). Candidates come from 127,000 Bangla words indexed by a coarse
phonetic key where vowels vanish and confusable letters merge (*valobashi* and ভালোবাসি are both
`BLBS`). P(w) is word frequency; P(s | w) compares *s* with the romanizer's spellings for *w*,
penalizing edits. Words with no candidate fall back to phonetic rules written for informal
Banglish.

## Reproduce

```bash
pip install -e ".[dev,train]"
pytest                                          # 122 tests
python -m training.build_model                  # language-ID model (tuned defaults)
python -m training.tune                         # re-tune on the ICON dev split
python -m benchmarks.benchmark --split test     # language-ID table above
python -m training.build_translit --tune        # transliteration vocabulary, tuned on Dakshina dev
python -m benchmarks.translit_benchmark --split test
```

Benchmark data is downloaded on first use into `benchmarks/data/` (git-ignored).

## Limitations

- **English loanwords.** ফোনে ("on the phone") is literally romanized *phone*, so a common English
  word can look Banglish. ICON annotators label English-root words as English; khichuri sometimes
  disagrees when a sentence is otherwise Banglish.
- **Homophones need sentence context.** Transliteration is word by word: *ta* becomes তা ("that")
  even after a noun where টা (the classifier) is meant.
- **Benchmarks are narrow.** ICON data is mostly West Bengal social media; Dakshina is formal
  Wikipedia vocabulary. Bangladeshi colloquial spelling is covered by the romanizer rules and
  unit tests rather than by a public benchmark.

## Project layout

```
src/khichuri/   normalize, tokenize, lid (language ID), romanize, transliterate, cli
src/khichuri/data/   lid.json.gz, translit.json.gz (+ provenance README)
training/       build_model, tune, build_translit
benchmarks/     ICON language-ID and Dakshina transliteration benchmarks
tests/          pytest suite
```

## Data and licenses

Code: MIT. The model files in `src/khichuri/data/` are derived from
[wordfreq](https://github.com/rspeer/wordfreq) (Robyn Speer) and are distributed under
CC BY-SA 4.0; see [`src/khichuri/data/README.md`](src/khichuri/data/README.md).
No ICON, Dutta (2022) or Dakshina data is included in this repository.

## Acknowledgements

- Amitava Das and colleagues for the ICON 2015/2016 code-mixing shared-task data, and Aparna
  Dutta for the corrected release and BiLSTM baseline predictions.
- Roark et al. (2020), *Processing South Asian Languages Written in the Latin Script: the Dakshina
  Dataset* (CC BY-SA 4.0).
- Robyn Speer, *wordfreq* (CC BY-SA 4.0 data).

---

Built by [Shahariar Akram](https://github.com/FinexSSS).
