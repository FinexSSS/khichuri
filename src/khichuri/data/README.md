# Data files

The code of khichuri is MIT-licensed. The model files in this folder are derived from
third-party data and are distributed under the
[Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
license, as their sources require.

| File | Built by | Derived from |
|---|---|---|
| `lid.json.gz` | `training/build_model.py` | [wordfreq](https://github.com/rspeer/wordfreq) word frequencies (CC BY-SA 4.0), Robyn Speer |
| `translit.json.gz` | `training/build_translit.py` | wordfreq Bangla word list and frequencies (CC BY-SA 4.0) |
| `dhwanilipi.tsv` | Ekotan's `scripts/make_rules.py`, unchanged | The Dhwanilipi sound alphabet of the thesis *Ekotan* (Shahariar Akram, Rajesh Saha Shawon, Adnan Jaidy; BRAC University, 2026): sound units, merges measured from aligned Bangla and Banglish word pairs, and position rules for the inherent vowel. It holds rules, not text from any dataset. |

No data from the ICON shared tasks, Dutta (2022) or Dakshina is included; those are used only
to tune and measure accuracy (`benchmarks/`, `training/tune.py`, `build_translit.py --tune`).
