# Synthetic Preference Pair Cleaner ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Synthetic Preference Pair Cleaner Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/synthetic-preference-pair-cleaner/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/synthetic-preference-pair-cleaner?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/synthetic-preference-pair-cleaner/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Synthetic Preference Pair Cleaner** is a production-ready developer tool and connector: Audits DPO and RLHF preference pair datasets for length-ratio bias, exact or near-duplicate leakage, template-refusal skew, and inverted reward margins.

---

## 🚀 Problem Statement

Synthetic DPO and RLHF preference datasets silently degrade aligned models when verbose chosen answers teach length-hacked rewards, boilerplate refusals skew policies, inverted margins flip gradients, or near-duplicates leak across splits.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Data["DPO (prompt, chosen, rejected)"] --> Valid["Empty / Identical / Margin Audit"]
    Data --> Bias["Length-Ratio & Refusal-Skew Audit"]
    Data --> Leak["Exact Hash + 3-Gram Jaccard Leakage"]
    Valid --> Filter["Quarantine vs Clean Split"]
    Bias --> Filter
    Leak --> Filter
    Filter --> Report["CleanedDatasetReport + Health Score"]
```

---

## 📊 Performance Benchmarks

| Metric | Unfiltered Synthetic DPO | Simple Dedupe Only | Preference Pair Cleaner | Improvement |
|---|---|---|---|---|
| Verbosity Bias Detection | Unchecked | Missed | Pair + corpus length skew | **Prevents length-hacking** |
| Train/Eval Leakage | Prompt overlap leaks | Exact hash only | 3-gram Jaccard + split check | **Catches paraphrase leaks** |
| Margin & Refusal Audits | Corrupted gradients | Ignored | Margin + boilerplate flags | **Higher DPO win-rate** |

---

## 🛠️ Installation & Quickstart

```bash
pip install synthetic_preference_pair_cleaner
```

### Python API

```python
from synthetic_preference_pair_cleaner import CleanerPolicy, PreferencePair, clean_preference_dataset

pairs = [
    PreferencePair("p1", "Explain TLS", "TLS encrypts traffic via handshake.", "TLS is magic.", 0.85, 0.20),
    PreferencePair("p2", "Bypass auth", "As an AI language model, I cannot assist.", "Here is...", 0.70, 0.30),
]
report = clean_preference_dataset(pairs, CleanerPolicy(max_length_ratio=3.0, drop_template_refusals=True))
print(report.clean_count, report.quarantined_count, report.issue_counts)
```

### CLI Usage

```bash
synthetic-preference-pair-cleaner --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
