# CS-433 Project 2: data work progress report@Harrishan · Dec 10, 2026

## Summary

The data pipeline and experiments are prepared, but no model has been trained on our data yet. Training waits on GPU access and one more data build, with submission due Dec 17, 2026.

- **Long documents are cut off.** The dataloader trains on at most about 1,024 tokens per document and discards the rest. Only 29% of raw CodeParrot tokens can ever be trained on.
- **CodeParrot needed cleaning.** Dropping files over 20,000 characters and near-duplicates reduces it from 470,278 to 339,187 files.
- **FineMath is often too advanced.** Our grade-school filter keeps 47% of its pages.
- **FineWeb is already clean.** We use it unfiltered.
- **Whether the filters raise the score is unknown.** Four ablation runs are ready to test them.

## Goal and setup

We train a small language model from scratch to score as high as possible on hidden math and Python problems, within 3 × 10¹⁸ FLOPs. The provided baseline scores 8.87 out of 100 and uses 35% of that budget.

- **Our focus:** data sources and quality. Model architecture and training code stay at the baseline.
- **Pretraining data** (FineWeb, FineMath, CodeParrot) is raw text and takes most of the budget. It determines what the model knows.
- **Fine-tuning data** (GSM8K, MBPP, TinyGSM, SmolTalk) is question-and-answer conversations. It teaches the model how to answer and costs about 1% of the budget.
- **Smoke test:** the full pipeline ran from data to submission on a laptop. Its score of 0.00 was expected for a tiny model.
- **Clusters:** data is built on Jed, which is for CPU work. Training is planned on Kuma, which has GPUs.

## Key finding: long documents are cut off

The dataloader fills rows of 1,024 tokens. When a document doesn't fit, it trains on the start and discards the rest (`nanochat/dataloader.py`).

&#91;embedded content: Our measurements, at most 1,024 tokens per document. FineWeb: shard 0, dataset token counts. Others: laptop builds, 3.5 characters per token.\]

This affects every data decision:

- **Mixture weights are misleading.** Weights count full documents, including the discarded part. A 25% weight for raw code gives only about 14% of real training.
- **More data is needed than it seems.** Our ablation mixtures use up about 2.3B tokens to train on 1.32B.
- **Filtering changes quantity as well as quality.** Shorter files lose less text, so filtered code gets a larger real share at the same weight.

The dataloader may be changed under the project rules. We left it as provided to stay comparable with the baseline.

## Datasets and filters

We built filtered versions of CodeParrot and FineMath, and kept the raw versions as controls. All filters are rule-based, so they cost no FLOPs.

| Source | Filter | Shards built | Training documents | Counted tokens (est.) |
| --- | --- | --- | --- | --- |
| `codeparrot` | None (control) | 10 | 470,278 | 1.39B |
| `code_max20k` | Files up to 20,000 characters | 10 | 416,173 | 0.66B |
| `code_max20k_dedup` | Same, plus near-duplicate removal | 10 | 339,187 | 0.51B |
| `finemath` | None (control) | 4 | 416,718 | 0.60B |
| `finemath_grade_school` | Grade-school level score above 0 | 4 | 196,375 | 0.29B |
| `fineweb` | None | 4 | 4,182,360 | 2.9B |

The configuration now asks for 8 shards of `finemath` and 16 of `finemath_grade_school`, so that neither repeats during an ablation.

### CodeParrot (Python code)

A few very large files dominate the raw data: 11% of files hold 51% of the characters. Many are generated bindings, data files or large framework modules.

- **Size limit:** dropping files over 20,000 characters halves the counted tokens but loses only about 15% of the trainable ones.
- **Near-duplicates:** MinHash finds files that share most of their 5-word sequences. It removes about 77,000 copies and forks, such as Django and Odoo files copied into other projects.
- **Python 2:** about 12% of files use Python 2 syntax, which fails in the Python 3.10 evaluation. We kept them because most of their code is still valid and code data is scarce.

### FineMath (math web pages)

Many pages are university level, while the benchmarks test grade-school problems. Each page gets a score per 1,000 characters, and we keep pages above 0:

> elementary words + 2 × worked arithmetic − advanced words − LaTeX ÷ 10

The score separates sites as intended: it keeps 78% of nrich.maths.org pages and 4% of math.stackexchange.com pages, at a slightly stricter cutoff of 0.5. Near-duplicates are only 0.4%, so we don't remove them.

### FineWeb (general web text)

Profiling one shard of 1,048,581 pages found nothing worth filtering. Near-duplicates were about 0.0% in the first 200,000 pages, and boilerplate was close to zero on 90% of sampled pages. The tokenizer also requires this source unchanged.

## Experiments prepared

Four ablation runs test the filters first, then a mixture search decides how much of each source to use. None has run yet.

### Ablations: do the filters help?

All four runs use the same 12-layer model, 2,520 pretraining steps and baseline fine-tuning. Each costs 35.2% of the budget, but exploratory runs don't count toward it.

| Run | Math | Code | Weights: web / math / code | Simulated real share |
| --- | --- | --- | --- | --- |
| `abl_raw` (control) | Raw | Raw | 30 / 45 / 25 | 41 / 46 / 14 |
| `abl_code` | Raw | Filtered | 35 / 48 / 17 | 42 / 42 / 16 |
| `abl_math` | Filtered | Raw | 30 / 45 / 25 | 41 / 46 / 14 |
| `abl_both` | Filtered | Filtered | 35 / 48 / 17 | 42 / 43 / 16 |

The weights differ because filtered code files are shorter, so less of them is cut off. At equal weights, the model would see 23% code instead of 14%, and we couldn't tell better code from more code.

### Mixture search: how much of each?

Five mixtures run on a smaller 8-layer model, which costs about one sixth as much. The best two are then confirmed on the 12-layer model.

| Mixture | Web | Math | Code |
| --- | --- | --- | --- |
| Balanced | 33% | 33% | 34% |
| Current | 30% | 45% | 25% |
| Math-heavy | 20% | 60% | 20% |
| Code-heavy | 20% | 40% | 40% |
| Low web | 10% | 50% | 40% |

### Reading the results

- Differences under about 1.5 points on a family score are within sampling error.
- Identical runs can differ by more: the baseline scored 8.87 once and 5.95 another time. Close results need a repeat run.
- Small models may score near zero, so the 8-layer search is ranked mainly by held-out fine-tuning loss.

## Corrections and limits

Three mistakes were caught before any training run, and the remaining uncertainties should be stated in the final report.

**Corrected**

- **Near-duplicate bug:** the first version matched unrelated files, with a median similarity of 0.21 between supposed copies. After the hashing fix, the median on one shard is 0.87.
- **Too little math data:** the first ablation setup would have repeated its math data. A simulation of the dataloader showed that training on 1.32B tokens uses up about 2.3B, so we added shards.
- **Unfair code comparison:** the filtered-code runs would have seen more code as well as cleaner code. The new weights fix most of this.

**Limits**

- Token counts for code and math are estimates at 3.5 characters per token. FineWeb counts come from the dataset itself.
- About 15% of the near-duplicates removed on one shard have a true similarity below 0.7, so some distinct files are lost.
- The math score is a keyword heuristic and is noisy near the cutoff.
- The ablation shares are simulated, not measured during training.

## Open issues and next steps

GPU access is the most urgent issue, because every remaining result depends on it.

- [x] **Confirm which GPU cluster we can use.** The `academic` partition was rejected on Kuma. Try `h100`, and if `cs-433` has no access, ask on the CS433 Ed forum.
- [ ] **Finish the second data build on Jed.** It adds the four fine-tuning sources and the extra math shards.
- [ ] **Run `abl_raw` first,** then the other three ablations once it finishes cleanly.
- [ ] **Run the mixture search** with the filters that helped.
- [ ] **Train the final model** at full budget: about 3.7B pretraining tokens, or 4.8 hours on one A100.
- [ ] **Write `runs/experiment.sh`,** which must rebuild the submitted model from scratch.
- [ ] **Explain a fingerprint mismatch.** The raw `codeparrot` build on Jed has the same document counts as the laptop build but a different fingerprint.
- [ ] **Package the submission** by Dec 17, 2026: dry run, data card notes and final report.

If time runs short, drop the mixture search before the ablations. The ablations are the main evidence for our data choices.
