# Tiny ML Lab

[![One algorithm a day](https://img.shields.io/badge/one--algorithm--a--day-yes-brightgreen)](https://github.com/RishabhPande/tiny-ml-lab)
[![numpy only](https://img.shields.io/badge/numpy--only-yes-blue)](https://github.com/RishabhPande/tiny-ml-lab)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/RishabhPande/tiny-ml-lab)
[![Tests](https://github.com/RishabhPande/tiny-ml-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/RishabhPande/tiny-ml-lab/actions/workflows/tests.yml)

**Fork it, fill the workbooks, check off the days.**

One famous ML algorithm a day, each in a single file, numpy only, done in under 60 seconds. Every algorithm comes with two tests: one that proves it works, and one that breaks it, so you learn exactly where each method fails.

This repo is work to do, not just code to read. Every folder has a `workbook.py` with TODO bodies: fill it in, run it to check yourself, then peek at `impl.py` if you get stuck.

## 🔁 How it works

```mermaid
flowchart LR
    A[Fork] --> B[Fill workbook] --> C[Run self-check] --> D[Check off the day] --> E[Join the Showcase]
```

## ⚡ 60-second quickstart

```bash
git clone https://github.com/RishabhPande/tiny-ml-lab.git
cd tiny-ml-lab
pip install -r requirements.txt
pytest
python algorithms/kmeans/impl.py
```

## Check your workbooks together

```bash
python scripts/check_workbooks.py                         # all days
python scripts/check_workbooks.py perceptron kmeans       # selected folders
python scripts/check_workbooks.py --json > workbook-status.json
```

The runner finds workbook folders automatically and runs each in a fresh Python
process from its own directory. It reports `todo`, `error`, `timeout`,
`unrecognized`, or `self-check-ok`. Unfilled workbooks print TODO feedback but
normally exit zero; this runner checks their feedback instead of treating that
zero as completion. Exit codes: 0 only when every selected self-check is OK,
1 when work remains or a check fails, 2 for invalid arguments.

**Self-check OK is not correctness grading.** It only means the workbook's
existing checks ran without their TODO/error feedback. The algorithm tests use
`impl.py`, not your workbook, so passing those tests does not grade your solution
either. Review your implementation and compare behavior before checking off
`PROGRESS.md`. This command never fills TODOs or edits your checklist.

Use only trusted local workbooks: running them executes Python with your own
permissions, not in a sandbox. The default 60-second timeout per workbook stops
the direct process, not arbitrary child processes or network access. Change it
with `--timeout SECONDS`. JSON includes only folder names and statuses, not
workbook output or exception details. No extra dependencies are needed.

## 📅 The days

| Day | Algorithm | One-liner |
| --- | --- | --- |
| 57 | [Matrix Factorization](algorithms/matrix-factorization/) | Alternating least squares on a ratings matrix, and why a user with no ratings gets the same zero prediction for every item |
| 58 | [Locality-Sensitive Hashing](algorithms/locality-sensitive-hashing/) | Random hyperplanes that bucket near neighbors together, and why too many bits in one table shatter the buckets and hide the true neighbor |
| 59 | [Bloom Filter](algorithms/bloom-filter/) | A bit array that never loses a member, and why a filter packed past its size says yes to everyone |
| 60 | [Count-Min Sketch](algorithms/count-min-sketch/) | A small table that counts a whole stream, and why a table with too few columns makes every rare item look heavy |
| 61 | [HyperLogLog](algorithms/hyperloglog/) | Registers that count distinct items without storing them, and why 16 registers can miss a third of the count |
| 62 | [MinHash](algorithms/minhash/) | Smallest hashes that guess how much two sets overlap, and why a 4 hash signature can read a faint overlap as five times too big |
| 63 | [Reservoir Sampling](algorithms/reservoir-sampling/) | A uniform sample of a stream of unknown length kept in one pass, and why a reservoir of 10 can miss a 1 percent slice entirely |
| 64 | [Conformal Prediction](algorithms/conformal-prediction/) | Intervals with a coverage promise from calibration residuals, and why the promise dies when the process shifts |
| 65 | [Local Outlier Factor](algorithms/local-outlier-factor/) | Density compared with the nearest neighbours only, and why a tight group far away reads as normal |
| 66 | [Apriori](algorithms/apriori/) | Frequent itemsets by downward closure pruning, and why a perfect rule about rare items is never even counted |

Latest 10 of 66 days. Older days, 10 to a page:

All days: [1-10](docs/days/page-1.md) · [11-20](docs/days/page-2.md) · [21-30](docs/days/page-3.md) · [31-40](docs/days/page-4.md) · [41-50](docs/days/page-5.md) · [51-60](docs/days/page-6.md) · [61-66](docs/days/page-7.md)

## 💥 Where they break

![Four failure modes: K-Means on rings, PCA on a circle, logistic regression on XOR, least squares with an outlier](docs/failure-modes.png)

*Four of the ten `test_breaks` tests, drawn from this repo's own `impl.py` files on the same synthetic data and seeds. Regenerate with `python docs/make_failure_gallery.py` (needs matplotlib; the algorithms stay numpy only).*

## 📏 The rules

- One file per algorithm (`impl.py`), numpy only, no downloads.
- Every demo runs in under 60 seconds on synthetic data with a fixed seed.
- Every algorithm has a `test_works` test (a real numeric assertion) and a
  `test_breaks` test (a real failure mode).
- Every algorithm has a `workbook.py`: the same API with TODO bodies and a
  standalone self-check. Fill it in yourself before reading `impl.py`.

## 🙌 How to take part

- Start here: copy [PROGRESS.md](PROGRESS.md) into your fork and check days
  off there as you finish them.
- Want the next algorithm? Vote in [REQUESTS.md](REQUESTS.md).
- Want to add an algorithm? Read [CONTRIBUTING.md](CONTRIBUTING.md).
- Finished days in your fork? Add yourself to the
  [Fork Hall of Fame](SHOWCASE.md).

## License

MIT. See [LICENSE](LICENSE).
