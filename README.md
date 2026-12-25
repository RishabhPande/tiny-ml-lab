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
| 1 | [Linear Regression](algorithms/linear-regression/) | Closed-form least squares, and how one outlier bends it |
| 2 | [K-Means](algorithms/kmeans/) | Lloyd's algorithm, and why it fails on rings |
| 3 | [K-Nearest Neighbors](algorithms/knn/) | Majority vote by distance, and the curse of noisy dimensions |
| 4 | [Gaussian Naive Bayes](algorithms/naive-bayes/) | Independent-feature classification, and what duplicated features do to it |
| 5 | [Decision Tree](algorithms/decision-tree/) | CART-style splits, and how an unlimited tree memorizes noise |
| 6 | [PCA](algorithms/pca/) | Eigendecomposition, and why it cannot see a circle |
| 7 | [Tiny Neural Net](algorithms/tiny-nn/) | A numpy MLP that solves XOR, and why scaling matters |
| 8 | [Logistic Regression](algorithms/logistic-regression/) | Gradient descent on log loss, and why a straight line cannot solve XOR |
| 9 | [Random Forest](algorithms/random-forest/) | Bagged trees with random feature subsets, and how majority vote erases a rare class |
| 10 | [DBSCAN](algorithms/dbscan/) | Density clustering, and why one radius cannot handle varying densities |
| 11 | [Gradient Boosting](algorithms/gradient-boosting/) | Stumps fit to residuals, and why trees cannot extrapolate |
| 12 | [PageRank](algorithms/pagerank/) | Random-surfer ranking, and why a closed loop traps all the rank |
| 13 | [Support Vector Machine](algorithms/svm/) | Maximum-margin linear classifier, and why a straight boundary cannot solve XOR |
| 14 | [Gaussian Mixture Model](algorithms/gmm/) | Soft clustering by EM, and why overlapping blobs cannot be told apart |
| 15 | [Hidden Markov Model](algorithms/hmm/) | Baum-Welch and Viterbi decoding, and why identical emissions hide the state |
| 16 | [Attention](algorithms/attention/) | Scaled dot-product self-attention, and why identical keys collapse it to a mean |
| 17 | [LoRA](algorithms/lora/) | Low-rank adapters on a frozen layer, and why a rank-1 update cannot fix a full-rank task |
| 18 | [RAG Retriever](algorithms/rag-retriever/) | TF-IDF cosine retrieval, and why synonyms it never saw return nothing |
| 19 | [Autoencoder](algorithms/autoencoder/) | A tiny MLP that compresses and rebuilds, and why a 1D bottleneck cannot hold a circle |
| 20 | [Q-Learning](algorithms/q-learning/) | Tabular Q-learning on a gridworld, and why a myopic agent never finds a delayed reward |
| 21 | [Isolation Forest](algorithms/isolation-forest/) | Random splits that isolate outliers fast, and why a tight cluster of anomalies hides itself |
| 22 | [Perceptron](algorithms/perceptron/) | The original linear learner, and why it never settles on XOR |
| 23 | [AdaBoost](algorithms/adaboost/) | Boosted stumps that correct each other, and why label noise turns the reweighting against it |
| 24 | [Ridge Regression](algorithms/ridge-regression/) | L2-penalized least squares that tames collinear features, and why too much penalty erases the signal |
| 25 | [Lasso Regression](algorithms/lasso-regression/) | L1-penalized least squares that zeroes useless features, and why it hands a shared effect to one twin feature |
| 26 | [Elastic Net](algorithms/elastic-net/) | L1 and L2 penalties mixed, and why a feature recorded in tiny units gets priced out and deleted |
| 27 | [Hierarchical Clustering](algorithms/hierarchical-clustering/) | Agglomerative merging bottom up, and why a thin chain of points joins two far apart clusters |
| 28 | [Spectral Clustering](algorithms/spectral-clustering/) | Eigenvectors of the graph Laplacian, and why a tiny sigma dissolves the graph it clusters |
| 29 | [t-SNE](algorithms/tsne/) | A neighbor preserving map to 2D, and why the distances between clusters on the map mean nothing |
| 30 | [Linear Discriminant Analysis](algorithms/lda/) | Projection that separates class means, and why classes with the same mean are invisible to it |
| 31 | [Quadratic Discriminant Analysis](algorithms/qda/) | One Gaussian per class with its own covariance, and why a handful of points per class cannot pin that covariance down |
| 32 | [Independent Component Analysis](algorithms/ica/) | FastICA unmixing by non-Gaussianity, and why Gaussian sources cannot be unmixed at all |
| 33 | [Non-Negative Matrix Factorization](algorithms/nmf/) | Multiplicative updates that split a non-negative matrix into parts, and why too few parts cannot rebuild a higher-rank matrix |
| 34 | [Mean Shift](algorithms/mean-shift/) | Walks uphill to density peaks, and why a window wider than the gap merges two clusters into one |
| 35 | [Gaussian Process Regression](algorithms/gaussian-process/) | Kernel-weighted regression with error bars, and why a length scale wider than the data flattens the curve |
| 36 | [Factor Analysis](algorithms/factor-analysis/) | A few hidden factors plus per-variable noise, and why one factor cannot stand in for two independent ones |
| 37 | [Self-Organizing Map](algorithms/self-organizing-map/) | A grid of prototypes that unfolds over the data, and why one unit cannot stand in for three far apart clusters |
| 38 | [Learning Vector Quantization](algorithms/learning-vector-quantization/) | Labelled prototypes that move toward their own class and away from the rest, and why one prototype cannot guard a split class |
| 39 | [Kalman Filter](algorithms/kalman-filter/) | Recursive tracking that blends a motion model with noisy measurements, and why a near-frozen model cannot follow a sharp turn |
| 40 | [Particle Filter](algorithms/particle-filter/) | A cloud of guesses that resamples toward the evidence, and why a cloud with no velocity jitter cannot turn |
| 41 | [Genetic Algorithm](algorithms/genetic-algorithm/) | Evolution by selection, crossover and mutation, and why a mutation rate of one half turns every child into a coin toss |
| 42 | [Simulated Annealing](algorithms/simulated-annealing/) | Hot random search that cools into a minimum, and why zero temperature traps it in the first local minimum it finds |
| 43 | [Metropolis-Hastings](algorithms/metropolis-hastings/) | MCMC sampling from a score alone, and why tiny steps that are almost always accepted never cross between two bumps |
| 44 | [Gibbs Sampling](algorithms/gibbs-sampling/) | One variable at a time from its conditional, and why near-perfect correlation makes the chain crawl |
| 45 | [Hamiltonian Monte Carlo](algorithms/hamiltonian-monte-carlo/) | Gradient-guided leapfrog trips that nearly conserve energy, and why a step size of 2.5 rejects nearly every proposal and freezes the chain |
| 46 | [Rejection Sampling](algorithms/rejection-sampling/) | Uniform proposals kept under an envelope, and why an envelope below the peak quietly flattens it |
| 47 | [Importance Sampling](algorithms/importance-sampling/) | Rare-event estimates from a shifted proposal, and why a proposal that never visits the event reports exactly zero |
| 48 | [Bootstrap](algorithms/bootstrap/) | Resampling with replacement to get error bars, and why it can never see past the largest value it was handed |
| 49 | [Thompson Sampling](algorithms/thompson-sampling/) | Beta posteriors that learn the best arm, and why a confident posterior cannot notice when the arms swap |
| 50 | [UCB](algorithms/ucb/) | Mean plus a confidence bonus that schedules exploration, and why one freak reward of 50 hijacks it for dozens of pulls |
| 51 | [Epsilon-Greedy](algorithms/epsilon-greedy/) | Running means with a fixed random exploration rate, and why zero exploration locks it onto the first lucky arm forever |
| 52 | [Value Iteration](algorithms/value-iteration/) | Bellman backups swept to the optimal policy, and why a discount of zero makes it blind past the next step |
| 53 | [Policy Iteration](algorithms/policy-iteration/) | Exact policy evaluation and greedy improvement taking turns until no action looks better, and why a model that leaves out the pit certifies a policy that walks straight into it |
| 54 | [SARSA](algorithms/sarsa/) | On-policy TD control from the action actually taken next, and why zero exploration learns exactly nothing |
| 55 | [Monte Carlo](algorithms/monte-carlo/) | First-visit episode averaging, and why a policy that never ends an episode gives it nothing to average |
| 56 | [Gradient Descent](algorithms/gradient-descent/) | Stepping against the gradient on the loss, and why a learning rate of 1.5 overshoots the bottom until the loss blows up |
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
