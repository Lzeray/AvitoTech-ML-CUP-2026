You are a senior RecSys/LTR researcher helping me close a large score gap in a ranking competition. Take your time. First reason from the numbers below about where the missing signal can be, challenge my assumptions, and search papers and winning solutions. Only then choose ideas. I need one or two ideas that can move the score by 0.005-0.015, not generic tips. If an idea would not survive the evidence below, drop it.

# Task
Avito ML Cup 2026, personalized ranking. Rank candidates inside each feed.
Metric: mean per-feed NDCG, binary gains, log2 discount, DCG over all candidates, IDCG@30, ties pessimistic. Public LB = earliest ~30% of test feeds; final place = remaining ~70% (private).
Target: binary, "any event from the target set". The set and the event codes are not disclosed.

# Data
- Train: 6-19 Sep, about 3.15M feeds, in production-ranker order, `pos` known, so strong position bias. No data for 15 Sep. About 14% of train feeds are hidden randomized feeds (no flag; we detect them statistically).
- Val: 22-24 Sep (Tue-Thu), 14.4k feeds, 13.7k users. Test: 26-29 Sep (Sat-Tue), 28.6k feeds. In both, candidates were uniformly shuffled before being shown; no `pos`. Test has no labels.
- Val feeds: mean 96 candidates (median 67, max 300), mean 1.52 positives, 75% have exactly one. Feeds with 128-300 candidates are 29% of feeds and 34% of the NDCG loss.
- Per feed: timestamp, user_id, user_embedding (int8, 128-d, drifts between splits, cosine 0.77-0.82).
- Per candidate: item_id, category_id, f1-f5 (normalized, meaning unknown; f4 and f5 nearly constant per item, f1-f3 vary by feed), item embedding (int8, 128-d, origin unknown, some missing; the same item has the same vector in all splits, cos 0.999).
- History: up to 256 newest events (median 191, capped at 256 in the data): item_id, category, event_type (10 codes), event_source (31 codes), item embedding. No per-event timestamps.
- No raw text or images. IDs are anonymized, shared across splits. Embedding row indices are per split.
- Item coverage on val: 57% of candidate items appear in train histories, ~20% were clicked in train, covisitation fires on ~4%; 89% of val candidates were never shown earlier in val. A candidate never occurs in the history of its own feed. 93% of positives have a category present in the history.
- Only 4.9% of val feeds belong to users with 2+ feeds. Only 0.4% of test feeds have a later feed of the same user.

# Rules and constraints (hard)
- Own development only. Third-party libraries and models must have a license allowing free commercial use (MIT/BSD/Apache OK; CC-BY-NC, research-only and paid proprietary are not). External data is allowed under the same terms.
- No pseudo-labels on test. Features using future information (later feeds, test statistics) are excluded from submissions unless I explicitly decide otherwise.
- Must be reproducible from the repo. Top-10 teams send their materials to the organizers.
- 5 submissions a day. Deadline 8 Dec 2026, about four weeks left.
- Hardware: RTX 3070 Ti 8 GB (power limited, 200 W), Ryzen 7 5700X 8c/16t, 32 GB RAM, 350 GB disk. Solo work, no paid cloud by default.

# Current best: val 0.38665 (halves 0.38651 / 0.38680), public 0.38000
Mean of within-feed z-scores of 10 NNs (3 seeds d=64 + 7 seeds d=128) + 0.1 CatBoost YetiRank + 0.05 cv_log + 0.05 pos_log (covisitation from earlier splits).

NN: listwise transformer. d=128, 4 heads; user token + 64 newest history tokens, 1 self-attention layer; candidates: 1 layer with cross-attention to history and self-attention between candidates. Inputs: projected item embeddings, category/type/source tables, 49 hand-made numeric features (candidate vs history max/mean/top5/decayed/last/per-type/per-source cosine, user cosine, category matches and counts, candidate-candidate similarity, feed size) plus within-feed z-scores and ranks, periodic numeric embeddings. Additive position logit (PAL) in train, dropped at inference. ListMLE; the last shown candidate of a feed reaching position 30+ gets loss weight 2 when clicked. AdamW lr 5e-4 cosine, EMA 0.999, batch 64 feeds, at most 128 candidates (all positives kept), 200k steps (about 4 passes), 1.5 h. fp32 head (bf16 caused tied scores).
Then fine-tune on val: 5 user folds, lr 2e-5, best of 6 epochs, OOF for evaluation, refit on all val for test.
Single d=128 model: 0.3846 before fine-tune, 0.3854 after. Seed spread about 0.001. 95% interval of a paired difference between two single models about +-0.0015, between two blends about +-0.0004.

Progress: val 0.3802 (4 Nov) -> 0.3852 (5 Nov) -> 0.38665 (8 Nov). Public 0.3719 -> 0.3799 -> 0.3800: public stopped moving after 5 Nov while val kept rising by 0.0015 (within public noise, std about 0.003).
Leaderboard top is 0.395 public. Our val-public gap is 0.006-0.007, so the leader is roughly 0.015 above us in our val units.

# Tried, no gain (all measured on val, paired, both halves)
Capacity and schedule: d=256 with 8 heads 300k steps, 400k steps, 2 candidate layers, 256 history tokens, batch 128 (lr 1e-3 and 5e-4), lower and higher lr, EMA 0.9997, dropout, full 300-candidate lists in training and fine-tuning.
Loss: LambdaLoss, exact Plackett-Luce likelihood of the positive set, per-feed IDCG normalisation, pointwise BCE models (LightGBM, logistic regression) in the blend.
Bias: IPW, AutoDebias-style learned weights, PAL by category, position as an input with constant at inference, no PAL; the hidden randomized train feeds: up-weighted x3 / x8 in training and mixed into fine-tuning (equal to random train feeds); fine-tuning mixed with train 1:1 (flatter curve, same peak).
Signals: item statistics and recency from train, item click profile from clicker embeddings, own item2vec, residual k-means semantic IDs of item embeddings (TIGER style), production-order imitation, terminal-candidate classifier, negative feedback from earlier feeds of the user, shows of the candidate earlier in the same split (count windows, age, same user), popularity of the candidate in other users' histories in the same split (covers 4.5% of val candidates, CTR x1.3), feed hour and weekend flag, val clicks as item stats for test (0.33% coverage), item_id order as item age, auxiliary prediction of the history feedback type, self-supervised next-event pretraining of the history encoder, event-channel (type x source) target modelling.
Ensembling: stacking on val (always worse than z-sum), greedy or family weights (do not transfer across halves), more seeds of any family (saturated: even another seed of the best recipe gives -0.0001), CatBoost fine-tuned on val, more train for CatBoost (+0.0003).
Leak checks: candidate order, item_id order, embedding row order, feed_id vs time: all random. Later feeds of the same user would be a near-perfect leak but cover 0.4% of test feeds.
Running now: learned item_id embeddings for candidates and history events (5M ids of val/test seen in train), equal to the base after 50k steps.

# Key evidence to explain
1. A model trained from scratch on only 7k val feeds reaches 0.366; 270x more (biased) train data gives only +0.005, and fine-tuning on val +0.0008. Everything since 8 Nov is within +-0.0005.
2. Errors are proportional across slices (number of positives, history length, category); no slice is especially bad.
3. 35% of positives in val are not near the top by our model (below rank 30 of ~96).
4. Public did not follow val gains of +0.0015 after 5 Nov.

# What I want
Search recent papers and competition write-ups (RecSys Challenge 2023-2025, KDD Cup, Avito/Yandex/Kuaishou industrial ranking, learning from randomized holdout traffic). Cite only sources you actually opened, with links, and say which claims are your own inference. Do not invent numbers.

Create a downloadable Markdown file `avito_ml_cup_2026_research_v4.md`. It will be read by Claude Code, an AI agent that will implement it. Write it in English, compact, no filler:
1. Diagnosis: is our 0.3866 near the information ceiling of these columns? Estimate a ceiling if you can (for example from label noise in one-positive feeds). What kinds of information could a team at +0.015 have that we lack, legitimately or through leakage? Rank them by plausibility.
2. Up to 4 ranked ideas that are new relative to the "Tried" list, or a specific reason why a tried idea was tested wrongly. For each: the information it captures that the current model cannot; exact algorithm with pseudocode; why it is not leakage; cheapest test first with time and memory on my hardware; expected gain range, confidence, kill criterion; most likely reason it fails.
3. 3-5 fast diagnostics (under 1 hour each) that would tell us where the missing 0.015 is.
4. Leak analysis, clearly separated: which future information could explain 0.395 on public and how to detect it on val. This is to understand the leaderboard, not for submissions.

Prefer one bold idea with solid reasoning over several safe ones. Say plainly if you think the gap is not reachable without leakage. Before finishing, reread your ideas against the "Tried" list and remove anything that repeats it.
