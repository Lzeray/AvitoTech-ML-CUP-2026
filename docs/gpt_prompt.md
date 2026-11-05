You are a senior RecSys/LTR researcher helping me close a score gap in a ranking competition. Take your time. Do not answer quickly. First reason from the numbers below about where the missing signal can be, challenge my assumptions, and search papers and winning solutions. Only then choose ideas. I want a few ideas that can really move the score, not a list of generic tips. If an idea would not survive the evidence below, drop it.

# Task
Avito ML Cup 2026, personalized ranking. Rank candidates inside each feed.
Metric: mean per-feed NDCG, binary gains, log2 discount, DCG over all candidates, IDCG@30, ties pessimistic. Public LB = earliest ~30% of test feeds; final place = remaining ~70% (private).
Target: binary, "any event from the target set". The set and the event codes are not disclosed.

# Data
- Train: 6-19 Sep, about 3.15M feeds, in production-ranker order, `pos` known, so strong position bias. No data for 15 Sep.
- Val: 22-24 Sep, 14.4k feeds. Test: 26-29 Sep, 28.6k feeds. In both, candidates were uniformly shuffled before being shown; no `pos`. Test has no labels. Public feeds are slightly larger than val feeds (103.6 vs 96.4 candidates).
- Val feeds: mean 96 candidates (median 67), mean 1.52 positives, 75% have exactly one.
- Per feed: timestamp, user_id, user_embedding (int8, 128-d, drifts between splits, cosine 0.77-0.82).
- Per candidate: item_id, category_id, f1-f5 (normalized, meaning unknown; f4 and f5 nearly constant per item, f1-f3 vary by feed), item embedding (int8, 128-d, origin unknown, some missing).
- History: up to 256 newest events: item_id, category, event_type (11 codes), event_source (31 codes), item embedding. No timestamps per event.
- No raw text or images. IDs are anonymized, shared across splits. Embedding row indices are per split.
- Item coverage on val: 57% of candidate items appear in train histories, ~20% were clicked in train, covisitation features fire on ~4%. Train histories: 2.44M users, 452M events, 91M items.
- Only 4.9% of val feeds belong to users with 2+ feeds.

# Rules and constraints (hard)
- Own development only. Third-party libraries and models must have a license allowing free commercial use (MIT/BSD/Apache OK; CC-BY-NC, research-only and paid proprietary are not). External data is allowed under the same terms.
- No pseudo-labels on test. Features using future information (later feeds, test statistics) are excluded from submissions unless I explicitly decide otherwise.
- Must be reproducible from the repo. Top-10 teams send their materials to the organizers.
- 5 submissions a day. Deadline 8 Dec 2026, about one month left.
- Hardware: RTX 3070 Ti 8 GB (power limited, 200 W), Ryzen 7 5700X 8c/16t, 32 GB RAM, 350 GB disk. Solo work, no paid cloud by default.

# Current best (public 0.37781, val 0.38338)
Mean of within-feed z-scores: 3 seeds of the NN + 0.1 CatBoost (YetiRank) + 0.05 cv_log + 0.05 pos_log (covisitation features, built from earlier splits).

NN: listwise transformer, d=64, 4 heads, 1 attention layer over 64 history tokens, 1 layer over candidates with cross-attention to history. Inputs: projected embeddings, category/type/source tables, 49 hand-made numeric features (candidate vs history and user similarities, category matches, feed-level values) plus within-feed z-scores and ranks, periodic numeric embeddings. Additive position logit in train, dropped at inference. ListMLE. The last shown candidate of a feed reaching position 30+ gets loss weight 2 when clicked (a click there is partly a session end). AdamW, lr 1e-3, cosine to 1e-5, EMA 0.999, batch 32 feeds, max 128 candidates. About 2400 feeds/s, so 400k steps (about 4 passes over train) = 1.5 h.
Then fine-tune on val: 5 user folds, lr 1e-4, up to 6 epochs, OOF for evaluation, refit on all of val for test.

# Results (val, public)
| Model | val | public |
| old d=128 2+3 layers ensemble + CB + covis | .37909 | .37165 |
| d=64 x3, 100k steps + CB + covis | .38018 | .37392 |
| d=64 x3, 200k steps + CB + covis | .38240 | .37514 |
| d=64 x3, 400k steps + CB + covis | .38338 | .37781 |
Single d=64 after fine-tune: 100k .3779, 200k .3799, 400k .3810. NN x3 alone at 400k: .38329, so CB and covis now add almost nothing.
lr 3e-4 at 200k: .38039 vs .37914 at lr 1e-3 (one seed).
Batch 64 instead of 32 at 200k steps, lr 1e-3: .38295 single model, +.0038 [+.0020, +.0055] vs batch 32, +.0017 vs 400k steps at batch 32 (one seed, 52 min). This is the largest gain of any single change.
Val-public gap: 0.0056-0.0086. Seed noise of one model: about 0.001. 95% interval of a paired difference between models: about +-0.0015.

Target: public 0.385, i.e. val about 0.391-0.394. Leaderboard top passed 0.39. I suspect results far above 0.385 may involve leakage, but this is unverified; a legitimate signal I am missing is just as possible.

# Tried, no stable gain (differences on val)
Models: d=128/256 at 100k steps (worse, -0.0014 to -0.0036), deeper stacks, MLP without attention (-0.0016), 256 history tokens (-0.0015), dropout 0.25 (-0.0006), train only on the last 5 days (about 0, so one third of the data is enough).
Debiasing: IPW, AutoDebias-style position weights learned on val, PAL by position x category: no stable gain over fine-tuning on val. LambdaLoss instead of ListMLE: -0.0005.
Signals: item statistics and recency from train as a correction over the blend (+0.0001 on the current base); item click profile from clicker embeddings; own item2vec on histories (44% coverage, no gain); f1-f3 item level vs deviation; negative feedback from earlier feeds; production-ranker imitation; identifying terminal candidates; hidden positives from later histories (no training run; 0.5% of negatives); future-history probe on val (tiny).
Pretraining: self-supervised next-event pretraining of the history encoder (-0.0023).
Ensembling: stacking on val (worse than z-sum); greedy weights (do not transfer across val halves); six diverse simple NNs (val +0.0006, public -0.0007); more seeds at the old architecture (saturated).
Evaluation: NDCG@5/10/20/30 all improve in line with full NDCG; no separate top-of-list problem.
Models trained from scratch on 7k val feeds reach .366, so 270x more biased train data gives only about +0.005.

# Puzzles to explain
1. Why did simplifying (d=128 to d=64) help so much, why do longer training, lower lr and especially a larger batch help, while more data per se does not? Gradient noise is my current guess: challenge it.
2. Why does a model learned on biased train gain from a little randomized val, and is more of that gain available?
3. Why is the score so low in absolute terms: is it near the noise ceiling for one-positive feeds? Can you estimate a ceiling from the data, and what would 0.39 imply about information available in the features?
4. What information in these columns can our current model not represent?

# Already running, do not spend your answer on these
Seeds of batch 64; batch 128; d=128 with batch 64. Next: lr and step counts around the best batch size.

# What I want
Search recent papers and competition write-ups (RecSys Challenge, KDD Cup, industrial LTR with randomized holdout data). Cite only sources you actually opened, with links, and say which claims are your own inference. Do not invent numbers.

Create a downloadable Markdown file `avito_ml_cup_2026_research_v2.md`. It will be read by Claude Code, an AI agent that will implement it. Write it in English, compact, no filler:
1. Diagnosis: your answers to the four puzzles, with reasoning and what evidence would refute each answer.
2. Up to 6 ranked ideas that are new relative to the lists above, or a specific reason why a tried idea was tested wrongly. For each:
   - hypothesis and which information it captures that the current model cannot;
   - exact algorithm: inputs, features or loss, pseudocode;
   - why it is not leakage and how it respects the rules (licenses included);
   - cheapest test first: what to run, time and memory on my hardware;
   - expected gain on val as a range, your confidence, and a kill criterion;
   - the most likely reason it will fail.
3. Diagnostics: 3-5 fast analyses that could change the plan.
4. Leak analysis, clearly separated: what kinds of future information could explain public scores above 0.385, and how to detect them on val. This is to understand the leaderboard; it is not for submissions.
5. A one-week plan in priority order, assuming one GPU.

Prefer one bold idea with solid reasoning over many safe ones, and say plainly if you think 0.385 is out of reach without leakage. Before finishing, reread your ideas against the "Tried" list and remove anything that repeats it.
