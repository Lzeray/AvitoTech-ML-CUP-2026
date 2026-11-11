# Avito ML Cup 2026 — research v4
**Prepared:** 11 November 2026  
**Baseline:** validation 0.38665 (halves 0.38651 / 0.38680), public 0.38000  
**Deadline:** 8 December 2026

## Executive conclusion

I would stop spending GPU time on wider/deeper transformers, new ranking losses, generic item statistics, self-supervised next-event objectives, or another same-family ensemble. The evidence says those axes are saturated.

There are only **two new experiments I would prioritize**:

1. **Past-label, similar-user retrieval over stable item/history embeddings.** The current model compares a candidate with *this user’s* history. It does not appear to compare the candidate with the items that *similar users, with similar histories, actually selected as positives in earlier feeds*. This is the most plausible missing legitimate collaborative signal. Recent REDS (ACM TOIS 2026) and ReAd (2026) support retrieval augmentation from similar users/items; implement a small past-only version, not their full architectures.
2. **Chronological randomized-feed validation and a weekday-fine-tuning gate.** Validation is Tue–Thu, while test starts Sat and includes Sat/Sun. The “weekend flag had no gain” result is not evidence against weekend generalization: validation contains no weekend rows. Preserve the pre-validation and post-validation model snapshots, then simulate the same weekday-fine-tune → weekend-test sequence using the 14% randomized training feeds. Only use a day-conditioned blend if the forward test supports it.

**My blunt view:** +0.005 is still plausible if either experiment reveals a genuinely missing signal. +0.015 over the current public score is not something I would expect from another neural-network tweak. It likely requires a material collaborative retrieval signal, a time-regime correction, or information that is not legally available. I cannot conclude that the current leader is leaking.

---

## 1. Diagnosis

### 1.1 Are we near the information ceiling?

**There is no defensible numerical Bayes ceiling from these aggregates.** Each feed has one realized binary outcome per candidate; there are no repeated randomized outcomes for the same user–candidate–context combination from which to estimate irreducible label noise. The 4.9% repeated-user-feed rate is too small to estimate a useful global ceiling.

Two scale checks:

- For a one-positive feed with 96 candidates, random ranking has expected NDCG
  \[
  \frac{1}{96}\sum_{r=1}^{96}\frac{1}{\log_2(r+1)}
  \approx 0.2118.
  \]
  The current 0.38665 is far above random, but this is not a ceiling.
- For a one-positive feed, NDCG is \(1/\log_2(r+1)\). A score of 0.3866 corresponds approximately to rank 5 if every feed had exactly one positive. This is only an intuition: 25% of feeds are multi-positive and IDCG differs.

The more important evidence is that **35% of positive candidates are still below rank 30**. That does not prove the missing labels are predictable, but it rules out the story that the model has nearly perfectly retrieved all observable signal. It leaves a large tail where additional candidate-conditioned evidence could matter.

An illustrative bound, not a measured ceiling: in a one-positive feed, moving a positive from rank 31–96 (NDCG about 0.15–0.20) to rank 5 (about 0.387) gains about 0.19–0.24 on that feed. Consequently, rescuing only a modest fraction of the tail could move the mean by several thousandths. The exact conversion is not identifiable because the 35% statistic is over positive candidates, not necessarily unique one-positive feeds, and multi-positive IDCG changes the marginal gain.

**Interpretation:** 0.3866 is not demonstrably near the information ceiling. It may be near the ceiling of the *current feature representation and training setup*. The plateau since 8 November, small seed variance, saturated ensemble, and repeated failures of generic feature additions make more architecture tuning a poor bet.

### 1.2 The validation/test calendar mismatch is a real blind spot

The split dates imply:

| Split | Dates | Weekdays |
|---|---|---|
| Train | Sep 6–19, 2026 (Sep 15 absent) | Includes weekends |
| Validation | Sep 22–24 | Tuesday–Thursday only |
| Test | Sep 26–29 | Saturday–Tuesday |

The test starts on Saturday; validation has no Saturday or Sunday. Therefore:

- “Weekend flag did not help validation” is **not a meaningful negative result**. The validation set contains no weekend observations.
- A weekday-only validation fine-tune can improve validation while failing to improve the first public test slice. The observed pattern—validation rising after 5 November while public stayed roughly flat—is consistent with this explanation, although public noise (about 0.003 by your estimate) means it is not conclusive.
- The public 30% is the earliest part of Sep 26–29, so it is likely more weekend-heavy than a uniformly sampled four-day test. Verify the actual feed timestamps at the public cutoff; do not assume equal daily feed counts.

This may explain part of the 0.006–0.007 val/public gap. It cannot automatically explain the entire gap to the leader.

### 1.3 What the training-data saturation suggests

The 3.15M training feeds do not provide 270 times the *useful randomized preference information*. Most are generated by a production ranker. The hidden randomized 14% is especially valuable for measuring transfer to shuffled candidates, but global upweighting did not help validation. That does not test whether the randomized weekend cohort predicts the randomized weekend test regime: validation is weekday-only.

The current neural model already uses the strongest obvious within-feed evidence: candidate-to-own-history similarities, category overlap, user/candidate similarities, and candidate-set interactions. More capacity, 256 history tokens, more candidates, alternate losses, event-channel models, item statistics, and generic item-ID memorization have been tested. The remaining plausible signal is more likely **cross-user supervised retrieval** or **temporal conditional shift** than another version of the same within-feed encoder.

### 1.4 What could explain a competitor +0.0135 public lead?

The live ODS board I opened on 11 November showed a leading public NDCG of 0.39354 and tenth place around 0.38836. Against your 0.38000 public score, that is approximately +0.01354 to the leader and +0.00836 to tenth place. Leaderboard values are time-sensitive; check the board again before making decisions.

Ranked explanations:

1. **Legitimate query-conditioned collaborative retrieval (high plausibility).** A system may transfer target-positive candidate evidence from users with similar histories. Your global clicker profile and covisitation features do not appear to do this in a query-specific way.
2. **Temporal/weekday generalization (high plausibility for public-vs-validation gap).** The evaluation calendar is unusually mismatched. A model selected on Tue–Thu validation may be worse on the first Sat/Sun public feeds.
3. **A stronger use of already supplied latent fields (medium plausibility).** The semantics of f1–f5 are unknown; f4/f5 are near-item-constant and user embeddings drift. A team may identify a useful interaction/normalization or learn a more stable user representation. This is legitimate only if the fields/embeddings were generated without future labels or test interactions.
4. **Future-contaminated histories or precomputed item fields (medium plausibility as a leak route).** The history has no event timestamps, and item embeddings/f4/f5 are nearly static across splits. If any were computed from the full period, they may encode later outcomes. This is not established.
5. **Full-period/test-period item popularity or future impressions (medium plausibility as a leak route).** This can help many candidates, unlike the same-user later-feed leak.
6. **Same-user later-feed leakage (low plausibility as the main explanation).** Only 0.4% of test feeds have a later feed from the same user. Even perfect ranking on just those feeds can add at most about 0.004 to a mean per-feed NDCG, so it cannot explain a +0.0135 gap by itself.
7. **More width, more seeds, or a novel generic loss (low plausibility).** The experiments have already saturated these axes.

A +0.015 public gap is not proof of leakage. It is, however, larger than I would attribute to routine hyperparameter or ensemble improvements at this stage.

---

## 2. Two experiments worth doing

Expected gains below are **my planning estimates, not numbers reported by the papers**. They are absolute NDCG changes. Treat them as conditional on the stated diagnostic passing.

### #1 — Past-label similar-user retrieval (REDS/ReAd-inspired)

**Hypothesis**

The current model measures whether candidate \(c\) resembles items in the *query user’s own history*. It does not directly ask:

> Among users whose history profile resembles this query user, which candidate-item embeddings have previously been positive?

That is a different signal from:
- global item popularity/statistics;
- covisitation between items;
- a global item clicker-embedding average;
- negative feedback from this same user;
- cosine similarity between a candidate and this user’s own 256 history events.

The candidate item embedding is unusually attractive for this experiment because it is stable across splits (same item cosine about 0.999). User embeddings, by contrast, drift (cosine 0.77–0.82). Therefore, build neighbor queries primarily from **history-derived profiles in item-embedding space**, not raw user embeddings. Add user embeddings only as a second retrieval view after checking cross-split alignment.

**Algorithm**

For each historical feed \(f\), construct a compact profile from its history:

\[
h_f=\operatorname{norm}\left(
\sum_{j=1}^{L_f} w_j\,e_j
\right),
\quad
w_j=\exp(-j/\tau)\,a_{\mathrm{type}(j)},
\]

where \(e_j\) is the supplied history item embedding and \(j=1\) is the newest event. Start with \(a_t=1\), then test event-type weights only if needed. Also store a normalized category histogram and the feed timestamp.

For every prior feed, store the candidate item embeddings with their **observed training labels**:
- positive set \(P_f=\{e_i:y_i=1\}\);
- optionally a small, fixed sample of negatives \(N_f\), for contrastive support.

For query feed \(q\), retrieve \(K\) nearest *earlier* historical profiles by cosine similarity. Deduplicate retrieved records by user so one prolific user cannot dominate. For candidate \(c\), compute a neighbor-positive score:

\[
r^+_{q,c} =
\frac{
\sum_{u\in \mathcal N_K(q)}
w(q,u)\,
\operatorname{LME}_{p\in P_u}
\left(\frac{\cos(e_c,e_p)}{T}\right)
}{
\sum_{u\in \mathcal N_K(q)}w(q,u)+\epsilon
},
\]

where \(w(q,u)=\max(\cos(h_q,h_u),0)^\alpha\exp(-\Delta t/\tau_u)\). `LME` is log-mean-exp; also emit a max version and count of distinct neighbors with a close positive.

Initial features per candidate:
- maximum and top-3 log-mean-exp cosine to positive candidate embeddings from retrieved users;
- number of distinct neighbors supporting a close positive;
- similarity-weighted positive support, normalized by each neighbor’s number of past positive feeds;
- exact candidate item-ID hit in retrieved users’ prior positives;
- category-conditioned support (same category only);
- optional corresponding negative-support feature from sampled prior negatives.

Do **not** use current-feed labels, later feeds, test labels, or any full-period item counts.

**Pseudocode**

```python
# All records are ordered by feed timestamp.
# profile_index contains only users/feeds strictly earlier than query time.
for query in feeds_sorted_by_time:
    hq = pool_history_item_embeddings(query.history)
    neighbors = profile_index.search(hq, top_k=100)

    # Remove duplicate users; keep only prior feed snapshots.
    neighbors = deduplicate_by_user(neighbors)
    neighbors = [n for n in neighbors if n.timestamp < query.timestamp][:K]

    for candidate in query.candidates:
        e = candidate.item_embedding
        pos_support = []
        neg_support = []
        supporters = 0

        for n in neighbors:
            s = max(cosine(hq, n.profile), 0.0) ** alpha
            s *= exp(-(query.timestamp - n.timestamp) / tau_user)

            pos_sim = cosine_to_topk(e, n.prior_positive_item_vectors)
            pos_support.append(s * logmeanexp(pos_sim / temperature))
            if max(pos_sim) > similarity_threshold:
                supporters += 1

            # Optional: same calculation on a deterministic small negative sample.
            neg_support.append(s * cosine_to_topk(
                e, n.prior_negative_item_vectors
            ))

        emit(candidate, sum(pos_support), supporters, sum(neg_support))

    # Only after querying the feed, append its labelled positives/negatives.
    # For train replay, the current feed becomes available only to later feeds.
    profile_index.add(query.profile, query.timestamp, query.user_id)
    label_memory.add(query.user_id, query.positive_item_vectors,
                     query.negative_sample_vectors, query.timestamp)
```

For the validation experiment, initialize memory from **train only**. Do not use validation labels to create features for validation feeds. For test, train + validation labels are earlier than Sep 26 and can be used for the later test feeds, provided each query still uses only records with earlier timestamps. For training features, build chronological out-of-time features; never calculate a train feed’s features from its own or later labels.

**Cheapest test first**

1. **Coverage audit (10–20 min):** build pooled history profiles for a 100k–250k user subset. Measure profile norm/variance, nearest-neighbor similarity distribution, and whether positive candidate vectors of nearest neighbors are available. Compare nearest users against random users.
2. **Validation probe (20–45 min):** build an approximate index on 250k historical users, retrieve 50–100 neighbors for all 14.4k validation queries, and generate the candidate support features. Use FAISS CPU (MIT) or hnswlib (Apache-2.0); verify the installed version’s license in the repo. The 250k × 128 float32 matrix is about 128 MB; allow 0.5–1.5 GB RAM for index and metadata. No GPU required.
3. **Score test (10–20 min):** evaluate raw neighbor features by validation label rate within baseline-score deciles, then try a small within-feed z-score correction on one half and test the fixed coefficient on the other half. Do not tune and report on the same half.
4. Only if the conditional lift is stable, build a full index over 2.44M users. A 2.44M × 128 float32 profile matrix is about 1.25 GB; budget roughly 3–6 GB RAM for vectors, HNSW graph, labels, and metadata. Full index construction/feature extraction may take 30–90 minutes on 8 CPU threads. The 3070 Ti is not needed for retrieval.

**Why it is not leakage / license**

Every retrieved profile and positive candidate comes from a labelled feed with timestamp strictly earlier than the query. The method uses no pseudo-labels, future feeds, or test-period aggregate statistics. The supplied embeddings are treated as ordinary input features; their provenance still needs auditing (see leakage section). FAISS is MIT-licensed and hnswlib is Apache-2.0. Do not copy REDS repository code: no explicit license file was visible when inspected. Reimplement the method in the competition repo and record package versions/licenses.

**Expected gain / confidence**

- If at least 20–30% of validation feeds have several meaningful neighbors and positive-item similarity has lift conditional on the current model score: **+0.002 to +0.006 validation**.
- If useful neighbor coverage is sparse or the support signal is mostly global popularity: **0 to +0.001**.
- Confidence: **medium-low**, but this is the best new legitimate signal I found. A +0.005 gain is plausible only if the first coverage and conditional-lift tests pass.

**Kill criterion**

Kill if (a) fewer than 10% of feeds have 5+ nontrivial neighbors, (b) positive support does not separate positives from negatives inside baseline-score deciles, or (c) a cross-half fixed correction gives <+0.0005 NDCG. Also kill if the gain is explained entirely by candidate item global positive frequency.

**Most likely failure**

The supplied history embeddings already encode most of the useful neighborhood structure, or nearest-history users are not behaviorally similar enough for their selected candidate items to transfer. User embedding drift may also make raw user-vector retrieval noisy; do not use raw cross-split user embeddings without an alignment audit.

### #2 — Out-of-time randomized weekend validation + weekday-fine-tune gate

**Hypothesis**

The validation model may be over-adapted to Tuesday–Thursday. The public test begins Saturday. The current fine-tune gains of +0.0008 on validation may not transfer to weekend feeds. The previous “weekend flag” experiment could not detect this because no validation feed was on a weekend.

The new experiment is not “add a weekend feature.” It is to **simulate the same train → weekday fine-tune → weekend inference sequence** on the hidden randomized subset of training feeds, then decide whether weekend test feeds should use the pre-validation model, the weekday-fine-tuned model, or a calibrated mixture.

**Algorithm**

Preserve two score functions:
- \(s^{pre}\): the model before fine-tuning on randomized validation feeds;
- \(s^{ft}\): the same model after weekday-only fine-tuning.

For each pseudo-test fold:
1. Train the base model on all eligible earlier training feeds.
2. Hold out a randomized-feed cohort from the most recent weekdays as pseudo-validation.
3. Fine-tune the base model on that weekday cohort.
4. Evaluate both snapshots on *later randomized feeds*, especially Saturday/Sunday.
5. Estimate a shrinkage-gated blend:
   \[
   s_{q,i}=z_q(s^{pre}_{q,i})+
   \alpha_{\mathrm{dow}(q)}
   \left[z_q(s^{ft}_{q,i})-z_q(s^{pre}_{q,i})\right].
   \]
   Here \(z_q\) is a within-feed z-score. Shrink day-specific \(\alpha\) toward a shared \(\alpha\); there are too few independent weekend days to fit a flexible gate.

Suggested chronological pseudo-fold:
- Candidate pool for base training: all eligible feeds dated Sep 6–11.
- Pseudo-validation for fine-tuning: hold out a randomized subset from Sep 8–11 and exclude those feeds from base training. The base may use the other earlier-than-pseudo-test feeds from those dates.
- Pseudo-test: randomized feeds from Sep 12–14 (Saturday–Monday), untouched by either stage.
- Repeat with another forward split if support exists, and report Saturday, Sunday, Monday separately.

Use the detected randomized-feed flag only to define the pseudo-validation and pseudo-test cohorts. Do not feed the detection flag to the ranker unless it is genuinely available at test time. Candidate order in those feeds is shuffled; ignore the original production position for them.

**Pseudocode**

```python
for fold in temporal_folds:
    pseudo_val = randomized_feeds_in(weekday_window)
    pseudo_test = randomized_feeds_in(later_weekend_window)
    base_train = eligible_feeds_before(pseudo_test_start) - pseudo_val

    base = train_ranker(base_train)  # pseudo_val/test labels excluded
    ft = fine_tune(base, pseudo_val)

    s_pre = score(base, pseudo_test)
    s_ft  = score(ft, pseudo_test)

    for day in ["Sat", "Sun", "Mon", "Tue"]:
        report_paired_ndcg(s_pre[day], s_ft[day])

    # Fit/shrink alpha only on earlier pseudo-folds, never on this fold's test labels.
    alpha_day = estimate_day_gate_from_prior_folds()
    s_gate = zscore(s_pre) + alpha_day * (zscore(s_ft) - zscore(s_pre))
    evaluate_on_next_fold_only(s_gate)
```

If the full NN is too expensive for every fold, first use a small CatBoost YetiRank model or a short NN run to establish whether the effect exists. The final gate must be confirmed with the actual NN snapshots.

**Cheapest test first**

1. **Calendar and score audit (10 min):** count test feeds by date, locate exactly which dates fall inside the earliest 30% public slice, and compare the timestamp/hour distribution with validation.
2. **Label-shift audit (15–30 min):** within randomized training feeds, compare positive rates and the positive-minus-negative distributions of baseline scores, f1–f5, categories, history-profile similarities, and feed size by day of week. Use feed bootstrap.
3. **Small forward model test (30–55 min):** train a 300–500-iteration CatBoost YetiRank residual on a capped sample (e.g. 1–3M candidate rows) from earlier randomized feeds, then test on later randomized Sat/Sun feeds. This does not certify the NN, but it tells whether the conditional ranking relationship changes.
4. If the shift is real, run one actual NN temporal fold (about 1–1.5 hours at the reported full schedule; short 50k-step check first). This is a full confirmation, not one of the sub-hour diagnostics.

**Why it is not leakage / license**

The model gate uses only the feed timestamp (available at inference) and two models trained on strictly earlier labelled data. No test labels or test-wide statistics are used. No future feeds enter the pseudo-test model. Use only the existing PyTorch/CatBoost stack.

**Expected gain / confidence**

- On the current Tue–Thu validation: likely **0 to +0.0005** by design; the gate should retain the existing weekday model.
- On the weekend chronological pseudo-test and potentially the early public slice: **+0.002 to +0.006** if weekday fine-tuning degrades weekend ranking.
- Confidence: **medium** that the experiment is necessary; **low-medium** that the effect will be large. This is the only honest way to evaluate the public/validation calendar mismatch.

**Kill criterion**

Kill the day gate if weekday fine-tuning is non-inferior on Sat/Sun pseudo-tests, or if the selected \(\alpha_{\rm weekend}\) changes sign/magnitude across pseudo-folds. Do not use a gate selected only from the public leaderboard.

**Most likely failure**

The public/validation gap is caused by something other than day-of-week, or the two training weekends are too few to estimate a stable weekend-specific effect.

---

## 3. Fast diagnostics (each under one hour)

1. **Exact public calendar composition (10 min).** Sort test feeds by the competition’s public ordering; find the 30% cutoff and count feeds per date/hour. Confirm whether public is mostly Saturday/Sunday or crosses deeply into Monday. This determines how much the weekday/ weekend mismatch can matter.
2. **Randomized-feed forward-shift table (20–40 min).** On the 14% randomized training feeds, report per-day NDCG, candidate/positive counts, baseline score calibration, and positive-minus-negative score distributions. Separate production and randomized feeds. If weekend randomized feeds are much worse than weekday randomized feeds, prioritize idea #2.
3. **Neighbor-memory coverage/lift (30–45 min).** On a 250k-user index, report for each validation feed: top-1/top-50 history-profile similarity, unique neighbor count, number of neighbors with prior positives, and candidate positive-support lift conditional on baseline-score decile. If no within-decile lift, kill idea #1 before full indexing.
4. **User-embedding coordinate audit (20–40 min).** On shared user IDs, compare raw cross-split cosine with centered/whitened cosine and held-out orthogonal Procrustes alignment. If the mapping substantially improves held-out similarity, add aligned user embeddings as a second view to neighbor retrieval. If it does not, use history-derived profiles only. Do not train a new NN for this diagnostic.
5. **Candidate-feature temporal drift (20–40 min).** For f1–f5, user embedding norms, history profile norms, category mix, candidate size, and embedding missingness, compare train-randomized, validation, and test distributions by date. Compute standardized mean differences and PSI/JSD. This cannot prove concept shift, but it can identify obvious time-regime mismatch and feature-generation anomalies.

---

## 4. Leakage analysis — diagnostic only, never submit

The strongest potential leaks are those that affect many candidates, not same-user future feeds that affect only 0.4% of test feeds.

### Ranked leak hypotheses

1. **Full-window item embeddings or f4/f5.** Item embeddings are nearly identical across splits, and f4/f5 are nearly item-constant. If the embedding or these scalars were computed using the full interaction period, they may contain future popularity or future co-engagement information. Static does not mean causal.
2. **Future events inside attached histories.** History rows have no per-event timestamps. If the snapshot was generated after the feed timestamp, a later item interaction or target event can reveal the earlier label. The “candidate never appears in its own feed history” fact reduces one obvious direct-hit route but does not prove all history events are pre-feed.
3. **All-test or future item popularity / future impressions.** Counts aggregated over the full validation/test interval can encode future item demand. DeNA’s RecSys Challenge 2024 winning industry paper explicitly separates future article statistics, future impressions, and strictly prior impressions; it reports a large AUC change when test-period impressions are included. The magnitude is dataset-specific and must not be transferred to Avito.
4. **Cross-user future interaction aggregates.** A candidate item’s future positive rate across users, future clicker embedding, or full-window category popularity can improve many feeds. This is more capable of explaining a large leaderboard gap than the later-feed-of-same-user trick.
5. **Public-slice selection / leaderboard overfitting.** A public score on the earliest 30% can reward features that exploit the first two days, including future aggregates built across the full four-day test. Repeated submissions can overfit the public slice.
6. **Same-user later feeds.** Only 0.4% test coverage; theoretical maximum gain is approximately 0.004 NDCG if every affected feed were improved from 0 to 1. It cannot explain +0.0135 by itself.

### How to test on validation

Use validation as a fake test and label all non-causal experiments **diagnostic-only**:

- **Future-history test:** for every validation feed, search the attached user history for candidate IDs and inspect event-type/category patterns that appear to be downstream. Since there are no event timestamps, compare the result to an independently reconstructed history snapshot from earlier training feeds where possible. If the organizer history construction cannot be proven past-only, mark provenance unresolved.
- **Item-field provenance test:** on items shared across time, compare f4/f5 and item embeddings to item target rates in earlier-only versus later-inclusive windows. Large improvement from later-inclusive labels is evidence that the field may encode future outcomes. Do not use these later-inclusive values for submissions.
- **Prior-only vs future-inclusive aggregates:** compute a causal prior-only item/popularity feature and a deliberately future-inclusive version on validation. The latter is only a leakage upper-bound diagnostic. The difference estimates the possible advantage of full-period aggregates; it is not a legitimate feature.
- **Row/ID artifacts:** already tested as random; preserve the test in the final audit after every new pipeline change. Include candidate-row permutation and arbitrary ID remapping.
- **Public/private mimic:** order validation feeds and evaluate the first 30% versus remaining 70%. If performance differs sharply, investigate time drift and public selection; this alone does not establish leakage.

The RecSys Challenge 2025 organizers documented a participant-discovered leak in the ordering of a “relevant clients” list and a score aggregation bug. That is a reason to test list order and evaluator behavior carefully, not evidence that Avito has the same defect.

---

## 5. Research read and what transfers

1. **Han et al., “Learning Popularity-Aware User Representations for Sequential Recommendation via Retrieval-Augmentation” (ACM TOIS 2026; online 16 Oct 2026).** REDS augments a user representation with top-\(k\) similar users, using supervision to retrieve collaborative signals, and separates the target user’s own history from similar-user history. This is the closest direct precedent for idea #1. Implement the retrieval principle, not the paper’s whole sequential recommender. The public repository was inspected but no explicit license file was visible; do not reuse its code without checking.
   - [Paper (DOI)](https://doi.org/10.1145/3858619)
   - [Official REDS repository](https://github.com/JaneHubb/REDS)

2. **Tang et al., “Retrieve-then-Adapt: Retrieval-Augmented Test-Time Adaptation for Sequential Recommendation” (arXiv 2026; revised 14 Aug 2026).** ReAd retrieves collaboratively similar items from a memory and combines them with the base sequential prediction through a lightweight fusion module. It supports adding a retrieved evidence vector to an existing ranker rather than replacing the ranker. Avito adaptation must remain past-only and must not train on test labels.
   - [Paper](https://arxiv.org/abs/2604.05379)

3. **Yoo et al., “Generalizable Recommender System During Temporal Popularity Distribution Shifts” (KDD 2025).** TPAB separates invariant item-property embeddings from temporally changing popularity embeddings and emphasizes that temporal popularity distributions change across periods. The relevant lesson is to validate across time; do not simply add another static popularity count (you already tested that).
   - [Paper PDF](https://q-rz.github.io/static/kdd25/kdd25-tpab-paper.pdf)

4. **Fujikawa et al., “Enhancing News Recommendation with Transformers and Ensemble Learning” (RecSys Challenge 2024 industry first place).** The winning DeNA solution explicitly used chronological splits, retraining on recent validation data, time-aware features, transformer + GBDT, and an analysis of future-statistics/impression leakage. The paper is a strong precedent for building a forward pseudo-validation rather than relying on a random weekday validation slice.
   - [Paper PDF](https://recsys.eb.dk/recsys-eb-dk/assets/pdf/papers/Fujikawa.pdf)
   - [Official RecSys winners page](https://recsys.acm.org/challenges/)
   - [Code repository linked by the paper](https://github.com/k-fujikawa/recsys-challenge-2024-1st-place)

5. **Ciliberto et al., “Exploiting Contextual Normalizations and Article Endorsement for News Recommendation” (RecSys Challenge 2024 academic first place).** FeatureSalad uses earlier in-view appearances as endorsement and contextual feature normalization; it explicitly labels future-aware endorsement and total pageviews as leakage. Your generic item-statistics and within-feed normalization experiments already cover much of this family, so I do not recommend repeating them.
   - [Paper PDF](https://recsys.eb.dk/recsys-eb-dk/assets/pdf/papers/Alari.pdf)
   - [Official RecSys winners page](https://recsys.acm.org/challenges/)

6. **Liu et al., “KuaiFormer: Transformer-Based Retrieval at Kuaishou” (2024).** This industrial system reframes retrieval as next-action prediction and discusses extracting multiple interests from user behavior histories. It is evidence that cross-user/interest retrieval is industrially relevant, but the full retrieval transformer is not suitable for your compute budget and overlaps with sequence ideas already tested.
   - [Paper](https://arxiv.org/abs/2411.10057)

7. **Chen et al., “UniFormer: Efficient and Unified Model-Centric Scaling for Industrial Recommendation” (KDD 2025 proceedings; arXiv 2026).** Kuaishou’s system separately models heterogeneous behavior sequences and feature/task interactions, with a unified scaling architecture. This supports modularizing behavior and candidate interaction, but your failed width/depth/longer-history tests make a full UniFormer-style rebuild a poor use of the remaining month.
   - [Paper](https://arxiv.org/abs/2606.27058)

8. **Ovchinnikov et al., “Long-History User Transformers for Real-Time Ad Ranking” (arXiv 2026).** The Yandex paper encodes long histories offline into a compact cached representation and combines that with fresh events at ranking time. It is relevant to the distinction between stable long-term and fresh short-term user state, but your histories are already capped at 256 and next-event/feedback pretraining has failed. Do not repeat that pretraining; use this as context for why history snapshots and timestamps matter.
   - [Paper](https://arxiv.org/abs/2607.14331)

9. **RecSys Challenge 2025 — Universal Behavioral Profiles.** The challenge focused on user profiles built from heterogeneous event logs (purchases, carts, visits, searches) and their transfer to multiple tasks. It is useful context for heterogeneous history modeling. Its dataset is CC-BY-NC 4.0 and is not eligible for reuse under your commercial-use rule.
   - [Official challenge description](https://recsys.acm.org/recsys25/challenge/)
   - [Dataset license notice](https://www.recsyschallenge.com/2025/)

---

## 6. Recommended order of work

**First 2 hours**
1. Establish the exact public timestamp cutoff.
2. Run the 250k-user neighbor-memory coverage/lift test.
3. Run the randomized train per-day score and positive-feature shift table.

**Next 1–2 days**
4. If neighbor lift passes, build full causal retrieval features, then add them as a residual feature family to the existing NN/score blend. Keep the original ensemble frozen as control.
5. If weekend fine-tuning degrades the pseudo-weekend score, build a day-gated blend of pre-validation and weekday-fine-tuned snapshots. Never tune that gate on the public leaderboard.

**Before submission**
6. Run all features through a timestamp audit (`max(source_timestamp) < query_timestamp`).
7. Reproduce the full pipeline from a clean checkout, record exact package versions and licenses, and save feature manifests/model configs.

### Final decision

The highest-upside legitimate idea is **query-conditioned positive-memory retrieval from similar users**. It captures supervised item choices made by behaviorally similar users, which is not equivalent to global popularity, covisitation, or comparing a candidate with the query user’s own history. The best deployment-specific safeguard is **weekend-aware selection between pre- and post-validation models**, but only if chronological randomized-feed tests show the need.

I would pursue these two and stop. I do not believe another generic transformer/ensemble iteration has a realistic path to +0.005–0.015. A +0.005 legitimate gain remains plausible; +0.015 is a stretch and would require a strong retrieval signal or a substantial temporal mismatch. There is not enough evidence to accuse the current leaderboard leader of leakage.
