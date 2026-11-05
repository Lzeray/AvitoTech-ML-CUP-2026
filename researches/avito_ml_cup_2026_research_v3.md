# Avito ML Cup 2026 — revised research plan (v2)

**Research date:** 2026-11-05  
**Baseline:** validation 0.38338; public 0.37781  
**Constraint:** strictly past-only, no test pseudo-labels, no future/test aggregates, own implementation, permissive licenses only.

## Executive decision

I would change the next experiment. The most promising new hypothesis is not another feature family: **the current full ListMLE may be training on arbitrary order inside binary-label tie groups**.

Training candidates are in production-ranker order, while labels are binary and evaluation only distinguishes positive from negative. If the loss sorts by label but preserves the original order among ties, a one-positive feed does not just teach the model to put the positive first. Full ListMLE also teaches it to reproduce the order of the remaining negatives. There are 95 such negatives in a typical 96-candidate feed. That order is not ground truth for this metric; in train it is the production ranker's order, while validation/test are shuffled.

This is a conditional hypothesis: inspect the actual loss implementation first. If it already marginalizes tied permutations, this hypothesis is false. If it does not, I would put a **tie-invariant partitioned Plackett–Luce loss** ahead of all remaining architecture experiments.

The second bet is a **MIND-lite candidate-conditioned multi-interest memory**: compress all 256 history events into a small bank of diverse interest slots, then let each candidate select its relevant slot. This is different from feeding 256 raw tokens to the transformer, which has already failed.

The third bet is a **latent target-channel model** that treats event_type × event_source as candidate-conditioned evidence channels and learns which channels predict the hidden target set. This is more targeted than ordinary event/source embeddings or averaging one prototype per type.

**Score realism:** 0.385 public is not mathematically out of reach without leakage, but it is a stretch. The required validation improvement is roughly +0.008 to +0.011. I would not expect one experiment to supply all of it. A real improvement would probably require the loss correction plus one genuinely new history signal. Scores above 0.385 are not evidence of leakage by themselves.

---

## 1. Diagnosis — revised interpretation of the four puzzles

### 1.1 Why d=64 helped; why longer training helps while more data does not

**Inference:** d=64 is acting as a useful information bottleneck and is easier to optimize under weak, biased supervision. Wider/deeper models can fit more of the production-ranker structure, noisy event semantics, and split-specific embedding variation. The monotonic gain from 100k to 400k steps suggests the compact model was still learning useful signal; it does not show that capacity is the bottleneck.

A new possible contributor is the loss-ordering issue in Section 2. If ListMLE preserves the original order within equal-label groups, longer training can improve prediction of the production ordering of negatives as well as true relevance. d=64 may suppress this nuisance task more effectively than d=128. That is plausible, not established.

“More data does not help” is unsurprising if the added observations repeat the same logging policy and the same tie-order convention. The number of feeds overstates the number of independent preference observations: positives are sparse, users/items repeat, and all candidates in one feed share context. A small randomized validation set can be unusually valuable because it changes the observation mechanism.

**Refutation tests:** compare d=64 and d=128 under the tie-invariant loss; inspect train/val loss by date and label-count bucket; and measure whether the current model’s negative-only ordering correlates with original production position after conditioning on features.

### 1.2 Why a small randomized validation set helps

**Inference:** it supplies a different ranking supervision regime, not merely more examples. Randomized candidate order removes the production order as a stable within-feed tie-breaker. Fine-tuning can therefore undo some of the ranking function's dependence on the logging ranker.

The current fine-tuning protocol may itself be suboptimal if it uses full ListMLE on a once-shuffled validation list: it can replace a systematic production-order tie-break with a fixed random tie-break. A tie-invariant objective avoids both. This makes the randomized validation set more useful without requiring more labels.

Do not assume that the entire validation gain is position-bias correction. It may be correction of the *ranking target*: train has implicit total-order supervision; validation has binary relevance.

**Refutation tests:** test whether the current ListMLE is tie-order sensitive; compare fixed-shuffle and per-epoch-shuffle fine-tuning; and check whether the gain survives separate validation dates and paired feed bootstrap.

### 1.3 Is 0.383 near the one-positive noise ceiling?

No useful Bayes ceiling can be inferred from the aggregates alone. The supplied data do not reveal \(P(y=1\mid x)\), repeated outcomes under identical conditions, or the fraction of positives that are fundamentally unpredictable.

Scale checks:

- For one positive uniformly random among 96 candidates, expected NDCG is about **0.2118**. For 104 candidates it is about **0.2071**. This is a random-ranking reference, not a noise ceiling.
- 75% of feeds have exactly one positive. Given mean 1.52 positives/feed, the remaining 25% average about 3.08 positives/feed (including any zero-positive feeds).
- On a feed with one positive, NDCG is \(1/\log_2(r+1)\). A positive at rank 5 scores about 0.387. Thus 0.39 is roughly “rank 5 on average” in the highly simplified one-positive case. The real aggregate mixes one-positive and multi-positive feeds and varying candidate counts.

**Inference:** 0.39 would mean the observable features carry substantial ranking information. It would not mean the model has reached the ceiling. Estimate practical headroom with cross-fitted repeated-context or feature-bucket oracles; do not infer it from training accuracy.

### 1.4 What information is most likely still missing?

1. **The correct supervision geometry.** The target is an unordered positive set and an unordered negative set, not a total permutation. This is the most important new hypothesis.
2. **Candidate-specific selection among multiple user interests.** A single pooled history vector or a shared attention context can blur distinct interests. A candidate should select which interest in the history is relevant.
3. **Which event channels predict the hidden target.** The label is “any event from a hidden target set.” The 11 event types and 31 sources can be treated as weakly supervised channels whose predictive utility is learned from the candidate labels.
4. **History reliability.** Events differ in reliability and recency. A view-like event and a high-intent event should not necessarily contribute equally; the model should learn reliability gates rather than just embed event/source IDs.
5. **Feed-level target cardinality.** A feed with one positive may need an exclusive-choice ranking function, while a feed with several positives may need a broader relevance function. The count is observable in training labels and might be predictable from feed context at inference.

---

## 2. Ranked experiments

Gain ranges below are **planning estimates**, not published results. They are absolute validation NDCG changes against 0.38338. Your paired 95% interval is about ±0.0015, so treat small single-run gains as noise until repeated.

### #1 — Tie-invariant partitioned Plackett–Luce loss

**Why this is the lead experiment.**

For binary labels, the correct supervision is a two-level partition:
\[
P=\{i:y_i=1\},\qquad N=\{i:y_i=0\},\qquad P\succ N.
\]
The ordering inside \(P\) and inside \(N\) is unknown and irrelevant to binary NDCG. Full ListMLE instead evaluates one total permutation. If its stable sort preserves candidate order inside ties, it silently supervises the production order among negatives (and positives).

This directly matches the issue studied by Ma et al., *Learning-to-Rank with Partitioned Preference: Fast Estimation for the Plackett–Luce Model* (AISTATS 2021). They formalize ordered partitions with unknown within-partition order and give a scalable likelihood estimator. This is not the same as LambdaLoss: it is a probabilistic marginal likelihood for a partial ranking.

**First: inspect the current implementation.** Confirm:
- whether labels are sorted with a stable sort;
- whether equal-label items retain their input order;
- whether every ListMLE suffix term is included after all positives have been placed;
- whether train candidates are passed in original production order;
- whether validation tie order is fixed by the one-time shuffle or re-randomized.

If within-tie permutations are already marginalized, do not run this as a “fix.”

**Exact objective.** Under a Plackett–Luce random-utility model, minimize the negative log probability that all positives occupy the first \(m=|P|\) ranks, in any order. Let \(A\subseteq P\) be the subset of positives already selected. Define:
\[
D(A)=\log\left(\sum_{j\in N}e^{s_j}+\sum_{i\in P\setminus A}e^{s_i}\right).
\]
Set \(F(\varnothing)=0\). For every \(i\in P\setminus A\):
\[
F(A\cup\{i\}) =
\operatorname{logaddexp}\left(
F(A\cup\{i\}),
F(A)+s_i-D(A)
\right).
\]
Then:
\[
\mathcal L_{\text{set-PL}}=-F(P).
\]
This sums the Plackett–Luce probabilities of every positive ordering and stops once all positives have been chosen. It imposes no ordering among negatives. For \(m=1\), it reduces exactly to softmax cross-entropy over all candidates:
\[
\mathcal L=-s_{pos}+\log\sum_j e^{s_j}.
\]

**Practical implementation.**
- Compute `logsumexp(scores_neg)` once per feed.
- Enumerate positive subsets with bit masks. Cache \(D(A)\) for each mask.
- Pseudocode:
```python
dp = {0: 0.0}                         # mask -> log probability mass
for mask in masks_sorted_by_popcount:
    remaining = positives_not_in(mask)
    log_den = logaddexp(logsumexp(neg_scores),
                        logsumexp(scores[remaining]))
    for i in remaining:
        nxt = mask | (1 << i)
        dp[nxt] = logaddexp(dp.get(nxt, -inf),
                            dp[mask] + score[i] - log_den)
loss = -dp[(1 << m) - 1]
```
- Complexity is \(O(m2^m)\) transitions plus subset denominators; memory is \(O(2^m)\). In 75% of feeds \(m=1\), so the common case is trivial.
- Use exact DP for \(m\leq 12\). For larger \(m\), either use the numerical-integration estimator from Ma et al. or a clearly marked pairwise-softplus fallback; log how many feeds use the fallback.
- For \(m=0\), there is no within-feed ranking target. Skip the ranking loss for that feed, or add a separate feed-level zero-positive auxiliary loss; do not invent a positive.
- Average per-feed loss, not per-candidate loss, to preserve the metric’s per-feed weighting.

**Required ablation matrix.**
A. Exact reproduction of current ListMLE.  
B. Current ListMLE, but randomly permute candidates within each equal-label group every epoch (keep each candidate’s original `pos` attached to it if used by the additive train-only position term).  
C. Set-PL partitioned likelihood above.  
D. C plus random candidate row permutation each epoch, with all features and train-only position values permuted together.

Run A/B/C first with one seed and 50k–100k steps; if one wins, run three seeds. Do not change architecture, optimizer, or val fine-tuning at the same time.

**Why no leakage / license.** Uses only the existing labels and candidate scores. It does not use test labels, future histories, or test statistics. Implement the DP in the existing PyTorch code; no new dependency or pretrained model. The AISTATS paper motivates the likelihood; implement your own version rather than importing code with an uncertain license.

**Cheapest test / hardware.** First write a synthetic unit test proving the loss is invariant to permutations within positive and negative groups and that \(m=1\) equals softmax CE. Then inspect the current loss. A 50k-step run should be roughly 11 minutes at the reported 2,400 feeds/s, plus overhead; 100k is roughly 22 minutes. GPU memory should be essentially unchanged. The DP is tiny for the observed positive counts.

**Expected gain / confidence.** If current ListMLE preserves the original tie order: **+0.0015 to +0.0040 validation**, medium-high confidence. If the current implementation already randomizes/marginalizes ties: **0 to +0.0005**, low confidence.

**Kill criterion.** No >0.001 paired improvement after 100k steps, no repeat across seeds, or no stable gain on at least two of the three validation dates.

**Most likely failure.** The existing implementation already randomizes ties, or production order among negatives is actually a useful proxy signal that the model has learned to exploit. Also, the simple PL choice model may be less well matched to NDCG than expected.

### #2 — MIND-lite candidate-conditioned interest memory over all 256 history events

**Hypothesis.** The failed 256-token experiment does not rule out useful information in older history. It rules out simply exposing 256 noisy tokens to the current attention stack. Compressing the sequence into a small number of distinct interest slots may preserve long-term preferences while controlling noise.

DIN demonstrates candidate-specific activation over behavior history. MIND goes further: it clusters a user’s history into multiple interest vectors and uses label-aware attention so a target item chooses its relevant interest. This is a direct conceptual fit for a feed with many candidates and diverse user histories.

**Architecture.**
1. For each history event \(j\), encode:
   - item embedding;
   - event_type and event_source embeddings;
   - category embedding;
   - ordinal recency bucket derived from newest-first history index \(j\);
   - missing-item-embedding mask.
2. Apply a learned reliability gate:
   \[
   v_j=\sigma(g_v(x_j))\odot W_vx_j.
   \]
   This suppresses unreliable events before aggregation. Optionally apply an output gate after attention. A 2026 industrial-ranking preprint, ReST, proposes this dual-gated design to address noisy behavior tokens; treat it as a design hypothesis, not proof of transfer.
3. Route all 256 events into \(K=8\) interest slots using 1–2 rounds of soft clustering/dynamic routing. Initialize from learned slot queries. Add a light diversity penalty so all slots do not collapse to the same history centroid.
4. For each candidate \(c\), compute label-aware attention over slots:
   \[
   a_{ck}=\operatorname{softmax}_k(c^\top W h_k/\tau),\qquad
   h_c=\sum_k a_{ck}h_k.
   \]
   Score candidate from `[baseline candidate representation, h_c, max_k similarity, entropy(a_c)]`.
5. Keep the existing d=64 scorer as a residual backbone: \(s_c=s_c^{base}+\gamma\Delta s_c\), with \(\gamma\) initialized near zero.

**Important distinction from the failed 256-token experiment.** The model never runs candidate attention over all 256 tokens. It first compresses 256 events into 8 distinct slots, then each candidate selects relevant interests. Also, unlike simple event-type means, the clusters are learned from the entire history and may represent cross-category interests.

**Cheapest test.**
- Run a small validation-only prototype on 2k–5k feeds: construct 8 interest slots and check that slot entropy/diversity is non-degenerate.
- Train one seed for 50k–100k steps with the same train/val protocol; keep the baseline representation as a residual.
- Add the value gate only after the interest-slot branch is shown to add signal, to avoid confounding.
- Expected GPU memory: try batch 16 first, then 32; K=8 makes the extra attention small. Target <7.5 GB VRAM with AMP. Runtime roughly 25–45 minutes for 100k steps if throughput is near baseline.

**Leakage / license.** Uses only the per-feed supplied history, in its existing order, and the candidate’s embedding. No future feed or pseudo-label. Implement the routing and gates from scratch in the existing PyTorch stack; do not use external weights or copy a non-commercial implementation.

**Expected gain / confidence.** **+0.0005 to +0.0022 validation**, medium confidence.

**Kill criterion.** Interest slots collapse (very low effective slot count), the branch gives <0.0005 on a validation-only residual probe, or the 100k-step model fails to beat baseline across two seeds.

**Most likely failure.** Current candidate-to-history cross-attention already approximates label-aware attention; 256 history may simply contain too little additional signal, or the ordinal sequence index may be a poor proxy for actual time.

### #3 — Latent target-event-channel model (event_type × event_source noisy-OR)

**Hypothesis.** The target label is explicitly defined as “any event from a hidden target set.” The history exposes 11 event types and 31 sources. Rather than asking a generic transformer to discover the useful channels implicitly, learn which behavior channels provide candidate-specific evidence for the hidden target.

This is not just adding event-type prototypes or more categorical embeddings. It is a structured model of *candidate-to-history evidence by channel*, supervised by the binary target.

**Features.** For candidate \(c\) and history channel \(g=(type,source)\), compute:
- `max_sim_g`: maximum cosine between candidate embedding and history item embeddings in channel \(g\);
- `top3_logmeanexp_g`: soft maximum over the three nearest history events in \(g\);
- `top1_rank_g`: ordinal history position of the nearest event;
- `count_g`, `unique_item_count_g`;
- optional category match and exact item-ID match.
Start with 11 event types and factorize source effects; only expand to 341 type-source combinations where support is sufficient.

For history event \(j\), use ordinal decay:
\[
q_{cj}=\operatorname{cos}(e_c,e_j)-\lambda_g\log(1+rank_j).
\]
Then aggregate within each channel:
\[
m_{cg}=\tau_g\log\sum_{j\in g}\exp(q_{cj}/\tau_g).
\]

**Structured target model.**
\[
h_{cg}=\operatorname{softplus}(\operatorname{MLP}_g[m_{cg},count_g,rank_g,category\_match]),
\]
\[
\eta_{cg}=\operatorname{softplus}(a_{type(g)}+b_{source(g)}+u_{type(g)}^\top v_{source(g)}),
\]
\[
p(y_c=1)=1-\exp\left(-\sum_g \eta_{cg}h_{cg}\right).
\]
This is a noisy-OR / competing-evidence construction: multiple channels can support a positive. Apply L1 or group-sparsity regularization to the channel weights so weak channels do not all receive arbitrary importance. Train with candidate BCE or add the resulting logit as a residual to the baseline ranker. Use the tie-invariant set loss for the ranking head if #1 wins.

**Cheapest test.**
- On validation first, compute candidate-to-history cosine top-k summaries for 11 event types (not all 341 source combinations).
- Fit a small regularized logistic/MLP residual model to baseline logits; evaluate per date and by history coverage.
- Only if it adds signal, expand source factorization and run the full feature/model path.
- Feature generation for 14.4k validation feeds is feasible in batches on the GPU; candidate×history tensor is at most about `96×256×128` per feed before batching. Stream the training features; do not materialize all candidate rows in RAM.
- Target 20–60 minutes for the validation probe and <2 hours for a streamed train feature pass, subject to I/O.

**Leakage / license.** Uses only each feed’s attached history and candidate features. No future feed, no test label, no pseudo-label, no external data. Implement with the existing PyTorch/NumPy stack.

**Expected gain / confidence.** **+0.0005 to +0.0025 validation**, medium-low confidence. It is most promising if a small subset of event types/sources shows stable candidate-conditioned lift on randomized validation.

**Kill criterion.** No incremental validation signal over existing candidate-history similarities; selected channel weights are unstable across folds/dates; or the top-k similarity features are almost entirely redundant with the current 49 engineered features.

**Most likely failure.** The target event set may not correspond to any stable history event channel, or the current cross-attention already learns the same channel selection.

### #4 — Positive-cardinality-conditioned mixture of rankers

**Hypothesis.** The one-positive regime (75% of feeds) and the multi-positive regime (the remaining 25%) may have different ranking structure. One-positive feeds are closer to an exclusive choice; multi-positive feeds may reflect broader intent. A single scoring head may average these regimes.

**Algorithm.**
1. Add a feed-level label-count target: classes `0`, `1`, `2`, `3–4`, `5+` (adjust bins after inspecting the histogram).
2. Predict the count class from feed context and permutation-invariant candidate summaries: user embedding, history summary, candidate count, category distribution, max/mean/entropy of baseline logits, top-score gaps, and pooled candidate representations.
3. Add two small candidate-score residual experts:
   - `exclusive_head`: tuned on one-positive feeds;
   - `broad_head`: tuned on multi-positive feeds.
4. Gate them using the predicted feed-level count distribution:
   \[
   s_{ci}=s_{base,ci}+p_{one}(q)\Delta s_{exclusive,ci}
   +p_{multi}(q)\Delta s_{broad,ci}.
   \]
5. Train the count head with cross-entropy and ranking heads with the same binary set-ranking objective. Use ground-truth counts only in training; use predicted counts at inference.

**Cheapest test.** Before touching the NN, train a cross-validated CatBoost count classifier on feed-level features and baseline OOF summaries. Measure multiclass log-loss and AUC for `one` vs `multi`. If it cannot predict the regime beyond a trivial baseline, kill this idea. If it can, add the auxiliary head and experts to one d=64 seed.

**Leakage / license.** Count labels are derived from the training feed’s own labels. At inference the count is predicted from feed inputs, never read from test labels. Existing CatBoost/PyTorch stack only.

**Expected gain / confidence.** **+0.0002 to +0.0012 validation**, low-medium confidence.

**Kill criterion.** `one` vs `multi` AUC is near chance on held-out validation, or the gated experts do not add >0.0005 paired NDCG.

**Most likely failure.** Positive cardinality is mostly irreducible event noise and is not predictable from the supplied context. The experts may also simply relearn the same ranking function.

---

## 3. Fast diagnostics — run before the expensive experiments

1. **ListMLE tie-order audit (highest priority, 15–30 min).** For 100 feeds, print the exact candidate permutation passed to ListMLE after label sorting. Verify whether the 0/1 groups preserve production position. Compare loss on the same scores under 20 random permutations within each label group. Also inspect gradient norms from positive-vs-negative and within-negative terms. If the loss is not invariant, #1 moves to first place (already ranked first).
2. **Inference permutation-equivariance test (15 min).** For 100 validation feeds, permute candidate rows 10 times, map scores back by candidate ID, and compare. A permutation-equivariant ranker should give identical per-candidate scores up to numerical tolerance. If not, find accidental row-index/position features, candidate positional embeddings, or normalization done before ID alignment. Test this separately from legitimate `pos` used only during training.
3. **Positive-count predictability (30–60 min).** Plot `num_pos` histogram and test one-vs-multiple count prediction from baseline OOF summaries and feed features. This decides whether #4 deserves GPU time.
4. **Event-channel lift (30–90 min).** For each event type/source, report support, candidate-to-history top-k similarity, positive-vs-negative distributions, and validation lift conditional on baseline score decile. This tests whether #3 has genuinely new information.
5. **Embedding-frame audit (30–60 min).** Keep the previous Procrustes test as a cheap diagnostic, not a top-ranked modeling idea. Test train↔validation held-out shared-ID alignment first. Only promote alignment if held-out cosine improves materially and downstream validation changes in the same direction.

---

## 4. Leakage analysis — diagnostic only, never submit

The most dangerous leak routes are still:

- **Future history:** the attached 256-event sequence may include interactions occurring after the feed, or a merged user history may cross feed timestamps. There are no event timestamps in the supplied history, so audit how the organizers constructed the snapshot.
- **Future item statistics or embeddings:** vectors and f4/f5 may have been generated using interactions after the feed.
- **Full-window endorsement/exposure:** candidate appearance counts built from all validation/test feeds can leak later popularity into earlier feeds. The RecSys Challenge 2024 FeatureSalad paper explicitly separates prior-only endorsement from future-aware endorsement and labels future trendiness/total pageviews as leakage.
- **Original row order or IDs:** candidate order, feed order, per-split embedding row indices, or stable ID assignment may correlate with labels even after visible candidate shuffling.
- **Public/private temporal asymmetry:** public is the earliest ~30% of test. A feature built from the full test interval can inject later-period information into public feeds and fail on private feeds.
- **Scoring or selection issues:** repeated public submissions, accidental split contamination, or metric implementation differences can make leaderboard movement unreliable.

**Validation tests:**
- Make prior-only and all-validation-feed item-exposure features; compare them strictly as diagnostics. A large uplift from all-feed counts estimates how much future exposure can leak.
- For each feed, search later history snapshots for its candidate items. Report positive/negative hit rates and future-history-only ranking performance; never submit this feature.
- Train a red-flag model using only row index, feed order, item ID hash, embedding row index, and timestamp. Strong performance demands an audit.
- Re-run validation after candidate permutation and ID permutation. Model predictions should be invariant to candidate row permutation and insensitive to arbitrary ID renumbering.
- Reproduce the public/private split on validation: earliest 30% versus remaining 70%. A large gap is evidence of temporal or ordering effects, not proof of leakage.
- Add an automated assertion to every feature builder: maximum source timestamp must be strictly earlier than the target feed timestamp.

The official RecSys Challenge 2025 site confirms that the challenge included open and hidden downstream tasks and that its dataset is CC-BY-NC. Do not reuse that dataset or code in this competition. The general lesson is to distinguish a paper’s method from the data/code license.

---

## 5. One-week execution plan

### Day 1 — inspect the objective before changing the model
- Audit the ListMLE implementation and tied-group sort behavior.
- Run the permutation-equivariance test.
- Implement unit tests for the set-PL loss: one-positive equivalence to softmax CE; invariance to permutation within positive/negative groups; finite gradients for \(m=0,1,2,12\).
- Do not launch the already-running architecture experiments early just to make room for this; compare when they finish.

### Day 2 — objective experiment
- Run current ListMLE vs random-tie ListMLE vs set-PL at 50k–100k steps.
- Keep the model, seeds, optimizer, position-logit handling, and all features fixed.
- Evaluate fixed validation predictions, paired feed bootstrap, and per-date slices.
- If the gain is stable, fine-tune with set-PL on randomized validation.

### Day 3 — history memory prototype
- Build 8 interest slots from all 256 history events.
- Test slot diversity and candidate-conditioned slot selection before full training.
- Train one residual d=64 model for 50k–100k steps.
- Do not add the channel model at the same time.

### Day 4 — event-channel probe
- Compute 11 event-type candidate-history similarity groups.
- Fit a small residual model against frozen baseline logits.
- Only expand event_source factorization if the type-level probe has stable validation lift.

### Day 5 — cardinality test and selective combination
- Fit the count classifier.
- Promote #4 only if the one-vs-multi signal is predictive.
- Combine only experiments that win independently. Do not tune ensemble weights on the same validation predictions and treat the result as confirmed.

### Day 6 — replicate and stress-test
- Run three seeds of the best objective/architecture combination.
- Report mean and paired confidence intervals; slice by date, feed size, positive count, item-history coverage, and user-history length.
- Compare against the known-good 0.38338 validation baseline.

### Day 7 — freeze
- Rebuild from a clean checkout and reproduce the winning validation predictions.
- Verify candidate-order invariance, time cutoffs, no future history, and no test-statistic dependency.
- Save configs, seeds, package versions, feature manifests, split IDs, and prediction files for organizers.

---

## 6. Research evidence — sources opened

### Directly relevant to the new loss

**Ma et al. (AISTATS 2021), “Learning-to-Rank with Partitioned Preference: Fast Estimation for the Plackett–Luce Model.”** The paper defines ordered relevance partitions whose within-partition ordering is unknown, exactly the structure of binary relevance groups. It discusses why exact PL likelihood marginalization is difficult and gives a numerical integration method with \(O(N+MS)\) complexity. This is the strongest methodological justification for the new loss.  
https://proceedings.mlr.press/v130/ma21a.html

### Directly relevant to candidate-conditioned history

**Zhou et al. (KDD 2018), “Deep Interest Network for Click-Through Rate Prediction.”** DIN argues that a single fixed user vector bottlenecks diverse behavior and proposes a local activation unit that adapts the history representation to each candidate ad. It was evaluated on industrial-scale data and deployed by Alibaba. Your current cross-attention is already in this family; the opportunity is not merely “add attention,” but to add structured multi-interest memory and candidate-aware selection.  
https://www.kdd.org/kdd2018/accepted-papers/view/deep-interest-network-for-click-through-rate-prediction

**Li et al. (KDD 2019), “Multi-Interest Network with Dynamic Routing for Recommendation at Tmall.”** MIND clusters history into several interest vectors with dynamic routing, then uses label-aware attention so the target item chooses the relevant interest. This is the closest design precedent for compressing 256 noisy events into 8 useful slots.  
https://arxiv.org/abs/1904.08030

**Chen et al. (September 2026 preprint), “From Language to Behavior: Scaling Sequence Transformers for Industrial Recommendation Ranking with Rec-Native Designs.”** ReST identifies noisy implicit behaviors and proposes dual-gated attention: gate the value stream before aggregation and gate the resulting context after aggregation. It also emphasizes ordinal versus physical temporal structure and sparse ranking supervision. Treat it as a recent architecture lead, not as validated evidence on Avito.  
https://arxiv.org/abs/2609.01240

### Competition evidence and caution

**RecSys Challenge 2024 FeatureSalad, “Exploiting Contextual Normalizations and Article Endorsement for News Recommendation.”** This winning academic solution used impression-level ranking features, prior in-view endorsement, user-history similarity, and per-impression feature normalization. It explicitly distinguishes prior-only features from future-aware leaking variants. This remains useful context, but I am no longer making exposure counts the lead recommendation because your item-statistics experiment already had almost no incremental value.  
https://recsys.eb.dk/recsys-eb-dk/assets/pdf/papers/Alari.pdf

**Official RecSys Challenge 2025 program.** The challenge focused on universal behavioral profiles from heterogeneous event histories. Its workshop program includes the first-place contrastive transformer/embedding-ensemble solution, event-sequence autoencoding, recurrent profiles, state-space sequence encoders, graph models, and feature-fusion approaches. The official page lists the dataset as CC-BY-NC 4.0, so do not reuse its dataset or artifacts under your commercial-use constraint. The relevant transfer is architectural diversity, not its data.  
https://www.recsyschallenge.com/2025/

**Official RecSys Challenge winners list.** Confirms the 2024 academic FeatureSalad solution and the 2023 academic winner on distribution shift/pessimistic rescaling. This supports checking distribution shift, but your own stacking and z-score results suggest that postprocessing is not the first place to spend time.  
https://recsys.acm.org/challenges/

---

## 7. What I would stop doing for now

- **Do not prioritize exposure counts** unless an audit proves your existing item-statistics feature omitted causal candidate-list exposure. The likely incremental value is small given your +0.0001 result.
- **Do not prioritize a larger/deeper transformer** until the loss-ordering issue is resolved. Your own d=128/depth experiments argue against it.
- **Do not repeat raw 256-token attention.** The proposed interest memory is a compressed multi-interest representation, not a longer raw sequence.
- **Do not repeat generic event-type prototypes.** The proposed channel model is a sparse, candidate-conditioned latent target-channel decomposition.
- **Do not prioritize SVD/covisitation or another generic ensemble.** Coverage and previous experiments make their expected value lower than the four experiments above.
- **Do not treat leaderboard scores as proof of leakage.** First investigate data order, future history, and the public/private temporal gap with controlled validation diagnostics.

## Final recommendation

The order is **(1) inspect and fix ListMLE tie semantics, (2) multi-interest memory over the full history, (3) latent target-channel evidence, (4) cardinality-conditioned experts**.

If the ListMLE implementation currently preserves production order within tied labels, I would expect the first experiment to be the highest-return change available under your compute budget. If it already handles ties correctly, the strongest new bet becomes MIND-lite candidate-conditioned history memory.

I would keep the 0.385 public target alive, but I would demand a stable +0.002 or larger validation improvement from a genuinely new signal before believing that the remaining gap can be closed legitimately.
