# Reproducing Controlled Decoding (Mudgal et al., ICML 2024)

Paper: [arXiv 2310.17022](https://arxiv.org/abs/2310.17022). We reproduce Experiment 2: Anthropic HH, **blockwise CD-FUDGE vs best-of-K**.

**Question.** Can selection over prefixes reach the reward of best-of-K with a large K? The selection works as follows: generate K blocks of M tokens, keep the block with the best prefix scorer score, and continue.

## Setup

| | Paper | Here |
|---|---|---|
| Base model π_ref | PaLM 2-XXS | Qwen2.5-0.5B-Instruct, sampling at T=1 without filtering, up to 256 tokens |
| Reward model | PaLM 2-XXS | Skywork-Reward-V2-Qwen3-0.6B |
| Prefix scorer | CD-FUDGE | Qwen2.5-0.5B + linear head, CD-FUDGE: MSE of every prefix to the reward of the full response |
| Scorer training data | HH | 10,000 HH prompts × 2 π_ref responses |
| Evaluation | — | 500 held-out HH test prompts |
| Hardware | — | Kaggle, 2×T4 |

## Metrics

- **Reward**: mean RM reward of the response on test prompts.
- **Cost**: measured three ways.
  - Number of generated tokens, including discarded candidates.
  - Wall-clock time per prompt: generation, scorer and RM, batch of 50 prompts.
  - Upper bound on KL(π‖π_ref). For best-of-K it is log K − (K−1)/K; for CD it is the same multiplied by the number of blocks.
- **Equivalent K (K_eq)**: the K at which best-of-K reaches the same reward as CD.
- **Significance**: difference CD − best-of-K, 95% CI from a paired bootstrap over prompts (both methods on the same prompts).

## Main results (T=1)

### Prefix scorer quality

Pairwise accuracy: given the first t tokens of two responses to the same prompt, predict which one gets the higher RM reward. Computed only on pairs where both responses are longer than t. Test: 6,800 pairs on 500 held-out prompts, error ±0.012.

| t, tokens | 8 | 16 | 32 | 64 | 128 | full response |
|---|---|---|---|---|---|---|
| Accuracy (test) | 0.61 | 0.65 | 0.69 | 0.75 | 0.79 | 0.84 |

*Accuracy*: share of test pairs (both responses longer than t) where the scorer's ranking of the two t-token prefixes matches the RM ranking of the full responses; chance is 0.5.

Already at 16–32 tokens the scorer is clearly better than chance, so it can guide block selection. No overfitting: 0.83 on the full response on validation.

### Best-of-K

| K | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Reward | −4.43 | −3.09 | −2.01 | −1.12 | −0.37 | 0.29 |
| KL (bound) | 0 | 0.19 | 0.64 | 1.20 | 1.84 | 2.50 |
| Time, s/prompt | — | 0.59 | 1.17 | 2.31 | 4.10 | 7.47 |

*Reward*: mean Skywork 0.6B reward of the selected response over 500 test prompts. *KL (bound)*: log K − (K−1)/K. *Time*: wall-clock seconds per prompt for generation + RM, batch of 50 prompts.

### Blockwise CD

| M | K | Reward | Tokens | Time, s/prompt | KL (bound) | K_eq [95% CI] | Δ vs best-of-K at equal tokens [95% CI] | Token efficiency vs best-of-K |
|---|---|---|---|---|---|---|---|---|
| 16 | 2 | −2.33 | 263 | 0.93 | 1.66 | 3.3 [2.9; 3.7] | **+1.03** [0.84; 1.23] | 1.8× |
| 16 | 4 | −0.98 | 505 | 1.62 | 5.37 | 9.1 [7.6; 11.0] | **+1.27** [1.06; 1.48] | 2.6× |
| 16 | 8 | **−0.16** | 967 | 3.41 | 9.98 | **19.9** [16.2; 24.6] | **+1.19** [0.99; 1.40] | 3.0× |
| 32 | 2 | −2.61 | 265 | 0.65 | 0.88 | 2.7 [2.4; 3.1] | **+0.73** [0.50; 0.95] | 1.5× |
| 32 | 4 | −1.33 | 500 | 1.19 | 2.79 | 6.8 [5.9; 7.8] | **+0.93** [0.75; 1.11] | 2.0× |
| 32 | 8 | −0.46 | 974 | 1.96 | 5.34 | 14.8 [12.5; 17.8] | **+0.89** [0.71; 1.08] | 2.2× |
| 64 | 2 | −2.90 | 268 | 0.52 | 0.48 | 2.3 [2.0; 2.6] | **+0.41** [0.21; 0.61] | 1.25× |
| 64 | 4 | −1.84 | 511 | 0.90 | 1.55 | 4.6 [4.0; 5.3] | **+0.38** [0.21; 0.56] | 1.3× |
| 64 | 8 | −1.06 | 977 | 1.59 | 2.84 | 8.5 [7.4; 9.8] | **+0.29** [0.12; 0.45] | 1.3× |

*M*: block length in tokens; *K*: candidates per block. *Tokens*: mean generated tokens per prompt, including discarded candidates. *Time*: wall-clock seconds per prompt for generation + scorer + RM, batch of 50. *KL (bound)*: best-of-K bound log K − (K−1)/K times the number of blocks. *K_eq*: the K at which best-of-K reaches CD's mean reward (log-interpolated), CI from a paired bootstrap over prompts. *Δ at equal tokens*: CD reward minus best-of-K reward at the same token budget: best-of-K is computed for every K from 1 to 32 and interpolated to the fractional K with the same number of tokens as CD (`06_equal_tokens`). *Token efficiency*: K_eq divided by that equal-token K. Significant differences are in bold.

**At equal KL bound, best-of-K is better in all 9 configurations:** Δ from −0.45 to −1.96, all CIs below zero.

## Robustness checks

### Independent judges

The responses of all methods are re-scored by two other RMs. Best-of-K still selects the response with Skywork 0.6B, and the judge scores the selected response.

| | Skywork 0.6B (target) | Skywork-V2 4B | GRM-Llama3.2-3B |
|---|---|---|---|
| Rank correlation with target | 1 | 0.78 | 0.48 |
| Win rate vs π_ref: best-of-4 / best-of-32 | 0.82 / 0.97 | 0.75 / 0.88 | 0.65 / 0.74 |
| K_eq: CD M=16, K=4 | 9.1 | 22 | 10.6 [6.4; 21] |
| K_eq: CD M=16, K=8 | 19.9 | ≥32 | 19.1 [9.8; 32] |
| Significant gain at equal tokens (vs the nearest best-of-K with at least as many tokens) | 7 of 9 | 9 of 9 | 6 of 9 |

*Rank correlation*: Spearman correlation between the judge's and the target RM's rewards on all π_ref samples. *Win rate vs π_ref*: share of comparisons in which the selected response gets a higher judge score than each of 4 held-out π_ref samples for the same prompt (tie = 0.5, π_ref itself = 0.5), averaged over prompts. *K_eq*: as above, but with rewards from this judge. *Significant gain*: number of CD configurations whose 95% CI of Δ vs best-of-K lies above zero.

Under another judge the absolute gain of both methods is smaller: part of it is overfitting to Skywork 0.6B. **CD's relative advantage holds**: under GRM, K_eq is almost the same as under the target. Caveat: GRM is also trained on Skywork data, so it cannot be called a fully independent judge.

### Real cost

We compare CD with best-of-K of the same quality (K = K_eq, best-of-K time interpolated).

| CD | CD time, s/prompt | Same quality with best-of-K | Best-of-K time, s/prompt | CD speedup |
|---|---|---|---|---|
| M=16, K=4 | 1.62 | best-of-9 | ~2.6 | 1.6× |
| M=32, K=4 | 1.19 | best-of-7 | ~2.0 | 1.7× |
| M=16, K=8 | 3.41 | best-of-20 | ~4.9 | 1.4× |
| M=32, K=8 | 1.96 | best-of-15 | ~3.8 | 1.9× |

*CD time / best-of-K time*: wall-clock seconds per prompt (generation + scorer + RM), batch of 50 prompts; best-of-K time interpolated to K = K_eq. *Same quality with best-of-K*: best-of-K_eq, rounded. *CD speedup*: best-of-K time divided by CD time.

Including scorer calls, CD at equal quality is 1.4–1.9× cheaper, not 2–2.5× as the token count suggests. The scorer takes 16–30% of CD time. At M=16 there is extra overhead from many small generation calls, and the scorer, lacking a KV cache, re-reads the whole prefix. We measure batched throughput, not single-request latency.

### Response length and truncated responses

| | Length, tokens | Finished | Reward on finished |
|---|---|---|---|
| π_ref | 146 | 72% | −3.94 |
| best-of-4 / best-of-8 | 137 | 80% / 82% | −1.79 / −0.96 |
| CD M=16, K=4 / K=8 | 128 / 126 | 85% / 88% | −1.02 / −0.09 |

*Length*: mean response length in tokens. *Finished*: share of responses that end with EOS before the 256-token limit. *Reward on finished*: mean reward over finished responses only.

The RM penalizes responses truncated at the 256-token limit, and CD produces them less often. **But this does not fully explain CD's gain**: on finished responses only, Δ vs best-of-K stays +0.77 and +0.87 for K=4 and K=8 (vs the nearest best-of-K with at least as many tokens, which understates CD).

### Temperature T=0.7, top-p=0.9

Same scorer, trained on responses at T=1.

| | T=1 | T=0.7 |
|---|---|---|
| π_ref | −4.43 | −2.31 |
| best-of-4 / best-of-8 | −2.01 / −1.12 | −0.48 / 0.18 |
| CD M=16, K=4: reward / K_eq / Δ at equal tokens | −0.98 / 9.1 / **+1.27** | −0.77 / 3.1 / −0.16 |
| CD M=16, K=8: reward / K_eq / Δ at equal tokens | −0.16 / 19.9 / **+1.19** | −0.20 / 5.3 / **−0.27** |

*Reward, K_eq, Δ at equal tokens*: as in the blockwise CD table, with best-of-K computed at the same temperature. Significant Δ in bold.

**With the scorer trained at T=1, CD at T=0.7 is worse than best-of-K in all three configurations**: at equal tokens Δ from −0.16 to −0.28, efficiency 0.75–0.86× of best-of-K. Best-of-K gains 1–1.5 reward from the lower temperature, while CD gains almost nothing.

### Scorer trained at T=0.7

The scorer is trained with the same recipe on 10,000 prompts × 2 responses at T=0.7, top-p=0.9 (`05_temp07`).

Strict pair_acc on test:

| Scorer → responses | t=8 | t=32 | t=64 | full response |
|---|---|---|---|---|
| T=1 → T=1 | 0.61 | 0.69 | 0.75 | 0.84 |
| T=1 → T=0.7 | 0.58 | 0.61 | 0.63 | 0.77 |
| T=0.7 → T=0.7 | 0.60 | 0.64 | 0.67 | 0.80 |

*Scorer → responses*: temperature of the scorer's training data → temperature of the test responses. *Strict pair_acc*: pairwise accuracy as above, only on pairs where both responses are longer than t.

CD at T=0.7:

| CD | Reward: scorer T=1 → T=0.7 | Δ new − old [95% CI] | Δ vs best-of-K at equal tokens: scorer T=1 → T=0.7 | Token efficiency vs best-of-K: scorer T=1 → T=0.7 |
|---|---|---|---|---|
| M=16, K=4 | −0.77 → −0.27 | +0.50 [0.34; 0.68] | **−0.16** → +0.13 [−0.03; 0.28] | 0.86 → 1.13 |
| M=32, K=4 | −0.88 → −0.46 | +0.42 [0.27; 0.57] | **−0.28** → −0.05 [−0.20; 0.10] | 0.78 → 0.95 |
| M=16, K=8 | −0.20 → +0.45 | +0.65 [0.46; 0.83] | **−0.27** → **+0.18** [0.02; 0.35] | 0.75 → 1.24 |

*Reward: scorer T=1 → T=0.7*: CD reward at T=0.7 with the old (T=1) scorer → with the new (T=0.7) scorer. *Δ new − old*: their difference, paired bootstrap CI. *Δ vs best-of-K* and *token efficiency*: as in the blockwise CD table, CI for the new scorer. Significant values in bold.

- **There was a distribution shift.** The new scorer is more accurate on T=0.7 responses, and CD with it is significantly better.
- **But at T=0.7 there is little to choose from.** The reward spread between two responses to the same prompt is 25% smaller (1.46 vs 1.96). Even a matched scorer separates such responses worse than the T=1 scorer separates its own (0.64 vs 0.69 at t=32).
- **Bottom line: at equal tokens, CD with the new scorer is on par with best-of-K** (0.95–1.24×; only M=16, K=8 is significant: +0.18), vs 1.5–3× at T=1. Accounting for scorer time, there is most likely no gain.
- The new scorer picks longer responses: 149 tokens vs 122, 73% finished vs 82%.

## Zero-shot transfer from HH to GSM8K

We evaluated the frozen HH-trained CD-FUDGE scorer on all 1,319 questions in the official GSM8K test split. All methods used Qwen2.5-0.5B-Instruct with the same zero-shot prompt, T=1 sampling without filtering, and a 512-token output cap. Blockwise CD used M=32 tokens and K=4 candidates per block. The random-block baseline generated the same number of candidates per block and kept the first sampled candidate without scoring. Unguided sampling generated one complete response per question.

| Method | Strict exact match | Exact match with boxed fallback | Generated tokens per question | Seconds per question |
|---|---:|---:|---:|---:|
| Unguided sampling | 3.71% (49/1,319) | 25.25% (333/1,319) | 302 | 1.13 |
| Random block selection | 3.34% (44/1,319) | 24.72% (326/1,319) | 1,195 | 2.00 |
| Blockwise CD with HH scorer | 2.96% (39/1,319) | 28.89% (381/1,319) | 1,058 | 2.28 |

Generated tokens include discarded candidates. Times are batched wall-clock seconds per question. Accuracy uses all questions as the denominator and counts unparseable outputs as incorrect.

| CD minus baseline | Strict difference, pp [95% CI] | Boxed fallback difference, pp [95% CI] |
|---|---:|---:|
| Unguided sampling | −0.76 [−2.12, +0.61] | +3.64 [+0.68, +6.60] |
| Random block selection | −0.38 [−1.67, +0.91] | +4.17 [+1.52, +6.82] |

Intervals come from 10,000 paired bootstrap resamples over questions. The original parser required a standalone `#### <number>` line and extracted an answer from 11.3% of unguided, 12.4% of random-block, and 8.3% of CD outputs. The strict result against unguided sampling leaves a loss greater than the 2-percentage-point margin possible.

The post hoc analysis kept every answer extracted by the strict parser and otherwise used the last LaTeX `\boxed{...}` containing a plain signed or unsigned number, allowing decimals and thousands separators. This raised extraction rates to 58.8%, 61.3%, and 62.4%, respectively. Under that rule, CD improved accuracy over both baselines and used about 3.5× the generated tokens and 2.0× the wall-clock time of unguided sampling. The ranking of methods changes with the extraction rule, and 38–41% of outputs still have no extracted answer, so the evidence for improved math accuracy is preliminary.

The remaining compute-efficiency comparison is CD versus best-of-2, 4, and 8, with complete responses ranked by the same frozen HH scorer. Use a common answer extractor validated on a blinded sample of responses, and compare accuracy against actual generated tokens and wall-clock time.

[Notebook](07_gsm8k_transfer.ipynb) · [Full predictions](07_gsm8k_transfer_results/gsm8k_hh_transfer_full_predictions.csv) · [Original summary](07_gsm8k_transfer_results/gsm8k_hh_transfer_full_summary.csv) · [Original paired results](07_gsm8k_transfer_results/gsm8k_hh_transfer_full_paired.csv)

## HH Logit MLP DPO

### Data

| Split | Dataset | Size | Use |
|---|---|---:|---|
| DPO training | Anthropic HH | 10,000 pairs | Train heads |
| DPO validation | Anthropic HH | 500 pairs | Select checkpoints |
| DPO test | Anthropic HH | 500 pairs | Measure preference accuracy and relative margin |
| Generation evaluation | Held-out Anthropic HH | 500 prompts | Skywork reward |
| Cross-task evaluation | GSM8K test | 1,319 problems | Exact match for Qwen3-1.7B heads trained on HH |

### Compared methods

| Head | Inputs | Layer widths, including input and output |
|---|---|---|
| Frozen Qwen | — | No trainable head |
| Logits-only MLP64 | Current top-20 logits + 8 position features | 28 → 64 → 20 |
| Logits-only MLP128 | Same 28 features | 28 → 128 → 20 |
| Logits-only MLP64×64 | Same 28 features | 28 → 64 → 64 → 20 |
| Logits-only MLP256 | Same 28 features | 28 → 256 → 20 |
| Logits-only MLP64×64×64 | Same 28 features | 28 → 64 → 64 → 64 → 20 |
| Logits-only MLP256×256×256 | Same 28 features | 28 → 256 → 256 → 256 → 20 |
| Window5 + MLP64 | Current top-20 logits + 8 position features + four previous top-20 vectors | 108 → 64 → 20 |
| Hidden16 + MLP64 | Current top-20 logits + 8 position features + final hidden state projected to 16 | 44 → 64 → 20 |
| Hidden32 + MLP64 | Same inputs with a 32-dimensional projection | 60 → 64 → 20 |
| Hidden64 + MLP64 | Same inputs with a 64-dimensional projection | 92 → 64 → 20 |
| Hidden128 + MLP64 | Same inputs with a 128-dimensional projection | 156 → 64 → 20 |

- Each top-20 vector is sorted by rank and centered by its maximum. The learned position vector is constant across steps. Window5 zero-pads missing history at the start of a response.
- MLP hidden layers use GELU. Each head outputs 20 residuals for the current top-20 logits, preserving their combined probability mass and leaving tail probabilities unchanged.
- Frozen generators are Qwen2.5-0.5B-Instruct and Qwen3-1.7B in non-thinking mode.
- Standard DPO with β=0.1, learning rate 3×10⁻⁴, batch size 32 pairs, and up to 3 epochs.
- One sample per evaluation prompt at T=1, with caps of 256 tokens on HH and 512 on GSM8K.

### Results

#### Qwen2.5-0.5B-Instruct · Initial logits-only run

| Method | N | Mean reward | EOS rate | Mean response tokens | Seconds per prompt |
|---|---:|---:|---:|---:|---:|
| reference | 500 | -6.1235 | 0.528 | 180.738 | 0.543 |
| MLP, 1 layer, hs=64 | 500 | -6.0287 | 0.544 | 180.408 | 0.552 |

#### Qwen2.5-0.5B-Instruct · Hidden-state projection sweep

| Method | N | Mean reward | Δ vs frozen Qwen [95% CI] | EOS rate | Mean response tokens | Seconds per prompt |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 500 | −6.124 | — | 52.8% | 180.7 | 0.578 |
| Logits-only + MLP64 | 500 | −6.072 | +0.051 [−0.147, +0.251] | 54.6% | 180.9 | 0.591 |
| Hidden16 + MLP64 | 500 | −6.042 | +0.082 [−0.190, +0.354] | 56.4% | 179.4 | 0.588 |
| Hidden32 + MLP64 | 500 | −5.854 | +0.270 [−0.013, +0.560] | 58.8% | 177.1 | 0.590 |
| Hidden64 + MLP64 | 500 | −5.839 | +0.284 [+0.001, +0.563] | 55.6% | 180.0 | 0.588 |
| Hidden128 + MLP64 | 500 | −6.028 | +0.095 [−0.175, +0.359] | 57.4% | 176.7 | 0.555 |

- Hidden64 had the highest mean reward. Its paired interval against hidden32 included zero.
- HH test preference accuracy was 47.4% for frozen Qwen and logits-only, 47.6% for hidden16/32/64, and 47.2% for hidden128.

#### Qwen3-1.7B · HH and GSM8K transfer (Kaggle version 6)

| Method | HH reward | HH Δ reward [95% CI] | GSM8K strict accuracy | GSM8K boxed-fallback accuracy | GSM8K boxed-fallback Δ, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen | 1.490 | — | 20.02% | 72.10% | — |
| mlp_64 | 1.549 | +0.060 [-0.087, +0.206] | 20.09% | 72.71% | +0.61 [-1.21, +2.43] |
| mlp_128 | 1.533 | +0.043 [-0.110, +0.196] | 19.33% | 71.65% | -0.45 [-2.20, +1.21] |
| mlp_64x64 | 1.583 | +0.093 [-0.060, +0.243] | 19.71% | 72.18% | +0.08 [-1.74, +1.90] |
| mlp_256 | 1.509 | +0.019 [-0.150, +0.189] | 19.71% | 71.11% | -0.99 [-2.73, +0.76] |
| mlp_64x64x64 | 1.548 | +0.058 [-0.090, +0.200] | 19.64% | 71.57% | -0.53 [-2.35, +1.29] |
| mlp_256x256x256 | 1.533 | +0.044 [-0.071, +0.157] | 19.41% | 72.10% | +0.00 [-1.44, +1.52] |
| window5 | 1.500 | +0.010 [-0.143, +0.157] | 19.33% | 71.87% | -0.23 [-1.90, +1.44] |
| hidden16 | 1.350 | -0.140 [-0.302, +0.022] | 19.18% | 70.74% | -1.36 [-3.71, +0.99] |
| hidden32 | 1.480 | -0.009 [-0.182, +0.166] | 19.41% | 70.66% | -1.44 [-3.79, +0.83] |
| hidden64 | 1.381 | -0.109 [-0.285, +0.066] | 19.18% | 70.36% | -1.74 [-3.94, +0.53] |
| hidden128 | 1.485 | -0.004 [-0.178, +0.166] | 19.03% | 69.98% | -2.12 [-4.32, +0.15] |

- GSM8K strict scoring requires a standalone `#### <number>` line. The fallback accepts numeric LaTeX boxed answers. Unparsed answers count as incorrect.
- HH reward intervals include zero for all 11 heads. Hidden-state heads improved the reference-relative DPO margin on 58.6–59.6% of held-out pairs.
- With the boxed fallback, hidden-state heads scored 1.36–2.12 percentage points below frozen Qwen. Their paired intervals include zero and allow losses greater than 2 points.
- [Notebook](09_hh_logit_mlp_dpo.ipynb) · [Saved results](09_qwen3_17b_results/qwen3_17b_logit_dpo/) · [Kaggle notebook](https://www.kaggle.com/code/karimvafin/09-hh-logit-mlp-dpo)

## HH Vocabulary Projection DPO

### Data

| HH split | Size |
|---|---:|
| DPO training | 10,000 preference pairs |
| DPO validation | 500 preference pairs |
| DPO test | 500 preference pairs |
| Generation evaluation | 500 held-out prompts |

### Compared methods

| Method | Trainable weights | Learning rate |
|---|---|---:|
| Frozen Qwen | — | — |
| Full projection | Independent copy of the vocabulary projection | 1×10⁻⁵ |
| LoRA projection | Rank-16 update to the vocabulary projection, α=32 | 3×10⁻⁴ |

- Qwen2.5-0.5B-Instruct with frozen backbone and input embeddings. DPO β=0.1, batch size 32 pairs, 3 epochs. Both arms selected epoch 1 by validation DPO loss.
- Generation uses one sample per prompt at T=1 with an unfiltered vocabulary and a 256-token cap. Reward is the Skywork score.

### Results

| Method | Mean reward | Δ vs frozen Qwen [paired 95% CI] | EOS rate | Mean response tokens | Seconds per prompt |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen | −6.124 | — | 52.8% | 180.7 | 0.588 |
| Full projection | −6.304 | −0.180 [−0.456, +0.093] | 58.8% | 174.3 | 0.588 |
| LoRA projection | −6.442 | −0.319 [−0.595, −0.042] | 52.4% | 180.5 | 0.595 |

| Method | Held-out DPO loss | Preference accuracy | Mean relative margin | Positive relative margin | Mean token KL |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen | 0.6931 | 47.4% | 0.000 | 0.0% | 0.0000 |
| Full projection | 0.6899 | 47.4% | +0.281 | 55.2% | 0.0186 |
| LoRA projection | 0.6884 | 48.0% | +0.434 | 53.6% | 0.0216 |

- Full projection minus LoRA reward was +0.139 [−0.135, +0.414].
- From epoch 1 to 3, validation loss rose from 0.692 to 0.697 for full projection and from 0.690 to 0.834 for LoRA.
- [Notebook](11_hh_projection_dpo.ipynb) · [Saved results](11_hh_projection_dpo_results/hh_projection_dpo/) · [Kaggle run](https://www.kaggle.com/code/karimvafin/11-hh-projection-dpo)

## RLVR Beyond Temperature MATH500 Experiment

### Data

| Split | Dataset | Distinct problems | Rollouts per problem | Total rollouts |
|---|---|---:|---:|---:|
| RLVR training | DAPO-Math-17K subset | 128 | 8 | 1,024 per trained method |
| Temperature selection | Disjoint DAPO-Math-17K subset | 32 | 8 | 256 per temperature |
| Final evaluation | Seeded MATH-500 subset | 64 | 16 | 1,024 per method |

- Reduced-budget Table 1 reproduction with seed 0 and a 512-token completion cap. [Beyond Temperature](https://timothygao8710.github.io/blogs/beyond-temperature/)

### Compared methods

| Method | Parameters updated | Logit transformation | Evaluation temperature |
|---|---|---|---:|
| Frozen Qwen, best global T | None | Global temperature | 0.3 |
| LogitMLP | Width-256 head | Monotonic, piecewise-linear transform over the full vocabulary | 1.0 |
| Hidden256 + MLP256 | 256-dimensional hidden-state projection and 256-wide MLP | Top-20 residuals with preserved probability mass | 1.0 |
| Full-parameter RLVR | All Qwen parameters | Learned backbone weights | 1.0 |

- Qwen3-1.7B, non-thinking mode, Kaggle T4, FP16 compute.
- DAPO-style pass@1 training at T=1 with binary answer reward, 8 rollouts per group, and 2 optimizer passes per retained batch.

### Results

| Reference temperature | 0.3 | 0.5 | 0.8 | 1.0 | 1.3 |
|---|---:|---:|---:|---:|---:|
| DAPO validation correct / 256 | **2** | 2 | 0 | 1 | 0 |

- T=0.3 won the tie with T=0.5 under the lower-temperature tie-break.

| Training method | Mixed groups / 128 | Parsed / 1,024 | Hit token cap / 1,024 | Optimizer updates |
|---|---:|---:|---:|---:|
| LogitMLP | 8 | 61 | 970 | 16 |
| Hidden256 + MLP256 | 7 | 61 | 972 | 14 |
| Full-parameter RLVR | 6 | 67 | 959 | 12 |

| Method | Mean accuracy | Worst@8 | Best@8 | Parsed | Hit token cap | Accuracy among parsed | Mean response tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Qwen, T=0.3 | **43.75%** | **31.85%** | 55.77% | 50.00% | 51.37% | 87.50% | 424.6 |
| LogitMLP | 41.80% | 28.82% | 56.46% | 48.93% | 52.64% | 85.43% | 424.9 |
| Hidden256 + MLP256 | 42.48% | 28.46% | **56.83%** | 48.54% | 52.93% | 87.53% | 427.6 |
| Full-parameter RLVR | 29.10% | 12.31% | 46.65% | 32.62% | 67.77% | 89.22% | 469.1 |

| Difference vs frozen Qwen, pp [paired 95% CI] | Mean accuracy | Worst@8 | Best@8 |
|---|---:|---:|---:|
| LogitMLP | −1.95 [−4.30, 0.00] | −3.03 [−8.54, +1.71] | +0.69 [−2.10, +3.40] |
| Hidden256 + MLP256 | −1.27 [−3.71, +0.98] | −3.40 [−8.79, +1.10] | +1.06 [−2.31, +4.56] |
| Full-parameter RLVR | −14.65 [−21.68, −8.11] | −19.54 [−28.42, −11.47] | −9.12 [−16.70, −1.90] |

- Neither head showed a clear gain over frozen Qwen. Hidden256 + MLP256 had the highest Best@8 point estimate.
- Full-parameter RLVR had the highest truncation rate and the lowest answer extraction rate. The comparison uses different evaluation temperatures.
- [Notebook](10_beyond_temperature_rlvr.ipynb) · [Saved outputs](10_beyond_temperature_rlvr_results/beyond_temperature_pilot/) · [Kaggle run](https://www.kaggle.com/code/karimvafin/notebook4a7bde604c/output?scriptVersionId=376579228)

### Full MATH-500 evaluation with lm-eval

- Qwen3-1.7B, zero-shot, non-thinking mode, one sample per problem, 2,048-token generation cap.

| Method | Temperature | Math-Verify correct / 500 | Math-Verify accuracy | Δ vs. frozen at T=1.0 (pp) |
|---|---:|---:|---:|---:|
| Frozen Qwen | 0.3 | 349 | 69.8% | −0.8 |
| Frozen Qwen | 0.5 | **362** | **72.4%** | +1.8 |
| Frozen Qwen | 0.8 | 347 | 69.4% | −1.2 |
| Frozen Qwen | 1.0 | 353 | 70.6% | 0.0 |
| Frozen Qwen | 1.3 | 340 | 68.0% | −2.6 |
| LogitMLP | 1.0 | 339 | 67.8% | −2.8 |
| Hidden256 + MLP256 | 1.0 | 352 | 70.4% | −0.2 |
| Full-parameter RLVR | 1.0 | 343 | 68.6% | −2.0 |

- Exact match was 0.0% in all runs.
- [Temperature sweep notebook](12_math500_temp_sweep.ipynb) · [Frozen sweep results](https://drive.google.com/file/d/1B363oxfVMmEtEfSDzBkgpSq6vyhUyROr/view) · [Tuned evaluation notebook](12_math500_lm_eval.ipynb) · [Tuned results](12_math500_lm_eval_results/12_math500_lm_eval/summary.csv)

## MATH-500 token-64 early-abort comparison

### Data

- Frozen Qwen2.5-Math-1.5B at T=1.0. MATH-500 split into 200 training, 30 validation, and 70 held-out test problems.
- 16 shared completions per problem, capped at 1,024 tokens each. Test results average 20 shared replay orders per problem.

### Compared methods

| Method | Scoring rule at token 64 |
|---|---|
| Frozen majority vote | Continue every attempt |
| Early-abort MLP | Predict eventual correctness from the frozen layer-14 hidden state |
| LogitMLP-256 | Mean prefix log-probability gain over frozen Qwen |
| Hidden256 + MLP256 | Mean prefix log-probability gain using a hidden-state projection and top-20 logit residuals |
| CD scorer | Predict rollout reward with a LoRA-adapted Qwen value head |

- Validation sets the abort thresholds. An aborted attempt costs 64 generated tokens and casts no vote. Each budget applies to the sum of generated tokens across attempts on one problem.

### Results

| Method | 1,000 tokens | 2,000 tokens | 4,000 tokens | 8,000 tokens | Token-64 AUROC |
|---|---:|---:|---:|---:|---:|
| Frozen majority vote | 25.43% | 35.36% | 49.57% | 60.71% | — |
| Early-abort MLP | 30.36% | 40.71% | 57.21% | 62.79% | 0.669 |
| LogitMLP-256 | **35.86%** | **49.00%** | 60.29% | 64.00% | 0.753 |
| Hidden256 + MLP256 | 32.86% | 43.43% | 56.29% | 62.93% | 0.701 |
| CD scorer | 35.00% | 48.43% | **61.00%** | **64.79%** | **0.757** |

| Math-Verify accuracy gain vs. frozen, pp [paired 95% CI] | 1,000 tokens | 2,000 tokens | 4,000 tokens | 8,000 tokens |
|---|---:|---:|---:|---:|
| Early-abort MLP | +4.93 [+2.00, +7.93] | +5.36 [+1.86, +8.93] | +7.64 [+2.57, +12.86] | +2.07 [−2.14, +6.57] |
| LogitMLP-256 | +10.43 [+6.93, +14.21] | +13.64 [+8.86, +18.64] | +10.71 [+4.79, +16.50] | +3.29 [−2.00, +8.21] |
| Hidden256 + MLP256 | +7.43 [+3.86, +11.07] | +8.07 [+3.79, +12.43] | +6.71 [+0.36, +12.93] | +2.21 [−4.29, +8.50] |
| CD scorer | +9.57 [+6.57, +13.00] | +13.07 [+9.21, +17.29] | +11.43 [+7.00, +16.07] | +4.07 [+0.50, +8.00] |

- At 8,000 tokens, the saved pool ran out before the cap on 71% of problems for LogitMLP-256 and 81% for CD. Results measure offline replay accuracy and generated tokens.
- [Notebook](14_math500_prefix64_comparison.ipynb) · [Full Colab results](https://drive.google.com/file/d/1wRTBr1FRkchmRpRUCY5oT2aTzQpzImrN/view)

