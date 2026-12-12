# R1 Step 0 ("two kinds of loop"): RESULTS (EXPLORATORY), 2026-11-16
Gate and rule: `GATE_R1_STEP0.md` (committed f0c7316 before computing; deviation D1 = post-hoc copy control, committed
af91f65 before any test-split number). Code `step0.py`, drivers `run_step0.sh`, `run_ctrl.sh`, post-hoc `posthoc_pc.py`.
Raw: `out/step0_results.json`, `out/weights.json`, `out/posthoc_pc.json` (activations in `cache/`, not committed, 630 MB;
the 2.8 GB LoRA-dW cache was deleted, it is rebuilt in 7 s by `step0.py weights`).
Compute: **297 GPU-s** (dev 105, act 61, tf 99, think 20, ctrl 12; each step under `flock gpu.lock flock cpu.lock
timeout --signal=KILL`, memory fraction 0.92, queued between D3c steps; `results/d3c` not touched) + ~440 CPU-s
(weights 7, analysis 2 x ~185, post-hoc 67) under `cpucompute.lock`. Nothing was downloaded: base and the
weight-space-programming checkpoint were both in the HF cache (verified: full 1.75 GB safetensors present for each).
One model (Qwen3.5-0.8B), one training seed per adapter; thinking-trace numbers come from 20 shipped samples.

## 1. Verdict against the pre-stated rule: **CONTINUE** (kill line not met)
- AUC_primary = **0.992** (prompt-bootstrap 95% CI [0.988, 0.995]), l* = 9 (selected on the select split), far above 0.75.
- All four A-vs-K10 entry/exit tests have CIs excluding 0 (table in sec. 4). The kill line needs both AUC < 0.75 and no
  difference; neither holds. As stated in the gate, the own-trajectory entry difference was expected from D3b counts.
- Secondary readings (no gate): **T3a holds** (AUC >= 0.85). **T3b fails as written**: cos(u_SFT, u_THINK) = -0.63 (layer
  15) and -0.64 (layer 19), |cos| > 0.5, the condition FABLE called "the loop circuit is shared: a bigger finding". The
  post-hoc checks in sec. 2 cut this down. **T4: NEITHER** (K10 enters less, but its in-loop exit hazard is not unchanged;
  it is slightly lower than A's, i.e. closer to the base, the opposite of "KL is a cure").

## 2. M1 / M2: one dominant "repetition" axis, shared in part with the thinking-loop edit
| quantity | value |
|---|---|
| matched tokens (DEV, 4e-4/0.5M, greedy + rp) | 9,624 (4,812 per class); prompts fit/select/test 100/50/50 |
| test AUC by layer 6 / 9 / 12 / 15 / 19 / 21 | 0.987 / **0.992** / 0.994 / 0.981 / 0.966 / 0.952 |
| logistic probe (layer 9, test) | 0.998 |
| AUC at loop onset (first-repeat window vs productive, test) | 0.760 (Barry reports 0.73 at onset for thinking loops [P-web]) |
| same tokens, states computed under the BASE | 0.991 |
| transfer to A's q5b generations (fresh prompts), under A / under base | 0.980 / 0.978 |
| cos(u_DEV, u_A) per layer | 0.97-0.98 |
| POST-HOC copy control: in-loop vs repeat tokens of NON-looping answers (test) | 0.932 |
| POST-HOC: repeat tokens of non-looping answers vs productive (test) | 0.889 |
| u_THINK: rank of (THINK - base) at layers 15 / 19 | rank 1 (top singular value carries 99.999%), 64 columns each; only these 2 tensors differ |
| cos(u_SFT, u_THINK), layer 15 / 19 | -0.634 / -0.645 (label-permutation null, 95th pct of abs: 0.36 / 0.33) |
| same after removing the top 20 PCs of PRODUCTIVE states (post-hoc) | -0.36 / -0.37 (null 0.17 / 0.14) |
| u_SFT vs PC1 of the pooled states | abs cos 0.98-0.99 (the loop direction is the top PC); u_THINK vs that PC1: 0.63 |
| base thinking traces (20 MATH-500 samples, 9 with a loop onset in the first 8,192 tokens; 576 loop / 1,280 productive tokens): AUC of u_SFT / of u_THINK / own mean-diff | 0.999 / 0.999 (sign-flipped) / 0.999 (in-sample) |
| cos(thinking-trace mean-diff, u_SFT) layer 15 / 19 | 0.74 / 0.77 ; with u_THINK -0.72 / -0.74 |

Reading. The SFT-loop direction is real, stable across adapters and prompt sets, present in the base's own residual
geometry (0.991 under base), and is the top principal axis of the pooled states. It is partly a "this token copies
earlier text" axis: ordinary repeats in non-looping answers already score 0.89 against fresh tokens. It still separates
loop tokens from ordinary copies (0.93), so it is copy-plus-lock-in, not copy alone (the copy set is not position-matched:
median position 324). The thinking-loop edit direction is a rank-1 vector that loads on the same dominant axis; after
removing class-free dominant directions the overlap falls to |cos| ~0.36 but stays above the null. In the base's
thinking traces the SFT direction separates loop from productive tokens as well as the thinking direction does. So the
data do not support "two different objects at the representation level" (T3b); they fit "one repetition/lock-in axis
that both kinds of loop occupy, plus loop-type-specific components". Whether the released thinking edit removes SFT
loops (T3's behavioural half) is untested; this gate did not generate text.

## 3. M3: LoRA deltas do not write along the loop axis in weight space, but shift activations along it, ordered A > K05 > K10
Weight-space write share (enrichment, 1 = isotropic; random-direction 5-95% band in brackets), modules at layers <= L:
| adapter | u_SFT (L = 9) | u_THINK15 | u_THINK19 |
|---|---|---|---|
| A | 1.21 [0.85, 1.20] | 1.27 [0.83, 1.18] | 1.15 [0.84, 1.14] |
| K05 | 0.99 [0.87, 1.15] | 1.27 [0.86, 1.14] | 1.19 [0.87, 1.14] |
| K10 | 0.94 [0.86, 1.14] | 1.21 [0.88, 1.13] | 1.14 [0.87, 1.12] |
| DEV (4e-4/0.5M) | 1.22 [0.82, 1.17] | 1.01 | 0.91 |
| D1 1e-4/4M | 1.19 [0.86, 1.20] | 1.10 | 1.00 |
All values are at or just outside the random band: no adapter concentrates its update on either direction.
Activation level (mean shift of <h_l, u> vs base on the 200 base-rp q5b answers, all productive text; 95% CIs over prompts):
| direction (layer) | loop - productive separation (DEV) | A | K05 | K10 | A - K10 |
|---|---|---|---|---|---|
| u_SFT (9) | +0.99 | +0.021 [0.020, 0.022] | +0.012 | +0.0086 | +0.013 [0.012, 0.013] |
| u_THINK (15) | -1.27 | -0.106 [-0.108, -0.105] | -0.073 | -0.057 | -0.050 [-0.051, -0.049] |
| u_THINK (19) | -1.88 | -0.189 [-0.193, -0.185] | -0.131 | -0.102 | -0.087 [-0.089, -0.084] |
Every adapter moves productive states toward the loop side of both axes, by 2-10% of the loop/productive separation,
with a clean dose order A > K05 (lambda 0.5) > K10 (lambda 1). The KL anchor halves the drift along the loop axis.
Shipped model sanity: (model_best - base) vs K10's merged dW on layers 15/19 residual writers: cos 0.991-0.998,
relative error 7-13% (bf16 rounding of a small delta), so model_best is the K10 adapter merged.

## 4. M4: entry differs strongly; exit differs a little and in the "wrong" direction for the cure story
| measure | base | A | K05 | K10 | A - K10 [95% CI] |
|---|---|---|---|---|---|
| own-trajectory entry hazard per 1k pre-onset tokens, q5b rp (loops) | 0.000 (0) | 0.187 (13) | 0.092 (7) | 0.025 (2) | +0.162 [0.074, 0.267] |
| same, greedy | 0.091 (11) | 3.65 (128) | 2.33 (114) | 1.47 (87) | +2.18 [1.28, 3.38] |
| TF log P of first-repeat window, 195 pooled loop traces | -0.763 | -0.596 | -0.598 | -0.622 | +0.026 [0.003, 0.048] |
| TF exit hazard per cycle (established loop) | 0.304 | 0.369 | 0.345 | 0.331 | +0.038 [0.029, 0.046] |
| TF mean per-token P(continue) | 0.9754 | 0.9743 | 0.9750 | 0.9752 | -0.0008 [-0.0014, -0.0003] |
- Entry: the KL anchor lowers the rate of entering a loop on its own trajectory by 7x (rp) / 2.5x (greedy). Teacher-forced
  entry probability on shared traces differs only slightly, and the pooled +0.026 is carried by A's own traces (+0.089;
  on K10's own traces -0.044): entry is mostly about which states each model's own trajectory visits.
- Exit: inside an established loop all four models continue with mean P ~0.975 per token. The per-cycle exit hazard is
  ordered A > K05 > K10 > base: the less a model is anchored, the *easier* it leaves a loop once in one. KL does not
  "cure" loops; it keeps the model near the base, which is the strongest locker of all. This is the prevention half of P4
  with a twist: prevention costs a little exit hazard. Pattern holds within each source of traces (A, K05, K10, base).
- Caveat: the per-cycle hazard is a mean of 1 - exp(sum of log P over a period) and is sensitive to rare low-probability
  tokens (rp traces contain tokens greedy would not pick); the per-token difference is under 0.1 percentage point.

## 5. What this means for R1
- R1 is not killed. But its headline premise "two different objects" did not survive at the representation level: the
  SFT loop axis and the thinking-loop edit share a dominant repetition axis (raw |cos| 0.63, 0.36 after removing class-free
  top PCs), and the SFT axis detects thinking loops in the base as well as the edit's own direction.
- What survived is the entry/exit decomposition (T4's entry half): KL acts at entry (7x lower entry hazard rp) and on the
  activation drift along the loop axis (halved), and it leaves the model a slightly *stronger* locker once inside.
- The informative next experiment is therefore behavioural, not more probing: does the released rank-1 thinking edit
  (or an LP edit along u_SFT) applied to A remove SFT loops, and at what cost to the q1 gain (FABLE T3 behavioural half +
  T5)? Because the axes overlap, the prior that the thinking edit removes a large share of SFT loops is now much higher
  than FABLE's 60% "orthogonal" guess implied, which is a sharper test.
