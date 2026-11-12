# Protocol: own multimodal grader (SIMM) - frozen before any Chen scoring

Status: DRAFT until committed. The commit that adds this file is the freeze; `scripts/own_model.py --predict chen` and
`scripts/text_embed.py --kind chen` refuse to run on Chen until this file is git-tracked.

## Model
SIMM = two towers trained from scratch on S&I train only (frozen public encoder WavLM-base-plus only). The planned third tower
(frozen MiniLM transcript embedding) was DROPPED on dev evidence (see Dev log), so it is not used for Chen:
1. audio: frozen WavLM-base-plus per-layer mean/std statistics (60 s cap), learned softmax layer weights, LayerNorm, Linear;
2. fluency: Silero-VAD + ASR-text features (8 intensive features + log n_words + log total_time), z-scored on S&I train;
(3. dropped: frozen all-MiniLM-L6-v2 transcript embedding.)
Fusion MLP -> softmax over the 8 grid scores 2.0..5.5; prediction = expectation. Loss = soft-target CE (sigma 0.5 half-steps) + 0.5 MSE.
Modality dropout 0.15. Selection and early stopping on S&I dev only. Seeds averaged.

## Training set
First 3000 S&I train responses with extracted audio features (same frozen subset as PROTOCOL_audio_frozen.md).

## Hyper-parameters (filled from dev only before commit)
mods = audio,flu; hidden 256; dropout 0.3; modality dropout 0.15; lr 3e-4; AdamW wd 1e-2; batch 64; max 80 epochs, patience 10 on dev
Spearman; 5 seeds averaged; train = first 3000 train responses (2907 have all inputs). Stack with Qwen text score: standardise + RidgeCV
(5-fold) fitted on S&I dev (n=876) only.

## Dev log (what was tried before freezing)
- audio+flu+MiniLM text: dev 0.710 (3 seeds). audio only: dev 0.714. flu only: 0.637. text only: 0.592. audio+flu: dev 0.737.
  Dev alone selects audio+flu. I also looked at S&I eval for these runs (text tower: eval 0.450 text only, 0.628 all three; audio+flu 0.707);
  the eval numbers agree with the dev choice and were not used to pick between audio+flu configurations. Hyper-parameter grid
  (h 128/256/512, dropout .2-.5, moddrop 0-.3, lr 3e-4/1e-3): all dev 0.728-0.739, differences are noise; defaults kept.
- Interpretation: the text-embedding tower memorises topics/prompts shared between train and dev and does not transfer to eval.

## Primary question and claim rule
Is SIMM (alone) and SIMM + Qwen text score (ridge stack fitted on S&I dev) better than the Qwen text scorer on S&I eval (n=1200) and on
Chen (n=45)? Spearman, paired bootstrap 95% CI of the difference; CI excludes 0 -> better/worse, else comparable (same rule as before).
Expectation stated in advance: S&I eval gain, Chen comparable (n=45 cannot resolve differences below about 0.1).

## Chen rules
Chen is scored once with the dev-chosen configuration. No Chen-based tuning. The final model uses no transcript embedding; its only text input is the
ASR-derived fluency features (word counts, rates, fillers, repeats) from `data/asr_chen_small.csv`. The Qwen score used in the stack is the
already-computed `results/kaggle/pred_chen.csv`. Examiner-stripped transcripts are a post-hoc sensitivity analysis only.
Anything run after this commit that differs from the above goes in the deviation log below.

## Deviation log
(none to the frozen run; additions below are post hoc, labelled, and not used for any selection)

## Results of the frozen run (2026-11-12, scored once)
S&I eval (n=1200): SIMM 0.706 (= Qwen 0.706, comparable, diff +0.000 [-0.024, +0.025]); stack Qwen+SIMM 0.740 (better, +0.034 [+0.025, +0.043]).
Chen (n=45): SIMM 0.362 [0.059, 0.624] (WORSE than Qwen 0.799, diff -0.437 [-0.740, -0.158]); stack 0.668 (worse, -0.131 [-0.276, -0.007]).
The stated expectation (Chen comparable) was NOT met: the jointly trained network does not transfer to IELTS.

## Post-hoc diagnostics (Chen seen; none used to choose anything)
- Single towers, same recipe: fluency-only 0.417, audio-only 0.523 (3 seeds).
- Cause hypothesis: the fluency tower included n_words and total_time; Chen recordings (160-440 s) lie far outside the S&I range (~60 s).
  Variant v3 (`--intensive`, drops those two): dev 0.725, S&I eval 0.701; Chen fluency-only 0.465, audio+fluency 0.511, stack with Qwen 0.655.
  So the duration shift is NOT the main cause. The same 8 intensive features in a linear ridge (PROTOCOL_audio_frozen) give Chen 0.743.
- Linear ridge on audio layer-mean statistics (same training set): S&I eval 0.712, Chen 0.615 (vs network audio-only 0.50-0.52): inside noise.
- Leave-one-part-out inside S&I (scripts/lopo.py, eval n=300 per part): network and ridge within ~0.03; so nonlinearity is not a general
  transfer problem. Reading: only the fluency contrast (ridge 0.743 vs network 0.42-0.47 on Chen) is clear; cause unknown.
  No further Chen runs of SIMM variants will be made.

## Addendum A (2026-11-12, written BEFORE the full-data model is scored on Chen): scale-up
Same recipe and hyper-parameters, but trained on all S&I train responses with extracted features (11,497; features in `data/audio_feats/bp60_big`,
separate from the frozen 3,000 subset). Learning curve on dev/eval (S&I only): 2,907 -> dev 0.738 / eval 0.706; 5,821 -> 0.744 / 0.720; 8,730 -> 0.751 / 0.730;
11,497 -> 0.753 / 0.732 (name `bigfull`, 5 seeds). On S&I eval it is better than the 3B LLM (+0.026 [0.004, 0.050], response-level bootstrap).
Chen will be scored ONCE with this model (`--feats data/audio_feats/bp60_big --name bigfull --intensive` is NOT used; default features as in the frozen run).
Expectation stated in advance: more S&I data does not fix the transfer failure, so Chen stays well below the LLM (worse). Any other outcome is reported as is.

### Addendum A result (scored once, 2026-11-12)
Chen (n=45): full-data SIMM 0.679 [0.457, 0.834], vs Qwen -0.120 [-0.351, +0.102] = comparable; stack Qwen+SIMM 0.797, -0.002 [-0.111, +0.100] = comparable.
The stated expectation (still worse) was NOT met: with 11,497 instead of 2,907 training responses the Chen score rose from 0.362 to 0.679.
Consequence: the earlier Chen failure was mostly a training-set-size effect, so the post-hoc "linear transfers where the network does not" reading above
is withdrawn (it was confounded with training size). S&I eval cluster bootstrap: SIMM-full vs Qwen +0.026 [0.0007, 0.053] (marginal), stack +0.044 [0.034, 0.057].
- Post hoc seed-stability (Chen seen, no tuning): 8 further single-seed full-data models (seeds 10-17) score Chen 0.629-0.699 (mean 0.662) vs 0.679 for the 5-seed average, so the result is not a lucky seed.
