# P170 (linear-layer probe networks): Stage-2 referee verdicts

Inputs read: the question (`results/pro_prompts/P170_blind_linear.md`), the canonical cells (`results/blind/P170_linear_cells.md`),
the model file `C:/blind/p170-models/prim_linear.py`. Experiment: `C:/blind/p170-referee-linear/bias_probe.py`, logs
`bias_probe.log` (base lr 3e-2: diverged, loss 13-20, discarded) and `bias_probe_lr3e-3.log` (the one used).

## DIFF 1: `ProbeLinear` `b.bias` init std σ (Table 1 and Table 2, 2 raw cells)

Raw cells: Table 1 (AdamW) `b.bias` σ: R1 n^-1/2, R2 1, R3 n^-1/2. Table 2 (SGD) `b.bias` σ: R1 n^-1/2, R2 1, R3 n^-1/2.

**Verdict: undetermined. The question's criterion does not fix this exponent: both n^-1/2 and 1 (and any exponent ≤ 0,
zero init included) are admissible. R1=R3 handle it best (they keep the default and state that a constant std also
works); R2's `1` is a valid choice, the μP-canonical one, but giving it as the only value overstates it.** Confidence:
high that both values are admissible; medium on which default to prefer.

Derivation (holds for both optimizers: the init exponent enters neither the gradient scale nor the update scale).
- Stability at init: y = W_b h + b, with W_b h entries Θ(1). A bias with std n^s, s ≤ 0, keeps y = Θ(1). s > 0 would blow
  up. So stability needs s ≤ 0 and nothing more.
- Gradient: ∂ℓ/∂b = Σ_tokens ∂ℓ/∂y, entries Θ(n^-1) (∂ℓ/∂y = W_outᵀ g, W_out entries n^-1, 256 fixed logits). This does not
  depend on b's init, so the agreed lr (AdamW 1, SGD n), ε (n^-1) and λ (ηλ fixed) hold for every s ≤ 0.
- Maximal update: under those rates Δb = Θ(1) per step whatever s is, so b's learned contribution to y is Θ(1) and the
  feature-update criterion in the question holds for every s ≤ 0.
- So the exponent is pinned only by a desideratum the question does not state: whether the *initial* bias contribution
  should persist in the limit.
  - s = 0 (R2): a tuned base std keeps an n-independent effect, as in the μP tables, which treat all biases like input
    weights with fan_in 1, at the maximal stable init.
  - s = −1/2 (PyTorch default, R1/R3): the init term is O(n^-1/2) and vanishes, so the n→∞ limit is the zero-init-bias
    limit. That limit is still stable and still feature-learning, but the base std stops mattering at large n, and a
    non-negligible tuned base std drifts across widths.
  - For the default base (uniform ±1/16 at n = 256, std ≈ 0.036) the difference is negligible already at the reference.
  - If "a configuration tuned on a small model transfers" is read as "every tuned constant keeps its effect", s = 0 is
    the principled default. The question's stated criterion (stability, maximal non-degenerate update) does not demand
    it.

Experiment (`bias_probe.py`, CPU, 4 threads). `ProbeLinear`, vocab 256, batch 8×16, Markov-chain next-token data (each
token has 4 fixed random successors). Run under the agreed AdamW rules: tok/bias lr 3e-3, hidden/out lr 3e-3·256/n, ε
scaled as agreed, out init std n^-1, β = (0.9, 0.95), wd 0. The b.bias init std is 1.0 at n = 256 under both rules, so
the two rules coincide at the reference. n ∈ {64, 128, 256, 512, 1024}, seeds {0, 1, 2}, 100 steps. Slopes are
least-squares on log-log over the 5 widths, one per seed.
- b.bias gradient RMS at step 0 (init), per-seed slope: −0.999 / −0.991 / −1.007 (default rule) and −0.993 / −0.966 /
  −0.990 (const rule). This confirms the n^-1 gradient scale, and hence the agreed ε exponent, for either init.
- Learned bias RMS after 100 steps, ‖b − b₀‖, per-seed slope: −0.18 / −0.21 / −0.21 under the n^-1/2 rule and −0.05 /
  −0.10 / −0.09 under the const rule. Both are Θ(1)-ish (0.09-0.16), so the feature update is non-degenerate under both.
  The learned trajectory drifts more with n under the default rule, as expected once the tuned init is not negligible.
- Held-out loss at step 100 is dominated by finite-width effects common to both rules (≈2.6 at n = 64 down to ≈2.0-2.1
  at n = 1024). The rules differ by ≤ 0.06 at n = 1024, which is within the seed spread (±0.07).
- This measures only init and the first 100 steps. It cannot separate the two limits beyond the drift above. It supports
  "both admissible", with s = 0 the more width-stable choice when the base std matters.

## AGREE cells: shared-error check

I re-derived every AGREE cell of both networks, in Tables 1, 2 and T. I found no error shared by all three answers.

Checked points:
- **Gradient entry scales.**
  - ∂ℓ/∂y, ∂ℓ/∂h and ∂ℓ/∂x are n^-1. Each backward step through a √n-normalised matrix acts on an incoherent vector, so it
    keeps the entry scale.
  - Hidden and `mid` weight gradients are x_j·δ_i = n^-1, so AdamW ε is n^-1. `mid`'s fan_in is n/4 ∝ n.
  - The out.weight gradient is y_j·g_k = Θ(1), so its ε is 1.
  - tok and bias gradients are n^-1, so their ε is n^-1.
- **AdamW lrs.**
  - tok and bias are 1.
  - Hidden, `mid` and out are n^-1. Adam normalises the entries of a gradient whose rank is at most 128, and that update
    acts coherently on the in-batch inputs, so ΔW·x = Θ(nη).
- **SGD lrs.**
  - tok and bias are n (gradient n^-1).
  - Hidden and `mid` are 1 (ΔW entries n^-1 · coherent sum over n).
  - out is n^-1 (gradient Θ(1), needs ΔW entries n^-1).
- **Init.**
  - out.weight std n^-1 is required, not the default n^-1/2. With n^-1/2, Δy is aligned with W_out⁰ (it is produced by
    backprop through W_out⁰), so W_out⁰·Δy grows like n^{1/2}.
  - Any std at or below n^-1, zero included, also works. The cell is an upper bound, which the answers state in prose.
- **Weight decay and β.**
  - ηλ fixed gives an n-independent decay timescale for both the init and the learned components.
  - The batch, the duration and the data are fixed, so β1, β2 and the momentum are fixed.
- **Table T** (a) 1, (b) n^-1, (c) 1 for every tag of both networks: consistent with the above. Δh = ΔW_a·x + W_a·Δx, and
  both terms are Θ(1).

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | `ProbeLinear` `b.bias` init std σ, Table 1 and Table 2 (2 cells) | undetermined: n^-1/2 (R1, R3) and 1 (R2) both admissible; R1=R3 state the alternative, R2 overstates uniqueness; 1 is the μP-canonical choice if the initial bias effect should persist | high (admissibility) / medium (preferred default) |

AGREE cells: no shared error found.
