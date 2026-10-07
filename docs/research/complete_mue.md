# Complete-μE — Optimal Hyperparameter Transfer and Scaling for MoE Models

## Citation
- Hongwu Peng et al. (11 authors; `docs/papers/complete_mue.md:245`). May 2026.
- arXiv:2605.23893 (pinned v2; `docs/papers/complete_mue.md:245`).

## Core idea
Transfer AdamW/init HPs tuned once on a **dense FFN** proxy to any MoE layout (activated experts a, total experts N,
per-expert width h, granularity, shared experts, group-balanced routing), composed with the usual width/depth/batch/
duration rules. MoE changes two things at once: the layer architecture (active width) and each expert's data
exposure (tokens per expert per step ≈ B·a/N). Two "bridges": **Bridge I** (dense FFN ↔ Dense MoE with all experts
active) is active-width μP plus a route scale r_a = a compensating normalized (sum-to-one) routing; **Bridge II**
(Dense MoE ↔ sparse MoE, changing a) applies μP on active width H_a = a·h, then an expert-side SDE argument: expert
batch and expert duration change by the same factor a'/a, so the Complete(d)P √(ρ_B/ρ_D) correction cancels — no
extra LR/WD change — while the expert-side SNR shifts (causing mild, bounded drift). Capacity (N), granularity and
hybrids are compositions of the two bridges. Recipe: "tune dense once, transfer to all MoE".

## Notation
- d residual width; dense FFN hidden H; MoE: N experts, width h each, a active per token, active width H_a = a h;
  hybrid H_tot = Σ_{m∈D} H_m + a Σ_{g∈G} h_g. Density s = a/N.
- Ratios ρ_d = d/d_*, ρ_H = H/d (active-width expansion ratio, *relative to d*), ρ_L, ρ_B, ρ_D (tokens; D = T·B).
- Token-choice top-a routing, normalized weights π_e(x) ≥ 0, Σ_{e∈A(x)} π_e = 1 (softmax or normalized sigmoid).
- Expert output o^{(e)}(x) = W_down^{(e)} u^{(e)}(x); block output y(x) = A(H_act) Σ_i g_i(x) o_i(x).

## The exact rules
### Layer-level (Table 2)
| case | tensor | multiplier A | route R | init std | LR |
|---|---|---|---|---|---|
| backbone width | router readout W_gate | – | – | ρ_d^{-1/2} | ρ_d^{-1} |
| backbone width | FFN/MoE up & gate W_up, W_v, W_g (all expert copies) | – | – | ρ_d^{-1/2} | ρ_d^{-1} |
| dense FFN | W_down, ρ_H = H/d | ρ_H^{-1} | 1 | ρ_d^{-1/2} ρ_H^{1/2} | ρ_d^{-1} |
| Dense MoE (a = N) | W_down, ρ_H = N h/d | ρ_H^{-1} | N | ρ_d^{-1/2} ρ_H^{1/2} | ρ_d^{-1} |
| activated experts (fixed N, h) | W_down, ρ_{H_a} = a h/d | ρ_{H_a}^{-1} | a | ρ_d^{-1/2} ρ_{H_a}^{1/2} | ρ_d^{-1} |
| capacity (fixed a, h; vary N) | same as activated | ρ_{H_a}^{-1} | a | ρ_d^{-1/2} ρ_{H_a}^{1/2} | ρ_d^{-1} |
| granularity (fixed s) | same, H_a = a h | ρ_{H_a}^{-1} | a | ρ_d^{-1/2} ρ_{H_a}^{1/2} | ρ_d^{-1} |
| shared/hybrid, dense/shared branch | W_down, ρ_{H_tot} | ρ_{H_tot}^{-1} | 1 | ρ_d^{-1/2} ρ_{H_tot}^{1/2} | ρ_d^{-1} |
| shared/hybrid, routed experts | W_down, ρ_{H_tot} | ρ_{H_tot}^{-1} | a | ρ_d^{-1/2} ρ_{H_tot}^{1/2} | ρ_d^{-1} |

Closed forms (Eqs. 2, 4, 7): A(H) = d/H; σ_down(d, H) = (H/d)^{1/2} σ_down^{(1)}(d); η_down(d, H) = η_down^{(1)}(d);
route scale r_a = a (r_N = N for Dense MoE); hybrid y = (d/H_tot)[Σ_{m∈D} o_m + a Σ_g Σ_e π_{g,e} o_g^{(e)}] with a
single global route scale and global normalization over all selected routed experts.
- Consistency check with plain μP: effective down-proj weight A·W has std (d/H)(H/d)^{1/2}σ^{(1)}(d) ∝ H^{-1/2}
  (= 1/√fan_in) and effective Adam LR A·η ∝ (d/H)(1/d) = 1/H (= 1/fan_in). So Bridge I is exactly μP for a fan-in-H
  hidden matrix, written in a gauge where the stored LR only depends on d.
- Exact forward-variance matching would use r_a^{exact} = a/√F_{a,N}, F_{a,N} := a·E[Σ_e π_e(x)²] (= 1 at uniform
  routing). Expansions: softmax F = 1 + (1/a)E Σ δ_j² + …; normalized sigmoid F = 1 + κ(μ̄)²(1/a)E Σ δ_j² + …; kept at 1.

### Global AdamW factors (Table 3), applied on top of Table 2
| axis | ratio | layer multiplier | η, λ | AdamW ε | 1 − β1,2 | setting |
|---|---|---|---|---|---|---|
| depth | ρ_L | residual branch ρ_L^{-1} | 1 | 1 | 1 | "use standard CompleteP depth-sensitive parameter groups" |
| batch | ρ_B | – | ρ_B^{1/2} | ρ_B^{-1/2} | ρ_B | fixed D; T → T/ρ_B |
| tokens / duration | ρ_D | – | ρ_D^{-1/2} | ρ_D^{1/2} | ρ_D^{-1} | fixed B; T → ρ_D T |
Combined: η, λ ∝ √(ρ_B/ρ_D); ε ∝ √(ρ_D/ρ_B); 1 − β ∝ ρ_B/ρ_D (identical to Complete(d)P).
(The depth row's "1" for η, ε refers to the *global* factor; CompleteP's per-group m_L^{α−1} / m_L^{-α} factors are
applied inside the "depth-sensitive parameter groups".)

## Derivation principles
### Bridge I (App A.1–A.2): active-width μP + route scale
- AdamW "gradient-magnitude-normalized regime": ΔW = −η P(G), P(cG) ≈ P(G) for c > 0 (scale invariance). So one-step
  functional updates depend only on explicit forward multipliers, not on gradient rescalings (e.g. router weights).
- Dense FFN down proj y = c_H W_down u, u ∈ R^H: Var[y] ≈ c_H² H v_down q_u; one-step |Δy| ≈ c_H η_down H μ_u (Adam
  entries Θ(η), coherent sum over H). Match both to the unit-expansion companion at the same d:
  c_H = A_H = d/H, v_down = (H/d) v^{(1)}, η_down = η^{(1)}.
- Dense/sparse MoE with normalized routing: gradient of expert e is scaled by r_a π_e(x) — removed by Adam's scale
  invariance — so each selected expert's output moves by ≈ η_down h μ_u, and the routed sum Σ π_e Δo_e averages
  these (weights ≈ 1/a), giving |Δy| ≈ r_a η_down h μ_u; matching the dense update at H = a h (≈ η_down a h μ_u)
  ⇒ **r_a = a**. Forward variance then matches up to F_{a,N}.
- Up/gate projections and router readout have fan-in d ⇒ ordinary backbone μP (no MoE rule).

### Bridge II (App A.3): expert-side SDE bookkeeping
- Balanced routing: B_exp(a) ≈ B a/N, D_exp(a) ≈ T B a/N; expert gradient noise σ_exp ∝ B_exp^{-1/2}.
- Proxy: θ_{t+1} = θ_t − η(g_t/σ_exp + λθ_t) with g_t = ḡ + σ_exp ξ_t; time step τ := η², σ_0 := ησ_exp (SNR
  parameter), normalized decay λ̃ = λ/η (per-step decay ηλ divided by τ = η²); the per-expert SDE
  dθ = −(1/σ_0) ḡ dτ − λ̃θ dτ − dW over horizon H_SDE = Tη² is governed by (σ_0, λ̃, H_SDE).
- Reference case (batch ×ρ_B, steps ÷ρ_B, same tokens): preserving all three requires η' = √ρ_B η, λ' = √ρ_B λ
  (Complete(d)P). Changing a at fixed B, T instead gives ρ_B^exp = ρ_D^exp = a'/a.
- **Hypothesis** (Complete(d)P-style iso-horizon): after layer matching, the dominant correction is
  η' = η √(ρ_B^exp/ρ_D^exp) = η, λ' = λ (cancels). What remains uncorrected: σ_0(a') = σ_0(a)/√(ρ_B^exp) — larger a
  ⇒ better expert-side SNR at fixed horizon ⇒ lower attainable loss, plus mild optimum drift. Not an exact invariance
  (applying the exact rule would change η for non-expert params too, which don't see a).
- Imbalanced routing: time-averaged per-expert loads π̄^{(e)}; per-expert ρ_B^{exp,e} = ρ_D^{exp,e} still, so the
  first-order cancellation holds expert-wise; fluctuations in σ_0^{(e,t)} add drift.

### Compositions (App A.4–A.5)
- Capacity N → N' at fixed (a, h): Dense-MoE companion width N h → N' h (Bridge I: A = d/(N'h), r = N'), then
  sparsify N' → a (Bridge II): factors cancel, final rule A = d/(a h), r = a, σ_down ∝ (a h/d)^{1/2}. SDE: expert
  B_exp, D_exp ∝ a/N' change together ⇒ cancel; SNR worsens (σ_exp ∝ √(N/(B a))) — capacity/noise trade-off.
- Fixed-density granularity (s = a/N fixed): expert tokens B s, T B s independent of (N, h) ⇒ ρ^exp = 1, no SDE
  correction; layer rule by active width a h with r = a.
- Hybrid/shared/group-balanced: one expanded FFN of width H_tot, one global multiplier d/H_tot, route scale a only on
  routed groups.
- Global schedule changes (A.6): Case A (batch/duration change at fixed architecture) — every expert sees the same
  ρ_B, ρ_D ⇒ standard √(ρ_B/ρ_D) factors; exact when ρ_D = 1 (fixed tokens), approximate at fixed steps (σ_0 shifts
  by 1/√ρ_B). Case B (MoE architecture change at fixed schedule) — expert ratios cancel ⇒ Table 2 only.

## Assumptions (→ engine knobs)
- Adam scale-invariance of updates (`optimizer_scale_invariant = True`); would not hold for SGD — the route-scale
  derivation relies on it (router weights and r_a disappear from the update direction).
- Token-choice top-a routing ⇒ deterministic active width per token (expert-choice would make it stochastic).
- Normalized routing weights (sum to 1 over active set); F_{a,N} ≈ 1 (near-uniform selected logits).
- Approximate load balance (expert token count ≈ B a/N); imbalance handled only to first order.
- SDE regime (small effective step, noise-dominated gradients); iso-horizon hypothesis inherited from Complete(d)P.
- Width scaling of d via ordinary μP; depth via CompleteP (α = 1 residual 1/L).
- AdamW with β1 = β2 in experiments (unusual; check if rules depend on it), WSD schedule.

## What an engine needs
1. **Routed-sum primitive**: y = r · Σ_{e∈A(x)} π_e(x) o_e(x) with |A| = a, Σ π = 1. Forward: variance ≈ r²/a² ·
   (sum of a independent expert outputs) · F; update: Adam-invariant ⇒ per-token update adds coherently over a
   experts each weighted ~1/a ⇒ route scale r = a restores the dense-equivalent update. The engine should derive
   r from "match the one-step update of an always-active concatenated FFN of width a h".
2. **Active-width abstraction**: the fan-in used for μP of a routed down-projection is the *active* width a h (per
   token), not N h nor h — i.e., treat the MoE block as a dense FFN of width H_a for scale purposes.
3. **Per-parameter data-exposure bookkeeping**: each parameter has an effective batch B_p and horizon D_p
   (experts: B·a/N; dense params: B). The SDE layer then computes per-parameter (η, λ, ε, β) factors from
   (ρ_{B_p}, ρ_{D_p}). This generalizes naturally to any sparsely-activated parameter (embeddings of rare tokens,
   MoE, conditional compute).
4. Policy for non-exact invariances: expose the residual σ_0 shift as a reported "expected drift" rather than
   correcting it.
5. Gauge conversion between multiplier form (A = d/H, LR ρ_d^{-1}) and multiplier-free μP (LR 1/H, var 1/H). The
   paper gives global ε factors but no layer factors in A, r_a, ρ_d or ρ_H (`docs/papers/complete_mue.md:249`).

## Empirical claims (validation targets)
- LM proxy: d = 128, 32 layers, batch 128 × 2048 tokens, 25k steps (12.5k/6.25k for duration/batch studies), gated
  attention, SwiGLU, WSD (1k warmup, 10–20% decay). Diffusion proxy: latent DiT 512², d = 128, batch 256, 100k steps,
  flow matching, AdaLN.
- Activated experts 64e{2,4,8,16,32,64}a vs ffn_1/ffn_8: LR, WD, init-std optima aligned (LM LR ~4e-4–4e-3; WD
  0.01–0.2 LM, 1e-4–3e-2 DF; init std 4e-4–4e-2 LM); larger a ⇒ lower loss; first 100 steps nearly overlap.
- Capacity (4e4a … 256e4a / up to 2048e4a DF), granularity (32e2a … 512e32a), shared experts (64e{2..7}a{6..1}s),
  group-balanced (64e8a{2,4,8}g), depth (4–32 layers), width (128–1024), FFN expansion (ffn_1…ffn_64): similar LR
  optima. More shared experts ⇒ higher loss.
- Fixed dense-tuned HPs (LM: LR 1e-3, init std 1e-2, WD 0.1; DF: LR 1.6e-3, std 2e-2, WD 1e-2) give monotone loss
  improvement along a, N, granularity, depth (Fig 6).
- Batch 128–1024: optima close at fixed steps (approximate) and fixed samples (exact SDE).
- Large-scale: ~4.5× convergence speedup for 240P 5s video diffusion and 5.3–5.5× LLM convergence speedups (100k
  iterations) of MoE over dense with transferred HPs. Capacity scaling under moderate granularity beats pure
  granularity on H100 latency/quality trade-off.

## Limitations / disagreements / hand-waving
- Bridge II is explicitly a hypothesis (non-strict SDE invariance); drift magnitude is only bounded qualitatively.
- The route-scale derivation depends entirely on Adam scale invariance; the ε of expert parameters (whose gradients
  are scaled by π_e ≈ 1/a and are sparser) is not discussed — per-expert ε should arguably scale with the expert's
  gradient scale (Complete(d)P principle), which changes with a and with routing weights.
- Router readout parameters use ordinary backbone μP; router-specific dynamics and gradient scale are not analyzed
  (`docs/papers/complete_mue.md:250`).
- Minima reported as "broad" — transfer judged by alignment of low-loss regions, not optimum location precision.
- Small proxies (d = 128) and mostly short horizons; β1 = β2 setting.
- Disagreement with "How to Set the LR for Large-Scale Pre-training" (which found μTransfer on Qwen3-MoE under-
  performs a fitted SP law): that paper used Malanicki et al. MoE init and did not use an active-width/route-scale
  rule — Complete-μE's r_a = a and active-width down-proj rule are candidate missing pieces.
