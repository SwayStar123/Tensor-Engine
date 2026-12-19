# Blind hand calculation — Adam, frozen transformer, fixed-rank LoRA

Written before inspecting implementation, derivation or case tests. I use signed powers: e.g. −1 means multiply by the inverse width ratio. Zero **exponent** means constant, not zero **value**. These are typical per-entry scales (or RMS over a dense vector), not a bound on the largest Gaussian coordinate.

## Specification and gauge

I choose a width experiment, one ordinary sequential pre-norm transformer layer (attention residual then MLP residual), **fixed depth**. This already tests multiple trainable bottlenecks in series. Also giving the local depth prediction below in case of a repeating-stack API. Fixed sequence length with multiple nonidentical visible tokens, fixed batch (one repeated example suffices), fixed nontrivial output dimension, fixed number of optimizer steps, fixed betas, no clipping, no width-dependent loss factor. Scale model and FFN channels proportionally to n; grow number of independent heads with n, head dimension d fixed. Thus attention temperature (e.g. 1/d), softmax, value mixing per head and their nondegenerate derivatives cost no powers. Ordinary smooth/nondegenerate MLP activation; normalization has order-one denominator, gain if present constant, no cancellation in relevant tangential directions. No trained biases, gains, embedding or head. No tying. Frozen base in a stable μP family, not a claim about arbitrary pretrained weights.

Each of Q,K,V,O,FF-in and FF-out is
    y = W* x + s B z,  z = A x
(column convention; s constant including any alpha/r, r fixed). Independent centered fan-in draws for W* and A, B **exact zero** (LoRA Init[1]). Frozen weights can instead have trained components provided the stated signal, Jacobian and correlation orders still hold. Count the wide residual and FF channels as width, not the rank. I use abc with effective weight = n^(−a) times stored parameter of std n^(−b), Adam LR n^(−c); tables use (−b,−a,−c), not (a,b,c). Put fan-in in the stored init, no forward factors except on the head. For a fixed effective tensor, multiplying its forward factor by t requires dividing stored std and Adam LR by t, multiplying gradient and outside-root ε by t and decay coefficient by t. This follows by rescaling the actual update, not by rescaling the LR alone.

## Local maximal-update prediction (isolated site / no downstream bottleneck feedback)

| group, all occurrences | init std | forward | Adam LR | ε | λ |
|---|---:|---:|---:|---:|---:|
| frozen embedding | 0 | 0 | — | — | — |
| frozen norm scale, if present (ones, not random) | deterministic | 0 | — | — | — |
| frozen Q,K,V,O,FF-in,FF-out base matrices | −1/2 | 0 | — | — | — |
| frozen unembedding | 0 | −1 | — | — | — |
| Q,K,V,O,FF-in,FF-out A (wide → rank) | −1/2 | 0 | −1 | 0 once active | +1 |
| Q,K,V,O,FF-in,FF-out B (rank → wide) | **zero** (nominal 0) | 0 | 0 | −1 | 0 |

A gate of FF-in shape, if used, is like FF-in. Frozen means excluded from the optimizer, not a constant finite LR. An equivalent frozen head is std n^−1, multiplier one.

* A one-hot lookup has no CLT sum. For unrelated centered rows and input x of RMS 1, var(row·x | x) = std² ||x||², hence std n^−1/2 for all wide contractions producing unit coordinates, including z. A rank sum needs no power. Zero B suppresses the initial perturbation. Residual adds over fixed depth cost no power. Readout n^−1 times an order-one row gives O(1) even at full alignment, typically n^−1/2 at random init; logits need not be bounded below. Loss adjoints at logits are order one.
* Locally, a readout backpropagates 1/n per channel; each frozen fan-in matrix transpose has √n summation against a generic adjoint and std 1/√n (assume the usual mixing, no exceptional coherence); skips preserve order. **For this table** assume the incoming adjoint g at each adapted projection stays at 1/n and the random part of A still contracts by CLT with changes in its input. These assumptions are appropriate at the first backward / for an isolated trainable site, not automatic at later steps. No leading cancellation across fixed tokens, steps, examples, residual paths or rank channels.
* G_B = s g zᵀ, G_A = s (Bᵀg) xᵀ. First G_A is identically zero; ε_A cannot be read off from that step. A learned B of entry size one aligned with g gives Bᵀg of order n/n = 1, **not** 1/√n. E.g. a sign first step against a persistent g has a sum of absolute values. Assume order-one overlap of current and previous normalized directions (same training point, no symmetry cancellation); independent B and g would instead give ε_A of order n^−1/2. Neither claim follows from shapes alone.
* Adam uses m̂/(√v̂ + ε). Over fixed times with nonzero active gradient size G, numerator and √v̂ scale as G and ε should track G for fixed relative damping. Thus processed coordinates are order one. Assume alignment of processed A update with x: for sign on one example the contraction uses Σ|xᵢ| = Θ(n); for Adam assume a nonzero limiting normalized overlap. Then Δz ~ n η_A, ΔB z ~ η_B. Require both order one once awake, so η_A ~ 1/n and η_B ~ 1. The mixed ΔB Δz is also order one. Larger powers violate stability under those overlaps.
* Adam plus optional **decoupled** decay −ηλθ (AdamW convention), not L2 in the gradient. Keep fractional shrinkage over fixed training time constant: ηλ ~ 1, small base product. Equivalently shrink z or Bz by order one like the local learned change. Matching individual entries of A's random initial part to its much smaller coherent update would be a different criterion. If decay is off λ is zero throughout.

Depth variant of the local table: for a repeated stack with residual factor L^−1 (α=1, outside each branch), assume strongly correlated learned movements summed over L and O(1) stream Jacobian transport. Initial independent residuals have aggregate RMS L^−1/2, stable on top of the embedding. Each internal change must be order one before the residual factor to contribute 1/L. Both g and Bᵀg acquire one L^−1. Thus both ε depth powers −1; all other applicable table powers in L zero. This conditional extension is not a joint limit theorem for stacked adapters.

## Simultaneous training: a stronger width test for this actual graph

The local assumption can fail even in a single layer. Consider the last two adapted MLP maps, with intermediate activation h = φ(u). Denote the last pair by A₂,B₂. After B₂'s first active update, q = s B₂ᵀg₂ can be Θ(1). Then
    g₁ = φ'(u) ⊙ (W₂*ᵀ g₂ + A₂ᵀ q).
The second term has coordinates of order n^−1/2, **larger** than 1/n. Even if A₂ is a fresh random matrix at initialization it is not fresh relative to the *next update*. For rank one, persistent data and sign-like Adam, the B₁ step moves u along sign(φ' ⊙ A₂ᵀ q) up to a common scalar and sign. Projecting the linearized change back onto A₂ gives a sum proportional to η_B₁ Σ|A₂ᵢ φ'ᵢ| ~ η_B₁ √n. For identity activation this is exact in exponent, and for generic activations assume nonzero signed response (also for finite small base steps). Order-one B₁ steps would blow up z₂, and then the branch output. This is a return along the same random row, not a CLT contraction. Even perfectly frozen W* does not freeze this path.

Thus I distinguish the local benchmark above from my **all-sites, stable finite-step prediction** below. Use the same frozen rows, init (including exactly zero B), forward factors and A rows as above. Assume generic full return alignment along a finite chain: an upstream projected step has nonzero overlap with the downstream rank-feature Jacobian pulled back through base maps; transposes of those base maps mix at constant RMS gain. No cancellation against other paths. Require maximal changes subject to *all* intermediate z being stable, not unit movement of every wide coordinate if that is impossible.

| simultaneous group | init std | forward | LR | ε (active regime) | λ |
|---|---:|---:|---:|---:|---:|
| all A | −1/2 | 0 | −1 | 0 | +1 |
| B of Q,K,V,O,FF-in (and gate if present) | zero | 0 | −1/2 | −1/2 | +1/2 |
| B of FF-out (terminal) | zero | 0 | 0 | −1 | 0 |

Here every nonterminal projection has a path through frozen maps to the input of the last A. For example, the pulled-back row for O includes the FF-in transpose and normalization, and Q,K,V also see O's transpose and a fixed-dimensional attention Jacobian. Under nondegeneracy its coordinates remain n^−1/2. The same coherent return gives the √n bound for each earlier B. With earlier B entries at most n^−1/2, their adjoint contractions are at most n·n^−1/2·n^−1/2 = 1 and achieve this once aligned. Earlier B A maps have bounded operator norm (fixed rank, both factors bounded in Euclidean norm per column/row), hence cannot keep amplifying the return. Earlier wide changes of RMS n^−1/2 have bounded Euclidean norm; each random A row then sees at most order one by Cauchy–Schwarz. An A step still moves its own z by order one and, through a learned aligned B, can affect the downstream rank feature at order one. Terminal B can still move wide coordinates by order one because no later random rank bottleneck reads them. This is an exponent balance under the specified overlaps, not a TP proof for arbitrary data. No single ε can follow every startup transient: before B₂ wakes, earlier G_B are 1/n, so with ε ~ n^−1/2 their first processed update is suppressed by n^−1/2; later the larger return dominates, earlier B aligns, then earlier A can wake fully. Decay uses the same fixed fractional criterion.

## Checked local paper anchors

* `docs/papers/tp5.md`, TP5.tex:2336,2380,2441–49 (CLT/LLN and desiderata), Table 8:1033–61 (embedding/hidden/head gauge), 2470–88 (Adam gauge equivalence, negligible ε in their argument).
* `docs/papers/lora_plus.md`, S:23–30, G:5–13,33–47,70–80 and P:84–117,121–160: Init[1], gradients, processed-gradient alignment and the informal Adam LR result. G:44 isolates **one** trainable adapter. No attribution of my ε, decay or sequential correction to LoRA+.
* `docs/papers/adamw_wd.md`, L:388–392,407–413: outside-root ε and shrinkage clock. `docs/papers/completep.md`, main:93,210,213 and app:51–59,80: residual convention and coherent sum heuristic. I use 1/L in amplitude, not squared norm.
