# P489: one Lipschitz rule for self-normalising terms (RMSNorm, LayerNorm, l2 normalize, eps added or clamped)

Goal: a single node rule, stated over a term shape, that gives sound and tight Lipschitz constants for every
normaliser below, in the calculus's state language. Prove each constant, show it is attained (or give the gap), and
state the rule so that it composes with the existing per-node rules. Complete proofs, real arithmetic. Numbers below
are sanity targets, not evidence.

## The calculus (as shipped, `tensor_engine/defn/lipschitz.py`)

A tensor is measured per slot (one example at one position) over its feature coordinates, then maximised over slots,
in a norm N in {rms, max, l1}: rms(v) = (1/n Σ_j v_j²)^½ over the slot's n features, max(v) = max_j |v_j|, l1(v) =
Σ_j |v_j|. An op's term is a DAG over labelled tensors; the walk gives every node a state:

- `size`: an upper bound on ‖node‖_N over the input ball (inputs bounded by their stated sizes);
- `top`: an upper bound on its max norm, when known;
- `change[s]`: a constant L_s with ‖node(x) − node(x′)‖_N ≤ Σ_s L_s ‖x_s − x′_s‖_{N_s} for every source s (an op input
  i in its norm, or the parameter W in its use's norm), for all inputs in the ball;
- `fixed`: for a node reading no input, its entries' interval [lo, hi] and least |entry|.

Existing rules: an Input has size its stated size and change 1 in itself; sums add sizes and changes (triangle);
`mul(a, b)` uses Hölder pairs (‖ab‖_N ≤ ‖a‖_N ‖b‖_max), change_s = L_s(a)·top(b) + top(a)·L_s(b); `div(a, d)` only by a
fixed d with a nonzero floor; `rsqrt`, `sqrt`, `reciprocal` only on fixed operands; a reduction `Red(how, over, ·)`
and moves have their own rules. A node with no rule makes the op refuse. Constants may carry width growth (monomials in
n): report constants as exact functions of n, c, ε.

What fails today: a normaliser divides by a statistic of its own numerator, which is not fixed, so the generic rules
refuse (and the product rule would give a loose, n-dependent bound even with a floor). These ops are hand-written
instead, and one hand-written constant was wrong: torch's `F.normalize` (clamp form below, c = 1) was certified with
1/√ε, while the true constant is 1/ε (measured 1000 vs claimed 31.6 at ε = 1e-3 on inputs near 0).

## The term shapes (exactly as the engine writes them, `primitives/norm.py`)

Per group of n entries (one statistic per group; a slot holds one or more groups along its features):

- u = x (RMS / l2) or u = x − mean_group(x) (LayerNorm, "centred");
- S(u) = (1/c) Σ_{j in group} u_j², with c = n ("mean square") or c = 1 ("sum", the l2 kind);
- added form: y = u · rsqrt(S(u) + ε);
- clamped form: y = u / clamp_min(sqrt(S(u)), ε);
- then optionally y ← y · g (a parameter gain, broadcast over groups, measured in max or rms) and y ← y · κ (a fixed
  constant).

ε > 0 is a literal, or the dtype's machine epsilon.

## What is wanted

1. For each of the 2 (u) × 2 (c) × 2 (form) maps x ↦ y without a gain: the exact global Lipschitz constant from x to
   y with both measured in rms over the slot, and in max → max and rms → max and max → rms. Treat one group and a slot
   of G groups (n features each, rms over all G·n). Give where each is attained.
2. The size of y in rms and in max over the whole input space (for example, is it ≤ √(n/c) in rms and ≤ √n·… in max?)
   and over a ball ‖x‖_rms ≤ R.
3. With a floor premise: if S(u) ≥ f > 0 is known (a stated floor on the input RMS), the constants on that set.
4. The rule: state, over the term shape `mul(u, rsqrt(add(Red(c, sq(u)), ε)))` and `div(u, clamp(sqrt(Red(c,
   sq(u))), ε))` where u is any node (not just an Input) and the reduction reads the same node u, the output state
   (size, top, change[s] for every source s, change[W] when a gain follows) as a function of u's state (size_u, top_u,
   change_u[s]) and of n, c, ε, and the floor if given. It must be sound for every upstream u: compose the normaliser's
   constant from 1 with u's change, or do better if u's own structure allows it, and say which. Say what the rule needs
   to recognise in the term (the same node under sq and as the numerator; which axes the reduction sums), so that it
   is one rule for a term shape and not a per-kind case.
5. Whether the centring (u = x − mean x) changes any constant (the centring is an orthogonal projection, so I expect
   not, but prove it, including its effect on max-norm constants).

## What counts as an answer

Closed forms with proofs (Jacobian bounds plus the path argument where the map is only piecewise smooth, as at the
clamp's kink), an attaining sequence for each constant or the exact gap, and the rule of item 4 stated precisely
enough to implement as `_Walk.rule` for that shape. Where a natural statement fails (for example max → max at large
n), give the counterexample and the corrected statement.
