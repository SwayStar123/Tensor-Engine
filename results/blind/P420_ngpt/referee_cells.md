Exponents are of width n (base 32) and depth L (base 1): coefficient = base * (n/32)^width_exp * L^depth_exp.
Cell id format: `<parameter or knob>|<coefficient>|<axis>`; derived invariant cells: `<parameter>|<axis>|invariant:<name>`.

## Reparameterisation symmetry (applies to every reparameterised vector)

A vector `p` is used in the forward pass as `p * (X_INIT / X_SCALE)` and stored with init `X_SCALE`. Under Adam as
specified (bias-corrected moments, eps added to `sqrt(v_hat)`, decoupled decay `p <- p * (1 - lr * wd)`), the following
change leaves the trajectory of the effective value `p * (X_INIT / X_SCALE)` exactly unchanged, step for step, for any
c > 0: multiply `X_SCALE` by c (so the stored init is c times larger), keep `X_INIT`, multiply `lr` by c, divide
`eps` by c, divide `wd` by c. (The stored gradient scales by 1/c, so `m_hat / (sqrt(v_hat) + eps)` is unchanged when eps
also scales by 1/c; the stored step then scales by c, which is the stored value's scale; `lr * wd` is unchanged.) In
exponents, adding s to e(X_SCALE), e(lr) and subtracting s from e(eps), e(wd) gives the same training. The quantities it
leaves fixed, computed from each side's own exponents per axis:

- `eff_init` = e(X_INIT)
- `lr_rel` = e(lr) - e(X_SCALE)
- `eps_rel` = e(eps) - e(X_INIT) + e(X_SCALE)
- `lr_wd` = e(lr) + e(wd)

Two answers that differ only along this symmetry are the same training rule; a difference in an invariant is a real
difference. Knob pairs: `ALPHA_*` for `alpha_attn`, `alpha_mlp`; `SQK_*` for `s_q`, `s_k`; `SZ_*` for `s_z`.

## Linked group 1: query/key path (`q.weight`, `k.weight`, `s_q`, `s_k`, `SQK_*`, `SCORE_SCALE`)

Disputed cells:

| id | A | B |
|---|---|---|
| blocks.*.q.weight\|eps\|width | -1 | -3/2 |
| blocks.*.k.weight\|eps\|width | -1 | -3/2 |
| blocks.*.s_q\|eps\|width | -1 | -3/2 |
| blocks.*.s_k\|eps\|width | -1 | -3/2 |
| blocks.*.s_q\|width\|invariant:eps_rel | -1 | -3/2 |
| blocks.*.s_k\|width\|invariant:eps_rel | -1 | -3/2 |

Agreeing cells of the same row (both sides give these values):

- `q.weight`, `k.weight`: init_std width -1/2, depth 0; lr width -1, depth 0; eps depth -1; wd n/a.
- `s_q`, `s_k`: init_std const; lr width 0, depth 0; eps depth -1; wd width 0, depth 0.
- Invariants of `s_q`, `s_k`: eff_init 0 (width), 0 (depth); lr_rel 0, 0; lr_wd 0, 0; eps_rel depth -1.
- Knobs: `SQK_INIT`, `SQK_SCALE` width 0, depth 0; `SCORE_SCALE` width -1, depth 0.

Declarations:

- A: states that its eps exponents for `q`, `k`, `s_q`, `s_k` use the gradient scale reached after training, that at
  exact initialisation these gradients are smaller by a factor width^(-1/2), and that using the initialisation scale
  instead would subtract 1/2 from their width eps exponents. A also declares the family
  SCORE_SCALE * SQK_INIT^2 ~ width^-1 (SQK_INIT ~ width^b, s_q/s_k eps ~ width^(-1-b)), choosing b = 0.
- B: notes that the loss is invariant to rescaling `s_q` by c and `s_k` by 1/c within a layer (a degenerate direction).

## Linked group 2: residual steps (`alpha_attn`, `alpha_mlp`, `ALPHA_INIT`, `ALPHA_SCALE`)

Disputed cells (literal):

| id | A | B |
|---|---|---|
| ALPHA_SCALE\|value\|depth | 0 | -1 |
| blocks.*.alpha_attn\|lr\|depth | 0 | -1 |
| blocks.*.alpha_attn\|eps\|depth | -1 | 0 |
| blocks.*.alpha_attn\|wd\|depth | 0 | 1 |
| blocks.*.alpha_mlp\|lr\|depth | 0 | -1 |
| blocks.*.alpha_mlp\|eps\|depth | -1 | 0 |
| blocks.*.alpha_mlp\|wd\|depth | 0 | 1 |

Invariants (each side computed from its own exponents; all agree):

| id | A | B |
|---|---|---|
| blocks.*.alpha_attn\|width\|invariant:eff_init | 0 | 0 |
| blocks.*.alpha_attn\|width\|invariant:lr_rel | 0 | 0 |
| blocks.*.alpha_attn\|width\|invariant:eps_rel | -1 | -1 |
| blocks.*.alpha_attn\|width\|invariant:lr_wd | 0 | 0 |
| blocks.*.alpha_attn\|depth\|invariant:eff_init | -1 | -1 |
| blocks.*.alpha_attn\|depth\|invariant:lr_rel | 0 | 0 |
| blocks.*.alpha_attn\|depth\|invariant:eps_rel | 0 | 0 |
| blocks.*.alpha_attn\|depth\|invariant:lr_wd | 0 | 0 |
| blocks.*.alpha_mlp\|width\|invariant:eff_init | 0 | 0 |
| blocks.*.alpha_mlp\|width\|invariant:lr_rel | 0 | 0 |
| blocks.*.alpha_mlp\|width\|invariant:eps_rel | -1 | -1 |
| blocks.*.alpha_mlp\|width\|invariant:lr_wd | 0 | 0 |
| blocks.*.alpha_mlp\|depth\|invariant:eff_init | -1 | -1 |
| blocks.*.alpha_mlp\|depth\|invariant:lr_rel | 0 | 0 |
| blocks.*.alpha_mlp\|depth\|invariant:eps_rel | 0 | 0 |
| blocks.*.alpha_mlp\|depth\|invariant:lr_wd | 0 | 0 |

Agreeing cells of the same row: `ALPHA_INIT` width 0, depth -1; `ALPHA_SCALE` width 0; `alpha_*` init_std const,
lr width 0, eps width -1, wd width 0.

Declarations:

- A: declares the family X_SCALE ~ size^s with the effective value held fixed (lr ~ size^s, eps ~ size^-s,
  wd ~ size^-s), stating that Adam makes s unobservable, and chooses s = 0.
- B: none.

## Linked group 3: output gain (`s_z`, `head.weight`, `SZ_*`)

Disputed cells:

| id | A | B |
|---|---|---|
| s_z\|eps\|width | 0 | -1/2 |
| s_z\|width\|invariant:eps_rel | 0 | -1/2 |

Agreeing cells of the same row:

- `s_z`: init_std const; lr width 0, depth 0; eps depth 0; wd width 0, depth 0.
- Invariants of `s_z`: eff_init 0, 0; lr_rel 0, 0; lr_wd 0, 0; eps_rel depth 0.
- `head.weight`: init_std width -1, depth 0; lr width -1, depth 0; eps width 0, depth 0; wd n/a.
- Knobs: `SZ_INIT`, `SZ_SCALE` width 0, depth 0.

Declarations:

- A: states that its eps exponent for `s_z` uses the gradient scale reached after training, that at exact
  initialisation this gradient is smaller by a factor width^(-1/2), and that using the initialisation scale instead
  would subtract 1/2 from its width eps exponent. A also declares the family SZ_INIT ~ width^c with head init_std and
  lr ~ width^(-1-c) and head eps ~ width^c, choosing c = 0.
- B: none.
