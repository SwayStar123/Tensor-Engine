# PROTO: executed differential for per-coefficient narrowing (exact rationals)

Everything here is in `<scratchpad>/nar/proto/` (scripts beside this file, raw outputs in `out/`, captured solves in `data/`). The repo
checkout was imported read-only; no pytest, no Lean. One slip: a heredoc wrote `crosscheck.py` into the checkout root
(untracked) for about a minute; it was moved here and `git status` is clean again. Labels: **[EXEC]** executed here,
**[MODEL]** a property of my model of the engine, not of the engine run.

## 0. Findings first

1. **No real test was ever unsound** [EXEC]: 0 violations for the corner test with guard, I2 re-validation, the one-cell
   basis test (I1), budgeted splitting (I4), per-prefix splitting and the component test, over 4 MLP box variants x 64
   subsets x 12 fields, 6 other solves with random boxes (Llama dense included) and the toys. Every deliberately unsound
   control was caught (dual-support-only: 120 violations per MLP variant, both P153 failures among them; unguarded corner
   on the fallback toy; endpoint-field and single-toggle on their toys).
2. **I4 (cell certificate + splitting) reproduces the referee results automatically and exactly** [EXEC]: on P166's box
   it finds 12 affine pieces in 16 certified cells and the supports sigma_in {P,B}, sigma_h1 {T,V}, mu_h1 {T,U},
   unit-gauge hidden lr {U,V}; T two-sided gives {P,B,T}, E two-sided {P,B,E}, both {P,B,E,T} (24 pieces, 58 cells;
   the t < 0 region the referee left uncomputed). It certified every invariant pair on every solve where it terminated.
3. **I1 as a single basis / single cell is nearly useless on two-sided boxes** [EXEC]: one cell contains the box of one
   two-sided tight rule row in 0/40 (MLP), 1/30 (transformer), 0/14 (Llama dense) trials; the nominal sits on a kink.
   One-sided boxes anchored at the nominal: 80/80, 57/60, 25/28 (the misses are tightenings that make the engine rows infeasible). On P166's box I1 certifies less than the corner test
   for sigma_in ({P,B,U,V} against {P,B}).
4. **Cost of exactness is 2^(two-sided tight groups)** [EXEC]: 2 cells for one group, 8 for three, 58 for the six-group
   MLP box; the tent chain has 2^k pieces for one group. I4 at a budget is sound but then certifies nothing.
5. **The theory agent's lifted test L** (`nar/theory/staged.py`, its own implementation, run here against my oracle):
   sound and complete on the first five MLP stages, 128/128 invariant pairs over all 64 subsets, polynomial; its
   single-piece test AW gets 42/128. I did not port L into my kernel, so it is untested on the other solves and toys.
6. **Failure: DeepTransformerAdam solve 1 did not finish** (two attempts, 7 CPU-minutes each). Tightening one group
   already costs 59 to 74 branch-and-bound nodes at the tight corner; joint boxes blow up the union search. My
   first-unmet-disjunction search is the bottleneck there, not the cell count. Unresolved.
7. **Exact enumeration on the real engine** (section 7) [EXEC]: of 7 global knobs with a written other value, none moves
   any of the 273 Llama dense coefficients (single flips of all 7; all 32 joint worlds of 5), in either gauge; on the
   grid transformer `activation_alignment` moves 4 of 133 (the eps of W_q0, W_k0, W_q1, W_k1) and nothing else moves; on
   the MLP nothing moves (64 worlds). No flip changed sigma or mu on either model.
8. **Modelling gap**: every LP table is on the certified union problem, with the fallback modelled. The engine's own
   MLP solve is 52 rows x 30 variables, no disjunction; desiderata are a guard on the evaluated point. At 72 of 972
   grid points of P166's box (360 of 972 with E, T two-sided) the stability-only lex max differs from the union lex
   max, so the engine would take its enforced path there. That path was not executed under shifted rows.

## 1. Data (`extract.py`, `extract_llama.py`, `data.py`, `check_data.py`)

- Captured with `tools.solver_certificates.certificates` (`capture` + `certify`); MlpAdam, MlpSgd, MlpMuon compared
  field by field with `formal/TensorEngine/Proofs/Solver/<name>/Solve0.lean`: rows, order, pins, disjunctions, point,
  names all equal [EXEC]. `baseRowCount := 52` in Lean is the engine's rows; the Python certificate's 54 adds the two
  single-alternative desiderata (rows 52, 53); rows 54-62 are the selected arms.
- **Two problems, kept apart.** *Engine LP*: rows 0-51, 30 variables, 9 stages, no disjunction (`enforced = False`).
  *Union problem*: 54 common rows + 9 disjunctions (2, 2, 3, 3, 3, 2, 5, 3, 3 arms = 9720 leaves). Both give the nominal
  (0, 0, 0, -1/2, -1, 0, -1, -1, 0) [EXEC]. Sections 2-6 are on the union problem.
- My exact lex max over the union equals the engine's point on all 17 captured solves [EXEC]:

| derivation | solves | variables | common rows | disjunctions | stages | pins | cold exact solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| MlpAdam / Sgd / Muon | 1 | 30 | 54 | 9 | 9 | 0 | 0.02 s |
| MlpPositionsAdam | 3 | 19 | 37 | 3 | 6 / 6 / 3 | 0 / 0 / 3 | 0.01 s |
| PrenormTanhHalfSgd | 3 | 28 | 67-68 | 3 | 6 / 6 / 3 | 0 / 0 / 3 | 0.01 s |
| AttentionScaledAdam | 3 | 59 | 109 | 17 | 17 / 17 / 8 | 1 / 1 / 10 | 0.04 s |
| AdapterPinnedAdam | 3 | 81 | 192 | 12 | 4 | 7 | 0.02 s |
| TransformerAdam | 1 | 138 | 275 | 41 | 40 | 0 | 0.4 s |
| DeepTransformerAdam | 3 | 132 | 288 | 30 | 15 / 29 / 15 | 14 / 0 / 14 | 0.05-0.16 s |
| Llama dense (release, proxy) | 1 | 402 | 835 | 127 (457 arms) | 78 | 0 | 2.8-3.0 s |

- **Llama dense** (`llama_sizes.py`, `out/llama_sizes.json`): `arms.derived(proxy_config("dense", seq=TRACE_SEQ))` with
  `vocab` 50304 -> 1024, because the true trace passed 4.7 GB RSS in 20 s (limit 5 GB). Assumption: vocab is not a
  traced axis, so the LP is unchanged; not checked against the full trace. Derivation 9.9 s, peak 1.8 GB,
  39 rules, 33 `_solve_axis` calls, all on width: 9 with 402 variables x 834 rows x 78
  stages, 24 with 2 stages and 4 to 68 pins; each call carries 5 two-arm desiderata; 15
  `_lexicographic_max` calls and 14 `desiderata.split` nodes in all (one leaf per enforced call).
  The 127 disjunctions are the certificate's (`pruning.before`), not the engine call's.

## 2. Conventions

- Rows `a.x <= b` over free variables; pins substituted; order = variable indices; lex max over the union of leaves.
- **Box**: each group is a set of common rows sharing one shift theta_g added to their right-hand sides, theta_g in
  [lo, hi] containing the nominal 0. For a set O of groups to drop, O ranges over its intervals and the rest is 0.
- **Outcome** [MODEL] (`nlp.Problem.engine`): `union` with the lex vector; `fallback` (lex max of the engine rows alone)
  when the union is infeasible or a stage unbounded; `rejected` when the relaxation is unbounded; `infeasible`.
  A field is invariant on O iff mode and value equal the nominal at every point of the box of O.
- **Fields**: the 9 LP stage variables (the `mup` gauge reads init = sigma, Adam lr = mu) and the unit-gauge Adam lr
  `mu[W] - sigma[W]` for W_in, W_h1, W_out (P305 verdict 14, taken from the report, not re-derived from the renderer).
- **Kernel** (`nlp.py`, own code): exact active-set primal and dual simplex over lexicographic objective vectors, Bland's
  rule, artificial unit rows for lineality. A basis is lex-dual feasible when every real row's vector
  `Z_i = (Binv[t_k][i])_k` is lex >= 0 and every artificial one's is 0. Used fact (elementary, proved in the docstring's
  terms): for ANY right-hand side every feasible x has `(x_t) <=lex (Binv b_J)_t`. So bounds never need primal
  feasibility; only attainment does. Warm starts: a child node or a shifted RHS keeps the parent's basis dual feasible.
- `tensor_engine.lp` is HiGHS floats plus an exact dual per stage and keeps no basis, so it was used only as a
  cross-check.

## 3. Oracle (`oracle.py`, `differential.exact_oracle`, `crosscheck.py`)

- **Grid** (independent of the tests): an exact union solve at every point of a product grid with both ends, the
  subdivision points and the nominal: 18750 points on each MLP variant (5 or 6 values per group), 81-144 on the random
  boxes. P166 formula (3) holds at all 18750 points of the one-sided box [EXEC].
- **Cells** (not independent of test (d): same code, unlimited budget): the full piecewise-affine solution. Every
  "moves" verdict is confirmed by a direct solve at the cell's interior point; grid and cells never disagreed.
  Spot check: 3972 points (972 grid + 3000 random) on the one-sided and the E, T two-sided MLP boxes, 0 uncovered,
  0 wrong; toys likewise.
- **Kernel checks**: against HiGHS stage by stage on the common rows at 60 / 60 / 12 random box points (MLP,
  transformer, Llama dense): 0 mismatches. Brute force over all 9720 MLP leaves with HiGHS at the nominal, at row 16
  = -2 and at (T = -1/2, P = 1/4, V = -1/2): agrees with the branch and bound each time.
- Supports: inclusion-minimal R over all 64 subsets (no monotonicity assumed).

## 4. The tests (`param.py`)

| | test | what it does | solves |
|---|---|---|---|
| (a) | corner + guard | lex vectors at the tightest and loosest corner; certifies the common prefix; refuses unless both corners are `union` | 2 union solves |
| (a0) | corner, no guard | the same without the mode check: control | 2 |
| (c1) | I2, stored certificate, constant witness | `Uniqueness.lex` duals: a stage's bound survives iff none of its rows is in a group of O that can be weakened; witness = the engine's point, which must stay in the union at the tight corner | 0 |
| (c2) | I2 bounds + tight-corner witness | same bounds, witness prefix from one union solve at the tight corner (P166 item 2) | 1 |
| (b) | I1, one cell | the cell certificate below on the whole box, no splitting | about 2-3 |
| (d) | I4 | split the cell along the affine function the certificate failed on; budget 200 cell attempts; any open cell means nothing is certified | measured below |
| (e) | I4 per prefix | (d) on the order truncated at the last stage a field reads | 17x (d) on the MLP, same result |
| (f) | component + guard | fields in a connected component (rows, arms, whole disjunctions) that no row of O touches | 2 |
| control | dual-support-only | certifies a field when O misses the stored dual support of its own stages: unsound by design | 0 |

**Cell certificate** (what I1 became; I1 as literally stated needs a vertex and one basis for bound and witness, and
neither survives the degeneracy):
- *Point*: a generic point of the cell's relative interior (max-slack centre plus rational jitter).
- *Attainment*: the union branch and bound there gives a winning node and its basis J; `x(theta) = A_J^-1 b_J(theta)`
  must satisfy every row of the node on the cell (exact maximum of an affine function: interval arithmetic on a box,
  a small exact LP on a cut cell) and one arm of every undecided disjunction on the whole cell.
- *Bound over the union*: a branch-and-bound tree in which every node is closed by its own lex-dual-feasible basis
  (`u_N(theta) <=lex w(theta)` on the cell, decided exactly stage by stage) or by a Farkas combination negative on the
  cell. Lex weak duality makes `u_N` valid on the whole cell without primal feasibility. A bound that ties on a face
  and loses a later stage there excludes that face, which is certified as a lower-dimensional cell of its own.
- *Fallback*: a cell with no union point is certified in fallback mode on the engine rows.
- Any failure returns the affine function to split on. Soundness of a certified cell rests only on the two bullets
  above; genericity of the point affects completeness and termination only.

## 5. Differential on the MLP-Adam union problem (`run_mlp.py`, full output `out/mlp.md`)

### 5.1 P166's box (E, T one-sided): totals, supports, every O

Oracle disagreements (grid vs cells) or open cells: none

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 37 | 431 | 128 | 264 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 37 | 431 | 128 | 264 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 456 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 443 | 64 | 64 | 0 | 0 | 0.05 |
| (b) I1 one cell | SOUND | 38 | 430 | 68 | 196 | 246 | 64 | 0.20 |
| (d) I4 split | SOUND | 468 | 0 | 908 | 2832 | 4184 | 584 | 3.17 |
| (e) I4 per prefix | SOUND | 468 | 0 | 15801 | 44105 | 42568 | 6248 | 44.51 |
| (f) component + guard | SOUND | 12 | 456 | 128 | 264 | 0 | 0 | 0.12 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 124 | 0 | 0 | 0 | 0 | 0.00 |

(pairs = (O, field) over 64 subsets O and 12 fields; the oracle has 468 invariant pairs.)

Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:

| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (e) I4 per prefix | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PB | PB | PB | PBETUV | PBET | PBUV | PB | PB | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBTUV | TV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | TU | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | UV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | {} | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBUV | {} | {} | PBETUV | V |

Per O: fields certified invariant (by index: 0=sigma[W_in], 1=mu[W_in], 2=sigma[W_h1], 3=mu[W_h1], 4=unit_lr[W_in], 5=unit_lr[W_h1], 6=sigma[W_out], 7=mu[W_out]); cells = certified cells / distinct affine pieces of the exact solution on the box of O.

| O (free groups) | cells/pieces | ORACLE | (a) | (a0) | (c1) | (c2) | (b) | (d) | (e) | (f) | CONTROL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| {} | 1/1 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 | 01234567 |
| P | 2/2 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 013467 |
| B | 2/2 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 01234567 |
| E | 1/1 | 023567 | 0 | 0 | - | - | 023567 | 023567 | 023567 | - | 23567 |
| T | 1/1 | 0567 | 0 | 0 | - | - | 0567 | 0567 | 0567 | - | 23567 |
| U | 2/2 | 012467 | 0124 | 0124 | - | 0124 | - | 012467 | 012467 | - | 01234567 |
| V | 2/2 | 013467 | 014 | 014 | - | 014 | - | 013467 | 013467 | - | 0123456 |
| PB | 4/3 | 123567 | - | - | - | - | - | 123567 | 123567 | - | 013467 |
| PE | 2/2 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 367 |
| PT | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PU | 4/4 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 013467 |
| PV | 4/4 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 01346 |
| BE | 2/2 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 23567 |
| BT | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 23567 |
| BU | 4/4 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 01234567 |
| BV | 4/4 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 0123456 |
| ET | 1/1 | 0567 | 0 | 0 | - | - | 0567 | 0567 | 0567 | - | 23567 |
| EU | 2/2 | 0267 | 0 | 0 | - | - | - | 0267 | 0267 | - | 23567 |
| EV | 2/2 | 0367 | 0 | 0 | - | - | - | 0367 | 0367 | - | 2356 |
| TU | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 23567 |
| TV | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| UV | 4/4 | 01467 | 014 | 014 | - | 014 | - | 01467 | 01467 | - | 0123456 |
| PBE | 4/3 | 23567 | - | - | - | - | - | 23567 | 23567 | - | 367 |
| PBT | 4/3 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PBU | 8/6 | 1267 | - | - | - | - | - | 1267 | 1267 | - | 013467 |
| PBV | 8/6 | 1367 | - | - | - | - | - | 1367 | 1367 | - | 01346 |
| PET | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PEU | 4/4 | 267 | - | - | - | - | - | 267 | 267 | - | 367 |
| PEV | 4/4 | 367 | - | - | - | - | - | 367 | 367 | - | 36 |
| PTU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PTV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PUV | 8/8 | 167 | - | - | - | - | - | 167 | 167 | - | 01346 |
| BET | 2/2 | 567 | - | - | - | - | - | 567 | 567 | - | 23567 |
| BEU | 4/4 | 267 | - | - | - | - | - | 267 | 267 | - | 23567 |
| BEV | 4/4 | 367 | - | - | - | - | - | 367 | 367 | - | 2356 |
| BTU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 23567 |
| BTV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BUV | 8/8 | 167 | - | - | - | - | - | 167 | 167 | - | 0123456 |
| ETU | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 23567 |
| ETV | 2/2 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| EUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| TUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| PBET | 4/3 | 567 | - | - | - | - | - | 567 | 567 | - | 367 |
| PBEU | 8/6 | 267 | - | - | - | - | - | 267 | 267 | - | 367 |
| PBEV | 8/6 | 367 | - | - | - | - | - | 367 | 367 | - | 36 |
| PBTU | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PBTV | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBUV | 16/12 | 167 | - | - | - | - | - | 167 | 167 | - | 01346 |
| PETU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PETV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PEUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PTUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| BETU | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 23567 |
| BETV | 4/4 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BEUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| BTUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| ETUV | 4/4 | 067 | 0 | 0 | - | - | - | 067 | 067 | - | 2356 |
| PBETU | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 367 |
| PBETV | 8/6 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBEUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PBTUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| PETUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |
| BETUV | 8/8 | 67 | - | - | - | - | - | 67 | 67 | - | 2356 |
| PBETUV | 16/12 | 67 | - | - | - | - | - | 67 | 67 | - | 36 |

Negative controls on this box:
- row 16 at -2 (O = U): oracle moves mu[W_h1]: True; the dual-support-only control certifies it: True; real tests certifying it: none
- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: True; the control certifies it: True; real tests certifying it: none

Full box: 16 certified cells, 0 open, 12 distinct affine pieces. Wall 74.0s.
grid oracle: 18750 points, 22.4s; modes ['union']

Completeness, in the referee's terms: corner gives {P,B}, {P,B,E,T,V}, all six (as P166 (c)); I2 with the stored
duals is weaker still (sigma_in needs {P,B,E,T}, because `u0_l0` uses rows 2, 3, 52); I1 one cell gives
{P,B,U,V}, {P,B,T,U,V}, {P,B,T,U,V}; I4 is exact.

### 5.2 Box variants (P166 verdict 8, P305 verdict 13)

Full box: one-sided 16 certified cells, 0 open, 12 distinct affine pieces; T two-sided 58 certified cells, 0 open, 24 distinct affine pieces; E two-sided 16 certified cells, 0 open, 12 distinct affine pieces; both 58 certified cells, 0 open, 24 distinct affine pieces.

T two-sided:

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 29 | 399 | 128 | 328 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 29 | 399 | 128 | 328 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 416 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 403 | 64 | 128 | 0 | 0 | 0.06 |
| (b) I1 one cell | SOUND | 22 | 406 | 66 | 154 | 250 | 64 | 0.16 |
| (d) I4 split | SOUND | 428 | 0 | 1763 | 7251 | 8377 | 1154 | 7.96 |
| (f) component + guard | SOUND | 12 | 416 | 128 | 328 | 0 | 0 | 0.13 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 84 | 0 | 0 | 0 | 0 | 0.00 |


| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PBT | PBT | PBT | PBETUV | PBET | PBTUV | PBT | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBTUV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBTUV | {} | PBETUV | V |

E two-sided: supports sigma_in {P,B,E}, the rest as on the one-sided box (table in `out/mlp.md`). Both two-sided:

| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | SOUND | 25 | 399 | 128 | 340 | 0 | 0 | 0.12 |
| (a0) corner, no guard | SOUND | 25 | 399 | 128 | 340 | 0 | 0 | 0.12 |
| (c1) I2 stored cert, const witness | SOUND | 12 | 412 | 0 | 0 | 0 | 0 | 0.00 |
| (c2) I2 stored bounds + tight-corner witness | SOUND | 25 | 399 | 64 | 140 | 0 | 0 | 0.06 |
| (b) I1 one cell | SOUND | 12 | 412 | 65 | 162 | 252 | 64 | 0.15 |
| (d) I4 split | SOUND | 424 | 0 | 2096 | 8851 | 9932 | 1376 | 7.12 |
| (f) component + guard | SOUND | 12 | 412 | 128 | 340 | 0 | 0 | 0.12 |
| CONTROL dual-support-only (unsound) | **120 VIOLATIONS** | 344 | 80 | 0 | 0 | 0 | 0 | 0.00 |


| field | ORACLE | (a) corner + guard | (a0) corner, no guard | (c1) I2 stored cert, const witness | (c2) I2 stored bounds + tight-corner witness | (b) I1 one cell | (d) I4 split | (f) component + guard | CONTROL dual-support-only (unsound) |
|---|---|---|---|---|---|---|---|---|---|
| sigma[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| mu[W_in] | ET | PBET | PBET | PBETUV | PBET | PBETUV | ET | PBETUV | ET |
| sigma[W_h1] | TV | PBETV | PBETV | PBETUV | PBETV | PBETUV | TV | PBETUV | P |
| mu[W_h1] | TU | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | TU | PBETUV | {} |
| unit_lr[W_in] | PBET | PBET | PBET | PBETUV | PBET | PBETUV | PBET | PBETUV | ET |
| unit_lr[W_h1] | UV | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | UV | PBETUV | P |
| sigma[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | {} | PBETUV | {} |
| mu[W_out] | {} | PBETUV | PBETUV | PBETUV | PBETUV | PBETUV | {} | PBETUV | V |

### 5.3 Controls on the MLP (all fire)

| control | sigma_in | sigma_h1 | mu_h1 | other moves |
|---|---:|---:|---:|---|
| nominal | 0 | -1/2 | -1 | |
| row 16 at -2 | 0 | -1/2 | **-2** | |
| rows 3, 9, 13 at +1/2 | 0 | **-1** | -3/2 | mu_in 1/2 |
| row 19 at -1 | 0 | **-1** | -1 | |
| row 2 at +1/2 | 0 | -1/2 | -1 | mu_in 1/2 only |
| row 2 at -1/2 | **-1/2** | -1/2 | -1 | mu_in -1/2 |

- Dual-support-only certifies mu[W_h1] on O = {U} and sigma[W_h1] on O = {T}; the oracle shows both move. 120
  violations per variant in all.
- No real test certifies mu[W_h1] on O = {U} or sigma[W_h1] on O = {T}; every test's supports for mu[W_h1] contain
  T and U, and for sigma[W_h1] contain T, on all four variants.

### 5.4 The theory agent's final algorithm (`theory_diff.py`, `out/theory_diff.md`)

`nar/theory/staged.py` (its implementation, first five stages, P166's box, all 64 subsets) against my oracle:

| theory test | certified but moving (violations) | certified / invariant pairs | missed |
|---|---:|---:|---:|
| AW (affine witness, single piece) | none  | 42 / 128 | 86 |
| L (lifted) | none  | 128 / 128 | 0 |

Inclusion-minimal supports:

| field | ORACLE | AW | L |
|---|---|---|---|
| sigma[W_in] | PB | PB | PB |
| mu[W_in] | ET | PBET | ET |
| mu[b_in] | {} | PB | {} |
| sigma[W_h1] | TV | PBTV | TV |
| mu[W_h1] | TU | PBTUV | TU |

L misses 0 invariant pairs, e.g. []

## 6. Other solves, single-cell statistics, toys

### 6.1 Random boxes on rule rows (`run_others.py`)

Boxes: 4 groups of 1-3 rows whose reason starts "term of" (two groups from rows tight at the nominal, two from any),
intervals drawn from [0, 1/2], [-1/2, 1/2], [-1/2, 0], [-1, 1/2]; all 16 subsets; hand-free but not rule-derived
(no occurrence binding exists). I4 budget 100 (60 transformer, 30 Llama). "open" cells are regions where the engine
rows themselves are infeasible, which the certificate does not handle; the oracle then rests on the grid alone.

## MlpPositionsAdam solve 1 (axis width): 19 variables, 37 common rows (35 engine rows), 3 disjunctions (arms 15), 6 stages, 0 pins, enforced=False; 9 fields; 1 components among the stages; nominal cold solve 0.01s

- seed 0: A: rows [6, 12] in [-1/2, 1/2]; B: rows [2, 19] in [-1/2, 0]; C: rows [33] in [-1, 1/2]; D: rows [11, 17] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 50 cells / 0 open / 15 pieces; 7 of 9 fields move on the full box; oracle notes: none; 3.4s
- seed 1: A: rows [12] in [0, 1/2]; B: rows [19] in [0, 1/2]; C: rows [10, 26] in [-1, 1/2]; D: rows [25, 27, 13] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 8 cells / 0 open / 6 pieces; 4 of 9 fields move on the full box; oracle notes: none; 0.7s
- seed 2: A: rows [30, 31, 6] in [0, 1/2]; B: rows [4] in [-1/2, 1/2]; C: rows [28, 11] in [-1/2, 1/2]; D: rows [8, 25, 15] in [0, 1/2]. Grid 81 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 5 of 9 fields move on the full box; oracle notes: none; 0.8s
- seed 3: A: rows [25, 6] in [-1, 1/2]; B: rows [17, 33, 19] in [0, 1/2]; C: rows [27, 0] in [-1/2, 0]; D: rows [12, 4, 15] in [-1/2, 0]. Grid 108 points, modes ['union']; full box 20 cells / 0 open / 9 pieces; 8 of 9 fields move on the full box; oracle notes: none; 1.7s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 207 / 356 | 149 | 2.5 | 0.0 | 0.0 | 0.002 |
| (c2) I2 stored bounds + tight-corner witness | none | 155 / 356 | 201 | 1.0 | 0.0 | 0.0 | 0.001 |
| (b) I1 one cell | none | 158 / 356 | 198 | 1.7 | 3.2 | 1.0 | 0.002 |
| (d) I4 split | none | 356 / 356 | 0 | 16.3 | 88.2 | 7.7 | 0.042 |
| (f) component + guard | none | 36 / 356 | 320 | 2.5 | 0.0 | 0.0 | 0.002 |
| CONTROL dual-support-only (unsound) | 110 | 222 / 356 | 134 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_in]'), (0, 'A', 'sigma[W_in]'), (0, 'B', 'sigma[W_in]'), (1, 'C', 'mu[W_h]')]

## PrenormTanhHalfSgd solve 1 (axis width): 28 variables, 67 common rows (62 engine rows), 3 disjunctions (arms 7), 6 stages, 0 pins, enforced=True; 9 fields; 1 components among the stages; nominal cold solve 0.01s

- seed 0: A: rows [9, 34] in [-1/2, 1/2]; B: rows [4, 54] in [-1/2, 0]; C: rows [60] in [-1, 1/2]; D: rows [21, 29] in [-1/2, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 9 cells / 2 open / 6 pieces; 9 of 9 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('D',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'C', 'D'): {'grid_ ...
- seed 1: A: rows [21] in [0, 1/2]; B: rows [57] in [0, 1/2]; C: rows [17, 37] in [-1, 1/2]; D: rows [36, 41, 27] in [-1/2, 1/2]. Grid 108 points, modes ['fallback', 'union']; full box 49 cells / 0 open / 8 pieces; 9 of 9 fields move on the full box; oracle notes: none; 8.4s
- seed 2: A: rows [59, 36, 25] in [0, 1/2]; B: rows [15] in [-1/2, 1/2]; C: rows [56, 17] in [-1/2, 1/2]; D: rows [4, 41, 29] in [0, 1/2]. Grid 81 points, modes ['fallback', 'union']; full box 61 cells / 0 open / 3 pieces; 9 of 9 fields move on the full box; oracle notes: none; 5.9s
- seed 3: A: rows [56, 33] in [0, 1/2]; B: rows [41] in [-1, 1/2]; C: rows [59, 52] in [-1, 1/2]; D: rows [0, 31] in [0, 1/2]. Grid 144 points, modes ['union']; full box 9 cells / 0 open / 6 pieces; 7 of 9 fields move on the full box; oracle notes: none; 1.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 147 / 180 | 33 | 3.1 | 0.0 | 0.0 | 0.003 |
| (c2) I2 stored bounds + tight-corner witness | none | 114 / 180 | 66 | 2.1 | 0.0 | 0.0 | 0.002 |
| (b) I1 one cell | none | 120 / 180 | 60 | 2.3 | 3.4 | 1.0 | 0.005 |
| (d) I4 split | none | 180 / 180 | 0 | 33.3 | 199.8 | 10.6 | 0.115 |
| (f) component + guard | none | 36 / 180 | 144 | 2.5 | 0.0 | 0.0 | 0.002 |
| CONTROL dual-support-only (unsound) | 294 | 150 / 180 | 30 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[U]'), (0, 'A', 'mu[v]'), (0, 'A', 'sigma[U]'), (1, 'C', 'mu[U]')]

## AdapterPinnedAdam solve 1 (axis width): 81 variables, 192 common rows (186 engine rows), 12 disjunctions (arms 34), 4 stages, 7 pins, enforced=False; 4 fields; 1 components among the stages; nominal cold solve 0.02s

- seed 0: A: rows [29, 112] in [-1/2, 1/2]; B: rows [17, 130] in [-1/2, 0]; C: rows [125] in [-1, 1/2]; D: rows [32, 51] in [-1/2, 1/2]. Grid 108 points, modes ['fallback', 'infeasible', 'union']; full box 6 cells / 2 open / 2 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('D',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', ' ...
- seed 1: A: rows [56] in [-1, 1/2]; B: rows [151] in [-1/2, 1/2]; C: rows [35, 96] in [0, 1/2]; D: rows [89, 132, 149] in [0, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 2 cells / 1 open / 1 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}}; 1.6s
- seed 2: A: rows [170, 117, 61] in [-1, 1/2]; B: rows [35] in [0, 1/2]; C: rows [112, 29] in [-1/2, 1/2]; D: rows [138, 146, 21] in [-1/2, 1/2]. Grid 108 points, modes ['infeasible', 'union']; full box 2 cells / 2 open / 2 pieces; 4 of 4 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 2}, ('B', 'C', ...

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 53 / 53 | 0 | 3.8 | 0.0 | 0.0 | 0.008 |
| (c2) I2 stored bounds + tight-corner witness | none | 53 / 53 | 0 | 2.0 | 0.0 | 0.0 | 0.005 |
| (b) I1 one cell | none | 28 / 53 | 25 | 2.2 | 3.6 | 1.0 | 0.006 |
| (d) I4 split | none | 53 / 53 | 0 | 11.3 | 65.6 | 4.2 | 0.050 |
| (f) component + guard | none | 12 / 53 | 41 | 2.5 | 0.0 | 0.0 | 0.005 |
| CONTROL dual-support-only (unsound) | 123 | 53 / 53 | 0 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_down_A]'), (0, 'A', 'mu[W_down_B]'), (0, 'A', 'mu[W_up_A]'), (1, 'A', 'mu[W_down_A]')]

## AttentionScaledAdam solve 1 (axis width): 59 variables, 109 common rows (108 engine rows), 17 disjunctions (arms 63), 17 stages, 1 pins, enforced=True; 25 fields; 1 components among the stages; nominal cold solve 0.04s

- seed 0: A: rows [77, 85] in [-1, 1/2]; B: rows [48] in [-1/2, 1/2]; C: rows [9, 56] in [-1/2, 1/2]; D: rows [67] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 30 cells / 0 open / 16 pieces; 9 of 25 fields move on the full box; oracle notes: none; 7.7s
- seed 1: A: rows [85] in [-1, 1/2]; B: rows [101] in [-1/2, 0]; C: rows [63] in [-1, 1/2]; D: rows [92, 20] in [-1/2, 1/2]. Grid 144 points, modes ['union']; full box 15 cells / 0 open / 12 pieces; 10 of 25 fields move on the full box; oracle notes: none; 4.4s
- seed 2: A: rows [69, 50, 102] in [0, 1/2]; B: rows [18] in [-1, 1/2]; C: rows [34] in [0, 1/2]; D: rows [16, 80] in [-1/2, 1/2]. Grid 108 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 6 of 25 fields move on the full box; oracle notes: none; 2.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 525 / 996 | 471 | 3.2 | 0.0 | 0.0 | 0.008 |
| (c2) I2 stored bounds + tight-corner witness | none | 507 / 996 | 489 | 2.2 | 0.0 | 0.0 | 0.004 |
| (b) I1 one cell | none | 173 / 996 | 823 | 2.3 | 3.6 | 1.0 | 0.007 |
| (d) I4 split | none | 996 / 996 | 0 | 25.7 | 100.0 | 7.8 | 0.105 |
| (f) component + guard | none | 75 / 996 | 921 | 3.2 | 0.0 | 0.0 | 0.008 |
| CONTROL dual-support-only (unsound) | 122 | 902 / 996 | 94 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_o]'), (0, 'A', 'sigma[W_o]'), (0, 'B', 'mu[W_k]'), (1, 'A', 'sigma[W_o]')]


## TransformerAdam solve 0 (axis width): 138 variables, 275 common rows (274 engine rows), 41 disjunctions (arms 167), 40 stages, 0 pins, enforced=True; 59 fields; 1 components among the stages; nominal cold solve 0.41s

- seed 0: A: rows [187, 20] in [-1/2, 1/2]; B: rows [227, 217] in [-1/2, 0]; C: rows [137, 210] in [-1/2, 1/2]; D: rows [263, 98] in [0, 1/2]. Grid 81 points, modes ['union']; full box 4 cells / 0 open / 4 pieces; 10 of 59 fields move on the full box; oracle notes: none; 20.1s
- seed 1: A: rows [250] in [-1/2, 1/2]; B: rows [117] in [0, 1/2]; C: rows [215] in [-1, 1/2]; D: rows [206, 166] in [0, 1/2]. Grid 108 points, modes ['union']; full box 5 cells / 0 open / 4 pieces; 4 of 59 fields move on the full box; oracle notes: none; 4.9s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 1202 / 1776 | 574 | 3.8 | 0.0 | 0.0 | 0.039 |
| (c2) I2 stored bounds + tight-corner witness | none | 1127 / 1776 | 649 | 2.8 | 0.0 | 0.0 | 0.031 |
| (b) I1 one cell | none | 468 / 1776 | 1308 | 3.0 | 3.4 | 1.0 | 0.039 |
| (d) I4 split | none | 1776 / 1776 | 0 | 14.0 | 30.7 | 3.8 | 0.207 |
| (f) component + guard | none | 118 / 1776 | 1658 | 3.8 | 0.0 | 0.0 | 0.039 |
| CONTROL dual-support-only (unsound) | 88 | 1752 / 1776 | 24 | 0.0 | 0.0 | 0.0 | 0.000 |
  - violations e.g. [(0, 'A', 'mu[W_k0]'), (0, 'A', 'sigma[W_v1]'), (0, 'A', 'unit_lr[W_k0]'), (1, 'A', 'sigma[W_down1]')]



## LlamaDense solve 0 (axis width): 402 variables, 835 common rows (834 engine rows), 127 disjunctions (arms 457), 78 stages, 0 pins, enforced=True; 117 fields; 1 components among the stages; nominal cold solve 2.82s

- seed 0: A: rows [679, 796] in [-1/2, 1/2]; B: rows [39, 240] in [-1/2, 1/2]; C: rows [441, 378, 825] in [-1/2, 0]; D: rows [437, 337] in [-1/2, 1/2]. Grid 81 points, modes ['infeasible', 'union']; full box 4 cells / 1 open / 4 pieces; 117 of 117 fields move on the full box; oracle notes: {('A',): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}, ('A', 'B', 'C', 'D'): {'grid_only': [], 'cells_only': [], 'open': 1}}; 23.0s
- seed 1: A: rows [519] in [-1, 1/2]; B: rows [237] in [-1/2, 1/2]; C: rows [449] in [0, 1/2]; D: rows [428, 593] in [-1, 1/2]. Grid 144 points, modes ['union']; full box 12 cells / 0 open / 8 pieces; 8 of 117 fields move on the full box; oracle notes: none; 67.8s

| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) corner + guard | none | 1207 / 2698 | 1491 | 2.2 | 0.0 | 0.0 | 0.128 |
| (b) I1 one cell | none | 464 / 2698 | 2234 | 1.4 | 3.6 | 1.0 | 0.067 |
| (d) I4 split | none | 2698 / 2698 | 0 | 9.5 | 51.5 | 5.7 | 0.745 |
| (f) component + guard | none | 234 / 2698 | 2464 | 2.0 | 0.0 | 0.0 | 0.126 |

DeepTransformerAdam solve 1: no result (finding 6). (f) never helped beyond trivial cases: every solve is one
component.

### 6.2 How often one cell contains the box (`basis_stats.py`)

| solve | groups | box kind | boxes | one cell suffices | median / max cells when split | boxes left open at budget 40 |
|---|---|---|---:|---:|---|---:|
| MLP-Adam solve 0 (union problem) | all 63 subsets of P, B, E, T, U, V | weaken | 63 | 31 | 2 / 4 | 0 |
| MLP-Adam solve 0 (union problem) | all 63 subsets of P, B, E, T, U, V | tighten | 63 | 31 | 2 / 4 | 0 |
| MLP-Adam solve 0 (union problem) | all 63 subsets of P, B, E, T, U, V | two_sided | 63 | 0 | 8 / 20 | 7 |
| MlpAdam solve 0: 31 rule rows, 30 tight at the union optimum | | | | | | |
| | one tight rule row | weaken | 40 | 40 | - / - | 0 |
| | one tight rule row | tighten | 40 | 40 | - / - | 0 |
| | one tight rule row | two_sided | 40 | 0 | 2 / 2 | 0 |
| | one slack rule row | weaken | 40 | 40 | - / - | 0 |
| | one slack rule row | tighten | 40 | 40 | - / - | 0 |
| | one slack rule row | two_sided | 40 | 40 | - / - | 0 |
| | three random rule rows, one group each | weaken | 20 | 17 | 2 / 2 | 0 |
| | three random rule rows, one group each | tighten | 20 | 13 | 2 / 5 | 0 |
| | three random rule rows, one group each | two_sided | 20 | 0 | 8 / 16 | 0 |
| TransformerAdam solve 0: 162 rule rows, 159 tight at the union optimum | | | | | | |
| | one tight rule row | weaken | 30 | 30 | - / - | 0 |
| | one tight rule row | tighten | 30 | 27 | 1 / 1 | 1 |
| | one tight rule row | two_sided | 30 | 1 | 2 / 2 | 0 |
| | one slack rule row | weaken | 30 | 30 | - / - | 0 |
| | one slack rule row | tighten | 30 | 30 | - / - | 0 |
| | one slack rule row | two_sided | 30 | 30 | - / - | 0 |
| | three random rule rows, one group each | weaken | 15 | 15 | - / - | 0 |
| | three random rule rows, one group each | tighten | 15 | 9 | 1 / 2 | 0 |
| | three random rule rows, one group each | two_sided | 15 | 0 | 8 / 12 | 0 |
| LlamaDense solve 0: 480 rule rows, 479 tight at the union optimum | | | | | | |
| | one tight rule row | weaken | 14 | 14 | - / - | 0 |
| | one tight rule row | tighten | 14 | 11 | 0 / 1 | 2 |
| | one tight rule row | two_sided | 14 | 0 | 2 / 2 | 0 |
| | one slack rule row | weaken | 14 | 14 | - / - | 0 |
| | one slack rule row | tighten | 14 | 14 | - / - | 0 |
| | one slack rule row | two_sided | 14 | 14 | - / - | 0 |
| | three random rule rows, one group each | weaken | 7 | 7 | - / - | 0 |
| | three random rule rows, one group each | tighten | 7 | 4 | 0 / 2 | 2 |
| | three random rule rows, one group each | two_sided | 7 | 0 | 8 / 8 | 2 |

"open" under tightening = the engine rows become infeasible. Tight rule rows: 30 of 31 (MLP), 159 of 162
(transformer), 479 of 480 (Llama dense).

### 6.3 Toys (`toys.py`, `out/toys.md`)

- **Fallback** (0 <= x <= 2, desideratum x >= z, max -x, z in [0, 3]): unguarded corner certifies the field (both
  corners 0), oracle shows -1 at z = 1: caught. The guard refuses. I4: union cell z in [0, 2] with slope, fallback cell
  [2, 3], and the face z = 2 certified as a union point.
- **Unbounded losing leaf**:
- x <= 0, {y <= 0 | x <= -1}: lex max over the union = ['0', '0']; modelled engine outcome = rejected (executed on the engine through `solve._solve_axis`: raises `Unbounded` in both cases)
- control x <= 0, {y <= 0 | x <= 0}: lex max over the union = ['0', 'inf']; modelled engine outcome = rejected (executed on the engine through `solve._solve_axis`: raises `Unbounded` in both cases)
  My model returns `rejected` for both, matching the executed engine but only because the relaxation is unbounded; the
  path dependence P305 (c) describes is not modelled. Note: a bounded nominal relaxation has a lex-dual-feasible basis,
  and that bounds every node for every right-hand side, so no RHS box can create this case.
- **Endpoints miss** (x <= t, y <= x, y <= 2 - x): endpoint-field control certifies y; corner refuses; I4 finds 2 cells.
- **Coupling** (x <= a, x + y <= 1, y <= 1): no test certifies y.
- **Duplicate rows** (x <= a, x <= b, weakened): supports {A} and {B}, both found; single-toggle control certifies
  x on O = {A, B}: caught.
- **Union jump** (x <= theta, 0 <= y <= 1, {y <= 0 | x <= 0}): 3 cells: theta < 0, theta > 0 and the point theta = 0,
  where the closed right cell is wrong and the certificate excludes it.
- **Tent chain**:

| k | pieces of the full solution | certified cells | open | cell attempts | exact LPs | theta-LPs | s | I4 budget 16 certifies | component test certifies |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 2 | 2 | 0 | 6 | 12 | 22 | 0.00 | ['z'] | ['z'] |
| 2 | 4 | 4 | 0 | 14 | 24 | 79 | 0.01 | ['z'] | ['z'] |
| 3 | 8 | 8 | 0 | 30 | 48 | 224 | 0.02 | ['z'] | ['z'] |
| 4 | 16 | 16 | 0 | 47 | 73 | 431 | 0.07 | - | ['z'] |
| 5 | 32 | 32 | 0 | 79 | 120 | 873 | 0.16 | - | ['z'] |
| 6 | 64 | 64 | 0 | 143 | 215 | 1857 | 0.42 | - | ['z'] |
| 7 | 128 | 128 | 0 | 271 | 407 | 4053 | 1.15 | - | ['z'] |

  z is invariant; budgeted I4 stops certifying it at k = 4; the component test certifies it at every k.
- Violations on the toys, controls and the unguarded test only:
- fallback (P166 b): (a0) corner, no guard: O=Z minus_x
- fallback (P166 b): CONTROL endpoint-field (unsound): O=Z minus_x
- fallback (P166 b): CONTROL single-toggle (unsound): O=Z minus_x
- endpoints miss (P166 v6): CONTROL endpoint-field (unsound): O=T y
- endpoints miss (P166 v6): CONTROL single-toggle (unsound): O=T y
- duplicate rows (joint dependence): CONTROL single-toggle (unsound): O=AB x

## 7. Exact enumeration on the real engine (`flip_enum.py`, `flip_sanity.py`, `out/flip_*.json`)

No LP model: `derive(d.source, assumptions', ...)` then `parameterize` with `arms.engine_training`, under every joint
combination of global `Assumptions` knobs, each at its first other vocabulary value (`rules_data._alternatives`);
`structures` = every parameter set to `aligned` together. `broadcast_means` resolves to the nominal and is dropped.
Dependence = membership in an inclusion-minimal support computed from all worlds.

| model | coefficients | knobs enumerated jointly | worlds | refusals | coefficients moved by any world | depend on none |
|---|---:|---|---:|---:|---|---:|
| mlp | 42 | activation_alignment, gradient_scale, value_independence, depth_coherence, capture_joint_law, structures | 64 | 0 | 0 | 42 |
| transformer | 133 | the same six | 64 | 0 | 4, all through activation_alignment: eps of W_q0, W_k0, W_q1, W_k1 | 129 |
| Llama dense (vocab 1024) | 273 | the first five (cap of 5; `structures` only as a single flip) | 32 | 0 | 0 | 273 |

- Per knob on Llama dense, coefficients depending on it: activation_alignment 0, gradient_scale 0,
  value_independence 0, depth_coherence 0, capture_joint_law 0, structures 0 (single flip only). By field: 39 / 39 of
  each of multiplier, init_std, lr, eps, weight_decay, one_minus_beta1, one_minus_beta2 depend on none. Identical in
  the `mup` and `unit` gauges. No jointly-only dependence and no non-unique support appeared on any model.
- What the flips do change (`out/flip_sanity.txt`): transformer: `activation_alignment` changes grad on 12 of 19
  parameters, `gradient_scale` on 4, sigma and mu on none; Llama dense: no flip changes sigma, mu or grad on any of 39.
- Limits: one alternative value per knob; 7 of the 402 single-knob ablations the engine enumerates on Llama dense
  (195 per-parameter structures, 40 propagation, 39 update ranks, the per-op `copy_common` / `init_coherent` members
  were not run); `Beta` interval values not probed. 32 worlds took 73 s after the 10 s trace (about 2.3 s per world).
- Reading: under this declared finite family none of these names is a premise of any Llama dense coefficient. That
  says the family's other values are inert on this graph, not that the names are proved.

## 8. Cost

Measured, my pure-Python exact kernel on the union problem (the engine's HiGHS call is 0.08 s on Llama dense):

| | MLP (30 x 54, 9 disj.) | transformer (138 x 275, 41) | Llama dense (402 x 835, 127) |
|---|---:|---:|---:|
| cold exact lex solve | 0.02 s | 0.4 s | 2.8 s |
| warm union solve at a shifted RHS | 0.001 s | 0.01-0.04 s | 0.06 s |
| corner test, per call | 0.002 s | 0.04 s | 0.13 s |
| I4, per call (4 groups, mixed intervals; MLP: the 64 subsets of 6 groups) | 0.05 s | 0.2 s, 14 exact LPs, 3.8 cells | 0.75 s, 9.5 exact LPs, 5.7 cells |
| I4, full six-group box | 31 cell attempts, 55 exact LPs, 0.25 s | | |

Estimates for a release model, with assumptions stated:
- *Single full-box pass, g groups*: cells grow as 2^(two-sided groups on tight rows) (measured 2, 8, 58 for 1, 3, 6).
  With ANATOMY's count of two LP-reading names on Llama dense, g = 2: about 4 cells, about 10 exact LPs, under 2 s.
  At g = 10 two-sided groups, about 10^3 cells at 0.13 s each measured, so minutes to tens of minutes in this kernel (extrapolated, not run); g in the hundreds is out of
  reach for the exact pass and needs a polynomial test (corner: 2 solves; L: not measured beyond the MLP).
- *Per-field refinement* (deletion filter): at most g calls per field, each on the box of the groups dropped so far;
  78 stages x g = 2 x 0.75 s is about 2 minutes on Llama dense, and one full-box pass already answers every field.
- Assumptions: boxes are RHS shifts of identified rows (no such binding exists yet); the union problem stands for the
  engine; cell counts on rule-derived boxes resemble the random ones; DeepTransformer-like search blow-ups do not occur.
- Exact enumeration on the engine instead: 2.3 s per world on Llama dense, so 2^g worlds cost 2.3 x 2^g seconds
  (g = 5: 73 s measured).

## 9. Test spec for the repo (text only, nothing applied)

Files: `tests/test_narrowing.py` (fast), `tests/test_narrowing_slow.py` (marker `slow`), helper `tests/narrowing_oracle.py`.

1. **Graphs**: `mlp()` under ADAM (the MlpAdam certificate), `mlp_with_positions()`, `attention_block("scaled")`; slow:
   `transformer()`. Problems come from `tools.solver_certificates.certificates(name)`, never from a pasted LP.
2. **Boxes, derived**: groups and intervals come from the rules: a row built from `Under(S, e, over=K)` on an upper
   bound gets [0, K/2] on its axis (its LLN form); an `If` / `Choice` reading gets the row its other branch emits,
   obtained by re-running the rule call with the knob flipped (`rules_data._ablations`); a premise with neither is not
   in any box and must stay charged (asserted). Until occurrence binding exists, the test builds groups from `RowLog`
   (op, phase) records, and the six-group MLP box is asserted to be what that construction returns, not typed in.
3. **Oracle**: for each box and each subset O (all subsets up to 6 groups; 20 seeded random subsets above), exact
   re-solve at every point of the product grid {lo, midpoint, hi, 0} per group, plus the interior point of every cell
   the narrowing reports. On real-engine cases (4 below) the oracle is re-derivation, not an LP.
4. **Assertions** (each against the oracle's computed sets, no literal exponents, no counts alone):
   - soundness: `certified(O) <= oracle_invariant(O)` for every O; a failure prints O, field, the grid point and both
     values;
   - exactness where claimed: when the narrowing reports no open cell, `certified(O) == oracle_invariant(O)`, and its
     cell values equal the direct solve at 200 seeded points;
   - supports: the reported inclusion-minimal supports equal the oracle's (on the MLP box this is where {P,B},
     {T,V}, {T,U} appear, as oracle output);
   - gauge: the same on the rendered fields of `parameterize(d, ADAM, gauge)` for both gauges (catches cancellation);
   - real engine: for every joint flip of the enumerable knobs on `mlp()` and `transformer()`, a coefficient outside the
     reported support keeps its rendered value.
5. **Negative controls** (each must fail when the unsound variant is substituted, asserted as "the oracle finds a
   violation"): dual-support-only on the MLP box (the oracle must report mu[W_h1] moving for O = the group of row 16
   and sigma[W_h1] for O = the group of rows 3, 9, 13, where the rows are found as "the Dshared[W_h1] term row tight
   with F[h0]" and "the O(1)-per-step caps of the input layer", by `RowLog`); corner test without the guard on the
   fallback toy; endpoint-field on (x <= t, y <= x, y <= 2 - x); single-toggle on duplicate rows. Plus: each real test
   keeps those two groups in the two supports.
6. **Budget control**: the tent chain at k = 6 with a 16-cell budget must report "uncertified", certify nothing, and
   still pass soundness.
7. **Runtime**: fast file under 60 s at `-n 2` (MLP all subsets: 3 s for I4, 18 s for the 18750-point grid; use the
   972-point grid in the fast file); slow file about 5 minutes (transformer boxes, Llama dense behind `slow`).
8. `tests/known_misses.py` gets no entry: an unsound certificate is a failing test.

## 10. Not done, or weak

- The engine was never run on shifted rows; outcomes are my model (finding 8).
- L was checked through the theory agent's code on the MLP only; I3 was not built; (c) handles the stored proofs'
  leaves, and all 17 captured proofs are leaves, so `split` / `empty` proofs are untested.
- The cells oracle shares code with test (d); independence comes from the grid, the per-cell direct solves and the
  9720-leaf brute force at three points.
- Cells where the engine rows are infeasible stay open; DeepTransformerAdam is unresolved; boxes on arms and
  normal-changing alternatives are out of scope; grids on the random boxes are coarse (3-4 values per group).
- Compute used: about 45 CPU-minutes including the abandoned runs.

## 11. Files

`nlp.py` kernel; `param.py` boxes, cells, certificate, tests, controls; `oracle.py`; `differential.py`; `mlp_box.py`;
`run_mlp.py`, `run_others.py`, `toys.py`, `basis_stats.py`, `crosscheck.py`, `theory_diff.py`; `extract.py`,
`extract_llama.py`, `llama_sizes.py`, `data.py`, `check_data.py`; `flip_enum.py`, `flip_sanity.py`; `watch.sh` (RSS cap).
Outputs: `out/mlp.md`, `out/others.log`, `out/others_transformer.log`, `out/others_llama.log`, `out/basis_stats.md`,
`out/toys.md`, `out/crosscheck.md`, `out/theory_diff.md`, `out/llama_sizes.json`, `out/flip_*.json`, `out/flip_sanity.txt`.
