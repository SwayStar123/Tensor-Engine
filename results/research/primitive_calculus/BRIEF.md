# Brief: a single-source primitive calculus (read-only research, 2026-12-10)

Repo: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine` (master at b544cda399). Project rules: `CLAUDE.md`.

## Rules (binding for every worker)

- Read and think only. Run no code, tests, python, lean or lake (this PC freezes under load). Read-only shell
  commands (`grep`, `wc`, `awk`, `sed -n`, `git show`, `git log`) are fine.
- Never check out branches; read other branches with `git show origin/<branch>:<path>`.
- Never kill processes you did not start.
- Write only under `results/research/primitive_calculus/`, and only your own output file.
- Papers are quoted exactly (from `docs/papers/`, source-anchored to the arXiv TeX); never state a paper's rule from memory.
- Every claim about the code cites `path:line`. Mark inferences "(inf)". Counts say how they were measured.
- If you spawn a subagent, never end your turn while it still runs.

## Context

A previous round (`results/research/rules_from_master_theorem/`, read `RESULT.md` and `census.md`) asked whether one
Tensor Programs exponent theorem could derive the per-primitive rules of the 44 primitive kinds
(`tensor_engine/primitives/`, 19.9k lines in kind modules; the `Primitive` base class with ~100 hooks is
`tensor_engine/primitives/base.py:450-1485`). It found exponent rule text is only ~1.1k lines (5.5%); hooks a typed
decomposition yields mechanically ~1.5k; the rest is per-op knowledge with no theorem behind it:

| category (census.md:183-197) | hooks | lines |
|---|---|---|
| coherence / copies / parity / invariance / lineage / dependence / capture laws | `init_parity`, `copy_backward`, `dependence`, `invariance`, `lineage`, `capture_law`, `own_gains`, `copy_flow`, `change_coherence`, `coherence_sign`, `law`, `capture_inputs` | ≈1.4k |
| first-step constants | `first_step` (32 kinds, 1,121), `_features_first_step` | ≈1.2k |
| execution / predict / init / trace / conformance | `run`, `predict`, `base_value`, `base_gain`, `init`, `constants`, `trace`, `traced`, `conformance_case` | ≈1.7k |
| Lipschitz / layout | `lipschitz`, `lipschitz_layouts`, `output_layout`, `layout_map` | ≈0.7k |
| accumulation counts / positions | `sum_rule`, `forward_sums`, `base_counts`, `positions_law` | ≈0.5k |
| key restrictions | `visible_keys`, `hidden_after`, `entry_floor/ceiling/tail`, keymask | ≈0.4k |
| eps / regime / floor reads | `eps_moment`, `eps_statistic`, `eps_refused`, `floored`, `divisor_nonzero` | ≈0.2k |
| stated premises | `own_stated`, `upstream_stated`, `post_solve_premises`, `certificates`, `param_stated` | ≈0.25k |
| depth / gradient support / unit constants | `depth_share`, `gradient_support`, `capture_*`, `unit_l2_over`, `value_bounds` | ≈0.3k |
| module helpers, builders, constants | | ~7k |

The decomposition already exists, hand-written, twice: `Primitive.limit` (43 kinds, composed from ~8 tape ops in
`tensor_engine/tp/tape.py`) and `Primitive.netsor` (7 kinds; `tensor_engine/netsor.py`). The previous round proposed a
"tropical ket" calculus: TP-decomposition exponents plus a **Gram table** γ(x,y) (exponent of |⟨x,y⟩|/dim; −∞ for
independent centred pairs; "aligned"/LLN γ = e_x + e_y) with Mehler/Hermite parity through nonlinearities
(γ_out = e_out + k(γ_in − e_a − e_b), k the first Hermite order with a nonzero coefficient). See its RESULT.md §2.

**Owner's question:** can we build a calculus or a single-source design for the biggest share of per-primitive code,
not just the 5.5%? Goal: a **single-source primitive**: each op defined once (e.g. a decomposition into a small
instruction set with typed index structure, plus its torch reference), from which as many hook categories as possible
are *derived*. Candidate starting ISA (designers may change it): `MM`/`MMᵀ` (contraction against a parameter),
`Co(φ)` coordinatewise with φ a symbolic scalar expression, `Mo(ψ; axis)` normalised mean, `Sum(axis)`, `Li(P)` fixed
linear index map (permute / copy / gather / window / cumsum / rotation), `Sel` (top-k / mask), `Draw` (fresh iid
factor, e.g. dropout mask), `Param` (with its init law), `Const`; every instruction carries einsum-style index labels.
An alternative single source is a tensor index-expression DSL (`y[b,i] = g[i]*x[b,i]*rsqrt(mean_i x[b,i]^2 + eps)`)
compiled both to torch and to the calculus.

Known facts to respect:
- Init coherence is decided in Python (`tensor_engine/provenance.py`, `coherent_reads`) and its CLT default where a
  correlation is missed is the smaller, *unsafe* reading (`docs/findings_log.md`, entry "2026-12-09 — The core decides
  lookup input; init coherence absent from `ic` is still a decision"). A derived Gram decision would be safe by
  construction.
- Two recorded misses (tied WᵀWh; copy-axis lineage 0.45 vs 0, `tests/known_misses.py`) are Gram-table predictions now
  being tested in the cloud. Do not re-derive them; cite them.
- Constants are theory-only: closed form, or quadrature with a certified bound over the assumed input law
  (`tensor_engine/softmax_moments.py`, merged in #681; `docs/todo.md` item O17). Never fits, never fixed-seed Monte Carlo
  on the coefficient path.
- Verified core: soundness-critical decision procedures are written once in executable Lean
  (`formal/TensorEngine/Core/`), compiled into a native library the engine calls (`tensor_engine/core.py`); no Python
  twin; without the core the engine takes a conservative path. Certificates (`Core/Cert.lean`,
  `docs/research/derivation_certificates.md`) check each derivation's LP rows; facts "decided by Python" with no checker
  are listed at `formal/TensorEngine/Core/Linear.lean:149-184`.
- Design principle: fully general, no special cases; knowledge lives only in per-primitive and per-transform rules;
  roles derived from graph structure, never names.

Representative primitives for worked derivations: `linear.py`, `norm.py` (RMSNorm), softmax attention
(`contract.py` → `softmax.py` → `attend.py`), and one hard one: `route.py` (and `delta_rule.py` as a recurrence if time).

Outputs of this round go in `results/research/primitive_calculus/`: `audit_*.md`, `design_*.md`, `adversary.md`,
`referee.md`, then `RESULT.md`.
