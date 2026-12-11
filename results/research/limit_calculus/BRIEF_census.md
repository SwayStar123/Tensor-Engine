# Census brief (limit-calculus research)

Repo: /home/user/Tensor-Engine (branch cl-limit-calculus, = master c2b094b). Read CLAUDE.md first (project rules).
Read-only task: do NOT edit any repo file except your own output file. Do NOT run `lake`/`lean` (another job is building).

**Owner's question.** `formal/TensorEngine/Proofs/` is ~588k lines. Much of it looks like a cross product: one
architecture × one optimizer × one kind of limit (init limit, trained limit, SDE/batch, depth, finite-width rate),
each proved from scratch. We are designing a calculus proved once, under which a new architecture/optimizer is an
instance. Your job: classify your slice of `Proofs/` precisely, by reading the actual theorem STATEMENTS (and the
first lines of their proofs), never by directory names.

**Classes** (assign every top-level entry `X.lean` + `X/` of your slice, and inside big directories, every
sub-directory / file group, so that lines add up):
- (a) general theory proved once (e.g. `Programs/MasterThm.lean` netsor master theorem, TP4Class, CLT): statement
  quantifies over a class of programs/networks/laws, not one architecture.
- (b) per-case instance of a general theorem that ALREADY EXISTS in the repo: the per-case headline's proof applies a
  general theorem (name it: e.g. `Programs.netsor_master_reuse`, `Programs.Lmat_cvp`, a TP4Class theorem…) and the
  per-case lines are mostly the instance's plumbing (defining the program, checking hypotheses).
- (c) per-case proof with NO general theorem behind it: the convergence/limit/rate argument is redone for this
  architecture/optimizer (even if it reuses general lemmas like CLT or Gronwall as tools). Say which "proof template"
  it replicates if you see parallel structure across directories (e.g. `AdamBatch/{CloseBase,CloseInd,Congr,
  Consistent,Exec,Exist,IdealPL,IdealPW,IdealProg,LimOut,Limit,Pivots,RowPW}` vs `Programs/Adam/` same names).
- (d) moment identities / claims the engine reads (closed-form Gaussian moments, rule constants).
- (e) solver, rule-check and certificate machinery.
- (f) other (analysis library lemmas, measurability, plumbing...).
A directory can split across classes; give lines per class. Mixed (b)/(c): say what fraction and why.

**Evidence required.** For each (b) entry, quote (path:line) the line where the general theorem is applied. For each
(c) entry, give the headline theorem's statement in one line and say what argument is redone (e.g. "induction on
steps of an outer-average closure, as in X"). Quote path:line for every claim.

**Engine use.** For each entry say whether the shipped engine reads it: look up its claims module in
`tensor_engine/claims/` (`AREA`, each `Claim(used_by=...)`), grep `tensor_engine/` (outside `claims/` and `tp/`)
for the claim names, and check `docs/formalization_map.md` (per-area bridge table: rule / executor / rule model /
ops / TP / cited / extra / research). Report the bridge per area.

**Line counts**: use `find formal/TensorEngine/Proofs/<X> -name '*.lean' | xargs cat | wc -l` (+ `X.lean`). Your
slice's entries and totals are in `results/research/limit_calculus/<groupfile>` ("name lines").

**Output**: write `results/research/limit_calculus/census_<tag>.md`:
1. A table: entry | lines | class split (a/b/c/d/e/f lines) | general theorem used (b) or argument redone (c) |
   engine bridge | evidence path:line.
2. Totals per class for your slice.
3. "Templates": parallel proof structures you found repeated across directories (list the directories, the shared
   step names, approx lines per copy). This is the most important part for the design.
4. Up to 10 lines of observations relevant to "what single general theorem would make these instances".
Be precise and terse. Label claims QUOTED (path:line), or say "inferred". Final message: the class totals + top 3
templates, ≤ 25 lines.
