# Design: one definition per primitive; structural and execution hooks derived from it (2026-12-10)
Read-only; nothing run. Paths under `tensor_engine/` unless `formal/`. "(inf)" = inference. Hook line counts are the audit's; coverage is +-15%.
## 0. Verdict
1. Single source = a **label-typed term** (a Python-embedded index-expression DSL, `Defn`) over ~10 instructions. It is the
   executable (`run` = its interpreter), the input of every analysis (abstract interpretation, one *domain* per hook family),
   and serialises to a small Lean IR the verified core analyses (no Python twin).
2. Derivable from it: G1 ~1,100/1,560 lines (70%), G2 ~270/529 (51%), G3 ~330/465 (71%), G4 ~1,530/2,687 (57%) -> ~3,230/5,241
   (62%) gross. Net of ~530 definition lines and ~2.9k Python + ~1k Lean lines of generic domains it is **roughly line-neutral**;
   the gain is per-kind cost (119 hook lines/kind today -> ~14 definition + ~45 residue) and decisions correct by construction.
3. What does not derive: coherence / alignment / tail laws, stated premises, refusals, first-step constants, top-k's value
   dependence, sequential kernels, rounding-kernel behaviour, the frontend's shape/role machinery (only ~400 of its 10,287
   lines are per-op).
4. Findings from the worked derivations (§3): D1 key hooks unprobed (= F1); D2 dtype-blind eps floor is in **both** norm and
   route (= F2 + route); D3 `base_counts` 4/44 (= F3); D4 `softmax.divisor_nonzero` ignores `KeyRestriction.empty`; D5 softmax
   vs SDPA disagree on an all-masked row (NaN vs 0); D6 `symmetry()` is a fixed-seed probe where the term gives it exactly;
   D7 `lipschitz_layouts` / `spread_heads` are einsum-label facts restated; D8 `W x` nine declarations (= F4); D9 `Support.Instr`
   already is a projection of the same program, built separately; D10 a derived norm bound is up to 2x looser than the shipped
   one unless the macro carries its proved summary.

## 1. The definition format
### 1.1 Labels and sorts
Every axis of every operand carries a label with a **sort**; equal labels in one signature are the same coordinate space.
`B` batch (iid examples), `P` the sequence's own position axis, `K` the key axis of a pairwise tensor, `F` a feature `Dim` of the
graph (growth = its `Mono` in the scaling axes; `*h` is a variadic group of F labels, bound at instantiation like
`Graph.contract`'s `over` suffix), `S` a fixed small extent (kernel taps). Sorts are what the analyses read: counts (F -> Mono,
P/K -> predicate cardinality), reads (P/K relations, `keys` of `Map`), independence (`B` independent, `P` not), `couples_slots`
(a reduction over B or P, `norm.py:306-309`). Gap: today positions are not in `Tensor.dims` (`index_maps.py:5-6`, the `Map`
docstring `:85-96`) and pairwise tensors are a flag; the DSL needs P/K labels as first-class, mapped back to that convention.

### 1.2 Instruction set (typed; each carries its signature)
| instr | form | semantics | what its transfer functions supply |
|---|---|---|---|
| `Ein` | `ein("bpi,oi->bpo", a, b?)` | multilinear contraction; summed = labels not in the output; one operand may be `Param` / `Fac` | links, sums + counts, reads, bilinear bound, JVP/VJP labels, `Ein`+Gaussian `Param` = `MatMul`, sparsity (product) |
| `Co` | `Co(e, xs...)` | coordinatewise scalar expression, labels broadcast-aligned | range/sign/zero/-inf transfer, sup\|phi'\|, parity, homogeneity degree, `Nonlin`/`Combine` |
| `Red` | `Red(sum\|mean\|max, label)` | reduction; `mean` is the normalised sum `Mo` | count = size of label, `bounded` flag, couples-slots |
| `Li` | `perm, regroup, slice, concat, gather(ids), window, shift, cumsum, rotate` | fixed linear index map, each with a Lean `Rel` | the `Rel` itself (`Core/Reads.lean:420-440`), layout |
| `Mask` | `Co(where(pred, x, fill))`, `pred` in the closed language of `q-k<c`, `k<=q`, `k<q//r`, `member(Sel)`, and/or | restricts position pairs | visible pairs, hidden fill, `empty` |
| `Sel` | `topk(score, k, label)` | detached, data-dependent index | stated property (selection fixed within a step), `k`, jump discontinuity |
| `Draw` | `Draw(law, shared=labels)` | fresh iid factor (dropout mask) | independence structure from `shared` |
| `Rec` | `Rec(label, state, step)` | sequential recurrence, Python-loop executed | affine-state flag, geometric Lipschitz, prefix reads |
| leaves | `Param(labels, init, norm, trainable)`, `Fac` (engine-derived multiplier), `Buf`, `Const`, `Ids` (one-hot input) | | init law, `ParamNorm`, one-hot (`selects`) |
**Macros with proved summaries**: `nrm(x, over, phi, psi, p, mean, eps|clamp, on_empty)` = `y = phi(x)/(Red(psi(x)) + eps)^(1/p)`
covers RMS/Layer/L2/Group/Batch norm (`p=2`, `psi=x^2`) and softmax (`p=1`, `phi=psi=exp`, max-shift is an intrinsic). The
expansion into `Co`/`Red` is its definition; analyses use the expansion unless a **summary lemma** (proved once, in Lean,
against the expansion) gives a tighter result (norm's `1/sqrt(eps)` bound, softmax's `max|ds|` bound). The scalar operators of
`Co` are the generalised `ACTIVATIONS` registry, which already holds value / numpy / odd / monotone / nonnegative /
zero-at-zero / derivative-at-zero / hand-written formula per entry (`activations.py:1-25`): the DSL extends it from unary
activations to the 15-odd scalar operators.
**Intrinsics**: a definition may declare `executes_as=F.rms_norm` (or `torch.softmax`, SDPA). `run` then calls the torch
kernel, and a differential test checks the kernel against the term's interpreter (float64 and executed dtype). Precedent:
`fused_reference.py` is exactly this hand-written (`_SDPA_OPS = {"contract": SCORES, "keymask": MASKED, "softmax": PROBS}`,
`:161`), and `fx_rewrites._computes` (`:729-750`) already matches fx subgraphs against a traced formula template.

### 1.3 Syntax (instance-level: a definition is a Python function of labels and attrs, so `if normalize:` runs at lowering)
```python
@defn("linear")                       # variants (conv, lookup, transpose, grouped) are separate defns sharing the einsum
def linear(x: "b p i", W: Param("o i", init=Gauss(var=1/size("i"))), *, c: Fac):
    return c * ein("bpi,oi->bpo", x, W)                    # transpose: ein("bpo,oi->bpi")
def lookup(ids: Ids("b p", over="i"), W: Param("o i", ...), *, c: Fac): return c * gather(W, ids, "i")   # `selects`
def conv(x: "b p i", W: Param("o i u"), *, c: Fac, kernel, stride):  return c * ein("bpui,oiu->bpo", window(x, "p", kernel, stride), W)

@defn("norm.rms")
def rms_norm(x: "b p f", g: Param("f", init=Ones), *, eps):
    return g * nrm(x, over="f", psi=sq, p=2, mean=True, eps=eps)       # layer: nrm(x - Red(mean,"f")(x), ...)

@defn("contract")
def contract(a: "b q *h *o", b: "b k *h *o", *, c: Fac):  return c * ein("bq*h*o,bk*h*o->bqk*h", a, b)
@defn("softmax")
def softmax(s: "b q k *h", *, mask):
    return nrm(Mask(s, pred(mask)), over="k", phi=exp, psi=exp, p=1, on_empty=NAN)   # 'none': no Mask
@defn("attend")
def attend(p: "b q k *h", v: "b k *h *d"):  return ein("bqk*h,bk*h*d->bq*h*d", p, v)

@defn("keymask")                                                                  # keymask.py:544-587 as data
def keymask(s: "b *h q k", sel: Opt["b *h q k"], *, mode, count, block):
    vis = {"window": (k <= q) & (q - k < count), "blocks": k < q // block, "topk": member(topk(sel, count, "k"), block)}[mode]
    return Mask(s, vis)

@defn("route")                                                                    # torch_ops.route :215-233
def route(s: "b p n", v: "b p n *d", *, k, normalize, eps, scale, bias: Opt[Buf("n")]):
    sel = Sel.topk(s + stop_grad(bias), k, "n")                  # detached index; `s * sel` keeps scores of the k chosen
    w = s * sel
    w = w / (Red(sum, "n")(w) + eps) if normalize else w         # divisor over the SELECTED members only
    return scale * ein("bpn,bpn*d->bp*d", w, v)

@defn("delta_rule")                                                               # torch_ops.delta_rule :34-60
def delta_rule(q: "b p h k", k: "b p h k", v: "b p h v", decay: Opt["b p h k"], beta: Opt["b p h"], *, erase):
    with Rec("p", state=S("b h k v", init=0)) as t:
        S1 = decay[t, ..., None] * t.S if decay else t.S
        S2 = S1 - beta[t] * k[t][..., None] * ein("bhk,bhkv->bhv", k[t], S1)[..., None, :] if erase else S1
        S3 = S2 + beta[t] * k[t][..., None] * v[t][..., None, :]
        return t.set(S3), ein("bhk,bhkv->bhv", q[t], S3)
```
### 1.4 Attachments and residue outside the term
Attached to the term: `Param.init` (Gauss / Ones / Zeros / lookup-row law / pretrained, `init`, `base_gain`, `weight_norm`),
`Fac` (the `output_factor` / `ctx.factor(op)` multiplier), `Draw` laws, `Buf`, `Ids`. Per-op residue stays as data, keyed by
**instruction class where it can be** (one table of ~20 entries, not per op): stated premises (`assumes`, `own_stated`
conditions -> claim names, `linear.py:282-294`), rule sets and claims (rulelang), coherence / alignment gains and tails
(`capture_law`, `dependence`, `law`, `TRAINED_GAIN_READING`), refusals (`eps_refused`, `route.issues`, `limit` refusals),
P_eff laws, conformance allowances / deviations / misses, `first_step`, op-specific `limit` guards (tie separation, degeneracy),
op-specific bounds with no instruction-level argument (attend's `keys_l1` mass, `attend.py:242-252`).

## 2. Hook by hook: derivation mechanism, or why it stays
Domains (D1-D6): D1 **reads** (compose `Rel`s through the term); D2 **counts** (sums and their lengths, forward and VJP labels);
D3 **scalar** (interval / sign / zero / -inf / finite, dtype-aware, over `Co` and `Red`); D4 **norm** (operator norms, sup|phi'|,
macro summaries); D5 **sparsity** (Support's polynomial folding, `Core/Support.lean:30-60`); D6 **moments** (rms, rho: `predict`).
### (3) Lipschitz and layout
| hook | mechanism | derive? |
|---|---|---|
| `axis_links` | union-find over equal labels; slot = (operand, axis) / (param, side, j) / (attr, `*over`, j) | yes (455/509); reshape/regroup via grouped labels `(a b)->c`, but the *observed* regroup comes from the frontend |
| `index_map` | D1: per instruction `Rel` (`Ein` ident on shared labels, whole on summed; `Mask` window/prefix; `Li` its own), composed; `lag` = first position the output depends on | yes (180/218), in Lean (§5); lattice values (`top`, `regroup`) stay conventions of `Core/Reads.lean` |
| `local_along` | D1: label passes at every use (no `Red`, not summed by `Ein`, `Li` pass); `Red` over B/P -> None | yes (85/102) |
| `lipschitz` | D4: `Ein` = `k*\|\|W\|\|*\|\|x\|\|` (Cauchy-Schwarz per summed label: sqrt(size) x RMS), `Co` = sup\|phi'\| over the operand's magnitude, `Red`/`Li` exact factors, `Sel` with `k<N` or `Nrm` without a floor -> `unbounded(reason)` (shipped as hand `no_rule`, `keymask.py:316`, `route.py:683-688`), `Rec` = geometric recurrence of the step's state Jacobian bound | yes ~260/451; stays: attend `keys_l1` mass, sink / hyper-residual / pool / depth_read (no instruction-level argument) |
| `lipschitz_layouts`, `weight_norm`, `spread_heads`, `normalised_rms` | label-addressed bounds are layout-free; `Param.norm`; `spread_heads` = einsum batch labels (in both operands and the output); `normalised_rms` = the `nrm` statistic evaluated by the interpreter | yes (63+6+8+15) |
| `output_layout`, `layout_map` | engine side: the interpreter's output label order is the layout; user side: the matcher's label binding (§1.2 intrinsics) | ~50% (the user-layout half is `physical_layout` frontend data) |
### (4) Counts, key restrictions, floors
| hook | mechanism | derive? |
|---|---|---|
| `forward_sums`, `sum_rule` (structure), `count_dims`, `gradient_positions`, `update_fan_in` | D2: forward sums = labels summed by `Ein` / `Red` (length = label size, or predicate cardinality for P/K); VJP w.r.t. operand j sums over labels of the other operands + cotangent not in j; weight gradient sums over labels not in `W` (the prefix, `linear.py:181-193` `use_axes`); one-hot `Ids` -> no sum (`_selects`) | structure yes (~100 + 40); the gain expression is `exponent(result) - exponent(term)` from the solved `d`, its `stated` reading attaches by instruction class (~+50, inf); aligned/CLT/trained claims stay |
| `base_counts` | D2: fan_in/out = base sizes of summed / free `F` labels; `positions` / `cap` = prefix labels; `rank` = min(fan_in, fan_out) of the weight-gradient `Ein`; defined for **every** kind | yes (F3 closed); routed `support_over` shares are graph-level, stay |
| `positions_law`, `refreshed_positions` | P_eff law of the sign read; data statement | stays (d) |
| `visible_keys`, `pair_restriction`, `visible_key_extent` | Support domain: `Mask` pred -> pairs counted (closed Presburger-with-floor-div language, growth by Lean count), hidden = the fill, `empty` = exists q with 0 visible keys | yes, in Lean (§5); data-dependent `member(Sel)`: count k known, emptiness not |
| `key_inputs`, `pairwise_key_inputs`, `key_consumed` | key label K kept / consumed in the output labels of the term | yes (26/26) |
| `hidden_after` | scalar transfer of each `Co` at a held value h in {0, -inf} with finite others: f(h, .) = h -> KEPT; sum over the held label (`Ein`, `Red`) -> RELEASED; else None | yes (55/61), in Lean; the "finite activations" premise (`base.py:1131-1132`) becomes a stated premise of the domain |
| `entry_floor`, `entry_ceiling` | D3 interval / sign of the output; dtype-aware (exp may underflow: NONNEGATIVE, not POSITIVE) | yes (85/85) |
| `entry_tail` | bounded: D3 range; sub-Gaussian: one instruction theorem per `Ein`+Gaussian `Param`+bounded operand (tied / 3-Gaussian products excluded by the operand's tail); `Nrm` -> NORMALISED | ~70/130; the law premises stay |
| `floored`, `divisor_nonzero`, `eps_dominated`, `renormalises_output` | every divisor subterm (`Nrm`, `Co(/)`): floor = `Co(+eps)` rounded to the executed dtype stays > 0 (or `clamp`); no-step = interval over `entry_floor`; step = the interpreter evaluates the divisor subterm on `step.constants` against a rounding envelope; `eps_dominated` = numerator zero and floored (literally `norm.py:480-481`); `renormalises_output` = the `nrm(rms, mean, uncoupled)` pattern | yes ~55/81 |
| `eps_moment` | which divisor, which base statistic and moment order (psi = x^2 -> 2) come from the term; `floor_ratio` arithmetic and sides stay | ~30% |
| `eps_refused`, `declared_regime_reads`, `regime_reads` | refusals | stays (36); a structural "every floored divisor is read by a regime rule" check could replace part (inf) |
### (5) Execution, predict, init, trace, conformance
| hook | mechanism | derive? |
|---|---|---|
| `run` | the interpreter of the term (`intrinsic` where declared) | is the definition (331 -> 0, moved into ~530 definition lines) |
| `init`, `base_gain`, `constants` (init) | `Param.init` law; `Fac` base gain = product of 1/sqrt(fan) over summed `F` labels | yes (28) |
| `limit` | dispatch by instruction: `Ein` -> `tape.bilinear(model.fn, moment=summed ∩ growing)`, `Co` -> `smooth`, `Li` -> `linear_map`, `Red` -> `reduce`; `symmetry()` (fixed-seed `torch.randn`, `tp/program.py:170-180`) replaced by exact degree / parity of the term (shares `Support.odd/even`) | ~300/636 (150 a + 150 c); stays: route tie separation (`tp.select`), norm degeneracy / tail guards, keymask top-k, delta_rule |
| `netsor` | `Ein`+Gaussian `Param` -> `MatMul`, `Co` -> `Nonlin`, linear `Co` -> `Combine`; the refusal list (`linear.py:738-750`) is conditions on `Param.init` and `Fac` | yes (40/47, all 7 kinds) |
| `forward_zero`, `backward_zero`, `changes`, `forward_value` | D5: ring-expanded term with exact cancellation (`mean` over a size-1 label gives `x - x = 0`: norm's `_centred_single`); VJP / JVP terms by symbolic differentiation; `Nrm` adds "divisor nonzero or no claim" | yes ~340/433 |
| `predict` | D6: `Ein`+`Param`: rms x sigma sqrt(fan) x factor, rho kept (CLT, `linear.py:555-559`); `Co`: `constants.act_rms` quadrature (already derived); `nrm`: attenuation from the statistic (`norm.py:648-668`) with the stated centred-ms claim; `Param.init_scale` / multiplier glue generic | ~150/321; attend's `RowLaw` / `softmax_moments` and depth stay |
| `traced`, `trace` (engine-defined fns) | signature gives argument binding and role checks (`shortconv.py:252`, `keymask.py:419-421`); literals / dims / params by label | ~200/397; route's bias-buffer checks stay |
| torch-native ops (`frontend`) | table `torch function -> defn + argument binding`; label unification is the axis inference | ~400 of ~808 per-op frontend lines (§4) |
| `conformance_case` | graph generated: the op between two linears along each F label (`shortconv.py:278` pattern); allowance, deviations, misses, seeds stay data | ~90/247 |
| `own_stated`, `upstream_stated`, `post_solve_premises`, `certificates`, `param_stated` | structural conditions (`zero_at_init`, `selects`, `common_part`, `span_rank`) from the term; claim attachment by instruction-class table | ~90/247 |

## 3. Worked derivations (derived vs shipped, line by line)
### 3.1 linear
| hook | derived | shipped | verdict |
|---|---|---|---|
| `axis_links` | b,p: out~x; i: x~W.in; o: out~W.out; transpose swaps sides | `linear.py:623-637` same, plus a conv branch with no prefix links | equal; derived is more general (conv with extra prefix dims) |
| `index_map` | x at identity positions, `i` whole; conv: `window` then `Ein` | `:254-257` (`position_wise`, conv `Map(("window",True),"all")`) | equal |
| `local_along` | `o`,`b`,`p` local, `i` summed | `:279-280` `dim not in summed_side` | equal |
| `forward_sums` | `Red(i)`, length `size(i)` (= `read_fans`); `Ids` -> none | `:460-462`, `_selects` | equal |
| `sum_rule` | forward over i; input gradient over o (+ members); weight gradient over (b,p) | `:464-492` (28 lines) | equal structure; gains via d |
| `base_counts` | fan_in, fan_out, positions, cap (= prefix), rank = min(i,o) | `:494-520` | equal; shipped adds routed `members/top` (graph-level) |
| `lipschitz` | `k*\|\|W\|\|*RMS(x)`; `Ids` -> l1 | `:524-539` | equal; the layout guards (`feature_axes != trailing`) vanish with labels |
| `predict` | sigma sqrt(fan) x factor, rho kept; `Ids`: sigma | `:555-559` | equal |
| `netsor` | `MatMul(std, fan_in)` | `:738-750` | equal; the 6-clause refusal list = conditions on `Param.init` / `Fac` / label structure |
| `forward_zero` etc. | product of non-zeros: `z0 or pz`; `[pz], z0`; `(dp and not z1) or (not pz0 and d)` | `:400-409` | equal (it is the product rule) |
D8 / F4: 9 declarations of one `W x` (audit §5) collapse to the einsum string; `read_fans` is called from 3 hooks (`:460,464,494`).
### 3.2 RMSNorm
- `index_map` / `local_along`: `Red` over `f` (F label) -> whole read on `f`, identity elsewhere; `Red` over B/P -> `across` and
  `None` (`norm.py:212-217, 306-309` match). `forward_sums`: `("mean square", size)` + `("mean", size)` for layer (`:357-362`).
- `divisor_nonzero` (shipped `:427-448`): derived = divisor `Co(+eps)` over `Red(mean, x^2)`; no-step: floor iff `round_dtype(eps) > 0` or
  `clamp`; step: evaluate the divisor on constants vs rounding. **D2**: shipped no-step is `self.floored(op)` (`:432-433`) =
  `default_eps or eps != 0` (`:507-510`), the dtype check lives only in the step branch (`:434-436`); `forward_zero` /
  `backward_zero` / `changes` call it with no step (`:450,455,462`). An explicit eps = 1e-12 in fp16 reads as floored (inf: the
  fp16 result at ms = 0 is `rsqrt(0)`). **Route repeats it**: `route.py:650-663` returns `certified` for `step=None` with no
  underflow test; the test is in the step branch (`:656-659`). One derived scalar rule (floor = dtype-rounded `+eps` > 0) fixes both.
- `predict` (`:648-668`) vs `_normalise`: attenuation `sqrt(ms/(ms+eps))`, the clamp branch and the l2 `n*ms` denominator are
  re-derived by hand (F5); derived from the term they cannot drift. The centred-ms claim (`CENTRED_MEAN_SQUARE`) stays a stated
  premise (a law of the input).
- `lipschitz` (`:611-626`): the expansion bound on `x * rsqrt(ms+eps)` is <= 2/sqrt(eps) (|dy| <= (1/r)|dx| (1 + ms/(ms+eps)))
  where the shipped `normaliser(op, eps)` is the projection-based 1/sqrt(eps) **(D10, inf)**: only the `nrm` summary lemma keeps it.
- `entry_tail`: `Nrm` -> NORMALISED unless coupled / non-constant gain (`:470-478`): derived by the `Nrm` rule + `Param` constancy.
### 3.3 softmax attention (contract -> softmax -> attend)
- contract: `Ein` over `*o`; `index_map` q at identity, k at `all` (key label K appears in the output: `contract.py:97-99`);
  `local_along` `index == 0 and dim not in over` (`:109-110`): derived from K not summed and the second operand read at every k.
- softmax: `index_map` `Map(keys="prefix"|"all", lag=int(causal))` (`softmax.py:89-92`) = the `Mask(k<=q)` prefix; **lag** = the first
  query's row has one visible key, so `nrm(exp, exp)` is the constant 1: needs the `Nrm` rule "support of size 1 -> constant", true for
  exp/exp, false for `rms` (x/sqrt(x^2) = sign). `visible_keys` `PairCounts(keys, queries)` with `hidden=ZERO`, `empty=emptied_rows`
  (`:146-148`): derived pairs count Theta(T) both ways (key k seen by T-k queries); hidden = `exp(-inf) = 0` = ZERO. `entry_floor`
  NONNEGATIVE (`:187-188`): derived (dtype-aware `exp` may underflow, so not POSITIVE; no disagreement).
- **D4** `divisor_nonzero` (`:171-173`): no-step returns `unmasked(op.inputs[0])`, which is `restriction is None or restriction.hidden != MASKED`
  (`base.py:2752-2758`), ignoring `KeyRestriction.empty` that `emptied_rows` reads (`:2395-2398`) and that `keymask` sets from
  `shows_every_row` (`keymask.py:281-283`). A softmax after a window keymask whose rows are proved non-empty therefore reads
  "possibly all -inf" (conservative, not unsound): the derived rule (divisor >= 1 iff the support is non-empty) uses one flag.
- **D5** an all-masked row: `torch_ops` softmax yields NaN (`softmax.py:355-361`; the limit refuses it, `:237-239`) while the SDPA
  reference zeroes it (`fused_reference.py:66-68`). One `nrm(..., on_empty=)` forces the engine to record which the user's
  kernel does (inf: kernel-version dependent); today the frontend sdpa lowering and the softmax op disagree silently.
- attend: `index_map` `(Map(keys="all"), shown_values(probs))` (`attend.py:68-70`): the probs' `Mask`-derived support decides which values
  are read (`shown_values`, `base.py:2386-2392`), `unsure` iff `empty`: derived by the same Support domain. `hidden_after` `RELEASED if
  hidden == ZERO else None` (`:190-191`): `Ein` sums over k, a ZERO-held operand drops the label, a `-inf` one is `-inf * v` (unknown):
  derived equal. `forward_sums` `("values", VISIBLE)`, value-gradient over `ATTENDING` (queries seeing a key), probability-gradient over the
  value dims (`:199-215`): the three label sets of `Ein`'s VJP; equal. `lipschitz` `keys_l1` (`:242-252`) needs the `softmax`
  summary (rows sum to 1, `max|ds|`), then the `Ein` bound gives the shipped `mass * values`; the `spread` head factor = batch label `h`.
### 3.4 route (`Sel.topk` + masked divisor + `Ein` over n)
- `index_map` `position_wise` (`route.py:437-440`: balancing bias fixed within a step; capacity dropping excluded): derived from `Sel` (detached,
  stated fixed) + `Ein`; the "capacity dropping would not" comment is a precondition the definition makes explicit (no `Sel` variant for it).
- `forward_sums` `("forward", TOP)` + `("normaliser", TOP)` iff `normalize` (`:642-648`): the `Ein` over n and the `Red(sum, n)`, length `k` =
  `Sel`'s cardinality, not `size(n)`; both equal. `base_counts` (`:532-539`) `top`, `size`: derived, equal.
- `divisor_nonzero` (`:650-663`): derived = divisor `Red(sum,n)(s*sel) + eps`: sign/floor domain over `entry_floor(s)`; matches the shipped
  four-way logic except the dtype hole (D2). `forward_zero/backward_zero/changes` (`:667-677`): product rule + `zero_weights` (derived: `Co` s/(S+eps)
  is 0 at s = 0 iff eps survives; s/S is never zero): equal. `lipschitz`: `k < N` -> `Sel` jump, `normalize` -> `Nrm` without floor: both are
  shipped reasons (`:683-688`) derived.
- `limit` (`:722-751`): the tie separation by r^-1/2 fluctuation (`tp.select`) and the nonzero-bias refusal stay (d).

## 4. Coverage against the audit (lines derived / total; (inf) +-15%)
| group | total | derived | per-op residue (what stays) | generic code that becomes shared |
|---|---|---|---|---|
| G1 | 1,560 | ~1,100 (70%) | recurrence / sink / hyper-residual / pool lipschitz, user-layout half, reshape observed regroup (~460) | `index_maps.py` 680, `lipschitz.py` 799 + `_growth` 423 stay, now fed by derived `Map` / `OpBound`; `physical_layout` 112 |
| G2 | 529 | ~270 (51%) | gains, aligned/CLT/trained readings, `positions_law`, `refreshed_positions`, routed shares (~260) | `counts.py` 280 |
| G3 | 465 | ~330 (71%) | tail laws (~60), refusals / regime reads (36), eps arithmetic, top-k emptiness (~40) | `overlap.py` 150, `crossover.py` 651 |
| G4 | 2,687 | ~1,530 (57%) | `limit` guards (336), predict d (170), conformance data (157), premises (157), zero d (~90), route trace | `torch_ops.py` 636 becomes intrinsics only |
| total | 5,241 | ~3,230 (62%) | ~2,010 | |
Costs: ~530 definition lines (44 kinds x ~12 with variants), ~2.9k new Python (interpreter ~300, D1 ~150 glue, D2 ~250, D3 ~400, D4 ~350, D5 ~150,
D6 ~250, limit dispatch ~200, matcher ~400, conformance generator ~150) and ~1k Lean (`Core/Defn.lean`, Reads composition, key / scalar domains).
Frontend: measured per-op method spans (`frontend.py` def lines): linear 25, embedding 34, convolution 76, group_norm_module 85, group_norm 33,
activation 45, softmax 42, attention 40, attention_mask 67, sdpa 73, power 27, lerp 50, unfold 76, pooling 55 (728) + the rms/layer_norm branch
(~80, inf) = ~808; a label-binding table replaces about half (~400, 4% of the file). The 95 `.kind ==` comparisons and the shape / axis / role
machinery are not per-op and stay. `fused_reference.py` (212) is replaced by the definitions' named subterms (roles = node names).

## 5. Soundness route
**Core-critical (decided once in Lean, `formal/TensorEngine/Core/`, compiled in via `core.py`, no Python twin, conservative path without the
core = `TOP` / `None` / `False` as the shipped defaults):** (a) the reads composition (`Defn -> Map`, extends `Core/Reads.lean`, which today
*receives* the `Map` as Python data, `index_maps.py:9-14`); (b) the Support / key lattice: visible pairs, hidden fill, `empty`, KEPT /
RELEASED (today unprobed and absent from the core: `Core/Linear.lean:151` lists `hidden_diagonal` as decided by Python; `soundness.py:1095-1102`
has no key check; F1); (c) the dtype-aware scalar domain: floors, ceilings, zero-at-zero, divisor nonzero, `eps` survival; (d) the sparsity trio
and exact degree / parity; (e) every count that enters an exponent (label products; predicate cardinality; the core already has an oracle for
count comparisons, `Cmp` `floorCmp` / `eventualCmp`, `Reads.lean:218`, and `valuesSearched`). Python supplies only graph-IR fields (label
sizes, attrs), which `Linear.lean:140-143` already classes as "not decided".
**Python-derived, refutation-probed (not core):** Lipschitz (diagnostic, `lipschitz.py:1-39`; `tests/test_lipschitz.py`), layouts, `predict`,
`netsor`, conformance graphs, premise attachment.
**IR sharing.** One Lean `inductive Defn.Instr` (Ein, Co (scalar `Expr`), Red, Li (`Reads.Rel`), Mask (`Pred`), Sel, Draw, Rec, leaves) with a
parser on the existing token protocol (`Core/Protocol.lean`, `Api.lean`: one entry point). `Support.Instr` (`gen / const / num / lin / mul / bil /
odd / even / map / wrap`, `Support.lean:12-27`) is the **parity-and-polynomial projection** of the same program: `bil` = `Ein`, `lin` = linear
`Co`/`Red`, `odd/even/map` = `Co` by parity (D9); `Defn.toSupport` replaces the Python-built support programs behind `init_parity`.
**Faithfulness.** `run` is the interpreter of the very term the analyses read, so faithfulness reduces to (i) a Lean semantics `evalReal` of the
instructions and per-instruction soundness theorems of each transfer function (~10 domains x ~12 instructions ~ 120 small lemmas, inf), (ii) the
Python interpreter equal to the Lean `Float` evaluator: differential tests **per instruction** and per defn (replaces the hand-mirrored
`Ops/*.lean`, 950 lines, and `tests/test_lean_differential*` per op; existing adjoint proofs of closed-form VJPs, e.g. `Ops/Norm.lean`, are
re-proved against the derived JVP/VJP or kept as the check of it), (iii) intrinsics (`executes_as`) checked equal to the interpreter, (iv) the
real-vs-float gap an explicit premise ("exact real arithmetic except eps survival and exp underflow"), replacing today's unchecked "finite
activations" (`base.py:1131-1132`). Statement review per CLAUDE.md for each new core theorem; one review pass, no fix loop.

## 6. Migration plan (each stage replaces hooks in the same change; no shims; old `run` is only the test oracle inside its PR)
| stage | content | deletes | risk |
|---|---|---|---|
| S0 | `Defn` IR (Python + Lean), interpreter, instruction differential tests; port act / add / mul / gain / scale / residual | their `run`s | none behavioural |
| S1 | D1 reads: `axis_links`, `index_map`, `local_along`, `key_inputs`, `lipschitz_layouts`; assert derived == shipped on all 44 kinds, then delete | ~900 | `Rel` lattice conventions (reshape.py:233-258); goldens unchanged if equal |
| S2 | D2 counts: `forward_sums`, `sum_rule` structure, `base_counts` for all kinds | ~270 | F3 makes crossovers "located" on 40 kinds: **derivation goldens change** (`behaviour_dump derivation --update`, reviewed) |
| S3 | D3 + key lattice in Lean: `hidden_after`, floors, ceilings, `divisor_nonzero` (dtype-aware), `visible_keys`; add the missing key probe | ~330 | D2/D4 fixes change zero-analysis results in exotic dtypes / after keymask; core build size and native-lib compile time |
| S4 | D5: zero trio, `symmetry()` replaced, premises attach | ~430 | probes in `soundness.py` (34 facts) must still pass |
| S5 | execution: `run` = interpreter with intrinsics, `limit` dispatch, `netsor`, `predict` (Ein / Co / nrm), conformance graph generation | ~1,000 | **Windows execution golden**: composite softmax / norm terms change rounding unless `executes_as` keeps torch kernels bit-exact; regenerate only on the Windows reference machine |
| S6 | frontend: `torch function -> defn` table; remove per-op branches; `fused_reference` removed | ~400 | graph-equals-model check; SDPA all-masked rows (D5) |
| S7 | D4 Lipschitz derived (`Rec` generic, macro summaries); remove per-op `lipschitz` | ~260 | looser constants where a summary is missing (D10) |
S1-S3 are index / count / scalar facts (equal or stronger results, most soundness value); S5-S6 carry the golden risk. All runs in a Boat sandbox.

## 7. Obstructions (candid)
1. **Data-dependent control flow.** `Sel` is opaque: its set is a stated fixed-within-step property; `k` known, membership and emptiness are
   not. Top-k keymask `own_position` is None (`keymask.py:268-276`), `constants` stays value-based (`:321-326`), route's `limit` ranking
   ties (`tp.select`) and the nonzero-bias refusal stay; capacity-based token dropping is outside the language (`route.py:437-440`).
2. **Sequential recurrences.** `Rec` executes as a Python loop (as `torch_ops.delta_rule` does, `:34-60`); chunked / Triton scan kernels
   are not the engine's `run` and the frontend can only match the engine's own function (`traced`, as `keymask` / `route` / `delta_rule`).
   `delta_rule.run` also couples to another op's eps (`delta_rule.py:805-812`): a cross-op premise outside any single term.
3. **Rounding is kernel behaviour.** The step-path `divisor_nonzero` rests on "a two-pass or Welford kernel" (`norm.py:429-430`); an
   abstract real-valued DSL cannot state a summation order. The dtype-aware domain covers eps survival and exp underflow only; reductions'
   forward error stays an interpreter evaluation (class c) or a stated premise.
4. **Multi-axis positions.** `P` is one axis; convolution / pooling / unfold over 2-D grids, padding modes (circular, reflect) and dilation
   exceed `Reads.Rel`'s windows (`index_maps` `window`); `Li.window` covers 1-D only, the rest stays hand (`convolution_module` 76,
   `spatial_unfold` 76, `pooling` 55 frontend lines).
5. **Op-specific bounds and laws.** Sinkhorn (20 `nrm` iterations with eps floors: derivable but huge; a Hilbert-metric contraction bound
   would need a dedicated lemma), attend's `keys_l1` mass, hyper-residual / mix, depth_read: macro summaries each need their own Lean proof.
   Coherence, alignment, tails, P_eff laws and refusals are data-law statements with no instruction-level theorem (§1.4).
6. **Cross-op structure.** Tied weights, shared params, grouped / batched / routed members (`support_over`), depth sharing and the
   attend-reads-softmax's-restriction flow live in the graph walk, not one term; the Support domain handles the last by carrying the
   restriction as an abstract value, the others stay.
7. **Performance.** The engine's `run` is only the conformance / `GraphModel` / limit executor at small base sizes (`torch_model.py:597`); the
   user trains their own module. So interpreting terms costs nothing that matters except bitwise drift, hence `executes_as`. Analysis cost: one
   core call per (defn, attrs) signature, memoised (a 10^4-op graph has few distinct signatures, inf).
8. **Proof volume.** ~120 transfer lemmas plus the real-semantics layer; summaries and the sub-Gaussian rule are hardest. Ship the expansion
   path first; summaries are optional tightenings, each its own reviewed theorem.
