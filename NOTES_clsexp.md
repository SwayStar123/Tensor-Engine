# TP4 exponent classification (clsexp)

The four modules in `formal/TensorEngine/Proofs/TP4Class/` contain 38 intentional proof holes. Each table marks the remaining leaves and the supplied glue. Line estimates describe future proofs. The source is `docs/papers/tp4.md`, checked against `TP4.tex` and `mainproofs.tex`. The main checkout has no classification-specific refereed answer or repair. P62 concerns a different one-step attention problem.

The quotient and its rates use real exponents, including all real shared SGD shifts. `Fin L` indexes hidden matrices from zero, `i.castSucc` embeds them in the full index set, and `Fin.last L` is the readout. `[NeZero L]` makes the hidden minimum attainable. `Pseudostable` is the paper's name for the inequalities [MP:56–75, 240–242]. `ReadoutTight` is their two-equality test. `CriticalReadoutInit` is the readout exponent in the variance calculation at nondegenerate hidden initialization [MP:278].

## Statement review

| Status | Finding and disposition |
|---|---|
| Fixed | The order split in `exponent_dichotomy` now identifies an attaining hidden matrix at zero and strict positivity at every matrix otherwise. |
| Fixed | `single_layer_shift_counterexample` compares executed logits under a coupled, nondegenerate Gaussian initialization. `scalarInputStep_shift` gives the simultaneous-shift identity for the same execution. |
| Fixed | The SP rate covers all real c, and the depth-one witness checks both incorrect table entries and the tight update condition. |
| Fixed | The depth-two facet witness tests all three pairs. Individual facet distinctions and the bijection onto the uniform slice are explicit. The two readout equalities can co-occur. |
| Fixed | The matrix decoder is checked against generated backward and parameter rules at the certificate point. The optimum's presentations exhaust the maximal orbit. The feasible witness now covers an entire ray. |
| Disputed | Literal tuple uniqueness fails at [TP4:1012]. The paper already treats symmetry-related presentations as equivalent at [TP4:967, 2503]. The orbit theorem agrees with that convention. |
| Open application | [MP:32–46, 80–103] quantifies over training routines and input/time and uses almost-sure size or convergence. [MP:133–141] requires a PSD kernel and joint convergence in distribution on finite time horizons. [TP4:2526–2529] requires convergence of finite-dimensional marginals to a GP with nonzero kernel. The exponent tests establish none of these analytic equivalences. §9a-3 and §9a-14 record proof gaps. The lead should keep these application entries open. |

## Why the corrections matter

* **Global SGD action.** [TP4:664, §9a-1] says “$f_t(\xi)$ stays fixed for all $t$ and $\xi$ if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.” In effective weights, initialization scales as n^−(a+b) and the SGD coefficient as ηn^−(2a+c). A simultaneous shift preserves both at all layers, so identical initial draws and training data give identical iterates by induction. The Lean execution uses a scalar input, one hidden layer and one step. At width 2, shift only the input matrix of μP by θ=1. Both effective initial weights and the effective input rate 2 agree. The effective readout rate changes from ½ to 2. Take ξ=1, η=1, tanh and the C¹ loss ℒ(f,y)=f. On the event that both Gaussian input entries are positive and both Gaussian readout entries negative (probability 1/16), every preactivation increases and both old and new features are positive. The shifted logit minus the original logit is −(3/2) times their positive inner product. This checks the shared-rate hypothesis with both matrices trainable and a width-independent routine [TP4:273–285, MP:25–27].
* **Uniqueness.** [TP4:1012, `thm:MUPvertex`] says “$\mu$P is the unique stable abc-parametrization with this property.” A global shift by 1 has every listed maximality, is stable, and has c=−2 rather than 0. The meaningful uniqueness is an orbit, or literal uniqueness in the section c=0. App. G explicitly quotients the symmetry [TP4:2502–2505]. For NTP [TP4:2524–2530] the nonzero initial GP clause is essential: the other properties alone give an entire edge.
* **SP at one hidden layer.** Table 1 [TP4:646] prints `$r$ & \cref{def:rMain} & $\nicefrac 1 2$` for SP; [TP4:649] prints 1 for s+r. With exactly the table's a=0, b=(0,½), c=1 and L=1, `def:rMain` gives r=3/2, s+r=2. The depth-one network satisfies all stability conditions and is nontrivial via 2a_out+c=1. For L≥2 there is a hidden layer with zero indicator and the table is correct. Thm 4.1's positive-r conclusion holds at every depth. The c=0 introductory SP and the c=1 stable table entry are distinguished in §9a-15.
* **Facets.** [TP4:2510] says “the nontrivial parametrizations reside in two facets of the stable polyhedron.” In the full quotient the update plane and the L distinct init planes each expose a facet. At L=2 take u and v on different init planes with (s,y)=(¾,2), and w=(¾,1,0) on the update plane. All three pairwise midpoints satisfy every row strictly. A proper face containing a pair would contain an interior point. Thus even two arbitrary proper facets cannot cover the three witnesses. `quotient_chart` lifts each to pseudostable abc data, and [MP:84–87] supplies the paper's interpretation for tanh. At depth one or on the uniform-body slice there are two such facets, as in [TP4:2541–2543].

## Exponents and classification

Write s=a_out+b_out, y=2a_out+c, dᵢ=2aᵢ+c−1+Iᵢ, where Iᵢ is one at the input matrix only. Thus rᵢ=min(s,y)+dᵢ and r=minᵢ rᵢ [MP:49–53; TP4:988–992]. For the finite minimum use `Finset.le_inf'_iff` and `Finset.exists_mem_eq_inf'` (also used in `Proofs/VardimRate/Summability.lean`) in `Data/Finset/Lattice/Fold`. For function equalities use `funext`, for the matrix index use `Fin.lastCases`, and for records use `AbcParam.ext`.

| Declaration | Status, dependencies and proof |
|---|---|
| `sameOrbit_iff_costs` | Leaf, 20–35. [TP4:660–666] Shift cancels in a+b and 2a+c. Conversely choose θ=(p.c−q.c)/2, apply both function equalities at each j and solve first for a, then b. |
| `shift_add` | Leaf, 5–10. [TP4:664] Extensionality and addition of the two real shifts in each field. |
| `shift_zero` | Glue by extensionality and simplification. |
| `costs_shift` | Glue from `sameOrbit_iff_costs` with witness θ. |
| `rates_shift` | Leaf, 8–15. [MP:49–53, TP4:990] Rewrite both costs using `costs_shift`, then rewrite the hidden function under `inf'`. |
| `conditions_shift` | Leaf, 20–40. [MP:56–87, TP4:990, 1005–1007, 2520–2530] Use `costs_shift` and `rates_shift` in the definitions. Split `MaxUpdated` at `Fin.lastCases`; reuse the component iff statements for the composite predicates. |
| `uniform_half` | Leaf, 10–20. [TP4:288–298, 2536, 2550] Split the last index, then i.val=0. Positive depth makes the output distinct from the first layer. |
| `uniform_spec` | Leaf, 25–45. [TP4:2532–2537; MP:56–75] At UP(t), s=1−t, y=1, all dᵢ=2t−1. For 0≤t≤½ the minimum selects s, every rᵢ=t and hence r=t. The output b=½−t is included (§9a-16). |
| `uniform_readout_costs` | Leaf, 8–15. [TP4:1005–1007; MP:56–75] Maximal readout gives y=1, s+r=1. Bounds r≥0 and s≥½ give the closed interval. |
| `uniform_hidden_costs` | Leaf, 12–25. [TP4:990, 2520, 2532–2537] Use `uniform_readout_costs`. Now s≤1=y, so rᵢ=r gives 2aᵢ+c=2r−Iᵢ. Init stability gives the other equality. |
| `uniform_orbit` | Leaf, 15–30. [`thm:uniformparam`, TP4:2532–2537] Use the preceding two cost lemmas and `sameOrbit_iff_costs`. Split hidden/readout and compare both costs with the displayed UP(r). |
| `uniform_characterization` | Glue from `uniform_orbit`, `uniform_readout_costs`, `uniform_spec`, `conditions_shift` and `rates_shift`. Both necessity and existence are included. |
| `fullyMaximal_iff_uniform_zero` | Leaf, 15–30. [TP4:988–992, 1005–1013] All hidden rates vanish iff they are uniform at zero (minimum of a constant on a nonempty type). Split off the final matrix to recover the readout update. |
| `muP_characterization` | Glue from the previous equivalence and `uniform_characterization` at zero. |
| `muP_literal_counterexample` | Glue from `muP_characterization` and the actual c field of `shift`. |
| `scalarInputStep_shift` | Glue by simultaneous invariance of the two cost functions inside `Training.outAfter`. |
| `single_layer_shift_counterexample` | Leaf, 45–85. The exponent check uses `muP_characterization`. Restrict `Limits.weightLaw 2 2` to the sign rectangle above, use the product law and check the one-step difference with `stepU`, `stepV` and `out`. |
| `ntp_characterization` | Glue from `uniform_readout_costs`, `uniform_characterization` and `uniform_half`. Here s=½ iff r=½. |
| `exponent_dichotomy` | Glue from the attained finite minimum and its bound at each layer [MP:49–53]. |
| `initCost_of_r_zero` | Direct substitution into the second logit inequality [MP:146–178, 1143–1156, `thm:main`(4)]. Nontriviality is unnecessary. |
| `standard_stable_iff` | Leaf, 20–40. [TP4:829–831, 895–898; MP:56–75] y=c gives necessity. For c≥1, s=½, every rᵢ=c−½+Iᵢ≥½. All init sums have the required values, r≥½ implies s+r≥1. Works without selecting a minimizing layer. |
| `standard_rate` | Leaf, 15–30. [TP4:678–683, 829–831] At arbitrary c use min(½,c)+c−1 plus the smallest input indicator. It is 1 at L=1 and 0 at L≥2. |
| `standard_one_layer_table` | Glue from `standard_stable_iff` and `standard_rate` at L=c=1. |
| `standard_positive_rate` | Glue from the SP lemmas, splitting the indicator for L=1. |

## Quotient geometry

A point of `Coord L` is (s,y,d). On the hidden init equalities these coordinates separate orbits. The stable polyhedron P has s≥½, y≥1 and for each i the three rows s+dᵢ≥0, y+dᵢ≥0, 2s+dᵢ≥1. In deriving the last row from s+r≥1 there is also s+y+dᵢ≥1, already implied by y≥1 and s+dᵢ≥0. At equality s+r=1, stability forces s≤1≤y, so an attaining layer gives 2s+dᵢ=1. Conversely if 2s+dᵢ=1, then s+dᵢ≥0 implies s≤1; the attained upper bound and logit stability squeeze s+r to 1. Thus nontriviality is exactly the union stated in Lean, including coattainment.

| Declaration | Status, dependencies and proof |
|---|---|
| `pseudostable_iff_poly` | Leaf, 35–60. [MP:49–75, `eq:actlogitinit`, `eqn:DeltaWNotTooBig`, `eq:logitblowuptrain`] Distribute the finite lower bound over all hidden rates and both arguments of min as above. |
| `quotient_chart` | Leaf, 35–60. [TP4:2502–2505; MP:56–75] `pseudostable_iff_poly` fixes hidden init sums. Equal coordinates now fix all costs, so use `sameOrbit_iff_costs` both ways. Inverse at c=0: a_out=y/2, b_out=s−a_out, aᵢ=(dᵢ+1−Iᵢ)/2, bᵢ=(1−Iᵢ)/2−aᵢ. Use `Fin.lastCases` and `pseudostable_iff_poly`. |
| `poly_convex` | Leaf, 12–25. [TP4:2502] Each explicit half-space is preserved by nonnegative combinations of weights summing to one. |
| `poly_full_span` | Leaf, 20–40. [TP4:2502–2505] Around (2,2,constant 2) the open box of coordinate radius ¼ lies strictly inside P. Use `IsOpen.affineSpan_eq_top` (Mathlib `Analysis/Normed/Affine/AddTorsorBases`) and monotonicity. |
| `nontrivial_facets_unbounded` | Leaf, 15–30. [TP4:2506–2511] In the update plane increase s from 2 at fixed y=1 and d=2. In an init plane increase y from 2 at s=¾ and dᵢ=−½, with dⱼ=1 elsewhere. |
| `poly_unbounded` | Glue by inclusion of the unbounded update facet. |
| `update_facet_span` | Leaf, 35–70. [TP4:711–713, 2510] Expose by −y. On the plane y=1, (2,1,constant 2) has strict slack in every other row. The face contains a relative open box there and therefore spans the plane. |
| `init_facet_span` | Leaf, 45–85. [TP4:711–713, 2510] Expose by −2s−dᵢ. Choose s=¾,y=2,dᵢ=−½, all other dⱼ=1. All other inequalities are strict, giving a relative open box. Distinct planes (coordinate evaluations) give distinct facets, including the update plane. |
| `nontrivial_facets` | Leaf, 20–35. Identify each readout test individually, including their intersection. [`thm:nontriviality`, TP4:711–713; `prop:lastlayermaximal`] Use `pseudostable_iff_poly`, the attained minimum and the two implications before this table. |
| `two_layer_init_boundary_counterexample` | Leaf, 30–55. The strict versions of the finitely many continuous row inequalities define an open subset of P. Check each midpoint in that set using the two indices. |
| `uniform_slice` | Leaf, 20–40. Repeat the singleton hidden coordinate. Reading any hidden coordinate gives the inverse on the constant slice since L>0. Use the same substitution in each facet equation [TP4:2554–2559]. |
| `uniformBody_iff_constant` | Leaf, 12–20. [TP4:990–992, 2520, 2554] Subtract the common readout minimum from two layer rates in the forward direction. Conversely all rates coincide with their attained minimum. |
| `uniform_coords` | Leaf, 8–15. [TP4:2532–2537] Evaluate the output and each hidden cost by `Fin.lastCases`. This identity is polynomial for all real t. |
| `edge_image` | Leaf, 20–35. [TP4:2513, 2550–2553] On the common face y=1, dᵢ=1−2s for every i. The hidden constraint s+dᵢ≥0 gives s≤1 since the body is nonempty. Put t=1−s. Conversely `uniform_coords` and 0≤t≤½ verify all rows. |
| `edge_exposed` | Leaf, 30–55. [TP4:2513, 2550–2553] The sum of the nonnegative slacks y−1 and 2s+dᵢ−1 vanishes exactly on the common face. Negate its linear part to obtain the exposing continuous linear functional. UP(0) attains the bound. |
| `uniform_segment` | Leaf, 15–30. [TP4:2532–2553] Use `uniform_coords`, `uniform_half` and `segment_eq_image_lineMap`. The barycentric coordinate toward NTP is 2t, inverse t=u/2. |
| `uniform_exposed_edge` | Glue from `edge_image`, `edge_exposed`, `uniform_segment`. Distinct endpoints have s=1 and s=½. |
| `muP_ntp_vertices` | Leaf, 20–40. [TP4:2513] Apply `IsExposed.isExtreme` to `uniform_exposed_edge` and `Set.mem_extremePoints`. An open-segment decomposition of an endpoint has both summands on the edge. Its extremal s-coordinate forces them both to be that endpoint. |

For the two affine-span proofs one can avoid relative-topology machinery: start at the indicated strictly feasible point, use independent free directions of its plane, move a small positive distance in each direction, and difference with the center. In the init plane an s-increment δ changes dᵢ by −2δ. The other dⱼ and y vary independently. A sufficiently small perturbation (e.g. 1/32 in each free coordinate) stays feasible. The resulting differences span the plane's direction space. For the update plane just omit the y-direction. The update facet is unbounded along increasing s with fixed large d, and every init facet is unbounded along increasing y.

## Solver specialization

`tools/solver_certificates.py` registers `derive_for(mlp(), SGD)`. `tensor_engine/model_zoo/models.py::mlp` defaults to **two hidden layers**, ReLU and trainable zero-initialized biases. Input/output dimensions are fixed along width. Read just the W_in, W_h1, W_out matrix exponents. In particular, the output bias can move at order one even when the matrix readout at initialization vanishes. TP4's main MLP has no bias. This specialization classifies the matrix exponents, without identifying the two graphs' stochastic dynamics or trying to assign a Gaussian std exponent to an exactly zero bias (§9a-2).

In `tensor_engine/solve.py::_build_rows` each F is an auxiliary upper bound for the op's forward signal. For a matrix op this is the *output*, distinct from the std σ of one matrix entry. Dshared tracks the directly update-driven change and its propagation, Dlocal the part rotated through random init weights. They are auxiliary upper bounds for changes. Their maximum with F gives the trained scale on the hidden activations at the chosen point (`Derivation.trained`, `rules.delta`). At h0 the available coordinates are F,Dshared; at h1 they are F,Dshared,Dlocal. LP columns 19,11 and 20,12,4, respectively, are all zero at the solution. The readout F at column 15 is −½. The zero bias has no sigma column.

The generated width LP point and objective order live in `Solver.MlpSgd.lp0`. The label-checked reads below use its `names` and `Certificate.at`. These are positive-power exponents, i.e. an exponent e means a factor n^e.

| Matrix | sigma column/value | mu column/value | effective gradient | multiplier-free LR | c=0 multiplier / stored std exponents |
|---|---|---|---:|---:|---|
| W_in | 28 / 0 | 22 / 0 | −1 | +1 | +½ / −½ |
| W_h1 | 27 / −½ | 21 / −1 | −1 | 0 | 0 / −½ |
| W_out | 29 / −1 | 23 / −1 | 0 | −1 | −½ / −½ |

`certificateGradients` reuses the chain topology and operator metadata of `Rules.Mlp2.ops`. Those records also carry an Adam example. This read supplies plain-SGD aligned training assumptions and gets σ, μ and the trained input exponents from the SGD certificate. It calls `Rules.backward` on every node and `Rules.paramActivation` on each trainable node in the linear, bias and ReLU chain, with a fixed-size input and unit loss-gradient seed. `GradientAgreement` requires successful execution and a named result for every matrix. At this point both transpose branches tie. The three results match `tests/golden/derivation/mlp2_relu.txt` lines 1–7 and 49–55. `Chain.lr` sizes plain SGD at the peak gradient. The stored multipliers and LRs in the golden agree with this training reading at the optimum. The LP exports no peak or LR columns. Its off-optimum real points use the displayed algebraic decoder, and feasible auxiliary bounds need not be attained activation scales.

For a choice of multiplier exponent α, `parameterization.parameterize` and `calculus.Chain.lr` give (multiplier, stored init, stored LR)=(α,σ−α,μ−grad−2α). Equating with (−a,−b,−c) gives a+b=−σ and 2a+c=grad−μ. Fixing c produces a=(grad−μ−c)/2. Varying the common c accounts for exactly TP4's shared shift. The engine's default multiplier-free rules have **per-matrix** learning rates, as the table shows. The c=0 representative is obtained by changing how those rules are stored. The classifier reads `lp0` itself, not the table or golden file.

**What the certificate calls a gauge.** `tensor_engine/claims/solver_certificates.py` emits effective σ and μ variables and `Uniqueness.gauge` in a space with F and D auxiliaries. `Solver.MlpSgd.u0` has two certified one-sided feasible directions, no tradeoffs and pivots 28 and 27. At nonnegative multiples s,t the three effective sigmas change by (−s,−t,s+t). The two directions also move μ and internal activation coordinates, preserving the loss coordinates and the certified multi-variable row slacks. The certificate's soundness is for the nonnegative cone based at the solution. A shared TP4 SGD shift instead projects to the zero vector on (σ,μ). In multiplier/init/LR presentations the shared-rate fiber is exactly TP4's one-dimensional action. In LP coordinates only its identity image is contained, and a nonidentity TP4 shift cannot be represented by a nonzero pair of these directions. This conclusion uses the actual `u0.orbit` and its soundness, independently of the names given to the directions.

`lp0.rows` has 52 base rows and 11 desideratum or selected-alternative rows. `FeasibleS u0` uses the base rows, two mandatory rows and the disjunctions. Starting at the certified point, decrease σ_out and F[W_out] together by δ≥0. This preserves row 35 with equality and preserves every selected inequality, including row 60. The same selected alternatives witness union feasibility. The decoded point has a=(−½,0,½), b=(½,½,½+δ), c=0. Here s=1+δ, y=1 and rᵢ=r=0. Every update is maximal, while the readout init test holds exactly at δ=0. Objective 6 (zero-based, `u0_l6`) maximizes σ_out at −1 with the earlier objectives pinned. The optimized matrix orbit is a strict subset of the feasible decoded presentations.

| Declaration | Status, dependencies and proof |
|---|---|
| `columns_present` | Leaf, 10–25. Check uniqueness of labels, point/name lengths, and every lookup used by the real decoder against `Solver.MlpSgd.lp0`. |
| `common_lr_iff` | Leaf, 15–30. [`defn:abc`, TP4:273–286] Compare the last two components of `storedRule` at each j. Solve 2a=grad−μ−c, b=−σ−a. Use `AbcParam.ext` for the forward implication, direct substitution for the reverse. |
| `readAbc_shift` | Leaf, 8–15. [TP4:664, `stmt:SGDsymmetry`] Extensionality in the three fields, `ring`/`linarith`. All σ, μ and gradient expressions are fixed in x. |
| `certified_weight_costs` | Leaf, 30–60. Reduce the rational `certificateGradients` computation and the matrix lookups at `lp0`. Substitute in the real decoder and compare both cost functions against the displayed μP representative. |
| `certified_muP` | Glue from `certified_weight_costs`, `sameOrbit_iff_costs`, `shift_zero`. Both c fields are zero, so θ=0. |
| `certified_fullyMaximal` | Glue from `certified_muP`, `readAbc_shift`, `muP_characterization`. |
| `certified_optimum` | Glue from union lexicographic optimality, gradient agreement, `readAbc_shift` and the μP characterization in both directions. |
| `tp4_shift_effective` | Leaf, 8–18. [TP4:660–666, `stmt:SGDsymmetry`] Apply `costs_shift`, evaluate `readAbc`, cancel terms. This gives both invariant σ and invariant μ with fixed effective gradient. |
| `orbit_sigma` | Leaf, 15–30. [`stmt:SGDsymmetry` comparison; `u0_g0`, `u0_g1`] Unfold `Uniqueness.orbit`, `orbitFrom`, `dirR`, `u0.gauge`. Project actual direction lists at the three sigma columns and simplify. Signed coefficients are algebraic here; feasibility uses nonnegative ones. |
| `orbit_preserves_sigma_iff` | Leaf, 10–20. [TP4:664; `u0.orbit`] Apply function equality at the first two matrices, then `orbit_sigma` forces s=t=0. For the converse unfold the zero orbit or enumerate Fin 3. |
| `certified_gauges_vs_tp4` | Glue from the orbit clause of `Solver.uniqueOk_sound`, `tp4_shift_effective` and `orbit_preserves_sigma_iff`. |
| `smallerReadout_feasible` | Leaf, 35–80. [`prop:lastlayermaximal`, TP4:1005–1007; `lp0`, `u0`] Use `Solver.Feasible`, `Solver.FeasibleS`, `evalR`, `DisjOk`. On the selected piece use feasibility at the original point (or check selected alternatives directly). The sum of coefficients at columns 29 and 15 is nonnegative in every selected row (zero in row 35) and in the originally selected disjuncts. Lowering both preserves each chosen inequality. Check this finite sign condition on rational row forms, then transfer it to the real sum. Alternatively enumerate the 63 fixed rows in groups. |
| `smallerReadout_costs` | Leaf, 20–40. For δ≥0 the trained readout branch stays at −1. Evaluate the two hidden rates and show the init-test surplus is exactly δ. |
| `feasible_without_max_init` | Glue joining the two witness lemmas on the same point. |

## Fill order and checks for the lead

The dependencies in the tables form the DAG. Independent first passes are (i) orbit algebra and the SP calculation, (ii) the UP representative and readout solve, (iii) the explicit half-spaces and their spans, (iv) the geometric edge functional, (v) certificate schema and numeric projections, and (vi) the finite row feasibility witness. Rates precede condition invariance; both cost calculations precede classification. The chart and facet proofs can proceed independently of solver work. The numeric projection and UP classification meet only in the certificate headline.

The lead can target the four modules directly in cloud Lean, then fill the leaves before connecting claims, root imports or axiom checks. A release axiom audit is meaningful after the intentional `sorry` proofs have been replaced. The requested corrections concern the wording of §9a/Table 1/App. G and how to report the LP's directions. No solver change is needed to express them.
