"""The generic Adam network IR (`Programs.AdamNet`): a network as data (instructions over a finite tag type: matrix uses,
named rows, moments; gradients as sums of outer or entrywise products; per-group Adam rates), trained by the shipped
Adam, and what is proved for every such network: the executed run is a Tensor Programs program, its width limit, the
own-update limits, Adam's step-1 alignment, the zero-lr statics, the sign-flip parity principle, the continuity of the
limits in the lr scale (positivity of the own update at small lr) and the step-0 independence of limit rows.

Lean: statements generated into `formal/TensorEngine/Generated/AdamNet.lean`; proofs in
`formal/TensorEngine/Proofs/AdamNet.lean` (lemmas under `formal/TensorEngine/Proofs/AdamNet/`). The transformer
instance is `claims/transformer_adam.py`.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AdamNet"
LEAN_IMPORTS = ("TensorEngine.Proofs.AdamNet.Parity",
                "TensorEngine.Proofs.AdamNet.Cont",
                "TensorEngine.Proofs.AdamNet.Support")
EXTRA_THEOREMS: tuple[str, ...] = ()

N = "Programs.AdamNet"
_TO_CONST = "Programs.InProb.ToConst"

_NET = f"∀ {{Tag Mat Vec : Type}} [Fintype Tag] [Fintype Vec] [Fintype Mat] {{net : {N}.Net Tag Mat Vec}} {{T : ℕ}}"
# `Zero` and `Parity` state `net` before the Fintype instances of Vec and Mat.
_NET_TAG = f"∀ {{Tag Mat Vec : Type}} [Fintype Tag] {{net : {N}.Net Tag Mat Vec}} [Fintype Vec] [Fintype Mat]"
_ARRAY_OF = "Programs.Idx (net.nMat T) n → ℝ"

_ADAM = ("the shipped Adam (`AttentionAdam.matrixStep`: bias-corrected moments, ε outside the root, as the engine's "
         "`EngineOptimizer` direction \"adam\" and `calculus.Elementwise`'s ε placement on the square root)")
_IR = ("An AdamNet (`Programs.AdamNet.Net`): instructions over a finite tag type, each a use of an n × n matrix "
       "(W e/√n or Wᵀ e/√n), a named row or a moment ⟨e, e'⟩_n of row expressions; every group takes one step of "
       + _ADAM + " per t, the matrix gradient being Σ_p l_p ⊗ r_p/(n√n) and a vector parameter's Σ_p l_p ⊙ r_p/n, "
       "with matrix lr η/√n, eps ε/(n√n) and vector lr η, eps ε/n (`Net.run`). ")
_REG = ("`Net.Reg`: 0 ≤ β₁ < 1, 0 < β₂ < 1, every group epsilon positive and every map of every row expression "
        "regular (Lipschitz activations, bounded Lipschitz derivatives, pseudo-Lipschitz scalings); the lrs are "
        "arbitrary")
_LAW = "the program's arrays iid N(0, 1), n → ∞"

ADAM_NET_EXEC_EQ = Claim(
    name="adam_net_exec_eq",
    used_by=("the shipped `EngineOptimizer` direction \"adam\" (bias correction, ε outside the root, "
             "`calculus.Elementwise`): the executed networks of the instance claims (`transformer_adam_executed`) are "
             "this program, which makes every limit below a statement about the executed Adam run"),
    statement=("Exact, every width n and every weight value. " + _IR + "For a well-formed net (`Net.WF`: every "
               "instruction reads only rows and moments of smaller rank), the run `Net.exRun` started from the "
               "program's arrays (`Net.W0`, `Net.g0`) is the executed program: after t ≤ T steps, at every "
               "coordinate i, the outputs of the matrix uses, every moment and every vector parameter are the "
               "program's rows `fbR`, events `momR` and `vparR` (rows `aA`, events `aZ`). The program's arrays are "
               "the weights; the network's own iid N(0, 1) initialization is the instance's network-law claim. The "
               "Lean update reads x/0 as 0 (torch's update when 1 − β^t ≠ 0)."),
    terms=(),
    lean_identity=f"""
∀ {{Tag Mat Vec : Type}} [Fintype Tag] [Fintype Vec] [Fintype Mat] {{net : {N}.Net Tag Mat Vec}},
  net.WF → ∀ {{T t : ℕ}}, t ≤ T → ∀ {{n : ℕ}} (Ws : {_ARRAY_OF}) (i : Fin n),
    (∀ b : Tag, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i =
      net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b) ∧
    (∀ b : Tag, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b = net.momR (net.aZ T Ws i) t b) ∧
    ∀ v : Vec, (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t
""",
)

ADAM_NET_MOM_LIMIT = Claim(
    name="adam_net_mom_limit",
    used_by=("the infinite-width limit of the executed Adam run of any AdamNet (the limit moments m* of the frozen "
             "ideal program): its instance is `transformer_adam_limit_program`"),
    statement=("Probabilistic. For a well-formed net under " + _REG + ", every horizon T, step t ≤ T and instruction a, "
               "the executed moment of `adam_net_exec_eq` converges in probability (" + _LAW + ") to the limit "
               "moment `momR (mStar T (Ostar T)) t a`. No pivot or rank hypothesis: the executed program is compared "
               "with the frozen ideal program of the consistent Lipschitz outer functions `Ostar`, whose inputs read "
               "the limit moments (`attention_adam_limit`'s route for the general IR)."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{t : ℕ}}, t ≤ T → ∀ a : Tag,
    {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a)
      (net.momR (net.mStar T (net.Ostar T)) t a)
""",
)

ADAM_NET_AVG_LIMIT = Claim(
    name="adam_net_avg_limit",
    used_by=("the infinite-width limit of the executed Adam run of any AdamNet, beyond the moments: every degree-1 "
             "average of the trained rows (the feature changes); its instance is `transformer_adam_limit_program`"),
    statement=("Probabilistic. For a well-formed net under " + _REG + ", every horizon T and every finite family of "
               "regular row expressions at steps ≤ T, each degree-1 pseudo-Lipschitz average (1/n) Σ_i f(row "
               "expressions at i) of the executed run converges in probability (" + _LAW + ") to its expectation over "
               "the limit rows (`reR` at `uStar`, `zStar` of `Ostar`, ξ ~ N(0, I_K)). Not covered: test functions of "
               "degree > 1."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{D : ℕ}} (sel : Fin D → {N}.RE Tag Vec × ℕ),
    (∀ d : Fin D, {N}.RE.Reg net.Bdd (sel d).1 ∧ (sel d).2 ≤ T) →
    ∀ {{f : (Fin D → ℝ) → ℝ}} {{L : ℝ}}, Limits.PseudoLipschitz f L 1 →
      {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => (∑ i : Fin n, f fun d : Fin D =>
          net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
        (∫ ξ : Fin (net.K T) → ℝ, f (fun d : Fin D => net.reR (net.uStar T (net.Ostar T) ξ)
          (net.zStar T (net.Ostar T) ξ) (sel d).2 (sel d).1) ∂Programs.stdPi (net.K T))
""",
)

_MS_OWN = ("Ops.linear (1 / Real.sqrt n) "
           "(fun i j : Fin n => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j) "
           "(net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i")

ADAM_NET_OWN_LIMIT = Claim(
    name="adam_net_own_limit",
    used_by=("the engine's maximal-update desideratum (recipe step 3: each update moves its layer's output by Θ(1)): "
             "the limit of the own-update size of a matrix use exists and is `ownStar`; positivity is a separate "
             "statement (`adam_net_step_alignment` reduces it to a Gram sum)"),
    statement=("Probabilistic. For a well-formed net under " + _REG + ", t + 1 ≤ T and a forward use of matrix k on the "
               "row expression e (instruction a), the mean square (1/n) Σ_i (ΔW e/√n)_i² of the executed own update "
               "of Adam step t + 1 (ΔW = W_(t+1) − W_t, e read at step t + 1) converges in probability (" + _LAW +
               ") to `ownStar`, the second moment of lr_k times the limit outer average of the own kernel at the ideal "
               "row. That the limit is nonzero is not stated here."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{t : ℕ}}, t + 1 ≤ T → ∀ {{a : Tag}} {{k : Mat}} {{e : {N}.RE Tag Vec}},
    net.ins a = {N}.Ins.fwd k e →
      {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => (∑ i : Fin n, ({_MS_OWN}) ^ 2) / n) (net.ownStar T k e t)
""",
)

_VOWN = ("((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) * "
         "net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i")

ADAM_NET_VOWN_LIMIT = Claim(
    name="adam_net_vown_limit",
    used_by=("the engine's maximal-update desideratum (recipe step 3) for vector parameters (embedding, gains, "
             "readout): the limits of their own-update size and mean exist"),
    statement=("Probabilistic. For a well-formed net under " + _REG + ", t + 1 ≤ T, vector parameters v_d and regular "
               "row expressions r_d (d < D): the mean square over i of "
               "Σ_d Δw_(v_d,i) r_d,i (Δw the change of Adam step t + 1, r_d read at step t + 1) converges in "
               "probability (" + _LAW + ") to `vownStar`, and its mean over i to `vownMean`. That the limits are "
               "nonzero is not stated here."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{t : ℕ}}, t + 1 ≤ T → ∀ {{D : ℕ}} (vs : Fin D → Vec) {{rs : Fin D → {N}.RE Tag Vec}},
    (∀ d : Fin D, {N}.RE.Reg net.Bdd (rs d)) →
      {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => (∑ i : Fin n, (∑ d : Fin D, {_VOWN}) ^ 2) / n)
        (net.vownStar T vs rs t) ∧
      {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => (∑ i : Fin n, ∑ d : Fin D, {_VOWN}) / n)
        (net.vownMean T vs rs t)
""",
)

_GRAM = "∑ p : Fin P, ∑ q : Fin P, (∫ ξ : α, L ξ p * L ξ q ∂μ) * ∫ ξ' : β, R ξ' p * R ξ' q ∂μ'"

ADAM_NET_STEP_ALIGNMENT = Claim(
    name="adam_net_step_alignment",
    used_by=("the engine's maximal-update desideratum (recipe step 3): the own update of a step-1 use is not "
             "negligible exactly when the Gram sum of its factors is positive; pure analysis, no network"),
    statement=("For independent ξ ~ μ, ξ' ~ μ' (probability measures), square-integrable L(ξ), R(ξ') ∈ ℝ^P, "
               "G = Σ_p L_p(ξ) R_p(ξ') and Adam's step-1 update adS₁(g) = g/(|g| + ε) (β's in [0, 1), ε > 0, "
               "`StepReg`): E[adS₁(G) G] > 0 iff Σ_pq E[L_p L_q] E[R_p R_q] > 0, and then the own-update vector "
               "D(ξ) = E_ξ'[adS₁(G) R(ξ')] has E‖D‖² > 0. The laws are arbitrary; the limit laws `stdPi k` are "
               "instances. Not covered: later steps (a non-constant history)."),
    terms=(),
    lean_identity=f"""
∀ {{α β : Type*}} [MeasurableSpace α] [MeasurableSpace β] {{P : ℕ}} {{μ : MeasureTheory.Measure α}}
  {{μ' : MeasureTheory.Measure β}} [MeasureTheory.IsProbabilityMeasure μ] [MeasureTheory.IsProbabilityMeasure μ']
  {{L : α → Fin P → ℝ}} {{R : β → Fin P → ℝ}} {{c : Programs.AdamMlp.Cfg}},
  {N}.StepReg c → {N}.L2Vec μ L → {N}.L2Vec μ' R →
    (0 < ∫ z : α × β, {N}.adS₁ c ({N}.pairing L R z) * {N}.pairing L R z ∂μ.prod μ' ↔
      0 < {_GRAM}) ∧
    (0 < {_GRAM} → 0 < ∫ ξ : α, ∑ p : Fin P, {N}.ownVec c μ' L R ξ p ^ 2 ∂μ)
""",
)

ADAM_NET_CONST_HISTORY = Claim(
    name="adam_net_const_history",
    used_by=("the shipped Adam's scale invariance (`calculus.Elementwise`: ε added to the root it tracks): the "
             "zero-lr statics and the step-1 direction of `adam_net_step_alignment` are t times this value"),
    statement=("Exact. The shipped bias-corrected Adam update (`AdamMlp.adS`) of a constant gradient history g of any "
               "length t + 1 is g/(|g| + ε), its first step, for β₁, β₂ ∈ [0, 1) and ε > 0 (`StepReg`)."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.AdamMlp.Cfg), {N}.StepReg c → ∀ (t : ℕ) (g : ℝ),
  Programs.AdamMlp.adS c (fun _ : Fin (t + 1) => g) = g / (|g| + c.ε)
""",
)

ADAM_NET_ZERO_LR_STATIC = Claim(
    name="adam_net_zero_lr_static",
    used_by=("the engine's maximal-update desideratum (recipe step 3), at the base point of a small-lr expansion: "
             "with every lr 0 the limit is static and a use's limit event grows as t times the step-1 direction"),
    statement=("Probabilistic limit, a.e. identities. Take outer functions Of (Lipschitz, `OuterPL`) whose averaged "
               "limit holds (`AvgLimit`: the conclusion of `adam_net_avg_limit` for Of) and every group lr 0 "
               "(`ZeroLr`), under " + _REG + ". The limit moments are the same at every step t ≤ T. If Of is also "
               "consistent (`Net.Consistent`: each is the limit of its use's outer average), the limit "
               "event of a forward or transposed use at step t is, ξ-almost everywhere, t times the step-1 direction "
               "`Net.dir` (Adam's step-1 update of the step-0 gradient entry, averaged against the step-0 input). "
               "`AvgLimit` and consistency hold for `Ostar`; the statement is about the lr-0 net, not a bound at "
               "lr > 0."),
    terms=(),
    lean_identity=f"""
{_NET_TAG} {{T t : ℕ}} {{Of : net.OuterFns}},
  net.Reg → net.OuterPL Of → net.ZeroLr → net.AvgLimit T Of →
    (t ≤ T → ∀ a : Tag, net.momR (net.mStar T Of) t a = net.momR (net.mStar T Of) 0 a) ∧
    (net.Consistent T Of →
      ∀ {{a : Tag}} {{k : Mat}} {{e : {N}.RE Tag Vec}} {{tr : Bool}},
        net.ins a = {N}.Ins.fwd k e ∧ tr = false ∨ net.ins a = {N}.Ins.bwd k e ∧ tr = true →
        t ≤ T → ∀ᵐ ξ ∂Programs.stdPi (net.K T),
          net.zStar T Of ξ (net.slot a t) = (t : ℝ) * {N}.Net.dir T Of k tr e ξ)
""",
)

ADAM_NET_PARITY = Claim(
    name="adam_net_parity",
    used_by=("`Assumptions.activation_alignment` = ALIGNED (a change of one activation contracts coherently with "
             "another, e.g. dq · k in attention) rests on a nonzero aggregate gradient: this is the exact case, "
             "derived from the program's sign symmetry, where it fails (zero own factors, so Adam's update is 0); "
             "instance `transformer_adam_qk_step1`"),
    statement=("Probabilistic. Under " + _REG + " and a sign-flip symmetry of the frozen ideal program below slot J "
               "(`Net.Parity`: flags choosing the flipped matrices and free vector inits, classes ρ (even 1, odd −1, "
               "zero 0) for the instructions and vector parameters that every instruction below J respects, checked "
               "on the instruction table by `RE.HasPar`): every limit moment below J of non-even class is 0; and for a "
               "forward use below J whose own factors have class 0 (`Net.OwnPar`) the cumulative own update "
               "(W_t − W_0) e_t/√n has mean square → 0 in probability (" + _LAW + "). The symmetry is a hypothesis "
               "to be supplied (the instance proves it for its net); the frozen program, not the executed one, is "
               "flip-symmetric when a nonlinearity reads an odd moment, which is why the limit is taken there."),
    terms=(),
    lean_identity=f"""
{_NET_TAG} {{T : ℕ}} {{fm : Mat → Bool}} {{fv : Vec → Bool}} {{ρ : ℕ → Tag → SignType}}
  {{ρv : ℕ → Vec → SignType}} {{J : ℕ}},
  net.Reg → net.WF → net.Parity T fm fv ρ ρv J →
    (∀ {{a : Tag}} {{t : ℕ}}, net.slot a t < J → ρ t a ≠ 1 → net.momR (net.mStar T (net.Ostar T)) t a = 0) ∧
    ∀ {{a : Tag}} {{k : Mat}} {{e : {N}.RE Tag Vec}} {{t : ℕ}}, net.slot a t < J → net.ins a = {N}.Ins.fwd k e →
      net.OwnPar ρ ρv k false t 0 →
        {_TO_CONST} (fun (n : ℕ) (Ws : {_ARRAY_OF}) => Programs.Stab.ms (Ops.linear (1 / Real.sqrt n)
          (fun i j : Fin n => (net.exRun T Ws t).W k i j - net.W0 T Ws k i j)
          (net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e))) 0
""",
)

_SCALE = "(net.scaleLr η)"
_SCALE0 = "(net.scaleLr 0)"

ADAM_NET_LR_CONTINUITY = Claim(
    name="adam_net_lr_continuity",
    used_by=("the engine's maximal-update desideratum (recipe step 3): the lower bound is proved at small lr by "
             "continuity of the limit in the lr scale η (`Net.scaleLr`: every lr times η) from the static net at "
             "η = 0 (`adam_net_zero_lr_static`); `adam_net_small_lr_positivity` is its use"),
    statement=("Probabilistic limits, continuity. For a well-formed net under " + _REG + ": the limit moment "
               "`momR (mStar T (Ostar T)) t a` of the net with every lr scaled by η is continuous in η (t ≤ T); "
               "for a forward use of matrix k on e (instruction a, t + 1 ≤ T) the limit own-update direction "
               "`ownDir` is continuous in η and the limit own update `ownStar` of the scaled net divided by η² tends "
               "to `ownDir` at η = 0 as η → 0, η ≠ 0. By the closeness induction of `adam_net_mom_limit` along "
               "sequences η_n → η₀ and a diagonal argument. Says nothing about the size of the limit."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{t : ℕ}},
    (t ≤ T → ∀ (a : Tag) (η₀ : ℝ),
      ContinuousAt (fun η : ℝ => net.momR ({_SCALE}.mStar T ({_SCALE}.Ostar T)) t a) η₀) ∧
    (t + 1 ≤ T → ∀ {{a : Tag}} {{k : Mat}} {{e : {N}.RE Tag Vec}}, net.ins a = {N}.Ins.fwd k e →
      (∀ η₀ : ℝ, ContinuousAt (net.ownDir T k e t) η₀) ∧
      Filter.Tendsto (fun η : ℝ => {_SCALE}.ownStar T k e t / η ^ 2) (nhdsWithin 0 {{0}}ᶜ)
        (nhds (net.ownDir T k e t 0)))
""",
)

ADAM_NET_SMALL_LR_POSITIVITY = Claim(
    name="adam_net_small_lr_positivity",
    used_by=("the engine's maximal-update desideratum (recipe step 3), lower side: a nonzero step-1 direction of the "
             "static net gives a positive own update at every small lr scale; instance `transformer_adam_feature_"
             "learning`"),
    statement=("Probabilistic limits, positivity below a threshold η₁ that depends on T and the whole net. For a "
               "well-formed net under " + _REG + " and t + 1 ≤ T: (matrix) for a forward use of matrix k with lr_k ≠ 0 "
               "on e whose step-1 direction `Net.dir` at η = 0 has positive second moment, the limit own update "
               "`ownStar` of the scaled net is positive for every η ∈ (0, η₁); (vector) for vector parameters v_d "
               "and regular rows r_d with `vownDir` > 0 at η = 0, `vownStar` is positive for every η ∈ (0, η₁); "
               "(mean) with `vownDirMean` ≠ 0 at η = 0, `vownMean` is nonzero for all small η > 0. By "
               "`adam_net_lr_continuity`. The hypotheses at η = 0 are not checked here (a Gram sum, "
               "`adam_net_step_alignment`); not covered: η ≥ η₁, where positivity can fail at isolated η."),
    terms=(),
    lean_identity=f"""
{_NET},
  net.Reg → net.WF → ∀ {{t : ℕ}}, t + 1 ≤ T →
    (∀ {{a : Tag}} {{k : Mat}} {{e : {N}.RE Tag Vec}}, net.ins a = {N}.Ins.fwd k e → net.mlr k ≠ 0 →
      0 < ∫ ξ : Fin ({_SCALE0}.K T) → ℝ,
        {N}.Net.dir T ({_SCALE0}.Ostar T) k false e ξ ^ 2
          ∂Programs.stdPi ({_SCALE0}.K T) →
      ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < {_SCALE}.ownStar T k e t) ∧
    (∀ {{D : ℕ}} (vs : Fin D → Vec) {{rs : Fin D → {N}.RE Tag Vec}}, (∀ d : Fin D, {N}.RE.Reg net.Bdd (rs d)) →
      (0 < net.vownDir T vs rs t 0 → ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < {_SCALE}.vownStar T vs rs t) ∧
      (net.vownDirMean T vs rs t 0 ≠ 0 →
        ∀ᶠ η : ℝ in nhdsWithin 0 (Set.Ioi 0), {_SCALE}.vownMean T vs rs t ≠ 0))
""",
)

_IDX = "net.N.idx"
_P_DT = f"""(net.RowClosed P fun x => x ≠ v) →
    (∀ (b : Tag) (k : Mat) (e : {N}.RE Tag Vec), Dt b → (net.ins b = {N}.Ins.fwd k e ∨ net.ins b = {N}.Ins.bwd k e) →
      P b ∧ {N}.RE.Reads P e ∧ {N}.RE.ReadsV (fun x => x ≠ v) e) →
    (∀ (b b' : Tag) (k : Mat) (e e' : {N}.RE Tag Vec), Dt b →
      (net.ins b = {N}.Ins.fwd k e ∧ net.ins b' = {N}.Ins.fwd k e' ∨
        net.ins b = {N}.Ins.bwd k e ∧ net.ins b' = {N}.Ins.bwd k e') → {_IDX} b' < {_IDX} b → Dt b') →
    (∀ (b b' : Tag) (k : Mat) (e e' : {N}.RE Tag Vec), P b →
      (net.ins b = {N}.Ins.fwd k e ∧ net.ins b' = {N}.Ins.bwd k e' ∨
        net.ins b = {N}.Ins.bwd k e ∧ net.ins b' = {N}.Ins.fwd k e') → {_IDX} b' < {_IDX} b → Dt b') →"""

ADAM_NET_STEP0_INDEPENDENCE = Claim(
    name="adam_net_step0_independence",
    used_by=("the init-structure argument of the maximal-update lower bound (`transformer_adam_witness_gram_pos`): "
             "a step-0 row does not move with a readout init, so the step-0 gradient factors correlate with it only "
             "through the structure the instance names"),
    statement=("Exact identity of the limit rows, and a vanishing mean. Every group lr 0 (`ZeroLr`), a vector "
               "parameter v with a free init, and tag sets P (row-closed, reading no v) and Dt (uses whose inputs are "
               "rows of P, closed under the earlier same-matrix uses of the same orientation; every earlier use of "
               "the opposite orientation of a use in P is in Dt: bookkeeping of the induction, a proof device). For a "
               "row expression e reading P and no v: the step-0 limit row of e is the same at two Gaussian rows that "
               "differ only in v's coordinate; and if the outer functions Of are Lipschitz and e is regular, "
               "E[ξ_v · row_0(e)] = 0."),
    terms=(),
    lean_identity=f"""
{_NET_TAG} {{T : ℕ}} {{Of : net.OuterFns}},
  net.ZeroLr → ∀ (v : Vec) {{P Dt : Tag → Prop}},
    {_P_DT}
    ∀ {{e : {N}.RE Tag Vec}}, {N}.RE.Reads P e → {N}.RE.ReadsV (fun x => x ≠ v) e →
      (∀ {{ξ ξ' : Fin (net.K T) → ℝ}}, (∀ j : Fin (net.K T), (j : ℕ) ≠ net.vslot v → ξ j = ξ' j) →
        net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e = net.reR (net.uStar T Of ξ') (net.zStar T Of ξ') 0 e) ∧
      (net.Reg → net.OuterPL Of → {N}.RE.Reg net.Bdd e →
        ∫ ξ : Fin (net.K T) → ℝ, ξ ⟨net.vslot v, {N}.Net.vslot_lt_K (net := net) T v⟩ *
          net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e ∂Programs.stdPi (net.K T) = 0)
""",
)

CLAIMS: tuple[Claim, ...] = (
    ADAM_NET_EXEC_EQ,
    ADAM_NET_MOM_LIMIT,
    ADAM_NET_AVG_LIMIT,
    ADAM_NET_OWN_LIMIT,
    ADAM_NET_VOWN_LIMIT,
    ADAM_NET_STEP_ALIGNMENT,
    ADAM_NET_CONST_HISTORY,
    ADAM_NET_ZERO_LR_STATIC,
    ADAM_NET_PARITY,
    ADAM_NET_LR_CONTINUITY,
    ADAM_NET_SMALL_LR_POSITIVITY,
    ADAM_NET_STEP0_INDEPENDENCE,
)

__all__ = claim_exports(globals())
