/- The width-limit bridge for a marked backward edge (`limitOps .backward`) up to logit gain √n. At an init `HomGrad`
   row the forward features are independent of the fresh readout columns (`fresh_read`), so logits with gain at most
   `B√n` are tight (`tight_read`, `logits_le`); the unit-seed Gram converges to a positive definite limit
   (`Prog.HomGrad.gram`), so on one event the row's mean square over its gain squared lies in `[a, A]` for every such
   rescaling at once (`uniform_lift`). At an `Edge` (a uniquely read input whose single rule term ties to its compiled
   row, exponent -1 at x*) this is the compiled VJP's mean square, `n^(2(b_R(y)+1))` up to constants, at every `y`
   whose logits gain relative to x* is at most √n (`edge_limit`). The compiled seed is `n ℓ'` (`dyOf`, `readoutGauge`),
   so the physical VJP's RMS `n^(b_R(y))` is a reading, not proved here. A dual over the syntactically forward rows
   (`stabilityRows`) gives that cap (`capCheck`, `edge_stability`), so it covers every recipe competitor
   (`edge_recipe`). Θₚ only: at gain √n the logits need not vanish, so no deterministic limit is claimed.
   Not read by the engine (the update-attainment decision does not consume it). -/
import TensorEngine.Proofs.Core.NetsorRowTie
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section
namespace TensorEngine.Core.Netsor.Width

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Rate
  TensorEngine.Solver TensorEngine.Core.Cert TensorEngine.Rules

variable {p : Prog} {μ : Model} {c : Cert} {n : ℕ}

/-- A draw of the program's Gaussian blocks at width `n`. -/
abbrev Draw (p : Prog) (μ : Model) (n : ℕ) := Idx (p.matrices μ) n → ℝ

/-- The matrix and initial-column blocks (not the readout columns). -/
def early (p : Prog) (μ : Model) (n : ℕ) : Set (Idx (p.matrices μ) n) :=
  {a | a.1.val < p.mats.length + p.vecs.length}

/-- Expression `e`'s value is measurable and reads only the matrices and initial columns (`early`). -/
def EarlyRead (p : Prog) (μ : Model) (n : ℕ) (e : Netsor.Expr) : Prop :=
  ∀ i : Fin n, Measurable (fun W : Draw p μ n => p.ev p.zeroVec μ W e i) ∧
    ∀ W V : Draw p μ n, (∀ a ∈ early p μ n, W a = V a) →
      p.ev p.zeroVec μ W e i = p.ev p.zeroVec μ V e i

lemma fwd_col {a : ℕ} (ha : a < p.vecs.length) :
    EarlyRead p μ n (.v a) := by
  intro i
  have hl : a < p.vecs.length + μ.dOut := by omega
  cases hz : p.zeroVec a with
  | true =>
    have eq : ∀ W : Draw p μ n, p.ev p.zeroVec μ W (.v a) i = 0 :=
      fun W => Prog.exec_zero p μ W hl hz i
    simp only [eq]
    exact ⟨measurable_const, fun _ _ _ => trivial⟩
  | false =>
    let w : Fin (p.matrices μ) := ⟨_, p.vec_lt μ hl⟩
    have eq : ∀ W : Draw p μ n, p.ev p.zeroVec μ W (.v a) i = gaussianColumn W w i :=
      fun W => p.exec_vec μ W hl hz i
    simp only [eq]
    refine ⟨(measurable_pi_apply i).comp (measurable_gaussianColumn w), ?_⟩
    intro W V h
    have hb : blk W w = blk V w := by
      funext j k
      exact h (w, j, k) (Nat.add_lt_add_left ha _)
    rw [gaussianColumn, gaussianColumn, hb]

lemma fwd_expr {b : ℕ} (hg : ∀ j < b, EarlyRead p μ n (.g j)) (e : Netsor.Expr)
    (hh : e.homog b = true) (he : e.Below b p.vecs.length false) :
    EarlyRead p μ n e := by
  induction e with
  | g j => exact hg j he
  | act k e ih =>
    cases k <;> simp [Expr.homog] at hh
    intro i
    obtain ⟨hm, hd⟩ := ih hh he i
    exact ⟨(Kernel.fn_continuous .relu).measurable.comp hm,
      fun W V h => congrArg (Kernel.fn .relu) (hd W V h)⟩
  | mul a b _ _ =>
    rcases a with _ | _ | q | _ <;> rcases b with _ | j | _ | _ | _ | _ | _ | _ <;>
      simp [Expr.homog] at hh
    intro i
    obtain ⟨hm, hd⟩ := fwd_col (μ := μ) (n := n) (p := p) (a := j) he.2 i
    simp only [Prog.ev_mulc]
    exact ⟨measurable_const.mul hm, fun W V h => congrArg (μ.κ q * ·) (hd W V h)⟩
  | _ => simp [Expr.homog] at hh

lemma fwd_all (hG : p.Good) (hh : p.atInit.homog p.forward = true)
    (hr : p.atInit.readout.homog p.forward = true) : EarlyRead p μ n p.readout := by
  have drop : ∀ e : Netsor.Expr, EarlyRead p μ n (e.init p.zeroVec) → EarlyRead p μ n e := by
    intro e he
    simpa only [EarlyRead, Prog.ev_init] using he
  apply drop
  refine fwd_expr ?_ _ hr (hG.readout.init _)
  intro j hj
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j (lt_of_lt_of_le hj hG.fwd)
    have hmM : m < p.matrices μ := by
      simp only [Prog.matrices]
      omega
    have hn : ¬ p.forward ≤ j := by omega
    have h0 : decide (p.forward ≤ j) = false := decide_eq_false hn
    have hk' : p.atInit.instrs[j]? = some (Instr.mk m false sc (e.init p.zeroVec) false) := by
      rw [h0] at hk
      rw [p.atInit_instr hk]
    have he : (e.init p.zeroVec).homog j = true :=
      Prog.homog_instr (p := p.atInit) hj (Prog.homog_le hj.le hh) hk'
    have hbe : e.Below j p.vecs.length false := by
      rw [h0] at hb
      exact hb
    have hf := drop e (fwd_expr (fun k h => ih k h (h.trans hj)) _ he (hbe.init _))
    let w : Fin (p.matrices μ) := ⟨m, hmM⟩
    intro i
    have eq : ∀ W : Draw p μ n, p.ev p.zeroVec μ W (.g j) i =
        Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W w)
          (fun k => p.ev p.zeroVec μ W e k) i := by
      intro W
      rw [Prog.ev_g (z := p.zeroVec) p μ W hG.wf hk hmM hb i, ite_eq_right_iff.mpr (fun h => absurd h hn)]
    simp only [eq]
    constructor
    · simp only [Ops.linear_apply]
      exact (Finset.measurable_sum _ fun k _ =>
        (measurable_pi_apply (w, i, k)).mul (hf k).1).mul_const _
    · intro W V h
      have hblk : blk W w = blk V w := by
        funext k l
        exact h (w, k, l) (show m < p.mats.length + p.vecs.length by omega)
      have hu : (fun k => p.ev p.zeroVec μ W e k) = fun k => p.ev p.zeroVec μ V e k :=
        funext fun k => (hf k).2 W V h
      rw [hblk, hu]

/-- The readout's input features. -/
def feature (p : Prog) (μ : Model) (n : ℕ) (W : Draw p μ n) : Fin n → ℝ :=
  p.ev p.zeroVec μ W p.readout

lemma fresh_read (hf : EarlyRead p μ n p.readout) (r : Fin μ.dOut) :
    let U := fun W : Draw p μ n => p.readRows p.zeroVec μ W r
    Measurable (feature p μ n) ∧ Measurable U ∧
    IndepFun (feature p μ n) U (matsLaw (p.matrices μ) n) ∧
    (matsLaw (p.matrices μ) n).map U = stdPi n := by
  intro U
  have hr : p.vecs.length + r.val < p.vecs.length + μ.dOut := Nat.add_lt_add_left r.isLt _
  let w : Fin (p.matrices μ) := ⟨_, p.vec_lt μ hr⟩
  have eu : U = fun W => gaussianColumn W w := by
    funext W i
    exact p.exec_vec μ W hr (p.zeroVec_ge (by omega)) i
  have hF : Measurable (feature p μ n) := measurable_pi_iff.2 fun i => (hf i).1
  rw [eu]
  have hU := measurable_gaussianColumn (n := n) w
  refine ⟨hF, hU, ?_, matsLaw_map_gaussianColumn w⟩
  refine TensorEngine.DepthRay.indep_of_det
    (S := early p μ n) (T := {a | a.1 = w}) ?_ hF hU
    (fun W V h => funext fun i => (hf i).2 W V h) ?_
  · refine Set.disjoint_left.2 fun a ha he => ?_
    change a.1 = w at he
    change a.1.val < p.mats.length + p.vecs.length at ha
    rw [he] at ha
    change p.mats.length + (p.vecs.length + r.val) < _ at ha
    omega
  · intro W V h
    have hb : blk W w = blk V w := by
      funext j k
      exact h (w, j, k) rfl
    rw [gaussianColumn, gaussianColumn, hb]
lemma feature_cv (h : p.Env μ) :
    ∃ L, CvI ProbRate (matsLaw (p.matrices μ))
      (fun n W => (∑ i, feature p μ n W i * feature p μ n W i) / n) L := by
  have H := Tape.converge (t := p.tape p.zeroVec μ.dOut) rateIdeal_probRate
    h.loss h.noKink.1 (Prog.pivots h.unshared h.gaussFwd h.kappa rateIdeal_probRate)
    (p.lower μ.dOut p.readout) (p.lower μ.dOut p.readout)
    (ae_of_all _ fun _ => Prog.lower_not_kinked_of_vjpFree μ.dOut h.vjpFree)
    (ae_of_all _ fun _ => Prog.lower_not_kinked_of_vjpFree μ.dOut h.vjpFree)
  exact ⟨_, H⟩

lemma dot_bound {A R : ℝ} (hn : 0 < n) (ha : 0 < A) (hr : 0 ≤ R)
    (u : Fin n → ℝ) :
    stdPi n {v | (∑ i, u i * u i) / (n : ℝ) ≤ A ∧
      Real.sqrt A * R < |∑ i, v i * u i| / Real.sqrt n} ≤
        2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  let d := Real.sqrt n * Real.sqrt A
  have hd : 0 < d := mul_pos (Real.sqrt_pos.2 hn') (Real.sqrt_pos.2 ha)
  by_cases hu : (∑ i, u i * u i) / (n : ℝ) ≤ A
  · have hw : ∑ i, u i / d * (u i / d) ≤ 1 := by
      simp only [div_mul_div_comm, ← Finset.sum_div]
      rw [div_le_iff₀ (mul_pos hd hd), one_mul, ← sq d]
      simp only [d, mul_pow, Real.sq_sqrt hn'.le, Real.sq_sqrt ha.le]
      rw [mul_comm (n : ℝ) A]
      exact (div_le_iff₀ hn').1 hu
    refine le_trans (measure_mono ?_) (StableDeg.stdPi_dot_tail (fun i => u i / d) hw hr)
    intro v hv
    have e : dotProduct (fun i => u i / d) v = (∑ i, v i * u i) / d := by
      unfold dotProduct
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun _ _ => by ring
    change R ≤ |dotProduct (fun i => u i / d) v|
    rw [e, abs_div, abs_of_pos hd, le_div_iff₀ hd]
    have hlt := (lt_div_iff₀ (Real.sqrt_pos.2 hn')).1 hv.2
    calc
      _ = Real.sqrt A * R * Real.sqrt n := by
        unfold d
        ring
      _ ≤ _ := hlt.le
  · simp [hu]

lemma tight_read (h : p.Env μ) (hh : p.atInit.homog p.forward = true)
    (hr : p.atInit.readout.homog p.forward = true) (r : Fin μ.dOut) :
    Tight (matsLaw (p.matrices μ))
      (fun n W => |∑ i, p.readRows p.zeroVec μ W r i * feature p μ n W i| / Real.sqrt n) := by
  obtain ⟨L, hcv⟩ := feature_cv h
  let A := |L| + 1
  have ha : 0 < A := add_pos_of_nonneg_of_pos (abs_nonneg _) zero_lt_one
  refine tight_of_tail fun ε hε => ?_
  have he : 0 < ε / 2 := half_pos hε
  obtain ⟨R, hr0, hR⟩ := StableDeg.exp_tail_le he
  have hlim := rateIdeal_probRate.null (hcv 1 zero_lt_one)
  refine ⟨Real.sqrt A * R, ?_⟩
  filter_upwards [eventually_gt_atTop 0,
    hlim.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 he))] with n hn hn'
  let H := feature p μ n
  let U := fun W : Draw p μ n => p.readRows p.zeroVec μ W r
  let S : Set ((Fin n → ℝ) × (Fin n → ℝ)) := {z |
    (∑ i, z.1 i * z.1 i) / (n : ℝ) ≤ A ∧
    Real.sqrt A * R < |∑ i, z.2 i * z.1 i| / Real.sqrt n}
  have hs : MeasurableSet S := by
    have h₁ : MeasurableSet {z : (Fin n → ℝ) × (Fin n → ℝ) |
        (∑ i, z.1 i * z.1 i) / (n : ℝ) ≤ A} :=
      measurableSet_le (by fun_prop) measurable_const
    have h₂ : MeasurableSet {z : (Fin n → ℝ) × (Fin n → ℝ) |
        Real.sqrt A * R < |∑ i, z.2 i * z.1 i| / Real.sqrt n} :=
      measurableSet_lt measurable_const (by fun_prop)
    exact h₁.inter h₂
  have hf : EarlyRead p μ n p.readout := fwd_all h.good hh hr
  obtain ⟨hm, hu, hi, hl⟩ := fresh_read hf r
  let P := matsLaw (p.matrices μ) n
  have : IsProbabilityMeasure ((matsLaw (p.matrices μ) n).map (feature p μ n)) :=
    (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have hb : P ((fun W => (H W, U W)) ⁻¹' S) ≤ ENNReal.ofReal (ε / 2) := by
    unfold P H U
    rw [← Measure.map_apply (hm.prodMk hu) hs,
      (indepFun_iff_map_prod_eq_prod_map_map hm.aemeasurable hu.aemeasurable).mp hi,
      hl, Measure.prod_apply hs]
    refine le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal (ε / 2)) fun u => ?_) ?_
    · refine (dot_bound hn ha hr0 u).trans ?_
      rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num)]
      exact ENNReal.ofReal_le_ofReal hR
    · simp
  let bad := {W | (1 : ℝ) ≤ |(∑ i, H W i * H W i) / (n : ℝ) - L|}
  have hbad : P bad ≤ ENNReal.ofReal (ε / 2) := le_of_lt hn'
  refine (measure_mono (t := bad ∪ ((fun W => (H W, U W)) ⁻¹' S)) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hbad hb).trans ?_))
  · intro W hw
    by_cases hW : W ∈ bad
    · exact Or.inl hW
    · have hx : |(∑ i, H W i * H W i) / (n : ℝ) - L| < 1 := lt_of_not_ge hW
      have hle : (∑ i, H W i * H W i) / (n : ℝ) ≤ A := by
        unfold A
        linarith [(abs_lt.mp hx).2, le_abs_self L]
      exact Or.inr ⟨hle, hw⟩
  · rw [← ENNReal.ofReal_add he.le he.le, add_halves]

/-- The compiled logits. -/
def logits (p : Prog) (μ : Model) {n : ℕ} (W : Draw p μ n) : Fin μ.dOut → ℝ :=
  fun r => μ.κ p.scale * p.out p.zeroVec μ W r

/-- The logits' gain under base-constant factors `e`. -/
def logGain (p : Prog) (e : ℕ → ℝ) : ℝ :=
  e p.scale * p.atInit.readout.facK e (p.atInit.gainK e)

/-- `B |κ| Σ_r |u_rᵀ h| / √n`: bounds the logits of every rescaling with gain at most `B√n`. -/
def envelope (p : Prog) (μ : Model) (B : ℝ) (n : ℕ) (W : Draw p μ n) : ℝ :=
  B * |μ.κ p.scale| * ∑ r, |∑ i, p.readRows p.zeroVec μ W r i * feature p μ n W i| / Real.sqrt n

lemma logits_le (hG : p.Good) (hh : p.atInit.homog p.forward = true)
    (hr : p.atInit.readout.homog p.forward = true) (hn : 0 < n)
    (W : Draw p μ n) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) {B : ℝ} (hb : 0 ≤ B)
    (hg : logGain p e ≤ B * Real.sqrt n) :
    ‖logits p (μ.scaleκ e) W‖ ≤ envelope p μ B n W := by
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hs := Real.sqrt_pos.2 hn'
  have henv : 0 ≤ envelope p μ B n W := by
    unfold envelope
    positivity
  refine (pi_norm_le_iff_of_nonneg henv).2 ?_
  intro r
  have hpos : 0 < logGain p e :=
    mul_pos (he _) (Expr.facK_pos he (Prog.gainK_pos p.atInit he) _)
  have eq : logits p (μ.scaleκ e) W r = logGain p e * logits p μ W r := by
    unfold logits logGain
    rw [Prog.out_gainK hG he hh hr W r]
    show e p.scale * μ.κ p.scale * _ = _
    ring
  rw [Real.norm_eq_abs, eq, abs_mul, abs_of_pos hpos]
  refine (mul_le_mul_of_nonneg_right hg (abs_nonneg _)).trans ?_
  unfold logits Prog.out envelope feature
  rw [abs_mul, abs_div, abs_of_pos hn']
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left
    (Finset.single_le_sum (f := fun k => |∑ i, p.readRows p.zeroVec μ W k i *
      p.ev p.zeroVec μ W p.readout i| / Real.sqrt n) (fun _ _ => by positivity)
      (Finset.mem_univ r)) (by positivity : 0 ≤ B * |μ.κ p.scale|))
  have hs2 : (n : ℝ) = Real.sqrt n * Real.sqrt n := by
    rw [← sq, Real.sq_sqrt hn'.le]
  have cancel : ∀ x : ℝ, Real.sqrt n * (x / (n : ℝ)) = x / Real.sqrt n := by
    intro x
    calc
      _ = Real.sqrt n * (x / (Real.sqrt n * Real.sqrt n)) :=
        congrArg (fun u => Real.sqrt n * (x / u)) hs2
      _ = _ := by field_simp
  have hmul : ∀ x y z : ℝ, x * Real.sqrt n * (y * (z / (n : ℝ))) =
      x * y * (z / Real.sqrt n) := by
    intro x y z
    rw [← cancel z]
    ring
  exact hmul _ _ _
/-- A `d × d` Gram matrix. -/
abbrev Gram (d : ℕ) := Fin d → Fin d → ℝ

/-- `sᵀ K s`. -/
def qform {d : ℕ} (K : Gram d) (s : Fin d → ℝ) :=
  ∑ i, ∑ j, s i * s j * K i j

/-- The entrywise ℓ¹ distance of two Gram matrices. -/
def gap {d : ℕ} (H K : Gram d) := ∑ i, ∑ j, |H i j - K i j|

lemma variation {d : ℕ} (H K : Gram d) (s : Fin d → ℝ) :
    |qform H s - qform K s| ≤ ‖s‖ ^ 2 * gap H K := by
  have hn : ∀ i, |s i| ≤ ‖s‖ := fun i => by simpa [Real.norm_eq_abs] using norm_le_pi_norm s i
  unfold qform gap
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [← mul_sub, abs_mul, abs_mul, sq]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul (hn i) (hn j) (abs_nonneg _) (norm_nonneg _)) (abs_nonneg _)

lemma uniform_seed (hc : compile c = .ok p) (hμ : μ.Proved c)
    (K : Gram μ.dOut) (hp : ∀ s, s ≠ 0 → 0 < qform K s) (R : ℝ) :
    ∃ a A D : ℝ, 0 < a ∧ 0 < A ∧ 0 < D ∧
      ∀ H : Gram μ.dOut, D * gap H K < a → ∀ z, ‖z‖ ≤ R →
        a ≤ qform H (μ.loss z) ∧ qform H (μ.loss z) ≤ A := by
  obtain ⟨hl, hn⟩ := Model.Proved.loss hc hμ
  let S := Metric.closedBall (0 : Fin μ.dOut → ℝ) |R|
  have hS : S.Nonempty := ⟨0, Metric.mem_closedBall_self (abs_nonneg _)⟩
  have hC : IsCompact S := isCompact_closedBall _ _
  let f := fun z => qform K (μ.loss z)
  have hf : Continuous f := by
    unfold f qform
    exact continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun j _ =>
      (((continuous_apply i).comp hl).mul ((continuous_apply j).comp hl)).mul continuous_const
  have hpos : ∀ z, 0 < f z := by
    intro z
    obtain ⟨r, hr⟩ := hn z
    exact hp _ fun hz => hr (congrFun hz r)
  obtain ⟨u, _, hmin⟩ := hC.exists_isMinOn hS hf.continuousOn
  obtain ⟨v, _, hmax⟩ := hC.exists_isMaxOn hS hf.continuousOn
  have hs : Continuous (fun z => ‖μ.loss z‖ ^ 2) := hl.norm.pow 2
  obtain ⟨w, _, hnorm⟩ := hC.exists_isMaxOn hS hs.continuousOn
  refine ⟨f u / 2, f v + f u / 2, ‖μ.loss w‖ ^ 2 + 1, half_pos (hpos u),
    add_pos (hpos v) (half_pos (hpos u)), by positivity, ?_⟩
  intro H hd z hz
  have hZ : z ∈ S := by
    rw [show S = Metric.closedBall 0 |R| from rfl, Metric.mem_closedBall, dist_zero_right]
    exact hz.trans (le_abs_self R)
  have hle : ‖μ.loss z‖ ^ 2 ≤ ‖μ.loss w‖ ^ 2 := hnorm hZ
  have hg : 0 ≤ gap H K := by
    unfold gap
    positivity
  have he : |qform H (μ.loss z) - f z| < f u / 2 :=
    lt_of_le_of_lt ((variation H K _).trans
      (mul_le_mul_of_nonneg_right (hle.trans (le_add_of_nonneg_right zero_le_one)) hg)) hd
  have hm : f u ≤ f z := hmin hZ
  have hM : f z ≤ f v := hmax hZ
  constructor
  · linarith [(abs_lt.mp he).1]
  · linarith [(abs_lt.mp he).2]

/-- The normalised Gram of the unit-seed backward rows at `t`. -/
def sample (p : Prog) (μ : Model) (t : String) (n : ℕ) (W : Draw p μ n) : Gram μ.dOut :=
  fun k l => (∑ i, p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true i *
    p.val p.zeroVec (μ.unit (Pi.single l 1)) W t true i) / n

/-- The mean square of `t`'s backward row. -/
def msAt (p : Prog) (μ : Model) (t : String) (n : ℕ) (W : Draw p μ n) :=
  (∑ i, p.val p.zeroVec μ W t true i ^ 2) / n

/-- Row `r`'s gain under base-constant factors `e`. -/
def rowGain (p : Prog) (r : Netsor.Row) (e : ℕ → ℝ) :=
  (r.expr.init p.zeroVec).facK e (p.atInit.gainK e)

variable {r : Netsor.Row} {t : String}

lemma scaled_ms (h : p.HomGrad t r) (hG : p.Good)
    (W : Draw p μ n) {e : ℕ → ℝ} (he : ∀ q, 0 < e q) :
    msAt p (μ.scaleκ e) t n W =
      rowGain p r e ^ 2 * qform (sample p μ t n W) (μ.loss (logits p (μ.scaleκ e) W)) := by
  let s := μ.loss (logits p (μ.scaleκ e) W)
  let b := fun k : Fin μ.dOut => p.val p.zeroVec (μ.unit (Pi.single k 1)) W t true
  have hx : ∀ i, p.val p.zeroVec (μ.scaleκ e) W t true i =
      rowGain p r e * ∑ k, s k * b k i := by
    intro i
    rw [Prog.val_seed_linear (μ := μ.scaleκ e) hG h.find h.row W i, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    exact (congrArg (p.gradAt (μ.scaleκ e) W k * ·)
      (Prog.val_gainK (μ := μ) hG he h.homog h.find h.row W (Pi.single k 1) i)).trans
        (by
          simp only [Prog.gradAt, rowGain, s, b]
          exact mul_left_comm _ _ _)
  unfold msAt
  simp only [hx, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  exact congrArg (rowGain p r e ^ 2 * ·) (ms_expand s b)

/-- `F² a ≤ X ≤ F² A`. -/
def Between (a A F X : ℝ) : Prop := F ^ 2 * a ≤ X ∧ X ≤ F ^ 2 * A

/-- **The uniform lift.** For a `HomGrad` row and each δ > 0 there are `0 < a ≤ A` such that from some width on, outside
    probability δ, every rescaling of the base constants by positive factors `e` whose logits gain is at most `B√n` has
    the row's mean square between `a` and `A` times its gain squared. -/
theorem uniform_lift (hc : compile c = .ok p) (h : p.HomGrad t r)
    (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {B : ℝ} (hb : 0 ≤ B) {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ a A : ℝ, 0 < a ∧ 0 < A ∧ ∀ᶠ n in atTop,
      matsLaw (p.matrices μ) n {W | ∃ e : ℕ → ℝ, (∀ q, 0 < e q) ∧
        logGain p e ≤ B * Real.sqrt n ∧
        ¬ Between a A (rowGain p r e) (msAt p (μ.scaleκ e) t n W)} ≤ δ := by
  obtain ⟨hl, hn⟩ := Model.Proved.loss hc hμ
  have env := h.env hc hl (hn _) hκ
  have ht : Tight (matsLaw (p.matrices μ)) (envelope p μ B) :=
    (Tight.sum Finset.univ fun i _ => tight_read env h.homog h.readout i).const_mul
      (mul_nonneg hb (abs_nonneg (μ.κ p.scale)))
  obtain ⟨R, hR⟩ := ht (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨K, hk, hp⟩ := h.gram hc μ hκ rateIdeal_probRate
  obtain ⟨a, A, D, ha, hA, _, hu⟩ := uniform_seed hc hμ K hp R
  have hgap : CvI ProbRate (matsLaw (p.matrices μ))
      (fun n W => D * gap (sample p μ t n W) K) 0 := by
    have hs := CvI.finset_sum rateClosed_probRate Finset.univ fun i _ =>
      CvI.finset_sum rateClosed_probRate Finset.univ fun j _ => (hk i j).abs_sub
    exact ((CvI.const rateClosed_probRate D).mul rateClosed_probRate hs).congr_lim (by simp)
  have hd := rateIdeal_probRate.null (hgap a ha)
  refine ⟨a, A, ha, hA, ?_⟩
  filter_upwards [eventually_gt_atTop 0, hR,
    hd.eventually (gt_mem_nhds (ENNReal.half_pos hδ.ne'))] with n hn' hr hd'
  let T := {W : Draw p μ n | a ≤ |D * gap (sample p μ t n W) K - 0|}
  have hT : matsLaw (p.matrices μ) n T ≤ δ / 2 := le_of_lt hd'
  refine (measure_mono (t := {W | R < envelope p μ B n W} ∪ T) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hr hT).trans (ENNReal.add_halves δ).le))
  rintro W ⟨e, he, hg, hbad⟩
  by_contra hW
  have hl' : envelope p μ B n W ≤ R := le_of_not_gt fun h' => hW (Or.inl h')
  have hd'' : |D * gap (sample p μ t n W) K - 0| < a :=
    lt_of_not_ge fun h' => hW (Or.inr h')
  rw [sub_zero] at hd''
  obtain ⟨lo, up⟩ := hu _ (lt_of_le_of_lt (le_abs_self _) hd'') _
    ((logits_le env.good h.homog h.readout hn' W he hb hg).trans hl')
  apply hbad
  rw [scaled_ms (μ := μ) h env.good W he]
  exact ⟨mul_le_mul_of_nonneg_left lo (sq_nonneg _),
    mul_le_mul_of_nonneg_left up (sq_nonneg _)⟩
/-- A checked backward edge: op `i`, marked backward, is the unique reader of its input `t`; `t`'s gradient row `r` is a
    chain tied to the rules (`Prog.tie`, `readsFrom`), with the same base constants raw and at init; its one rule term
    gives row `R` (`termRow`, the axis constant included) of exponent -1 at x*; `L` is the logits' gain form. -/
structure Edge (c : Cert) (p : Prog) (i : ℕ) (g : GOp) (t : String)
    (r : Netsor.Row) (R : Solver.Row) (L : Form) : Prop where
  compiled : compile c = .ok p
  op : c.ops[i]? = some g
  input : g.ins = [t]
  unique : c.ops.filter (·.ins.contains t) = [g]
  marked : (limitOps c .backward)[i]? = some true
  find : p.rows.find? (fun x => x.tensor == t && x.backward) = some r
  ties : p.tie c = true
  reads : Netsor.readsFrom c t = true
  chain : r.expr.chainRow p.bwdOk = true
  atoms : r.expr.atoms p.gainAtoms = (r.expr.init p.zeroVec).atoms p.atInit.gainAtoms
  rebuild : ∃ T, gradTerms c (c.ops.length + 1) t = [T] ∧ termRow c.axis T [] = some R ∧
    sameForm R.form (unknownForm T) = true
  base : Solver.eval R.form c.lp.at - R.bound = -1
  gain : gainForm c p = some L

variable {i : ℕ} {g : GOp} {R : Solver.Row} {L : Form}

lemma Edge.hom (H : Edge c p i g t r R L) : p.HomGrad t r := by
  obtain ⟨g', t', r', hg, ht, hh⟩ := bwdLimitOps_homGrad H.compiled H.marked
  have eg : g' = g := Option.some.inj (hg.symm.trans H.op)
  subst g'
  have et : t' = t := by simpa using ht.symm.trans H.input
  subst t'
  have er : r' = r := Option.some.inj (hh.find.symm.trans H.find)
  subst r'
  exact hh

/-- Row `R`'s exponent at `y`. -/
def expo (R : Solver.Row) (y : ℕ → ℝ) := evalR R.form y - R.bound

lemma Edge.factor (H : Edge c p i g t r R L) (hn : 0 < n) (y : ℕ → ℝ) :
    rowGain p r (gaugeGain c p y n) = (n : ℝ) ^ (expo R y + 1) := by
  obtain ⟨T, ht, _, hs⟩ := H.rebuild
  obtain ⟨f, hf, he⟩ := row_tie_gain H.compiled H.ties (readsFrom_sound H.reads)
    H.find (chainRow_sound H.chain) y n
  have hft : unknownForm T = f := by simpa [bwdForm, ht] using hf
  rw [← hft, ← sameForm_eval hs y, ← sameForm_eval hs (solved c),
    max_eq_left (show 1 ≤ n from hn)] at he
  have hb : evalR R.form (solved c) - R.bound = -1 := by
    unfold solved
    rw [Solver.evalR_cast]
    exact_mod_cast H.base
  rw [show evalR R.form y - evalR R.form (solved c) = expo R y + 1 by
    unfold expo
    linarith] at he
  rw [he, rowGain, Expr.facK_atoms _ (p.atInit.gainK_atoms _) (r.expr.init p.zeroVec),
    Expr.facK_atoms _ (p.gainK_atoms _) r.expr, H.atoms]

lemma gain_le (hl : gainForm c p = some L) (hn : 0 < n) (y : ℕ → ℝ)
    (hy : evalR L y - evalR L (solved c) ≤ 1 / 2) :
    logGain p (gaugeGain c p y n) ≤ 1 * Real.sqrt n := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n from hn)
  refine (Prog.logit_atoms p.atInit _).trans_le ?_
  show (p.atInit.logitAtoms.map fun q => ((max n 1 : ℕ) : ℝ) ^
    (evalR (gaugeOf c p q) y - evalR (gaugeOf c p q) (solved c))).prod ≤ _
  rw [max_eq_left (show 1 ≤ n from hn), prod_rpow (by linarith : (0 : ℝ) < n),
    one_mul, Real.sqrt_eq_rpow]
  apply Real.rpow_le_rpow_of_exponent_le hn'
  have hsub := Multiset.sum_map_sub (m := (p.atInit.logitAtoms : Multiset ℕ))
    (f := fun q => evalR (gaugeOf c p q) y)
    (g := fun q => evalR (gaugeOf c p q) (solved c))
  simp only [Multiset.map_coe, Multiset.sum_coe] at hsub
  rw [hsub, ← gainForm_eval hl, ← gainForm_eval hl]
  exact hy

/-- The mean square of op `g`'s compiled VJP at input `t`, at the LP point `y` (`vjpOf`). -/
def edgeMS (c : Cert) (p : Prog) (μ : Model) (g : GOp) (t : String) (y : ℕ → ℝ)
    (n : ℕ) (W : Draw p μ n) :=
  (∑ j : Fin n, vjpOf c p μ y W g t readoutGauge j.val ^ 2) / n

lemma Edge.vjp_ms (H : Edge c p i g t r R L) (μ : Model) (y : ℕ → ℝ) (W : Draw p μ n) :
    edgeMS c p μ g t y n W = msAt p (modelAt c p μ y n) t n W := by
  unfold edgeMS msAt
  refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
  have hn : 0 < n := (Nat.zero_le _).trans_lt j.isLt
  obtain ⟨_, g₀, q₀, _, hg, _, _, _, _, hback⟩ := compile_sound H.compiled μ y n hn W
  have hr : (p.rows.any fun x => x.tensor == t && x.backward) = true := by
    exact List.any_eq_true.mpr ⟨r, List.mem_of_find?_eq_some H.find,
      by simpa using List.find?_some H.find⟩
  have he := hback t hr j
  rw [H.unique, gaugeAt_ok c g₀ q₀ hg] at he
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at he
  exact congrArg (· ^ 2) he.symm

/-- At x* the edge's compiled VJP has a positive deterministic mean-square limit. -/
theorem edge_point (H : Edge c p i g t r R L) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ a : ℝ, 0 < a ∧ CvI I (matsLaw (p.matrices μ)) (edgeMS c p μ g t (solved c)) a := by
  obtain ⟨hl, hn⟩ := Model.Proved.loss H.compiled hμ
  obtain ⟨a, ha, hcv⟩ := H.hom.cv H.compiled μ hl (hn _) hκ hI
  refine ⟨a, ha, CvI.congr (fun n W => ?_) hcv⟩
  have he : (modelAt c p μ (solved c) n).κ = μ.κ := by
    funext q
    simp [modelAt, Model.scaleκ, Model.rescale, gaugeGain]
  have hv : ∀ e : ℕ → ℝ, e = μ.κ →
      msAt p μ t n W = msAt p (μ.rescale e μ.η) t n W := by
    rintro k rfl
    rfl
  rw [H.vjp_ms]
  exact hv _ he

/-- **The edge's scale over the √n-gain half-space.** With probability at least `1 - δ` from some width on, for every
    `y` whose logits gain exponent exceeds x*'s by at most ½, the compiled VJP's mean square is within `[a, A]` of
    `n^(2(b_R(y)+1))`. -/
theorem edge_limit (H : Edge c p i g t r R L) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ a A : ℝ, 0 < a ∧ 0 < A ∧ ∀ᶠ n in atTop,
      matsLaw (p.matrices μ) n {W | ∃ y : ℕ → ℝ, evalR L y - evalR L (solved c) ≤ 1 / 2 ∧
        ¬ Between a A ((n : ℝ) ^ (expo R y + 1)) (edgeMS c p μ g t y n W)} ≤ δ := by
  obtain ⟨a, A, ha, hA, h⟩ :=
    uniform_lift H.compiled H.hom μ hμ hκ (B := 1) zero_le_one hδ
  refine ⟨a, A, ha, hA, ?_⟩
  filter_upwards [eventually_gt_atTop 0, h] with n hn hv
  refine (measure_mono ?_).trans hv
  rintro W ⟨y, hy, hbad⟩
  refine ⟨gaugeGain c p y n, (gaugeGain_bwdClass c p μ y).pos n, gain_le H.gain hn y hy, ?_⟩
  rw [H.factor hn y]
  rw [H.vjp_ms] at hbad
  exact hbad

/-- A row justified by a forward rule or bound. -/
def forwardReason (c : Cert) : Why → Bool
  | .rule j _ | .bound j => (c.vars[j]?).any fun v => v.1 == "F"
  | _ => false

/-- A row passing its strict check whose sources are forward and none `bwdPremise`. -/
def forwardOK (c : Cert) (a : Solver.Row × Why) : Bool :=
  forwardReason c a.2 &&
    ((checkRow c (replays c) a.1 a.2).toOption.any fun rd =>
      rd.2.1.all fun src => src.premise != bwdPremise &&
        src.site.all fun site => site.2 == .forward) &&
    (rowError c (replays c) a.1 a.2).isNone

/-- The rows justified on forward sites alone, never reading `bwdPremise`. -/
def stabilityRows (c : Cert) : List Solver.Row :=
  ((c.lp.rows.zip c.whys).filter (forwardOK c)).map Prod.fst

/-- `L ≤ L(x*) + ½`. -/
def halfCap (c : Cert) (L : Form) : Solver.Row :=
  ⟨L, Solver.eval L c.lp.at + 1 / 2⟩

/-- A Farkas dual of `L ≤ L(x*) + ½` over `stabilityRows`. -/
def capCheck (c : Cert) (L : Form) (dual : List (ℕ × ℚ)) : Bool :=
  c.whatIf.isEmpty &&
    Solver.implicationOk (stabilityRows c) Option.none (halfCap c L) dual

lemma forward_feasible (hw : c.whatIf = []) {s y : ℕ → ℝ} (hs : CappedScales c s)
    (hy : Holds c (replays c) s y) : Feasible (stabilityRows c) y := by
  intro a ha
  obtain ⟨⟨row, w⟩, hmem, he⟩ := List.mem_map.mp ha
  change row = a at he
  subst row
  have hpass := (List.mem_filter.mp hmem).2
  simp only [forwardOK, Bool.and_eq_true, Option.isNone_iff_eq_none] at hpass
  exact justified_holds hs hy hpass.2 hw

lemma capCheck_sound {dual : List (ℕ × ℚ)} (hc : capCheck c L dual = true)
    {y : ℕ → ℝ} (hy : Feasible (stabilityRows c) y) :
    evalR L y - evalR L (solved c) ≤ 1 / 2 := by
  simp only [capCheck, Bool.and_eq_true] at hc
  have hb := Solver.implicationOk_sound (stabilityRows c) Option.none (halfCap c L)
    dual hc.2 y hy (by simp)
  change evalR L y ≤ ((Solver.eval L c.lp.at + 1 / 2 : ℚ) : ℝ) at hb
  push_cast at hb
  unfold solved
  rw [Solver.evalR_cast]
  linarith

/-- `edge_limit` over every point the forward stability rows allow, given a passing `capCheck`. -/
theorem edge_stability (H : Edge c p i g t r R L) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {dual : List (ℕ × ℚ)}
    (hd : capCheck c L dual = true) {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ a A : ℝ, 0 < a ∧ 0 < A ∧ ∀ᶠ n in atTop,
      matsLaw (p.matrices μ) n {W | ∃ y : ℕ → ℝ, Feasible (stabilityRows c) y ∧
        ¬ Between a A ((n : ℝ) ^ (expo R y + 1)) (edgeMS c p μ g t y n W)} ≤ δ := by
  obtain ⟨a, A, ha, hA, h⟩ := edge_limit H μ hμ hκ hδ
  refine ⟨a, A, ha, hA, ?_⟩
  filter_upwards [h] with n hv
  refine (measure_mono ?_).trans hv
  rintro W ⟨y, hy, hbad⟩
  exact ⟨y, capCheck_sound hd hy, hbad⟩

/-- `edge_stability` at every point meeting the recipe with capped scales (a strict check, no what-if). -/
theorem edge_recipe (H : Edge c p i g t r R L) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) (hw : c.whatIf = []) {dual : List (ℕ × ℚ)}
    (hd : capCheck c L dual = true) {δ : ℝ≥0∞} (hδ : 0 < δ) :
    ∃ a A : ℝ, 0 < a ∧ 0 < A ∧ ∀ᶠ n in atTop,
      matsLaw (p.matrices μ) n {W | ∃ s y : ℕ → ℝ, CappedScales c s ∧ Holds c (replays c) s y ∧
        ¬ Between a A ((n : ℝ) ^ (expo R y + 1)) (edgeMS c p μ g t y n W)} ≤ δ := by
  obtain ⟨a, A, ha, hA, h⟩ := edge_stability H μ hμ hκ hd hδ
  refine ⟨a, A, ha, hA, ?_⟩
  filter_upwards [h] with n hv
  refine (measure_mono ?_).trans hv
  rintro W ⟨s, y, hs, hy, hbad⟩
  exact ⟨y, forward_feasible hw hs hy, hbad⟩

end TensorEngine.Core.Netsor.Width
end
