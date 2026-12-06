import TensorEngine.Proofs.TopKLimit.FreshReadoutClt
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Stability.Tail

/-! Identification of the first two coarse keys. No conditioning on reaching a prefix: the
selected sets below are arbitrary *deterministic* sets, and can even be empty. We only compare
logits at order one; the comparison at time 1 need not be correct on the CLT scale. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.B6

variable {T B N : ℕ}

private abbrev EIdx (T B N : ℕ) := Hist (T+1) B N × Fin (T+1) × Fin B × Fin N
private abbrev EarlyLaw (N : ℕ) := fun n => moeLaw N n
private abbrev key (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (b : Fin B) (e : Fin N)
    (n : ℕ) (θ : MoeW N n) := moeLogit act (1 / (n : ℝ)) θ (xs b) e

/-- Init member readout before gating (the scalar called r_e in moeDLogit). -/
def memberRead (act : ℝ → ℝ) (x : Fin 2 → ℝ) {n : ℕ} (θ : MoeW N n) (e : Fin N) :=
  (∑ i, wv θ i * moeU act θ x e i) / n

/-- Stream preactivation update profile with gate, loss derivative, data and dact(h1)
factored out. Both transposes use the corresponding *forward* matrix. -/
def expertBack (act dact : ℝ → ℝ) (x : Fin 2 → ℝ) {n : ℕ} (θ : MoeW N n) (e : Fin N) :=
  Ops.linearT (1 / Real.sqrt n) (wW θ e) fun j =>
    Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) j * dact (moeH2 act θ x e j)

/-- Initialization bounds sufficient for one-step comparison: these are ungated profiles, so
the bounds do not assert moments of reciprocals of random gate denominators. -/
structure InitBounds (act dact : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (N : ℕ) : Prop where
  pre (p : ℕ) (b : Fin B) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |moeH1 θ (xs b) i| ^ p) / n
  rowQ (p : ℕ) (e : Fin N) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |wQ θ e i| ^ p) / n
  back (p : ℕ) (b : Fin B) (e : Fin N) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |expertBack act dact (xs b) θ e i| ^ p) / n
  member (b : Fin B) (e : Fin N) : InProbTo (EarlyLaw N)
    (fun _ θ => memberRead act (xs b) θ e) 0
  router (b : Fin B) (e : Fin N) : InProbTo (EarlyLaw N) (key act xs b e) 0

/-- P420 astra §2, step-0 LLN (M; no referee repair). The moment-free NETSOR master theorem
bounds every fixed moment of the two-transpose profile; for the two scalar reads condition on
all features except the fresh v or Q, using Limits.map_row_gaussian. -/
theorem init_bounds {act dact ddact : ℝ → ℝ} (ha : C11W act dact) (hd : C11W dact ddact)
    (xs : Fin B → Fin 2 → ℝ) : InitBounds act dact xs N := by
  sorry

variable {act dact ddact φ dφ ddφ : ℝ → ℝ} {η : ℝ}
  {dl ddl : Fin B → ℝ → ℝ} {xs : Fin B → Fin 2 → ℝ}

/-- Coefficients in the two terms of the stream backward pass (at n cR = 1). -/
def FirstCoeffs (act φ dφ : ℝ → ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) : Prop :=
  ∀ b e,
    InProbTo (EarlyLaw N) (fun n θ =>
      dl b (moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b)) *
        moeDLogit act φ dφ (1 / (n : ℝ)) (S b) θ (xs b) e) 0 ∧
    InProbTo (EarlyLaw N) (fun n θ =>
      dl b (moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b)) *
        moeGate act φ (1 / (n : ℝ)) (S b) θ (xs b) e)
      (if e ∈ S b then dl b 0 / (S b).card else 0)

/-- P420 astra §2, freeze the step-0 coefficients (S; P422 scalar localization).
Every r and logit vanishes; on a nonempty set D → |S|φ(0) > 0. Off S both terms are zero. -/
theorem coeffs_at_zero (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (h : InitBounds act dact xs N) (S : Fin B → Finset (Fin N)) : FirstCoeffs act φ dφ dl xs S := by
  sorry

/-- The gate-independent comparison stream: throw out Q, take score identically 1 and
score derivative zero, and clamp the loss derivative at f=0 before making the first step. -/
def ungatedH (act dact : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (n : ℕ) (θ : MoeW N n) :=
  let θ₀ : MoeW N n := (wU θ, 0, wW θ, wW2 θ, wv θ)
  moeH act (moeSgdStep act dact (fun _ => 1) (fun _ => 0) (1 / (n : ℝ))
    η (fun c _ => dl c 0) xs S θ₀) (xs b)

def proxyRead (act dact : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (e : Fin N) (n : ℕ) (θ : MoeW N n) :=
  (∑ i, wQ θ e i * ungatedH act dact η dl xs S b n θ i) / n

/-- The gate and loss derivative factor out of both expert transposes. -/
private theorem expertBack_scaled {n : ℕ} (c : ℝ) (θ : MoeW N n) (S : Finset (Fin N))
    (x : Fin 2 → ℝ) (χ : ℝ) (e : Fin N) (i : Fin n) :
    Ops.linearT (1 / Real.sqrt n) (wW θ e) (moeDelta2 act dact φ c S θ x χ e) i =
      (χ * moeGate act φ c S θ x e) * expertBack act dact x θ e i := by
  have hδ : moeDelta2 act dact φ c S θ x χ e = fun j =>
      (χ * moeGate act φ c S θ x e) *
        (Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) j * dact (moeH2 act θ x e j)) := by
    funext j
    rw [moeDelta2, Ops.linearT_smul, mul_assoc]
  rw [hδ, Ops.linearT_smul, expertBack]

/-- P420 astra §2, unroll the first batch step (S; SGD only).
The expert profile carries χg and the router profile χD. The factor n in the step
cancels the readout scale; θ, including the matrices in expertBack, is pre-update. -/
theorem first_profiles {n : ℕ} (hn : 0 < n) (θ : MoeW N n) (S : Fin B → Finset (Fin N))
    (x : Fin 2 → ℝ) :
    let c := 1 / (n : ℝ)
    let θ' := moeSgdStep act dact φ dφ c η dl xs S θ
    let χ := fun b => dl b (moeOut act φ c (S b) θ (xs b))
    let α := fun b e => χ b * moeDLogit act φ dφ c (S b) θ (xs b) e
    let β := fun b e => χ b * moeGate act φ c (S b) θ (xs b) e
    (∀ i, moeH1 θ' x i = moeH1 θ x i - η * ∑ b,
        ((∑ l, xs b l * x l) * dact (moeH1 θ (xs b) i) *
         ∑ e, (α b e * wQ θ e i + β b e * expertBack act dact (xs b) θ e i))) ∧
    (∀ e i, wQ θ' e i = wQ θ e i - η * ∑ b, α b e * moeH act θ (xs b) i) := by
  intro c θ' χ α β
  have hnR : (n : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hn)
  have hc : (n : ℝ) * c = 1 := by
    dsimp [c]
    rw [one_div, mul_inv_cancel₀ hnR]
  let profile (b : Fin B) (i : Fin n) :=
    ∑ e, (α b e * wQ θ e i + β b e * expertBack act dact (xs b) θ e i)
  have hδ (b : Fin B) (i : Fin n) :
      moeDeltaH act dact φ dφ c (S b) θ (xs b) (χ b) i = profile b i := by
    simp only [moeDeltaH, hc, one_mul, expertBack_scaled, profile, α, β]
  have hU (i : Fin n) (l : Fin 2) :
      wU θ' i l = wU θ i l - η * ∑ b,
        profile b i * dact (moeH1 θ (xs b) i) * xs b l := by
    change wU θ i l - η * n * (∑ b,
      moeDeltaH act dact φ dφ c (S b) θ (xs b) (χ b) i *
        dact (moeH1 θ (xs b) i) * xs b l / n) = _
    rw [mul_assoc, Finset.mul_sum]
    apply congrArg (fun z : ℝ => wU θ i l - η * z)
    apply Finset.sum_congr rfl
    intro b _
    rw [hδ, ← mul_div_assoc, mul_comm (n : ℝ), mul_div_cancel_right₀ _ hnR]
  constructor
  · intro i
    change moeH1 θ' x i = moeH1 θ x i - η * ∑ b,
      (∑ l, xs b l * x l) * dact (moeH1 θ (xs b) i) * profile b i
    simp only [moeH1, Ops.linear_apply, mul_one, hU, sub_mul, Finset.sum_sub_distrib]
    apply congrArg (fun z : ℝ => (∑ l, wU θ i l * x l) - z)
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro b _
    apply Finset.sum_congr rfl
    intro l _
    ring
  · intro e i
    change wQ θ e i - η * n * (∑ b, α b e * c * moeH act θ (xs b) i) = _
    rw [mul_assoc, Finset.mul_sum]
    apply congrArg (fun z : ℝ => wQ θ e i - η * z)
    apply Finset.sum_congr rfl
    intro b _
    rw [← mul_assoc, mul_left_comm (n : ℝ), hc, mul_one]

/-- P420 astra §2, coarse scalar restoration (M; P422 scalar localization).
In a finite linear combination of profiles with tight empirical moments, one can freeze the
scalar coefficients before applying the activation in mean square. No independence is assumed. -/
theorem mixture_stability {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (P : ∀ n, Measure (Ω n))
    {I : Type*} [Fintype I] (v : I → ∀ n, Ω n → Fin n → ℝ) (c : I → ∀ n, Ω n → ℝ) (d : I → ℝ)
    (hd : ∀ j, InProbTo P (c j) (d j))
    (hv : ∀ j (q : ℕ), Programs.Tight P fun n ω => (∑ i, |v j n ω i|^q) / n)
    (ha : C11W act dact) :
    let y := fun n (ω : Ω n) i => act (∑ j, d j * v j n ω i)
    Programs.Tight P (fun n ω => (∑ i, (y n ω i)^2) / n) ∧
    InProbTo P (fun n ω => (∑ i, (act (∑ j, c j n ω * v j n ω i) - y n ω i)^2) / n) 0 := by
  sorry

/-- P420 astra §2, first SGD step (M; P422: restore on the same matrices). Use first_profiles for
both trajectories, at the same θ except for Q. Use mixture_stability on the
two preactivations and Cauchy–Schwarz on the first Q update (oₚ(1) in normalized row norm). -/
theorem first_read_comparison (hs : MoeSmooth act dact ddact φ dφ ddφ)
    (h : InitBounds act dact xs N) (S : Fin B → Finset (Fin N)) (hc : FirstCoeffs act φ dφ dl xs S)
    (b : Fin B) (e : Fin N) :
    Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, (ungatedH act dact η dl xs S b n θ i)^2) / n) ∧
    InProbClose (EarlyLaw N) (fun n θ => key act xs b e n
      (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S θ)) (proxyRead act dact η dl xs S b e) := by
  sorry

/-- P420 sol §2, held-out Gaussian row (S; P423: exclude Q on every token).
Given the proxy stream, the proxy read has variance ms(h)/n. Tightness suffices at coarse
scale; no positivity or deterministic trained Gram limit is needed. -/
theorem proxy_read_zero (hs : C11W act dact) (hd : C11W dact ddact) (S : Fin B → Finset (Fin N))
    (b : Fin B) (e : Fin N) (hb : Programs.Tight (EarlyLaw N) (fun n θ =>
      (∑ i, (ungatedH act dact η dl xs S b n θ i)^2) / n)) :
    InProbTo (EarlyLaw N) (proxyRead act dact η dl xs S b e) 0 := by
  sorry

variable {a : Hist (T+1) B N → Fin (T+1) → Fin B → Fin N → ℝ}
variable {R : EIdx T B N → EIdx T B N → ℝ}

section Identification

local instance (n : ℕ) : IsProbabilityMeasure (EarlyLaw N n) := by
  unfold EarlyLaw moeLaw Limits.weightLaw Programs.stdPi
  infer_instance

local instance : IsProbabilityMeasure (gaussLaw R) := by
  unfold gaussLaw
  infer_instance

/-- Translate bounded continuous tests to Mathlib’s weak convergence. -/
private lemma inLawTo_distribution {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {E : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {X : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν]
    (h : InLawTo P X ν) : TendstoInDistribution X atTop id P ν :=
  (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ h.1 aemeasurable_id).2
    (fun g => h.2 g g.continuous ⟨‖g‖, fun x => (Real.norm_eq_abs _).symm.trans_le (g.norm_coe_le_norm x)⟩)

/-- P420 sol §1, coarse identification (S; no repair). Project InLawTo to one key; tightness
at √n scale forces its unscaled center, as in CLT.cvpDist_of_sqrt_tendstoInDistribution. -/
theorem coarse_from_fine (hc : MoeGaussianCLT act dact φ dφ η dl xs a R) (i : EIdx T B N) :
    InProbTo (EarlyLaw N) (fun _ θ => frozenLogit act dact φ dφ η dl xs θ i)
      (a i.1 i.2.1 i.2.2.1 i.2.2.2) := by
  let c := a i.1 i.2.1 i.2.2.1 i.2.2.2
  let F := fluctField act dact φ dφ η dl xs a
  have hd := (inLawTo_distribution hc).continuous_comp (continuous_apply i)
  -- The CLT supplies a.e. measurability, so use a measurable version before rescaling.
  let Y n := (hd.forall_aemeasurable n).mk (fun θ => F n θ i)
  let U (n : ℕ) (θ : MoeW N n) := Y n θ / Real.sqrt n + c
  have hUm (n : ℕ) : Measurable (U n) :=
    ((hd.forall_aemeasurable n).measurable_mk.div_const _).add_const _
  have hY (n : ℕ) : (fun θ => F n θ i) =ᵐ[EarlyLaw N n] Y n :=
    (hd.forall_aemeasurable n).ae_eq_mk
  have hU : TendstoInDistribution (fun (n : ℕ) θ => Real.sqrt n • (U n θ - c))
      atTop (fun x => x i) (EarlyLaw N) (gaussLaw R) := by
    refine hd.congr (fun n => ?_) EventuallyEq.rfl
    by_cases hn : n = 0
    · subst n
      exact Eventually.of_forall fun θ => by simp [fluctField]
    · have hs : Real.sqrt (n : ℝ) ≠ 0 := by positivity
      filter_upwards [hY n] with θ hθ
      change F n θ i = Real.sqrt n * (U n θ - c)
      rw [hθ]
      simp [U, hs, mul_div_cancel₀]
  apply Programs.CvP.congr_ae (X := U)
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hs : Real.sqrt (n : ℝ) ≠ 0 := by positivity
    filter_upwards [hY n] with θ hθ
    simp [U, ← hθ, F, fluctField, c, hs]
  · exact CLT.cvp_iff_cvpDist.mpr (CLT.cvpDist_of_sqrt_tendstoInDistribution hUm hU)

/-- P420 sol §2, held-out readout at initialization (M; no repair). Take the iid-row LLN
for the stream Gram and project fresh_readout_clt_identity_holds at two distinct members;
the variance is twice the stream diagonal, including the singular zero-diagonal case. -/
theorem init_diff_law (ha : C11W act dact) (b : Fin B) (e f : Fin N) (hef : e ≠ f) :
    InLawTo (EarlyLaw N) (fun n θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ))
      (gaussianReal 0 (2 * streamKer act xs b b).toNNReal) := by
  sorry

/-- Subtracting two Gaussian rows gives the Gaussian law of their difference. -/
private lemma gaussLaw_map_contrast (i j : EIdx T B N) :
    (gaussLaw R).map (fun x => x i - x j) = gaussianReal 0 (contrastVar R i j).toNNReal := by
  unfold gaussLaw
  rw [Measure.map_map (by fun_prop) (by fun_prop)]
  have he : (fun x => x i - x j) ∘ (fun (ξ : EIdx T B N → ℝ) k => ∑ l, R k l * ξ l) =
      fun ξ => ∑ l, ξ l * (R i l - R j l) := by
    funext ξ
    simp only [Function.comp_apply, mul_sub, ← Finset.sum_sub_distrib, mul_comm]
  rw [he]
  exact Programs.Stab.map_sum_gaussian (fun l => R i l - R j l)

/-- P420 astra §4, equality of Gaussian contrast laws (S; no repair). For zero init centers
project the joint law onto e−f. Uniqueness and map_row_gaussian identify variance without
invoking uniform integrability or using gaussian_contrast_null backwards. -/
theorem identify_init_contrast (hc : MoeGaussianCLT act dact φ dφ η dl xs a R)
    (hz : ∀ A b e, a A 0 b e = 0) (A : Hist (T+1) B N) (b : Fin B) (e f : Fin N) (v : ℝ)
    (hv : 0 ≤ v) (hdiff : InLawTo (EarlyLaw N)
      (fun n θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ))
      (gaussianReal 0 v.toNNReal)) :
    contrastVar R (A,0,b,e) (A,0,b,f) = v := by
  let i : EIdx T B N := (A, 0, b, e)
  let j : EIdx T B N := (A, 0, b, f)
  let C : (EIdx T B N → ℝ) → ℝ := fun x => x i - x j
  have hC : Continuous C := (continuous_apply i).sub (continuous_apply j)
  have hproj := (inLawTo_distribution hc).continuous_comp hC
  have hinit (n : ℕ) :
      C ∘ fluctField act dact φ dφ η dl xs a n =
        fun θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ) := by
    funext θ
    simp [C, i, j, fluctField, frozenLogit, moeSgdFrozen, hz, key, mul_sub]
  simp only [hinit] at hproj
  have he := tendstoInDistribution_unique _ hproj (inLawTo_distribution hdiff)
  rw [Measure.map_id, show C ∘ id = C from rfl, gaussLaw_map_contrast i j] at he
  have hvar := congrArg NNReal.toReal (gaussianReal_ext_iff.mp he).2
  rwa [Real.coe_toNNReal _ (by
    unfold contrastVar
    positivity), Real.coe_toNNReal _ hv] at hvar

end Identification

/-- P420 astra §2/§4, identify B6's side conditions (S; no rank or reachability repair
is needed here). Use uniqueness in probability twice and read off the variance from the
projected Gaussian law, not from limits of unbounded second-moment tests. -/
theorem early_identification (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (hc : MoeGaussianCLT act dact φ dφ η dl xs a R) :
    (∀ A b e, a A 0 b e = 0) ∧ (∀ (h : 1 < T+1) A b e, a A ⟨1,h⟩ b e = 0) ∧
      ∀ A b e f, e ≠ f → contrastVar R (A,0,b,e) (A,0,b,f) = 2 * streamKer act xs b b := by

  letI (n : ℕ) : IsProbabilityMeasure (EarlyLaw N n) := by
    unfold EarlyLaw moeLaw Limits.weightLaw Programs.stdPi
    infer_instance
  have hb := init_bounds (N := N) hs.act_c11 hs.dact_c11 xs
  have hz : ∀ A b e, a A 0 b e = 0 := by
    intro A b e
    apply Programs.CvP.unique (coarse_from_fine hc (A,0,b,e))
    simpa [Programs.CvP, InProbTo, frozenLogit, moeSgdFrozen, key] using hb.router b e
  refine ⟨hz, ?_, ?_⟩
  · intro ht A b e
    let S := A 0
    obtain ⟨hB, hclose⟩ := first_read_comparison (η := η) hs hb S (coeffs_at_zero hs hl hb S) b e
    have hz' := proxy_read_zero hs.act_c11 hs.dact_c11 S b e hB
    let X := fun n θ => key act xs b e n (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S θ)
    let Y := proxyRead act dact η dl xs S b e
    have hdiff : Programs.CvP (EarlyLaw N) (fun n θ => X n θ - Y n θ) 0 := by
      simpa only [Programs.CvP, InProbClose, sub_zero, X, Y] using hclose
    have hzero : Programs.CvP (EarlyLaw N) X 0 := by
      simpa only [sub_add_cancel, add_zero, Y] using Programs.CvP.add hdiff hz'
    apply Programs.CvP.unique (coarse_from_fine hc (A,⟨1,ht⟩,b,e))
    simpa [frozenLogit, moeSgdFrozen, X, key, S] using hzero
  · intro A b e f hef
    have hv : 0 ≤ 2 * streamKer act xs b b := by
      unfold streamKer
      exact mul_nonneg zero_le_two (integral_nonneg fun _ => mul_self_nonneg _)
    exact identify_init_contrast hc hz A b e f _ hv (init_diff_law hs.act_c11 b e f hef)

end TensorEngine.TopKLimit.B6
