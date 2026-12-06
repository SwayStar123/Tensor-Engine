import Mathlib.Algebra.Order.Chebyshev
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

/-- A polynomial derivative bound gives a polynomially weighted mean-value bound. -/
private theorem activation_diff_bound (ha : C11W act dact) :
    ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ x y,
      |act x - act y| ≤ C * (1 + |x| + |y|) ^ p * |x - y| := by
  obtain ⟨L, p, hL⟩ := ha.2
  refine ⟨|dact 0| + |L|, by positivity, p + 1, fun x y => ?_⟩
  let R := |x| + |y|
  have hx : x ∈ Set.Icc (-R) R := by
    apply abs_le.mp
    dsimp [R]
    linarith [abs_nonneg y]
  have hy : y ∈ Set.Icc (-R) R := by
    apply abs_le.mp
    dsimp [R]
    linarith [abs_nonneg x]
  have hder (z : ℝ) (hz : z ∈ Set.Icc (-R) R) :
      ‖deriv act z‖ ≤ (|dact 0| + |L|) * (1 + R) ^ (p + 1) := by
    have hz' : |z| ≤ R := abs_le.mpr hz
    have hR : 0 ≤ R := by
      dsimp [R]
      positivity
    rw [(ha.1 z).deriv, Real.norm_eq_abs]
    have h := abs_add_le (dact z - dact 0) (dact 0)
    rw [sub_add_cancel] at h
    have hstep : |dact z - dact 0| ≤ |L| * (1 + R) ^ p * (1 + R) := by
      refine (hL z 0).trans ?_
      simp only [abs_zero, add_zero, sub_zero]
      gcongr
      · exact le_abs_self L
      · linarith
    have hpow : 1 ≤ (1 + R) ^ (p + 1) := one_le_pow₀ (by linarith)
    rw [pow_succ] at hpow ⊢
    calc
      _ ≤ |L| * (1 + R) ^ p * (1 + R) + |dact 0| := h.trans (add_le_add_left hstep _)
      _ ≤ _ := by
        rw [add_mul]
        nlinarith [mul_le_mul_of_nonneg_left hpow (abs_nonneg (dact 0))]
  simpa only [Real.norm_eq_abs, R, add_assoc] using
    (convex_Icc (-R) R).norm_image_sub_le_of_norm_deriv_le
      (fun z _ => (ha.1 z).differentiableAt) hder hy hx

/-- Jensen on the finite profile index, with a constant profile for the unit term. -/
private theorem tight_profile_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} {I : Type*} [Fintype I] (v : I → ∀ n, Ω n → Fin n → ℝ)
    (q : ℕ) (hv : ∀ j, Programs.Tight P fun n ω => (∑ i, |v j n ω i| ^ (q + 1)) / n) :
    Programs.Tight P fun n ω => (∑ i, (1 + ∑ j, |v j n ω i|) ^ (q + 1)) / n := by
  classical
  let K : ℝ := (Fintype.card (Option I) : ℝ) ^ q
  refine Programs.Tight.mono (Y' := fun n ω => K * (1 + ∑ j, (∑ i, |v j n ω i| ^ (q + 1)) / n))
    (Eventually.of_forall fun n ω => ?_) ?_
  · have h (i : Fin n) : (1 + ∑ j, |v j n ω i|) ^ (q + 1) ≤
        K * (1 + ∑ j, |v j n ω i| ^ (q + 1)) := by
      let f : Option I → ℝ := fun o => o.elim 1 (fun j => |v j n ω i|)
      have hf (j : Option I) : 0 ≤ f j := by
        cases j with
        | none => exact zero_le_one
        | some j => exact abs_nonneg _
      simpa [K, f, Fintype.sum_option] using
        (pow_sum_le_card_mul_sum_pow (s := Finset.univ) (f := f) (fun j _ => hf j) q)
    refine (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)).trans ?_
    rw [← Finset.mul_sum, mul_div_assoc, Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      add_div, Finset.sum_div]
    gcongr
    exact div_self_le_one _
  · exact ((Programs.tight_const 1).add (Programs.Tight.sum Finset.univ fun j _ => hv j)).const_mul
      (by
        dsimp [K]
        positivity)

/-- Bound a finite linear combination by the coefficient and profile absolute sums. -/
private theorem abs_profile_sum_le {I : Type*} [Fintype I] (a w : I → ℝ) :
    |∑ j, a j * w j| ≤ (∑ j, |a j|) * (1 + ∑ j, |w j|) := by
  calc
    _ ≤ ∑ j, |a j * w j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |a j| * (1 + ∑ k, |w k|) := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      have := Finset.single_le_sum (f := fun k => |w k|) (fun k _ => abs_nonneg _) (Finset.mem_univ j)
      linarith
    _ = _ := by rw [Finset.sum_mul]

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
  classical
  obtain ⟨C, hC, p, hact⟩ := activation_diff_bound ha
  let V (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + ∑ j, |v j n ω i|
  let Δ (n : ℕ) (ω : Ω n) := ∑ j, |c j n ω - d j|
  let D : ℝ := 1 + ∑ j, |d j|
  let A := C * (1 + 2 * D) ^ p
  let M (n : ℕ) (ω : Ω n) := (∑ i, (V n ω i ^ (p + 1)) ^ 2) / n
  let X (n : ℕ) (ω : Ω n) (i : Fin n) := ∑ j, c j n ω * v j n ω i
  let Y (n : ℕ) (ω : Ω n) (i : Fin n) := ∑ j, d j * v j n ω i
  have hV n ω i : 1 ≤ V n ω i := le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => abs_nonneg _)
  have hD : 0 ≤ D := by
    dsimp [D]
    positivity
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  have hM : Programs.Tight P M := by
    have he : (p + 1) * 2 - 1 + 1 = (p + 1) * 2 := by omega
    simpa only [M, ← pow_mul, he] using
      tight_profile_envelope v ((p + 1) * 2 - 1) (fun j => hv j _)
  have hΔ : Programs.CvP P Δ 0 := by
    have hj (j : I) : Programs.CvP P (fun n ω => |c j n ω - d j|) 0 := by
      have hc : Programs.CvP P (c j) (d j) := hd j
      simpa using hc.comp (fun z => |z - d j|) (by fun_prop)
    simpa [Δ] using Programs.CvP.finset_sum Finset.univ (fun j _ => hj j)
  have hY n ω i : |Y n ω i| ≤ D * V n ω i :=
    (abs_profile_sum_le d (fun j => v j n ω i)).trans
      (mul_le_mul_of_nonneg_right (by
        dsimp [D]
        linarith) (by linarith [hV n ω i]))
  have hXY n ω i : |X n ω i - Y n ω i| ≤ Δ n ω * V n ω i := by
    simpa only [X, Y, Δ, V, ← Finset.sum_sub_distrib, ← sub_mul] using
      abs_profile_sum_le (fun j => c j n ω - d j) (fun j => v j n ω i)
  have hX n ω i (h : Δ n ω ≤ 1) : |X n ω i| ≤ D * V n ω i := by
    refine (abs_profile_sum_le (fun j => c j n ω) (fun j => v j n ω i)).trans
      (mul_le_mul_of_nonneg_right ?_ (by linarith [hV n ω i]))
    have hh : (∑ j, |c j n ω|) ≤ Δ n ω + ∑ j, |d j| := by
      dsimp only [Δ]
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun j _ => by simpa using abs_add_le (c j n ω - d j) (d j)
    dsimp [D]
    linarith
  have hbound {x y U a : ℝ} (hU : 1 ≤ U) (hx : |x| ≤ D * U) (hy : |y| ≤ D * U)
      (hxy : |x - y| ≤ a * U) : |act x - act y| ≤ (A * a) * U ^ (p + 1) := by
    have hbase : 1 + |x| + |y| ≤ (1 + 2 * D) * U := by nlinarith
    calc
      _ ≤ C * (1 + |x| + |y|) ^ p * |x - y| := hact x y
      _ ≤ C * ((1 + 2 * D) * U) ^ p * (a * U) := by gcongr
      _ = _ := by
        dsimp only [A]
        rw [mul_pow, pow_succ]
        ring
  have havg (n : ℕ) (ω : Ω n) (f : Fin n → ℝ) (K : ℝ)
      (h : ∀ i, |f i| ≤ K * V n ω i ^ (p + 1)) :
      (∑ i, f i ^ 2) / n ≤ K ^ 2 * M n ω := by
    dsimp only [M]
    rw [← mul_div_assoc, Finset.mul_sum]
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    rw [← mul_pow, ← sq_abs (f i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) _
  constructor
  · refine Programs.Tight.mono (Eventually.of_forall fun n ω => ?_)
      (hM.const_mul (a := (|act 0| + A * D) ^ 2) (sq_nonneg _))
    apply havg
    intro i
    have h := hbound (hV n ω i) (hY n ω i)
      (show |(0 : ℝ)| ≤ D * V n ω i by
        rw [abs_zero]
        exact mul_nonneg hD (by linarith [hV n ω i]))
      (by simpa using hY n ω i)
    have h₀ := abs_add_le (act (Y n ω i) - act 0) (act 0)
    rw [sub_add_cancel] at h₀
    rw [add_mul]
    rw [add_comm]
    exact h₀.trans (add_le_add h
      (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hV n ω i))))
  · intro ε hε
    simp only [sub_zero]
    apply ENNReal.tendsto_nhds_zero.2
    intro δ hδ
    obtain ⟨K, hK⟩ := hM (δ / 2) (ENNReal.half_pos hδ.ne')
    let t := min 1 (Real.sqrt (ε / (2 * (1 + A ^ 2 * |K|))))
    have ht : 0 < t := by
      dsimp [t]
      positivity
    have ht1 : t ≤ 1 := min_le_left _ _
    have htK : (A * t) ^ 2 * |K| < ε := by
      have h := pow_le_pow_left₀ ht.le (min_le_right 1 (Real.sqrt (ε / (2 * (1 + A ^ 2 * |K|))))) 2
      rw [Real.sq_sqrt (by positivity)] at h
      have hmul := mul_le_mul_of_nonneg_left h (show 0 ≤ A ^ 2 * |K| by positivity)
      rw [mul_pow, mul_right_comm]
      refine hmul.trans_lt ?_
      have hden : 0 < 2 * (1 + A ^ 2 * |K|) := by positivity
      rw [← mul_div_assoc, div_lt_iff₀ hden]
      nlinarith [mul_nonneg hε.le (show 0 ≤ A ^ 2 * |K| by positivity)]
    have hsmall := (ENNReal.tendsto_nhds_zero.1 (hΔ t ht)) (δ / 2)
      (ENNReal.half_pos hδ.ne')
    filter_upwards [hK, hsmall] with n hn hm
    refine le_trans (measure_mono (t := {ω | K < M n ω} ∪ {ω | t ≤ |Δ n ω - 0|}) ?_) ?_
    · intro ω hω
      by_cases hKω : K < M n ω
      · exact Or.inl hKω
      by_cases htω : t ≤ |Δ n ω - 0|
      · exact Or.inr htω
      exfalso
      have hΔ₀ : 0 ≤ Δ n ω := Finset.sum_nonneg fun j _ => abs_nonneg _
      have ht' : Δ n ω ≤ t := by
        simpa [abs_of_nonneg hΔ₀] using (lt_of_not_ge htω).le
      have hb := havg n ω (fun i => act (X n ω i) - act (Y n ω i)) (A * Δ n ω)
        (fun i => hbound (hV n ω i) (hX n ω i (ht'.trans ht1)) (hY n ω i) (hXY n ω i))
      have hpos : 0 ≤ (∑ i, (act (X n ω i) - act (Y n ω i)) ^ 2) / n := by positivity
      have hle : (A * Δ n ω) ^ 2 * M n ω ≤ (A * t) ^ 2 * |K| := by
        gcongr
        exact (le_of_not_gt hKω).trans (le_abs_self K)
      exact (not_lt_of_ge (show ε ≤ |(∑ i, (act (X n ω i) - act (Y n ω i)) ^ 2) / n| from hω))
        (by
          rw [abs_of_nonneg hpos]
          exact hb.trans_lt (hle.trans_lt htK))
    · exact (measure_union_le _ _).trans ((add_le_add hn hm).trans (ENNReal.add_halves δ).le)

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

/-- The clamped step has measurable coordinates, even without regularity of the loss. -/
private theorem measurable_ungatedH (ha : Continuous act) (hd : Continuous dact)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (n : ℕ) (i : Fin n) :
    Measurable (fun θ : MoeW N n => ungatedH act dact η dl xs S b n θ i) := by
  simp only [ungatedH, moeH, moeH1, moeSgdStep, moeBatchGrad, moeGrad, moeDeltaH, moeDelta2,
    moeH2, moeGate, moeDLogit, wU, wQ, wW, wW2, wv, Ops.linear_apply, Ops.linearT_apply,
    zero_div, zero_mul]
  fun_prop

/-- Chebyshev on a single held-out Gaussian row. -/
private theorem gaussian_row_read_tail {n : ℕ} (a : Fin n → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Programs.stdPi n {q | ε ≤ |(∑ i, q i * a i) / n|} ≤
      ENNReal.ofReal (((∑ i, a i ^ 2) / n) / ε ^ 2 / n) := by
  let v := ((1 / (n : ℝ)) ^ 2 * ∑ i, a i ^ 2).toNNReal
  have hm := Limits.map_row_gaussian (1 / (n : ℝ)) a
  change (Programs.stdPi n).map _ = gaussianReal 0 v at hm
  let E : Set ℝ := {x | ε ≤ |x|}
  have hE : MeasurableSet E := measurableSet_le measurable_const (by fun_prop)
  have hc := meas_ge_le_variance_div_sq (μ := gaussianReal 0 v) (memLp_id_gaussianReal 2) hε
  rw [variance_id_gaussianReal] at hc
  change gaussianReal 0 v {x | ε ≤ |x - ∫ y, y ∂gaussianReal 0 v|} ≤ _ at hc
  rw [integral_id_gaussianReal] at hc
  simp only [sub_zero] at hc
  rw [← hm, Measure.map_apply (by fun_prop) hE] at hc
  have hv : (v : ℝ) / ε ^ 2 = ((∑ i, a i ^ 2) / n) / ε ^ 2 / n := by
    dsimp only [v]
    rw [Real.coe_toNNReal _ (by positivity)]
    ring
  simpa only [E, Set.preimage_ofPred_eq, mul_one_div, hv] using hc

/-- P420 sol §2, held-out Gaussian row (S; P423: exclude Q on every token).
Given the proxy stream, the proxy read has variance ms(h)/n. Tightness suffices at coarse
scale; no positivity or deterministic trained Gram limit is needed. -/
theorem proxy_read_zero (hs : C11W act dact) (hd : C11W dact ddact) (S : Fin B → Finset (Fin N))
    (b : Fin B) (e : Fin N) (hb : Programs.Tight (EarlyLaw N) (fun n θ =>
      (∑ i, (ungatedH act dact η dl xs S b n θ i)^2) / n)) :
    InProbTo (EarlyLaw N) (proxyRead act dact η dl xs S b e) 0 := by
  classical
  have ha : Continuous act := continuous_iff_continuousAt.2 fun z => (hs.1 z).continuousAt
  have hd' : Continuous dact := continuous_iff_continuousAt.2 fun z => (hd.1 z).continuousAt
  intro ε hε
  simp only [sub_zero]
  apply ENNReal.tendsto_nhds_zero.2
  intro δ hδ
  obtain ⟨K, hK⟩ := hb (δ / 2) (ENNReal.half_pos hδ.ne')
  have ht : Tendsto (fun n : ℕ => ENNReal.ofReal ((|K| / ε ^ 2) / n)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat (|K| / ε ^ 2))
  filter_upwards [hK, ENNReal.tendsto_nhds_zero.1 ht (δ / 2) (ENNReal.half_pos hδ.ne')] with n hn ht'
  let μU := Limits.weightLaw n 2
  let μQ := Limits.weightLaw N n
  let μR := (Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod
    ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod (Programs.stdPi n))
  let μ := μU.prod μR
  let perm := fun θ : MoeW N n => ((θ.1, θ.2.2), θ.2.1)
  have hm : Measurable perm := by fun_prop
  have : IsProbabilityMeasure μU := by
    dsimp [μU, Limits.weightLaw]
    infer_instance
  have : IsProbabilityMeasure μQ := by
    dsimp [μQ, Limits.weightLaw]
    infer_instance
  have : IsProbabilityMeasure μR := by
    dsimp [μR, Limits.weightLaw, Programs.stdPi]
    infer_instance
  have hmap : (moeLaw N n).map perm = μ.prod μQ := by
    change (μU.prod (μQ.prod μR)).map perm = (μU.prod μR).prod μQ
    apply Measure.ext_prod₃_iff'.2
    intro s t u hs' ht'' hu
    rw [Measure.map_apply hm ((hs'.prod ht'').prod hu)]
    have he : perm ⁻¹' ((s ×ˢ t) ×ˢ u) = s ×ˢ (u ×ˢ t) := by
      ext θ
      simp only [perm, Set.mem_preimage, Set.mem_prod]
      tauto
    rw [he]
    simp only [Measure.prod_prod]
    ac_rfl
  let h := fun (z : (Fin n → Fin 2 → ℝ) × _) => ungatedH act dact η dl xs S b n (z.1, 0, z.2)
  have hh (i : Fin n) : Measurable fun z => h z i :=
    (measurable_ungatedH ha hd' S b n i).comp (by fun_prop)
  let ms := fun z => (∑ i, h z i ^ 2) / n
  have hms : Measurable ms := by
    dsimp [ms]
    fun_prop
  -- Truncate by feature energy so the Gaussian tail bound is uniform on the fibers.
  let a := fun z i => if ms z ≤ |K| then h z i else 0
  have ham (i : Fin n) : Measurable fun z => a z i :=
    Measurable.ite (measurableSet_le hms measurable_const) (hh i) measurable_const
  have haK z : (∑ i, a z i ^ 2) / n ≤ |K| := by
    by_cases hz : ms z ≤ |K|
    · simpa only [a, ite_eq_left hz, ms] using hz
    · simp [a, hz]
  let E := {z : _ × (Fin N → Fin n → ℝ) | ε ≤ |(∑ i, z.2 e i * a z.1 i) / n|}
  have hE : MeasurableSet E := measurableSet_le measurable_const (by fun_prop)
  have htail : (μ.prod μQ) E ≤ ENNReal.ofReal ((|K| / ε ^ 2) / n) := by
    rw [Measure.prod_apply hE]
    calc
      _ ≤ (∫⁻ _, ENNReal.ofReal ((|K| / ε ^ 2) / n) ∂μ) := by
        apply lintegral_mono
        intro z
        have hrow := (measurePreserving_eval (fun _ : Fin N => Programs.stdPi n) e).map_eq
        change μQ.map (Function.eval e) = Programs.stdPi n at hrow
        let F := {q : Fin n → ℝ | ε ≤ |(∑ i, q i * a z i) / n|}
        have hF : MeasurableSet F := measurableSet_le measurable_const (by fun_prop)
        change μQ ((Function.eval e) ⁻¹' F) ≤ _
        rw [← Measure.map_apply (measurable_pi_apply e) hF, hrow]
        exact (gaussian_row_read_tail (a z) ε hε).trans
          (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
            (div_le_div_of_nonneg_right (haK z) (sq_nonneg _)) (Nat.cast_nonneg n)))
      _ = _ := by simp [μ]
  refine (measure_mono (t := {θ | K < ms (perm θ).1} ∪ perm ⁻¹' E) ?_).trans ?_
  · intro θ hθ
    by_cases hg : K < ms (perm θ).1
    · exact Or.inl hg
    · right
      have hg' := (le_of_not_gt hg).trans (le_abs_self K)
      simpa only [E, Set.mem_preimage, Set.mem_ofPred_eq, a, ite_eq_left hg', perm, h,
        proxyRead, ungatedH, wQ, wU, wW, wW2, wv] using hθ
  · have hhK : (moeLaw N n) {θ | K < ms (perm θ).1} ≤ δ / 2 := hn
    have hp : (moeLaw N n) (perm ⁻¹' E) ≤ δ / 2 := by
      rw [← Measure.map_apply hm hE, hmap]
      exact htail.trans ht'
    exact (measure_union_le _ _).trans ((add_le_add hhK hp).trans (ENNReal.add_halves δ).le)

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
