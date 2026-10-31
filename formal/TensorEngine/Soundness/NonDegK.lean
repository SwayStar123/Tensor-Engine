/- Nondegeneracy at init for every depth (`nonDeg_all`): exactly, at every width n ≥ 1 and every p, each hidden
   pre-activation misses every null set a.s. (a Gaussian block acting on a nonzero vector), so φ, φ', ℓ'(f₀) and,
   through a forward tangent pass dual to backprop, ∂f/∂h_l are nonzero a.s. -/
import TensorEngine.Soundness.K1Init
import TensorEngine.Soundness.Split

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

variable {k d n : ℕ}

/-- A scalar that is a dot product of a Gaussian block with a vector fixed by the rest of the draw misses every
    null set, up to the event that the vector vanishes. -/
lemma split_null {X ι : Type*} [MeasurableSpace X] [Fintype ι] {μX : Measure X} [IsProbabilityMeasure μX]
    (e : (Par k d n → ℝ) ≃ᵐ X × (ι → ℝ)) (he : MeasurePreserving e (law k d n) (μX.prod (stdG ι)))
    (a : X → ι → ℝ) (ha : Measurable a) (T : (Par k d n → ℝ) → ℝ)
    (hT : ∀ z, T z = ∑ x, a (e z).1 x * (e z).2 x) {N : Set ℝ} (hN : volume N = 0) :
    law k d n {z | T z ∈ N} ≤ law k d n {z | ∑ x, a (e z).1 x ^ 2 = 0} := by
  have h1 : {z | T z ∈ N} = e ⁻¹' {w | ∑ x, a w.1 x * w.2 x ∈ N} := by
    ext z
    simp [hT]
  rw [h1, he.measure_preimage_equiv]
  exact (dot_null μX a ha hN).trans_eq (he.measure_preimage_equiv {w | ∑ x, a w.1 x ^ 2 = 0}).symm

section Forward

variable (S : Setup k d) (p : Coord k → ℝ)

private lemma scale_pos (hS : Hyp S) (hn : 0 < n) (l : Fin (k + 1)) (κ : Kind) :
    0 < S.c (l, κ) * (n : ℝ) ^ p (l, κ) :=
  mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)

private lemma eq_zero_of_phi (hS : Hyp S) {y : ℝ} (h : S.φ y = 0) : y = 0 :=
  hS.mono.injective (h.trans hS.odd.map_zero.symm)

/-- The first pre-activations miss every null set a.s. -/
private lemma hInit_zero_null (hS : Hyp S) (hn : 0 < n) (i : Fin n) {N : Set ℝ} (hN : volume N = 0) :
    law k d n {z | S.hInit p z 0 i ∈ N} = 0 := by
  obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
  set s := S.c (0, .sigma) * (n : ℝ) ^ p (0, .sigma) with hs
  have hs0 := (scale_pos S p hS hn 0 .sigma).ne'
  set coef : Par k d n → ℝ :=
    Sum.elim (fun q : Fin n × Fin d => if q.1 = i then s * S.x q.2 else 0) fun _ => 0 with hcoef
  have hc : coef ≠ 0 := fun h => by
    have := congrFun h (.inl (i, a))
    simp [hcoef] at this
    exact ha (this.resolve_left hs0)
  have hz : ∀ z : Par k d n → ℝ, S.hInit p z 0 i = ∑ e, z e * coef e := by
    intro z
    simp [Setup.hInit, Setup.pre, Setup.init, hcoef, hs, layer, Fintype.sum_sum_type, Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun j _ => by ring
  have := stdG_lin_null hc hN
  simp only [hz]
  exact this

private lemma measurable_hidAsm (m : Fin (k - 1)) :
    Measurable fun r : HidRest k d n m → ℝ => hidAsm m r 0 :=
  (hidSplit m).symm.measurable.comp (measurable_id.prodMk measurable_const)

/-- The next pre-activation, given the draw outside its weight, is a Gaussian dot product with φ(h_m). -/
private lemma hInit_succ_le (hS : Hyp S) (hn : 0 < n) (m : Fin (k - 1)) (i : Fin n) {N : Set ℝ} (hN : volume N = 0) :
    law k d n {z | S.hInit p z (m + 1) i ∈ N} ≤ law k d n {z | ∑ j, S.φ (S.hInit p z m j) ^ 2 = 0} := by
  set s := S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) with hs
  set a : (HidRest k d n m → ℝ) → Fin n × Fin n → ℝ :=
    fun r x => if x.1 = i then s * hidIn m S p r x.2 else 0 with ha_def
  have hin : ∀ z : Par k d n → ℝ, ∀ j, hidIn m S p (hidSplit m z).1 j = S.φ (S.hInit p z m j) := by
    intro z j
    have := congrFun (hInit_hidAsm_le m S p (hidSplit m z).1 (hidSplit m z).2 0 (j := m) le_rfl) j
    rw [hidAsm_hidSplit] at this
    simp only [hidIn, this]
  have ha : Measurable a := by
    refine measurable_pi_iff.2 fun x => ?_
    by_cases hx : x.1 = i
    · simp only [ha_def, hx, ite_true]
      exact measurable_const.mul (hS.smooth.continuous.measurable.comp
        ((measurable_hInit S hS.smooth.continuous p m x.2).comp (measurable_hidAsm m)))
    · simp [ha_def, hx]
  refine (split_null (hidSplit m) (mp_hidSplit m n) a ha (fun z => S.hInit p z (m + 1) i) (fun z => ?_) hN).trans
    (measure_mono fun z hz => ?_)
  · have h := hInit_hidAsm_succ m S p (hidSplit m z).1 (hidSplit m z).2 i
    rw [hidAsm_hidSplit] at h
    simp only [h, hidG, ha_def, Fintype.sum_prod_type, hidSplit_apply]
    simp [Finset.mul_sum, hs]
    exact Finset.sum_congr rfl fun j _ => by ring
  · have hs0 := (scale_pos S p hS hn (hidL m) .sigma).ne'
    have h : ∑ x, a (hidSplit m z).1 x ^ 2 = s ^ 2 * ∑ j, S.φ (S.hInit p z m j) ^ 2 := by
      simp only [ha_def, Fintype.sum_prod_type, hin]
      simp [mul_pow, Finset.mul_sum]
    exact (mul_eq_zero.1 (h ▸ (hz : ∑ x, a (hidSplit m z).1 x ^ 2 = 0))).resolve_left (pow_ne_zero 2 hs0)

private lemma outAsm_splitOut (z : Par k d n → ℝ) :
    outAsm (splitOut k d n z).1 (splitOut k d n z).2 = z :=
  (splitOut k d n).symm_apply_apply z

private lemma measurable_outAsm : Measurable fun r : Rest k d n → ℝ => outAsm r 0 :=
  (splitOut k d n).symm.measurable.comp (measurable_id.prodMk measurable_const)

/-- Every init pre-activation is read off the draw before the readout. -/
private lemma hInit_split (z : Par k d n → ℝ) (j : ℕ) :
    S.hInit p z j = S.hInit p (outAsm (splitOut k d n z).1 0) j := by
  conv_lhs => rw [← outAsm_splitOut z]
  exact hInit_outAsm S p _ _ _ j

/-- The init output, given the rest, is a Gaussian dot product with φ(h_{k-1}). -/
private lemma f0_le (hS : Hyp S) (hn : 0 < n) {N : Set ℝ} (hN : volume N = 0) :
    law k d n {z | S.f0 p z ∈ N} ≤ law k d n {z | ∑ j, S.φ (S.hInit p z (k - 1) j) ^ 2 = 0} := by
  set s := S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma)
  set a : (Rest k d n → ℝ) → Fin n → ℝ := fun r j => s * S.φ (S.hInit p (outAsm r 0) (k - 1) j) with ha_def
  have ha : Measurable a := measurable_pi_iff.2 fun j => measurable_const.mul
    (hS.smooth.continuous.measurable.comp ((measurable_hInit S hS.smooth.continuous p _ j).comp measurable_outAsm))
  refine (split_null (splitOut k d n) (mp_splitOut n) a ha (S.f0 p) (fun z => ?_) hN).trans
    (measure_mono fun z hz => ?_)
  · conv_lhs => rw [← outAsm_splitOut z]
    rw [f0_outAsm, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by
      simp only [ha_def]
      ring
  · have hs0 := (scale_pos S p hS hn (Fin.last k) .sigma).ne'
    have h : ∑ j, a (splitOut k d n z).1 j ^ 2 = s ^ 2 * ∑ j, S.φ (S.hInit p z (k - 1) j) ^ 2 := by
      simp only [ha_def, mul_pow, ← Finset.mul_sum, hInit_split S p z]
    exact (mul_eq_zero.1 (h ▸ (hz : ∑ j, a (splitOut k d n z).1 j ^ 2 = 0))).resolve_left (pow_ne_zero 2 hs0)

/-- Given the null-set property of level j, the activations there do not all vanish, a.s. -/
private lemma phi_sq_null (hS : Hyp S) (hn : 0 < n) {j : ℕ}
    (h : ∀ (i : Fin n) (N : Set ℝ), volume N = 0 → law k d n {z | S.hInit p z j i ∈ N} = 0) :
    law k d n {z | ∑ i, S.φ (S.hInit p z j i) ^ 2 = 0} = 0 := by
  refine measure_mono_null (fun z hz => ?_) (h ⟨0, hn⟩ {0} (by simp))
  have := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).1 hz ⟨0, hn⟩ (Finset.mem_univ _)
  exact eq_zero_of_phi S hS (pow_eq_zero_iff two_ne_zero |>.1 this)

/-- Every pre-activation coordinate misses every null set, a.s. -/
lemma hInit_null (hS : Hyp S) (hn : 0 < n) (j : ℕ) (hj : j < k) (i : Fin n) {N : Set ℝ} (hN : volume N = 0) :
    law k d n {z | S.hInit p z j i ∈ N} = 0 := by
  induction j generalizing i N with
  | zero => exact hInit_zero_null S p hS hn i hN
  | succ j ih =>
    exact le_antisymm ((hInit_succ_le S p hS hn ⟨j, by omega⟩ i hN).trans
      (phi_sq_null S p hS hn fun i' _ hN' => ih (by omega) i' hN').le) zero_le

/-- The activations of a hidden layer do not all vanish, a.s. -/
lemma phi_sq_null_of_lt (hS : Hyp S) (hn : 0 < n) {j : ℕ} (hj : j < k) :
    law k d n {z | ∑ i, S.φ (S.hInit p z j i) ^ 2 = 0} = 0 :=
  phi_sq_null S p hS hn fun i _ hN => hInit_null S p hS hn j hj i hN

/-- No φ'(h_{j,i}) vanishes, a.s. -/
lemma deriv_null (hS : Hyp S) (hn : 0 < n) {j : ℕ} (hj : j < k) :
    law k d n {z | ∃ i, deriv S.φ (S.hInit p z j i) = 0} = 0 := by
  have : {z : Par k d n → ℝ | ∃ i, deriv S.φ (S.hInit p z j i) = 0} =
      ⋃ i, {z | S.hInit p z j i ∈ {y | deriv S.φ y = 0}} := by
    ext z
    simp
  rw [this]
  exact measure_iUnion_null fun i => hInit_null S p hS hn j hj i hS.derivNull

end Forward

/-! ### The tangent pass -/

namespace Setup

variable (S : Setup k d)

/-- The tangent pass dual to backprop, from layer `l` at the unit vector `i`:
    t_{l+r+1} = W_{l+r} (φ'(h_{l+r}) ⊙ t_{l+r}). -/
def tang (θ : Par k d n → ℝ) (l : ℕ) (i : Fin n) : ℕ → Fin n → ℝ
  | 0 => Pi.single i 1
  | r + 1 => fun i' =>
    if h : l + r < k - 1 then
      ∑ j, θ (.inr (.inl (⟨l + r, h⟩, i', j))) * (deriv S.φ (S.pre θ θ (l + r) j) * tang θ l i r j)
    else 0

private lemma bp_succ' (θ : Par k d n → ℝ) {m : ℕ} (hm : m < k - 1) (j : Fin n) :
    S.bp θ m j = deriv S.φ (S.pre θ θ m j) * ∑ i, θ (.inr (.inl (⟨m, hm⟩, i, j))) * S.bp θ (m + 1) i := by
  obtain ⟨r, hr⟩ : ∃ r, k - 1 - m = r + 1 := ⟨k - 2 - m, by omega⟩
  have h1 : k - 1 - (m + 1) = r := by omega
  have h2 : k - 2 - r = m := by omega
  have h3 : r + 1 < k := by omega
  subst h2
  simp only [bp, hr, h1, bpR, h3, ↓reduceDIte]

/-- Duality: ∂f/∂h_{l,i} is the tangent started at `i` against ∂f/∂h at a later layer. -/
lemma bp_eq_tang (θ : Par k d n → ℝ) (l : ℕ) (i : Fin n) :
    ∀ r, l + r ≤ k - 1 → S.bp θ l i = ∑ j, S.bp θ (l + r) j * S.tang θ l i r j
  | 0 => fun _ => by simp [tang, Pi.single_apply]
  | r + 1 => fun h => by
    have hq : l + r < k - 1 := by omega
    rw [bp_eq_tang θ l i r (by omega), show l + (r + 1) = l + r + 1 from rfl]
    simp only [tang, hq, ↓reduceDIte]
    simp_rw [S.bp_succ' θ hq, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i' _ => Finset.sum_congr rfl fun j _ => by ring

/-- The tangent is measurable in the weights. -/
lemma measurable_tang (hφ : Continuous S.φ) (hφ' : Continuous (deriv S.φ)) (l : ℕ) (i : Fin n) :
    ∀ r j, Measurable fun θ : Par k d n → ℝ => S.tang θ l i r j
  | 0, j => by
    simp only [tang]
    exact measurable_const
  | r + 1, j => by
    by_cases h : l + r < k - 1
    · simp only [tang, h, ↓reduceDIte]
      exact Finset.measurable_sum _ fun j' _ => (measurable_pi_apply _).mul
        ((hφ'.measurable.comp (measurable_pre S hφ _ j')).mul (measurable_tang hφ hφ' l i r j'))
    · simp [tang, h]

/-- The tangent reads the hidden weights and pre-activations below layer `l + r` only. -/
lemma tang_congr {θ θ' : Par k d n → ℝ} (l : ℕ) (i : Fin n) :
    ∀ r, (∀ (m : Fin (k - 1)) i' j, m.val < l + r → θ (.inr (.inl (m, i', j))) = θ' (.inr (.inl (m, i', j)))) →
      (∀ j, j < l + r → S.pre θ θ j = S.pre θ' θ' j) → S.tang θ l i r = S.tang θ' l i r
  | 0 => fun _ _ => rfl
  | r + 1 => fun h2 h1 => by
    have ih := tang_congr l i r (fun m i' j hm => h2 m i' j (by omega)) fun j hj => h1 j (by omega)
    funext i'
    simp only [tang]
    by_cases h : l + r < k - 1
    · simp only [h, ↓reduceDIte]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [h2 ⟨l + r, h⟩ i' j (Nat.lt_succ_self _), congrFun (h1 (l + r) (by omega)) j, congrFun ih j]
    · simp [h]

end Setup

/-! ### Backprop is nonzero -/

section Backward

variable (S : Setup k d) (p : Coord k → ℝ)

private lemma measurable_init : Measurable (S.init p : (Par k d n → ℝ) → Par k d n → ℝ) :=
  measurable_pi_iff.2 fun e => by
    simp only [Setup.init]
    fun_prop

private lemma layer_hid_ne' {m m' : Fin (k - 1)} (h : m' ≠ m) (i j : Fin n) :
    ¬ layer (.inr (.inl (m', i, j)) : Par k d n) = hidL m := fun h' =>
  h (Fin.ext (by simpa [layer, hidL, Fin.ext_iff] using h'))

/-- The tangent up to layer m reads the draw outside weight m only. -/
private lemma tang_split (m : Fin (k - 1)) (l : ℕ) (i : Fin n) (r : ℕ) (hr : l + r = m.val)
    (z : Par k d n → ℝ) :
    S.tang (S.init p (hidAsm m (hidSplit m z).1 0)) l i r = S.tang (S.init p z) l i r := by
  conv_rhs => rw [← hidAsm_hidSplit m z]
  refine S.tang_congr l i r (fun m' i' j hm' => ?_) fun j hj => ?_
  · have hne : m' ≠ m := Fin.ne_of_val_ne (by omega)
    simp only [Setup.init, layer, hidAsm_ne m _ _ (layer_hid_ne' hne i' j)]
  · exact hInit_hidAsm_le m S p _ 0 _ (j := j) (by omega)

/-- The tangent started at a unit vector does not vanish, a.s.: each step applies an independent Gaussian block
    to a nonzero vector. -/
private lemma tang_null (hS : Hyp S) (hn : 0 < n) (l : ℕ) (i : Fin n) :
    ∀ r, l + r ≤ k - 1 → law k d n {z | S.tang (S.init p z) l i r = 0} = 0
  | 0 => fun _ => by
    refine measure_mono_null (fun z hz => ?_) (measure_empty (μ := law k d n))
    have := congrFun (hz : S.tang (S.init p z) l i 0 = 0) i
    simp [Setup.tang] at this
  | r + 1 => fun h => by
    have hq : l + r < k - 1 := by omega
    set m : Fin (k - 1) := ⟨l + r, hq⟩ with hm
    set i₀ : Fin n := ⟨0, hn⟩
    set s := S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) with hs
    set u : (HidRest k d n m → ℝ) → Fin n → ℝ := fun r' j =>
      deriv S.φ (S.hInit p (hidAsm m r' 0) (l + r) j) * S.tang (S.init p (hidAsm m r' 0)) l i r j with hu
    set a : (HidRest k d n m → ℝ) → Fin n × Fin n → ℝ :=
      fun r' x => if x.1 = i₀ then s * u r' x.2 else 0 with ha_def
    have hD : ∀ z : Par k d n → ℝ, ∀ j, S.hInit p (hidAsm m (hidSplit m z).1 0) (l + r) j = S.hInit p z (l + r) j := by
      intro z j
      have := congrFun (hInit_hidAsm_le m S p (hidSplit m z).1 0 (hidSplit m z).2 (j := l + r) le_rfl) j
      rwa [hidAsm_hidSplit] at this
    have hT : ∀ z : Par k d n → ℝ, S.tang (S.init p z) l i (r + 1) i₀ =
        ∑ x, a (hidSplit m z).1 x * (hidSplit m z).2 x := by
      intro z
      simp only [Setup.tang, hq, ↓reduceDIte, ha_def, hu, Fintype.sum_prod_type, hD z,
        tang_split S p m l i r rfl z]
      simp [hidSplit_apply, Setup.init, Setup.hInit, layer, hs, hidL, hm]
      exact Finset.sum_congr rfl fun j _ => by ring
    have ha : Measurable a := by
      refine measurable_pi_iff.2 fun x => ?_
      by_cases hx : x.1 = i₀
      · simp only [ha_def, hu, hx, ite_true]
        refine measurable_const.mul (Measurable.mul ?_ ?_)
        · exact (hS.smooth.continuous_deriv le_rfl).measurable.comp
            ((measurable_hInit S hS.smooth.continuous p _ x.2).comp (measurable_hidAsm m))
        · exact (S.measurable_tang hS.smooth.continuous (hS.smooth.continuous_deriv le_rfl) l i r x.2).comp
            ((measurable_init S p).comp (measurable_hidAsm m))
      · simp [ha_def, hx]
    have hle := split_null (hidSplit m) (mp_hidSplit m n) a ha (fun z => S.tang (S.init p z) l i (r + 1) i₀) hT
      (N := {0}) (by simp)
    have hsub : {z | ∑ x, a (hidSplit m z).1 x ^ 2 = 0} ⊆
        {z | S.tang (S.init p z) l i r = 0} ∪ {z | ∃ j, deriv S.φ (S.hInit p z (l + r) j) = 0} := by
      intro z hz
      have hs0 := (scale_pos S p hS hn (hidL m) .sigma).ne'
      have h : ∑ x, a (hidSplit m z).1 x ^ 2 = s ^ 2 * ∑ j, u (hidSplit m z).1 j ^ 2 := by
        simp only [ha_def, Fintype.sum_prod_type]
        simp [mul_pow, Finset.mul_sum]
      have h0 : ∑ j, u (hidSplit m z).1 j ^ 2 = 0 :=
        (mul_eq_zero.1 (h ▸ (hz : ∑ x, a (hidSplit m z).1 x ^ 2 = 0))).resolve_left (pow_ne_zero 2 hs0)
      by_cases hB : ∃ j, deriv S.φ (S.hInit p z (l + r) j) = 0
      · exact Or.inr hB
      · refine Or.inl (funext fun j => ?_)
        have h1 : u (hidSplit m z).1 j = 0 := pow_eq_zero_iff two_ne_zero |>.1
          ((Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).1 h0 j (Finset.mem_univ _))
        simp only [hu, hD z, tang_split S p m l i r rfl z] at h1
        exact (mul_eq_zero.1 h1).resolve_left (not_exists.1 hB j)
    refine measure_mono_null (fun z (hz : S.tang (S.init p z) l i (r + 1) = 0) =>
      (by simp [hz] : S.tang (S.init p z) l i (r + 1) i₀ ∈ ({0} : Set ℝ))) (le_antisymm ?_ zero_le)
    exact hle.trans ((measure_mono hsub).trans (measure_union_null (tang_null hS hn l i r (by omega))
      (deriv_null S p hS hn (j := l + r) (by omega))).le)

/-- The backprop vector does not vanish at any hidden layer, a.s.: it is the readout, a Gaussian vector given the
    rest, dotted into the tangent (dual to backprop). -/
private lemma bp_null (hS : Hyp S) (hn : 0 < n) {l : ℕ} (hl : l ≤ k - 1) :
    law k d n {z | S.bp (S.init p z) l = 0} = 0 := by
  have hk := hS.depth
  set i₀ : Fin n := ⟨0, hn⟩
  set s := S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma)
  set r₀ := k - 1 - l
  have hr₀ : l + r₀ = k - 1 := by omega
  set u : (Rest k d n → ℝ) → Fin n → ℝ := fun r' j =>
    deriv S.φ (S.hInit p (outAsm r' 0) (k - 1) j) * S.tang (S.init p (outAsm r' 0)) l i₀ r₀ j with hu
  set a : (Rest k d n → ℝ) → Fin n → ℝ := fun r' j => s * u r' j with ha_def
  have hD : ∀ z : Par k d n → ℝ, ∀ j, S.hInit p (outAsm (splitOut k d n z).1 0) (k - 1) j = S.hInit p z (k - 1) j :=
    fun z j => (congrFun (hInit_split S p z (k - 1)) j).symm
  have hTg : ∀ z : Par k d n → ℝ,
      S.tang (S.init p (outAsm (splitOut k d n z).1 0)) l i₀ r₀ = S.tang (S.init p z) l i₀ r₀ := by
    intro z
    conv_rhs => rw [← outAsm_splitOut z]
    refine S.tang_congr l i₀ r₀ (fun m i' j _ => ?_) fun j _ => ?_
    · simp only [Setup.init, layer, outAsm_hid]
    · exact hInit_outAsm S p _ 0 _ j
  have hT : ∀ z : Par k d n → ℝ, S.bp (S.init p z) l i₀ =
      ∑ j, a (splitOut k d n z).1 j * (splitOut k d n z).2 j := by
    intro z
    have h := S.bp_eq_tang (S.init p z) l i₀ r₀ (by omega)
    rw [hr₀] at h
    rw [h]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hb := bp_outAsm_last S p (splitOut k d n z).1 (splitOut k d n z).2 j
    rw [outAsm_splitOut z] at hb
    simp only [hb, ha_def, hu, hD z, hTg z]
    ring
  have ha : Measurable a := by
    refine measurable_pi_iff.2 fun j => measurable_const.mul (Measurable.mul ?_ ?_)
    · exact (hS.smooth.continuous_deriv le_rfl).measurable.comp
        ((measurable_hInit S hS.smooth.continuous p _ j).comp measurable_outAsm)
    · exact (S.measurable_tang hS.smooth.continuous (hS.smooth.continuous_deriv le_rfl) l i₀ r₀ j).comp
        ((measurable_init S p).comp measurable_outAsm)
  have hle := split_null (splitOut k d n) (mp_splitOut n) a ha (fun z => S.bp (S.init p z) l i₀) hT
    (N := {0}) (by simp)
  have hsub : {z | ∑ j, a (splitOut k d n z).1 j ^ 2 = 0} ⊆
      {z | S.tang (S.init p z) l i₀ r₀ = 0} ∪ {z | ∃ j, deriv S.φ (S.hInit p z (k - 1) j) = 0} := by
    intro z hz
    have hs0 := (scale_pos S p hS hn (Fin.last k) .sigma).ne'
    have h : ∑ j, a (splitOut k d n z).1 j ^ 2 = s ^ 2 * ∑ j, u (splitOut k d n z).1 j ^ 2 := by
      simp only [ha_def, mul_pow, ← Finset.mul_sum]
    have h0 : ∑ j, u (splitOut k d n z).1 j ^ 2 = 0 :=
      (mul_eq_zero.1 (h ▸ (hz : ∑ j, a (splitOut k d n z).1 j ^ 2 = 0))).resolve_left (pow_ne_zero 2 hs0)
    by_cases hB : ∃ j, deriv S.φ (S.hInit p z (k - 1) j) = 0
    · exact Or.inr hB
    · refine Or.inl (funext fun j => ?_)
      have h1 : u (splitOut k d n z).1 j = 0 := pow_eq_zero_iff two_ne_zero |>.1
        ((Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).1 h0 j (Finset.mem_univ _))
      simp only [hu, hD z, hTg z] at h1
      exact (mul_eq_zero.1 h1).resolve_left (not_exists.1 hB j)
  refine measure_mono_null (fun z (hz : S.bp (S.init p z) l = 0) =>
    (by simp [hz] : S.bp (S.init p z) l i₀ ∈ ({0} : Set ℝ))) (le_antisymm ?_ zero_le)
  have := tang_null S p hS hn l i₀ r₀ (by omega)
  exact hle.trans ((measure_mono hsub).trans (measure_union_null this
    (deriv_null S p hS hn (j := k - 1) (by omega))).le)

/-- ℓ'(f₀) does not vanish, a.s. -/
private lemma lossDeriv_null (hS : Hyp S) (hn : 0 < n) :
    law k d n {z | deriv S.ℓ (S.f0 p z) = 0} = 0 :=
  le_antisymm ((f0_le S p hS hn (N := {y | deriv S.ℓ y = 0}) hS.lossNull).trans
    (phi_sq_null_of_lt S p hS hn (Nat.sub_lt hS.depth Nat.one_pos)).le) zero_le

private lemma eq_zero_of_rms {w : ℕ} {v : Fin w → ℝ} (h : rms v = 0) : v = 0 :=
  by_contra fun h' => rms_ne_zero h' h

/-- The activations of a hidden layer have nonzero RMS, a.s. -/
private lemma rms_phi_null (hS : Hyp S) (hn : 0 < n) {j : ℕ} (hj : j < k) :
    law k d n {z | rms (S.φ ∘ S.hInit p z j) = 0} = 0 :=
  measure_mono_null (fun z (hz : rms (S.φ ∘ S.hInit p z j) = 0) => by
    exact Finset.sum_eq_zero fun i _ => by
      simp [show S.φ (S.hInit p z j i) = 0 from congrFun (eq_zero_of_rms hz) i])
    (phi_sq_null_of_lt S p hS hn hj)

/-- Every layer's gradient RMS is nonzero, a.s. -/
private lemma layerRms_null (hS : Hyp S) (hn : 0 < n) (l : Fin (k + 1)) :
    law k d n {z | layerRms (S.grad (S.init p z)) l = 0} = 0 := by
  have hk := hS.depth
  have hA := lossDeriv_null S p hS hn
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  by_cases h0 : l = 0
  · subst h0
    refine measure_mono_null (fun z (hz : layerRms (S.grad (S.init p z)) 0 = 0) => ?_)
      (measure_union_null hA (bp_null S p hS hn (l := 0) (by omega)))
    rw [S.layerRms_grad_in hS] at hz
    rcases mul_eq_zero.1 hz with h | h
    · rcases mul_eq_zero.1 h with h | h
      · exact Or.inl (abs_eq_zero.1 h)
      · exact Or.inr (eq_zero_of_rms h)
    · exact absurd h hx
  by_cases hl : l = Fin.last k
  · subst hl
    refine measure_mono_null (fun z (hz : layerRms (S.grad (S.init p z)) (Fin.last k) = 0) => ?_)
      (measure_union_null hA (rms_phi_null S p hS hn (j := k - 1) (by omega)))
    rw [S.layerRms_grad_out hS] at hz
    rcases mul_eq_zero.1 hz with h | h
    · exact Or.inl (abs_eq_zero.1 h)
    · exact Or.inr h
  · obtain ⟨m, rfl⟩ : ∃ m : Fin (k - 1), l = hidL m := by
      have h1 : l.val ≠ 0 := fun h => h0 (Fin.ext h)
      have h2 : l.val ≠ k := fun h => hl (Fin.ext (by simpa using h))
      have h3 := l.isLt
      refine ⟨⟨l.val - 1, by omega⟩, Fin.ext ?_⟩
      simp only [hidL]
      omega
    have hm := m.isLt
    refine measure_mono_null (fun z (hz : layerRms (S.grad (S.init p z)) (hidL m) = 0) => ?_)
      (measure_union_null (measure_union_null hA (bp_null S p hS hn (l := m.val + 1) (by omega)))
        (rms_phi_null S p hS hn (j := m.val) (by omega)))
    rw [S.layerRms_grad_hid hS] at hz
    rcases mul_eq_zero.1 hz with h | h
    · rcases mul_eq_zero.1 h with h | h
      · exact Or.inl (Or.inl (abs_eq_zero.1 h))
      · exact Or.inl (Or.inr (eq_zero_of_rms h))
    · exact Or.inr h

end Backward

/-- Nondegeneracy at init at every depth: with probability 0 at every width n ≥ 1 and every p (the exponent
    hypotheses are not needed), a layer's gradient or the loss derivative at the init output vanishes. -/
theorem nonDeg_all (k : ℕ) : NonDeg k := by
  intro d S hS
  refine ⟨fun l p _ => ?_, fun p _ => ?_⟩ <;> refine Tendsto.congr' ?_ tendsto_const_nhds <;>
    filter_upwards [eventually_gt_atTop 0] with n hn
  · exact (layerRms_null S p hS hn l).symm
  · exact (lossDeriv_null S p hS hn).symm

end TensorEngine.Soundness
