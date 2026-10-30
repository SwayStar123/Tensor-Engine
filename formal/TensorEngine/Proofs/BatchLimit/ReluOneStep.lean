/- One step of training (T = 1) of the relu batch program: `KinksOK` holds exactly when every input (training and
   evaluation) is nonzero, for any batch (repeated inputs, conflicting labels, vanishing ℓ'), with no freshness
   hypothesis. -/
import TensorEngine.Proofs.BatchLimit.ReluKinks
import TensorEngine.Proofs.BatchLimit.ReluNecessity
import TensorEngine.Proofs.BatchLimit.ReluRow
import TensorEngine.Proofs.Programs.NonSmooth.Dir

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-! ### Gaussian forms with coefficients that read only the first d coordinates -/

section Forms

variable {a d : ℕ} {ι : Type*} (R : Finset ι) (X : Fin a → ℝ) (h : ι → (Fin a → ℝ) → ℝ) (ℓ : ι → Fin a → ℝ)

/-- The coefficient of ξ_i in `formF`. -/
def formB (i : Fin a) (ξ : Fin a → ℝ) : ℝ := ∑ r ∈ R, h r ξ * ℓ r i

/-- α(ξ) − Σ_r h_r(ξ) Σ_i ℓ_ri ξ_i with α linear. -/
def formF (ξ : Fin a → ℝ) : ℝ := ∑ j, X j * ξ j - ∑ i, formB R h ℓ i ξ * ξ i

variable {R X h ℓ}

lemma formF_update (hind : ∀ r ξ (i : Fin a) x, d ≤ i.val → h r (Function.update ξ i x) = h r ξ)
    (hXd : ∀ j : Fin a, d ≤ j.val → X j = 0) {i : Fin a} (hi : d ≤ i.val) (ξ : Fin a → ℝ) (x : ℝ) :
    formF R X h ℓ (Function.update ξ i x) = formF R X h ℓ ξ - formB R h ℓ i ξ * (x - ξ i) := by
  have hB : ∀ i' ξ' , formB R h ℓ i' (Function.update ξ' i x) = formB R h ℓ i' ξ' := fun i' ξ' => by
    unfold formB
    simp only [hind _ _ i x hi]
  have hupd : ∀ (g : Fin a → ℝ) (i' : Fin a), g i' * Function.update ξ i x i'
      = g i' * ξ i' + (if i' = i then g i' * (x - ξ i) else 0) := fun g i' => by
    by_cases h' : i' = i
    · subst h'
      simp
      ring
    · simp [h']
  unfold formF
  simp only [hB]
  rw [Finset.sum_congr rfl fun j _ => hupd (X ·) j, Finset.sum_congr rfl fun j _ => hupd (formB R h ℓ · ξ) j]
  simp only [Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true, hXd i hi]
  ring

end Forms

section FormsNull

variable {a d : ℕ} {ι : Type*} {R : Finset ι} {X : Fin a → ℝ} {h : ι → (Fin a → ℝ) → ℝ} {ℓ : ι → Fin a → ℝ}
  (hX : ∃ j, X j ≠ 0) (hXd : ∀ j : Fin a, d ≤ j.val → X j = 0) (hm : ∀ r, Measurable (h r))
  (hind : ∀ r ξ (i : Fin a) x, d ≤ i.val → h r (Function.update ξ i x) = h r ξ)
  (hℓ : ∀ r (i : Fin a), i.val < d → ℓ r i = 0)

include hℓ in
lemma formB_zero {i : Fin a} (hi : i.val < d) (ξ : Fin a → ℝ) : formB R h ℓ i ξ = 0 := by
  simp [formB, hℓ _ _ hi]

include hm in
lemma measurable_formB (i : Fin a) : Measurable (formB R h ℓ i) :=
  Finset.measurable_sum _ fun r _ => (hm r).mul measurable_const

include hm in
lemma measurable_formF : Measurable (formF R X h ℓ) :=
  (Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_pi_apply j)).sub
    (Finset.measurable_sum _ fun i _ => (measurable_formB hm i).mul (measurable_pi_apply i))

include hind in
lemma formB_update {i : Fin a} (hi : d ≤ i.val) (ξ : Fin a → ℝ) (x : ℝ) (i' : Fin a) :
    formB R h ℓ i' (Function.update ξ i x) = formB R h ℓ i' ξ := by
  unfold formB
  simp only [hind _ _ i x hi]

/-- The linear part α is affine with slope X_j0 along the coordinate j0. -/
lemma lin_update (j0 : Fin a) (ξ : Fin a → ℝ) (x : ℝ) :
    ∑ j, X j * Function.update ξ j0 x j = ∑ j, X j * ξ j + X j0 * (x - ξ j0) := by
  have : ∀ j, X j * Function.update ξ j0 x j = X j * ξ j + (if j = j0 then X j * (x - ξ j0) else 0) := fun j => by
    by_cases h' : j = j0
    · subst h'
      simp
      ring
    · simp [h']
  simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

lemma stdPi_lin_null (hX : ∃ j, X j ≠ 0) : stdPi a {ξ | ∑ j, X j * ξ j = 0} = 0 := by
  obtain ⟨j0, hj0⟩ := hX
  refine stdPi_zero_null_of_affine j0 (Finset.measurable_sum _ fun j _ => measurable_const.mul
    (measurable_pi_apply j)) fun ξ => ⟨X j0, ∑ j, X j * ξ j - X j0 * ξ j0, hj0, fun x => ?_⟩
  rw [lin_update]
  ring

include hX hXd hm hind hℓ in
/-- **The zero set of a form with coefficients reading only the first d coordinates is null**: α(ξ) − Σ_r h_r(ξ)
    Σ_i ℓ_ri ξ_i, α a nonzero linear form of the first d coordinates, the h_r functions of the first d coordinates,
    the ℓ_r supported on the others. -/
theorem stdPi_form_null : stdPi a {ξ | formF R X h ℓ ξ = 0} = 0 := by
  have hsub : {ξ | formF R X h ℓ ξ = 0} ⊆ {ξ | ∑ j, X j * ξ j = 0} ∪
      ⋃ i : Fin a, {ξ | formF R X h ℓ ξ = 0 ∧ formB R h ℓ i ξ ≠ 0} := by
    intro ξ hξ
    by_cases hall : ∀ i, formB R h ℓ i ξ = 0
    · left
      simpa [formF, hall] using hξ
    · right
      push Not at hall
      obtain ⟨i, hi⟩ := hall
      exact Set.mem_iUnion.2 ⟨i, hξ, hi⟩
  refine measure_mono_null hsub (measure_union_null (stdPi_lin_null hX) (measure_iUnion_null fun i => ?_))
  by_cases hi : i.val < d
  · convert measure_empty (μ := stdPi a)
    ext ξ
    simp [formB_zero hℓ hi]
  · have hi' : d ≤ i.val := not_lt.1 hi
    refine stdPi_null_of_affine i ((measurable_formF hm (X := X) (ℓ := ℓ)) (measurableSet_singleton 0)
      |>.inter ((measurable_formB hm i) (measurableSet_singleton 0)).compl) fun ξ => ?_
    by_cases hb : formB R h ℓ i ξ = 0
    · refine ⟨1, 0, one_ne_zero, fun x hx => ?_⟩
      exact absurd (by simpa [formB_update hind hi'] using hx.2) (by simpa using hb)
    · refine ⟨-formB R h ℓ i ξ, formF R X h ℓ ξ + formB R h ℓ i ξ * ξ i, neg_ne_zero.2 hb, fun x hx => ?_⟩
      have : formF R X h ℓ (Function.update ξ i x) = 0 := hx.1
      rw [formF_update hind hXd hi'] at this
      linarith

include hX hXd hm hind hℓ in
/-- The positivity version of `stdPi_form_null`: the form is positive with positive probability. -/
theorem stdPi_form_pos : stdPi a {ξ | 0 < formF R X h ℓ ξ} ≠ 0 := by
  intro h0
  have hS : MeasurableSet {ξ | 0 < formF R X h ℓ ξ} :=
    measurableSet_lt measurable_const (measurable_formF hm)
  have hA : ∀ i : Fin a, stdPi a {ξ | formB R h ℓ i ξ ≠ 0} = 0 := by
    intro i
    by_cases hi : i.val < d
    · convert measure_empty (μ := stdPi a)
      ext ξ
      simp [formB_zero hℓ hi]
    · have hi' : d ≤ i.val := not_lt.1 hi
      by_contra hpos
      refine stdPi_pos_of_sections i hS ((measurable_formB hm i) (measurableSet_singleton 0)).compl
        (fun ξ x => by simp [formB_update hind hi']) hpos (fun ξ hξ => ?_) h0
      have hb : formB R h ℓ i ξ ≠ 0 := hξ
      have : {x : ℝ | Function.update ξ i x ∈ {ξ | 0 < formF R X h ℓ ξ}}
          = {x : ℝ | 0 < -formB R h ℓ i ξ * x + (formF R X h ℓ ξ + formB R h ℓ i ξ * ξ i)} := by
        ext x
        simp only [Set.mem_ofPred_eq, formF_update hind hXd hi']
        constructor <;> intro h <;> linarith
      rw [this]
      exact volume_affine_pos_ne (neg_ne_zero.2 hb)
  obtain ⟨j0, hj0⟩ := hX
  have hlin : stdPi a {ξ | 0 < ∑ j, X j * ξ j} ≠ 0 := by
    refine stdPi_pos_of_sections j0 (measurableSet_lt measurable_const (Finset.measurable_sum _ fun j _ =>
      measurable_const.mul (measurable_pi_apply j))) MeasurableSet.univ (fun _ _ => by simp)
      (by simp) fun ξ _ => ?_
    have : {x : ℝ | Function.update ξ j0 x ∈ {ξ | 0 < ∑ j, X j * ξ j}}
        = {x : ℝ | 0 < X j0 * x + (∑ j, X j * ξ j - X j0 * ξ j0)} := by
      ext x
      simp only [Set.mem_ofPred_eq, lin_update]
      constructor <;> intro h <;> linarith
    rw [this]
    exact volume_affine_pos_ne hj0
  refine hlin (measure_mono_null (fun ξ hξ => ?_) (measure_union_null h0 (measure_iUnion_null hA)))
  by_cases hall : ∀ i, formB R h ℓ i ξ = 0
  · left
    have : 0 < ∑ j, X j * ξ j := hξ
    show 0 < formF R X h ℓ ξ
    simpa [formF, hall] using this
  · right
    push Not at hall
    obtain ⟨i, hi⟩ := hall
    exact Set.mem_iUnion.2 ⟨i, hi⟩

/-- **The zero set of E(ξ) + ξ_d B(ξ) is null** when the linear form E is nonzero, does not read ξ_d, and B does
    not depend on ξ_d. -/
theorem stdPi_lin_add_null {e : Fin a → ℝ} (he : ∃ i, e i ≠ 0) (j : Fin a) (hej : e j = 0) {B : (Fin a → ℝ) → ℝ}
    (hB : Measurable B) (hBj : ∀ ξ x, B (Function.update ξ j x) = B ξ) :
    stdPi a {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0} = 0 := by
  have hsub : {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0} ⊆ {ξ | ∑ i, e i * ξ i = 0} ∪
      {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0 ∧ B ξ ≠ 0} := fun ξ hξ => by
    by_cases hb : B ξ = 0
    · left
      simpa [hb] using hξ
    · exact Or.inr ⟨hξ, hb⟩
  refine measure_mono_null hsub (measure_union_null (stdPi_lin_null he) ?_)
  refine stdPi_null_of_affine j (((Finset.measurable_sum _ fun i _ => measurable_const.mul (measurable_pi_apply i)).add
    ((measurable_pi_apply j).mul hB)) (measurableSet_singleton 0) |>.inter (hB (measurableSet_singleton 0)).compl)
    fun ξ => ?_
  by_cases hb : B ξ = 0
  · refine ⟨1, 0, one_ne_zero, fun x hx => absurd (by simpa [hBj] using hx.2) (by simpa using hb)⟩
  · refine ⟨B ξ, ∑ i, e i * ξ i, hb, fun x hx => ?_⟩
    have h1 : ∑ i, e i * Function.update ξ j x i + Function.update ξ j x j * B (Function.update ξ j x) = 0 := hx.1
    rw [lin_update, hBj] at h1
    simp only [Function.update_self, hej] at h1
    linarith

end FormsNull

/-! ### Functions of the form ξ_j · G with G independent of ξ_j -/

section DG

variable {a : ℕ} (j : Fin a)

/-- F(ξ) = ξ_j G(ξ) with G a measurable function of polynomial growth that does not depend on ξ_j. -/
def IsDG (F : (Fin a → ℝ) → ℝ) : Prop :=
  ∃ G : (Fin a → ℝ) → ℝ, PB G ∧ (∀ ξ x, G (Function.update ξ j x) = G ξ) ∧ ∀ ξ, F ξ = ξ j * G ξ

variable {j}

lemma IsDG.zero : IsDG j (fun _ => 0) := ⟨fun _ => 0, PB.const 0, fun _ _ => rfl, fun ξ => by simp⟩

lemma IsDG.mul_const {F : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (r : ℝ) : IsDG j (fun ξ => r * F ξ) := by
  obtain ⟨G, hG, hI, he⟩ := hF
  exact ⟨fun ξ => r * G ξ, (PB.const r).mul hG, fun ξ x => by simp only [hI], fun ξ => by simp only [he]; ring⟩

lemma IsDG.add {F F' : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (hF' : IsDG j F') : IsDG j (fun ξ => F ξ + F' ξ) := by
  obtain ⟨G, hG, hI, he⟩ := hF
  obtain ⟨G', hG', hI', he'⟩ := hF'
  exact ⟨fun ξ => G ξ + G' ξ, hG.add hG', fun ξ x => by simp only [hI, hI'], fun ξ => by simp only [he, he']; ring⟩

lemma IsDG.sub {F F' : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (hF' : IsDG j F') : IsDG j (fun ξ => F ξ - F' ξ) := by
  have := hF.add (hF'.mul_const (-1))
  simpa [sub_eq_add_neg] using this

lemma IsDG.ite (p : Prop) [Decidable p] {F : (Fin a → ℝ) → ℝ} (hF : p → IsDG j F) :
    IsDG j (fun ξ => if p then F ξ else 0) := by
  by_cases hp : p
  · simpa [hp] using hF hp
  · simpa [hp] using IsDG.zero (j := j)

lemma IsDG.sum {ι : Type*} (S : Finset ι) {F : ι → (Fin a → ℝ) → ℝ} (hF : ∀ i ∈ S, IsDG j (F i)) :
    IsDG j (fun ξ => ∑ i ∈ S, F i ξ) := by
  classical
  have : ∀ i, ∃ G : (Fin a → ℝ) → ℝ, i ∈ S → (PB G ∧ (∀ ξ x, G (Function.update ξ j x) = G ξ) ∧
      ∀ ξ, F i ξ = ξ j * G ξ) := fun i => by
    by_cases hi : i ∈ S
    · obtain ⟨G, h⟩ := hF i hi
      exact ⟨G, fun _ => h⟩
    · exact ⟨fun _ => 0, fun h => absurd h hi⟩
  choose G hG using this
  refine ⟨fun ξ => ∑ i ∈ S, G i ξ, PB.finset_sum S fun i hi => (hG i hi).1,
    fun ξ x => Finset.sum_congr rfl fun i hi => (hG i hi).2.1 ξ x, fun ξ => ?_⟩
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i hi => (hG i hi).2.2 ξ

/-- E[ξ_t F] = 0 for t ≠ j when F = ξ_j G: independence of ξ_j (Gaussian, centred). -/
lemma IsDG.integral_coord_mul {F : (Fin a → ℝ) → ℝ} (hF : IsDG j F) {t : Fin a} (ht : t ≠ j) :
    ∫ ξ, ξ t * F ξ ∂(stdPi a) = 0 := by
  obtain ⟨G, hG, hI, he⟩ := hF
  have : ∀ ξ, ξ t * F ξ = ξ j * (ξ t * G ξ) := fun ξ => by rw [he]; ring
  simp_rw [this]
  exact integral_coord_mul_eq_zero_pb j ((PB.coord t).mul hG) fun ξ x => by
    rw [Function.update_of_ne ht, hI]

end DG

/-! ### The limit row map as a linear form plus the Ż terms -/

section Split

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {u : ℕ}

/-- The coefficient of the row coordinate i in G-var k when the Ż terms are left out. -/
def ecf (θ : ParG u) (k i : ℕ) : ℝ :=
  if i < k then (if cls mat tr i = cls mat tr k then pg θ 0 k i * (pg θ 3 i i * pg θ 0 i i) else 0)
  else if i = k then pg θ 0 k k else 0

/-- The Ż terms of G-var k: those of the revealed columns of its earlier uses and its own. -/
def dterm (θ : ParG u) (S : Fin u → Fin 2 → ℝ) (k : ℕ) : ℝ :=
  (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
      ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg S 1 t else 0) else 0)
    + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S 1 t else 0

lemma sum_ecf (θ : ParG u) {k : ℕ} (hk : k < u) (ξ : Fin u → ℝ) :
    ∑ i : Fin u, ecf mat tr θ k i * ξ i = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * eg ξ s)) else 0) + pg θ 0 k k * eg ξ k := by
  have h1 : ∑ i : Fin u, ecf mat tr θ k i * ξ i = ∑ i ∈ Finset.range u, ecf mat tr θ k i * eg ξ i := by
    rw [← Fin.sum_univ_eq_sum_range (fun i => ecf mat tr θ k i * eg ξ i) u]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eg_apply ξ i.isLt]
  rw [h1, ← Finset.sum_subset (Finset.range_mono (Nat.succ_le_of_lt hk)) (fun i _ hi => by
      have : ¬ i ≤ k := by simpa [Nat.lt_succ_iff] using hi
      simp [ecf, show ¬ i < k by omega, show ¬ i = k by omega]),
    Finset.sum_range_succ, ← Fin.sum_univ_eq_sum_range (fun i => ecf mat tr θ k i * eg ξ i) k]
  simp only [ecf, lt_irrefl, ite_false, ite_true]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [s.isLt, ite_true]
  split_ifs <;> ring

variable {mat tr σ φ}

lemma zG_split (θ : ParG u) (hθ1 : ∀ s t, pg θ 1 s t = 0) {k : ℕ} (hk : k < u) (ξ : Fin u → ℝ) :
    zG mat tr σ φ u θ ξ ⟨k, hk⟩
      = ∑ i : Fin u, ecf mat tr θ k i * ξ i + dterm mat tr θ (stG mat tr σ φ u θ ξ) k := by
  have haR : ∀ {m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ), aRow mat tr θ S e s = e s := by
    intro m S e s
    simp [aRow, hθ1]
  rw [zG_rec mat tr σ φ hk, sum_ecf mat tr θ hk]
  simp only [gamRow, haR, dterm]
  have hs : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
        (pg θ 0 s s * eg ξ s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          pg θ 2 s t * sg (stG mat tr σ φ u θ ξ) 1 t else 0)) else 0)
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * eg ξ s))
          else 0) + ∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
        ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg (stG mat tr σ φ u θ ξ) 1 t else 0)
          else 0 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs <;> ring
  rw [hs]
  ring

lemma dterm_zero (θ : ParG u) (S : Fin u → Fin 2 → ℝ) {k : ℕ}
    (hc : ∀ s ≤ k, cls mat tr s = cls mat tr k → ∀ t < s, cls mat tr t = oppClass mat tr s → pg θ 2 s t = 0) :
    dterm mat tr θ S k = 0 := by
  unfold dterm
  rw [Finset.sum_eq_zero (fun s _ => ?_), Finset.sum_eq_zero (fun t _ => ?_), add_zero]
  · split_ifs with ht
    · rw [hc k le_rfl rfl t t.isLt ht, zero_mul]
    · rfl
  · split_ifs with hs
    · rw [Finset.sum_eq_zero (fun t _ => ?_), mul_zero, mul_zero]
      split_ifs with ht
      · rw [hc s s.isLt.le hs t t.isLt ht, zero_mul]
      · rfl
    · rfl

lemma isDG_dterm {j : Fin u} (θ : ParG u) (k : ℕ)
    (hD : ∀ t < k, cls mat tr t = oppClass mat tr k → IsDG j (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 t)) :
    IsDG j (fun ξ => dterm mat tr θ (stG mat tr σ φ u θ ξ) k) := by
  unfold dterm
  refine IsDG.add (IsDG.sum _ fun (s : Fin k) _ => IsDG.ite _ fun hs => IsDG.mul_const (IsDG.mul_const
    (IsDG.sum _ fun (t : Fin s) _ => IsDG.ite _ fun ht => IsDG.mul_const (hD t (t.isLt.trans s.isLt) ?_) _) _) _)
    (IsDG.sum _ fun (t : Fin k) _ => IsDG.ite _ fun ht => IsDG.mul_const (hD t t.isLt ht) _)
  rwa [← oppClass_eq_of_cls mat tr hs]

end Split

end TensorEngine.Programs.GenX.NonSmooth

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

/-! ### The row functions after one step -/

section Row

variable {c : Cfg}

private lemma N_eq_P (hT : c.T = 1) : c.N = c.P := by
  unfold N
  rw [hT, one_mul]

private lemma cut_of_lt {s : ℕ} (hs : s < c.P) : c.cut s = 0 := by
  unfold cut
  rw [Nat.div_eq_of_lt hs, Nat.mul_zero]

private lemma h1F_cut0 (u m : ℕ → ℝ) {s : ℕ} (hs : c.cut s = 0) :
    c.h1F u m s = ∑ j : Fin c.d, c.X (c.ex s) j * u j := by
  rw [h1F_range, hs]
  simp

private lemma h2F_cut0 (u m : ℕ → ℝ) {s : ℕ} (hs : c.cut s = 0) : c.h2F u m s = u (c.fIdx s) := by
  rw [h2F_range, hs]
  simp

private lemma vF_cut0 (u m : ℕ → ℝ) {s : ℕ} (hs : c.cut s = 0) : c.vF u m s = u c.d := by
  rw [vF_range, hs]
  simp

private lemma lt_P_of_lt_cut (hT : c.T = 1) {r s : ℕ} (hs : s < c.nb) (hr : r < c.cut s) : r < c.P := by
  have := c.cut_le_N hs
  have := c.N_eq_P hT
  omega

/-- h1 of a sub-step of the last step reads the gradient of the first step only through the transposed rows. -/
private lemma h1F_t1 (hT : c.T = 1) {s : ℕ} (hs : s < c.nb) (u m : ℕ → ℝ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j) - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (c.gram (c.ex r) (c.ex s) * (u (c.bIdx r) * c.dact (∑ j : Fin c.d, c.X (c.ex r) j * u j))) := by
  rw [h1F_range]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr0 : c.cut r = 0 := cut_of_lt (c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr))
  rw [h1F_cut0 u m hr0, hr0]
  simp

private lemma h2F_t1 (hT : c.T = 1) {s : ℕ} (hs : s < c.nb) (u m : ℕ → ℝ) :
    c.h2F u m s = u (c.fIdx s) - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (m (c.pIdx r s) * (c.dl (c.ex r) (m (c.outIdx r)) * u c.d * c.dact (u (c.fIdx r)))) := by
  rw [h2F_range]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr0 : c.cut r = 0 := cut_of_lt (c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr))
  unfold d2F
  rw [vF_cut0 u m hr0, h2F_cut0 u m hr0]

end Row

/-! ### The first step: the rows of the limit row map -/

section Rows

variable {c : Cfg}

/-- The limit parameters of the relu batch program at stage a. -/
private abbrev thL (c : Cfg) (a : ℕ) : GenX.ParG a :=
  thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K a

/-- The limit row map of the relu batch program at stage a. -/
private abbrev zL (c : Cfg) (a : ℕ) (ξ : Fin a → ℝ) : Fin a → ℝ :=
  zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thL a) ξ

/-- Its directions. -/
private abbrev sL (c : Cfg) (a : ℕ) (ξ : Fin a → ℝ) : Fin a → Fin 2 → ℝ :=
  stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thL a) ξ

private lemma cls_opp_fwd {t r : ℕ} (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.fIdx r)) :
    ∃ q, t = c.bIdx q ∧ q < c.N ∧ c.ex q < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_fIdx] at hm
  rw [c.tTr_fIdx] at htr
  exact c.bwd_of hm (Bool.eq_true_of_not_eq_false htr)

private lemma cls_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx q)) : ∃ q', t = c.bIdx q' ∧ q' < c.N ∧ c.ex q' < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.bwd_of hm htr

private lemma cls_opp_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.bIdx q)) : ∃ r, t = c.fIdx r := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.fwd_of hm (by simpa using htr)

/-- The columns of U and the readout weights have classes of their own. -/
private lemma cls_ne_of_lt_o {i k : ℕ} (hi : i < c.o) (hk : c.o ≤ k) :
    cls c.tMat c.tTr i ≠ cls c.tMat c.tTr k := by
  intro h
  have h1 := congrArg Fin.val ((GenX.cls_eq_iff _ _).1 h).1
  rw [c.tMat_val_of_lt hi] at h1
  have hK : c.o < c.K := by
    have := Nat.mul_pos c.bsz_pos (show 0 < c.nb from by unfold nb; have := c.P_pos; omega)
    unfold K
    omega
  unfold tMat at h1
  split_ifs at h1 with hW
  · simp at h1
  · simp only at h1
    omega

private lemma ecf_lt_o (θ : GenX.ParG a) {k i : ℕ} (hi : i < c.o) (hk : c.o ≤ k) :
    ecf c.tMat c.tTr θ k i = 0 := by
  simp [ecf, show i < k by omega, c.cls_ne_of_lt_o hi hk]

private lemma bIdx_lt_fIdx_iff {q r : ℕ} (h : c.bIdx q < c.fIdx r) : q < r := by
  by_contra hqr
  rcases (not_lt.1 hqr).lt_or_eq with h' | h'
  · have := c.fIdx_lt_fIdx h'
    have := c.fIdx_lt_bIdx q
    omega
  · have := c.fIdx_lt_bIdx q
    subst h'
    omega

private lemma bIdx_lt_bIdx_iff {q r : ℕ} (h : c.bIdx q < c.bIdx r) : q < r := by
  by_contra hqr
  rcases (not_lt.1 hqr).lt_or_eq with h' | h'
  · have := c.bIdx_lt_bIdx h'
    omega
  · subst h'
    omega

section InvFwd

variable (hl : ∀ b, Lip (c.dl b))
include hl

/-- A use of W of the class of the forward use of an earlier sub-step either inverts its pivot in the limit
    parameters, or has a zero entry on it. -/
private lemma inv_fwd {a k s : ℕ} (hs : s < k) (hk : k < a) (hKk : k < c.K)
    (hm : c.tMat k = c.tMat s) :
    pg (c.thL a) 3 s s * pg (c.thL a) 0 s s = 1 ∨ pg (c.thL a) 0 k s = 0 := by
  have hφ := tPhiE_wf hl
  have hsk1 : s < k + 1 := hs.trans (Nat.lt_succ_self k)
  have e3 : pg (c.thL a) 3 s s = pg (c.thL k) 3 s s :=
    pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ hk.le 3 hs hs
  have e3' := pg_star_inv_pw c.tMat c.tTr (fun _ => 1) (eψ := c.tPsiE) hφ hs hKk hm
  have e0a : pg (c.thL a) 0 s s = pg (c.thL k) 0 s s :=
    pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ hk.le 0 hs hs
  have e0b : pg (c.thL k) 0 s s = cholRec (cls c.tMat c.tTr)
      (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) k (c.thL k)) s s :=
    pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hs le_rfl
  rw [e3, e3', ← e0b, ← e0a]
  by_cases hx : pg (c.thL a) 0 s s = 0
  · right
    have h1 : pg (c.thL a) 0 k s = pg (c.thL (k + 1)) 0 k s :=
      pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hk) 0 (Nat.lt_succ_self k) hsk1
    have h2 : pg (c.thL a) 0 s s = pg (c.thL (k + 1)) 0 s s :=
      pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hk) 0 hsk1 hsk1
    rw [h1, pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ (Nat.lt_succ_self k) hs.le]
    refine cholRec_eq_zero_of_diag _ _ hs ?_
    rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hsk1 le_rfl, ← h2, hx]
  · left
    exact inv_mul_cancel₀ hx

end InvFwd

section Dirs

private lemma pb_zL (hl : ∀ b, Lip (c.dl b)) {a i : ℕ} (hi : i < a) : PB fun ξ : Fin a → ℝ => c.zL a ξ ⟨i, hi⟩ :=
  pb_stG c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) a (c.thL a) ⟨i, hi⟩ 0

private lemma pb_eg_zL (hl : ∀ b, Lip (c.dl b)) {a i : ℕ} : PB fun ξ : Fin a → ℝ => eg (c.zL a ξ) i := by
  by_cases hi : i < a
  · simpa only [eg_apply _ hi] using c.pb_zL hl hi
  · simpa only [eg, hi, dite_false] using PB.const (m := a) 0

private lemma nb_of_lt_P (hT : c.T = 1) {r : ℕ} (hr : r < c.P) : r < c.nb := by
  have := c.N_eq_P hT
  unfold nb
  omega

/-- **Step 0: the Ż coefficients of a forward use vanish.** The covariance of the earlier backward coordinates with
    the residual of relu(h1_r) is 0 (`zdot_fwd_bwd`, the step has no earlier gradient). -/
private lemma zdot_step0 (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a r : ℕ} (hr : r < c.P) (hra : c.fIdx r < a) {t : ℕ} (ht : t < c.fIdx r)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.fIdx r)) : pg (c.thL a) 2 (c.fIdx r) t = 0 := by
  obtain ⟨q, rfl, -, -⟩ := c.cls_opp_fwd hc
  exact c.zdot_fwd_bwd hact hdact hl (c.nb_of_lt_P hT hr) (c.bIdx_lt_fIdx_iff ht)
    (Or.inl (by rw [cut_of_lt hr]; exact Nat.zero_le _)) hra

/-- **Step 0: the forward G-vars do not read the readout coordinate** (they are linear in the forward coordinates). -/
private lemma zL_fwd_ind (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q : ℕ} (hq : q < c.P) (hqa : c.fIdx q < a) (hda : c.d < a) (ξ : Fin a → ℝ) (x : ℝ) :
    c.zL a (Function.update ξ ⟨c.d, hda⟩ x) ⟨c.fIdx q, hqa⟩ = c.zL a ξ ⟨c.fIdx q, hqa⟩ := by
  have hθ1 : ∀ s t, pg (c.thL a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  have hD : ∀ ζ : Fin a → ℝ, dterm c.tMat c.tTr (c.thL a) (c.sL a ζ) (c.fIdx q) = 0 := fun ζ => by
    refine dterm_zero _ _ fun s hs hcs t hts hct => ?_
    obtain ⟨r', rfl⟩ := c.cls_fwd hcs
    have hr' : r' ≤ q := by
      by_contra h
      have := c.fIdx_lt_fIdx (not_le.1 h)
      omega
    exact c.zdot_step0 hT hact hdact hl (hr'.trans_lt hq) (by omega) hts hct
  unfold zL
  rw [zG_split (c.thL a) hθ1 hqa, zG_split (c.thL a) hθ1 hqa]
  rw [show dterm c.tMat c.tTr (c.thL a) (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thL a)
    (Function.update ξ ⟨c.d, hda⟩ x)) (c.fIdx q) = 0 from hD _, hD ξ, add_zero, add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i = (⟨c.d, hda⟩ : Fin a)
  · subst hi
    rw [c.ecf_lt_o _ (show c.d < c.o by unfold o; omega) (c.o_le_fIdx q), zero_mul, zero_mul]
  · rw [Function.update_of_ne hi]

/-- **The input of a backward use of step 0**: δh2 = ℓ'(f) v_0 relu'(h2), v_0 the readout coordinate. -/
private lemma inp_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) {q a : ℕ} (hq : q < c.P)
    (hqB : c.ex q < c.B) (θ : GenX.ParG a) (hba : c.bIdx q ≤ a) (Z : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.bIdx q) Z
      = c.dl (c.ex q) (pg θ 4 (c.outIdx q) (c.outIdx q)) * eg Z c.d * heav (eg Z (c.fIdx q)) := by
  have hqN : q < c.N := by rw [c.N_eq_P hT]; exact hq
  unfold inpM
  simp only [hba, ↓reduceDIte]
  rw [pwFun_tPhiE hact hdact, c.tPhi_bIdx hqN hqB]
  unfold d2F
  rw [vF_cut0 _ _ (cut_of_lt hq), h2F_cut0 _ _ (cut_of_lt hq), hdact, eg_castLE hba Z (c.d_lt_bIdx q),
    eg_castLE hba Z ((c.fIdx_lt_bIdx q)), eg_apply _ (c.outIdx_lt_bIdx q), one_mul]

private lemma isDG_inp_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {q a : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hba : c.bIdx q ≤ a) (hfa : c.fIdx q < a) (hda : c.d < a) :
    IsDG (⟨c.d, hda⟩ : Fin a) (fun ξ => inpM (fun _ => 1) (pwFun c.tPhiE) (c.thL a) a (c.bIdx q) (c.zL a ξ)) := by
  refine ⟨fun ξ => c.dl (c.ex q) (pg (c.thL a) 4 (c.outIdx q) (c.outIdx q)) * heav (eg (c.zL a ξ) (c.fIdx q)),
    (PB.const _).mul (PB.heav (c.pb_eg_zL hl).1), fun ξ x => ?_, fun ξ => ?_⟩
  · simp only [eg_apply _ hfa, c.zL_fwd_ind hT hact hdact hl hq hfa hda]
  · beta_reduce
    rw [c.inp_bwd hT hact hdact hq hqB _ hba, eg_apply _ hda]
    have := c.zE_col (a := a) (j := c.d) le_rfl hda ξ
    simp only [zL, this]
    ring

private lemma isDG_sg_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a : ℕ} (hda : c.d < a) : ∀ q, q < c.P → c.ex q < c.B → c.bIdx q < a →
      IsDG (⟨c.d, hda⟩ : Fin a) (fun ξ => sg (c.sL a ξ) 1 (c.bIdx q)) := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
  intro hq hqB hqa
  have hqN : q < c.N := by rw [c.N_eq_P hT]; exact hq
  have hrec : (fun ξ : Fin a → ℝ => sg (c.sL a ξ) 1 (c.bIdx q)) = fun ξ => pg (c.thL a) 3 (c.bIdx q) (c.bIdx q) *
      (inpM (fun _ => 1) (pwFun c.tPhiE) (c.thL a) a (c.bIdx q) (c.zL a ξ) - ∑ t : Fin (c.bIdx q),
        if cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx q) then pg (c.thL a) 0 (c.bIdx q) t * sg (c.sL a ξ) 1 t
        else 0) := funext fun ξ => sg_dir_rec _ _ _ _ hqa _ ξ
  rw [hrec]
  refine IsDG.mul_const (IsDG.sub (c.isDG_inp_bwd hT hact hdact hl hq hqB hqa.le
    ((c.fIdx_lt_bIdx q).trans hqa) hda) (IsDG.sum _ fun (t : Fin (c.bIdx q)) _ => IsDG.ite _ fun hc =>
      IsDG.mul_const ?_ _)) _
  obtain ⟨q', hq', hN', hB'⟩ := c.cls_bwd hqN hqB hc
  have hlt : q' < q := c.bIdx_lt_bIdx_iff (hq' ▸ t.isLt)
  rw [hq']
  exact ih q' hlt (hlt.trans hq) hB' (hq' ▸ t.isLt |>.trans hqa)

/-- **Step 0: the Ż coefficients of a backward use vanish.** The covariance of a forward coordinate with the residual
    of δh2 is 0: the residual is ξ_d times a function of the forward coordinates (E ξ_d = 0). -/
private lemma zdot_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q t : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hqa : c.bIdx q < a) (ht : t < c.bIdx q)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.bIdx q)) : pg (c.thL a) 2 (c.bIdx q) t = 0 := by
  have hqN : q < c.N := by rw [c.N_eq_P hT]; exact hq
  obtain ⟨r, hr⟩ := c.cls_opp_bwd hqN hqB hc
  have hda : c.d < c.bIdx q := c.d_lt_bIdx q
  have hdt : c.d < t := hr ▸ c.d_lt_fIdx r
  rw [pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hqa) 2 (Nat.lt_succ_self _)
    (ht.trans (Nat.lt_succ_self _))]
  show pg (growP (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.bIdx q)) _) 2
    (c.bIdx q) t = 0
  rw [GenX.pg_growP_new _ _ 2 (ht.trans (Nat.lt_succ_self _))]
  simp only [GenX.newRowStar, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  split_ifs
  have hcoord : ∀ {F : (Fin (c.bIdx q) → ℝ) → ℝ}, IsDG (⟨c.d, hda⟩ : Fin (c.bIdx q)) F →
      ∫ ξ, GenX.aRow c.tMat c.tTr (c.thL (c.bIdx q)) (c.sL (c.bIdx q) ξ) (eg ξ) t * F ξ ∂stdPi (c.bIdx q) = 0 :=
    fun hF => by
      simp_rw [GenX.aRow_star, eg_apply _ ht]
      exact hF.integral_coord_mul fun h => by
        have := congrArg Fin.val h
        simp only at this
        omega
  rw [hcoord (c.isDG_inp_bwd hT hact hdact hl hq hqB le_rfl (c.fIdx_lt_bIdx q) hda), zero_sub, neg_eq_zero]
  refine Finset.sum_eq_zero fun u _ => ?_
  split_ifs with hu
  · obtain ⟨q', hq', hN', hB'⟩ := c.cls_bwd hqN hqB hu
    have hlt : q' < q := c.bIdx_lt_bIdx_iff (hq' ▸ u.isLt)
    rw [hcoord (F := fun ξ => sg (c.sL (c.bIdx q) ξ) 1 u) (by
      rw [hq']
      exact c.isDG_sg_bwd hT hact hdact hl hda q' (hlt.trans hq) hB' (hq' ▸ u.isLt)), mul_zero]
  · rfl

/-- **Step 0: the backward G-vars are linear in the backward coordinates** (the Ż terms vanish). -/
private lemma zL_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hqa : c.bIdx q < a) (ξ : Fin a → ℝ) :
    c.zL a ξ ⟨c.bIdx q, hqa⟩ = ∑ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.bIdx q) i * ξ i := by
  have hqN : q < c.N := by rw [c.N_eq_P hT]; exact hq
  have hθ1 : ∀ s t, pg (c.thL a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  unfold zL
  rw [zG_split (c.thL a) hθ1 hqa, dterm_zero _ _ fun s hs hcs t hts hct => ?_, add_zero]
  obtain ⟨q', rfl, hN', hB'⟩ := c.cls_bwd hqN hqB hcs
  have hle : q' ≤ q := by
    by_contra h
    have := c.bIdx_lt_bIdx (not_le.1 h)
    omega
  exact c.zdot_bwd hT hact hdact hl (hle.trans_lt hq) hB' (by omega) hts hct

end Dirs

/-! ### h1 as a form -/

/-- The input of example b as a coefficient vector on the Gaussian coordinates (0 beyond the first d). -/
private def Xv (c : Cfg) (a b : ℕ) : Fin a → ℝ := fun j => if j.val < c.d then c.X b j else 0

private lemma Xv_of_ge {a b : ℕ} {j : Fin a} (hj : c.d ≤ j.val) : c.Xv a b j = 0 := by
  simp [Xv, not_lt.2 hj]

private lemma sum_Xv {a : ℕ} (hda : c.d < a) (b : ℕ) (ξ : Fin a → ℝ) :
    ∑ j : Fin c.d, c.X b j * eg (c.zL a ξ) j = ∑ j : Fin a, c.Xv a b j * ξ j := by
  set g : ℕ → ℝ := fun j => (if j < c.d then c.X b j else 0) * eg ξ j with hg
  have hZ : ∀ j : ℕ, j < c.d → eg (c.zL a ξ) j = eg ξ j := fun j hj => by
    rw [eg_apply _ (hj.trans hda), eg_apply _ (hj.trans hda)]
    exact c.zE_col (a := a) (j := j) hj.le (hj.trans hda) ξ
  have h1 : ∑ j : Fin c.d, c.X b j * eg (c.zL a ξ) j = ∑ j ∈ Finset.range c.d, g j := by
    rw [← Fin.sum_univ_eq_sum_range g c.d]
    exact Finset.sum_congr rfl fun j _ => by simp [hg, hZ j j.isLt]
  have h2 : ∑ j : Fin a, c.Xv a b j * ξ j = ∑ j ∈ Finset.range a, g j := by
    rw [← Fin.sum_univ_eq_sum_range g a]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [hg, Xv, eg_apply ξ j.isLt]
  rw [h1, h2]
  refine Finset.sum_subset (Finset.range_mono hda.le) fun j _ hj => ?_
  have : ¬ j < c.d := by simpa using hj
  simp [hg, this]

private lemma o_lt_of_bS {s a : ℕ} (ha : c.bS (c.cut s) ≤ a) : c.d < a := by
  have := c.o_le_bS (c.cut s)
  unfold o at this
  omega

/-- The coefficient functions of h1_s as a form: the step relu'(h1_r) of the first step, weighted. -/
private def hform (c : Cfg) (a s r : ℕ) (ξ : Fin a → ℝ) : ℝ :=
  c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) * heav (∑ j, c.Xv a (c.ex r) j * ξ j)

/-- The backward G-var of the sub-step r as a linear form of the Gaussian coordinates. -/
private def lform (c : Cfg) (a r : ℕ) (i : Fin a) : ℝ := ecf c.tMat c.tTr (c.thL a) (c.bIdx r) i

/-- **h1 of the last step is a form of the Gaussian coordinates**: the first layer, minus the batch gradient, whose
    backward G-vars are linear in the backward coordinates. -/
private lemma h1_form (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (m : ℕ → ℝ) (ξ : Fin a → ℝ) :
    c.h1F (eg (c.zL a ξ)) m s = formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ := by
  unfold hform lform
  have hda := c.o_lt_of_bS ha
  rw [c.h1F_t1 hT hs, c.sum_Xv hda]
  have hsw : ∑ i : Fin a, formB (Finset.range (c.cut s)) (fun r ξ => c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) *
      heav (∑ j, c.Xv a (c.ex r) j * ξ j)) (fun r i => ecf c.tMat c.tTr (c.thL a) (c.bIdx r) i) i ξ * ξ i
      = ∑ r ∈ Finset.range (c.cut s), c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) *
        heav (∑ j, c.Xv a (c.ex r) j * ξ j) * ∑ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.bIdx r) i * ξ i := by
    unfold formB
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  unfold formF
  rw [hsw]
  congr 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr' := Finset.mem_range.1 hr
  by_cases hB : c.ex r < c.B
  · have hrP : r < c.P := c.lt_P_of_lt_cut hT hs hr'
    have hba : c.bIdx r < a := (c.bIdx_lt_bS hr').trans_le ha
    rw [hdact, c.sum_Xv hda, eg_apply _ hba, c.zL_bwd hT hact hdact hl hrP hB hba ξ]
    ring
  · rw [c.wt_of_ge (not_lt.1 hB)]
    simp

/-- The hypotheses of `stdPi_form_null` for h1_s. -/
private lemma h1_form_hyps {s a : ℕ} (hda : c.d < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    (∃ j, c.Xv a (c.ex s) j ≠ 0) ∧ (∀ j : Fin a, c.d ≤ j.val → c.Xv a (c.ex s) j = 0) ∧
      (∀ r, Measurable (c.hform a s r)) ∧
      (∀ r ξ (i : Fin a) x, c.d ≤ i.val → c.hform a s r (Function.update ξ i x) = c.hform a s r ξ) ∧
      ∀ r (i : Fin a), i.val < c.d → c.lform a r i = 0 := by
  have hlin : ∀ r, Measurable fun ξ : Fin a → ℝ => ∑ j, c.Xv a (c.ex r) j * ξ j := fun r =>
    Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_pi_apply j)
  refine ⟨?_, fun j hj => c.Xv_of_ge hj, fun r => measurable_const.mul (PB.heav (hlin r)).1,
    fun r ξ i x hi => ?_, fun r i hi => c.ecf_lt_o _ (by unfold o; omega) (c.o_le_bIdx r)⟩
  · obtain ⟨j, hj⟩ := hX
    exact ⟨⟨j, j.isLt.trans hda⟩, by simpa [Xv] using hj⟩
  · unfold hform
    rw [lin_update, c.Xv_of_ge hi, zero_mul, add_zero]

/-- **No atom of h1 after one step** (nonzero input). -/
private lemma null_h1 (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | c.h1F (eg (c.zL a ξ)) m s = 0} = 0 := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := c.h1_form_hyps (s := s) (c.o_lt_of_bS ha) hX
  have : {ξ : Fin a → ℝ | c.h1F (eg (c.zL a ξ)) m s = 0}
      = {ξ | formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ = 0} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, c.h1_form hT hact hdact hl hs ha m]
  rw [this]
  exact stdPi_form_null h1 h2 h3 h4 h5

/-- **h1 after one step is positive with positive probability** (nonzero input). -/
private lemma pos_h1 (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | 0 < c.h1F (eg (c.zL a ξ)) m s} ≠ 0 := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := c.h1_form_hyps (s := s) (c.o_lt_of_bS ha) hX
  have : {ξ : Fin a → ℝ | 0 < c.h1F (eg (c.zL a ξ)) m s}
      = {ξ | 0 < formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, c.h1_form hT hact hdact hl hs ha m]
  rw [this]
  exact stdPi_form_pos h1 h2 h3 h4 h5

/-! ### h2 after one step -/

/-- The input of a forward use is relu of h1 (any parameters). -/
private lemma inp_fwd (hact : c.act = Ops.relu) (hdact : c.dact = heav) {s a : ℕ} (hs : s < c.nb) (hsa : c.fIdx s ≤ a)
    (θ : GenX.ParG a) (Z : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx s) Z
      = Ops.relu (c.h1F (eg Z) (eg (fun b : Fin (c.fIdx s) => pg θ 4 b b)) s) := by
  unfold inpM
  simp only [hsa, ↓reduceDIte]
  rw [pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact, one_mul]
  congr 1
  refine c.h1F_congr_cut _ _ _ _ s hs (fun i hi => ?_) fun b _ => rfl
  exact eg_castLE hsa Z (hi.trans_le ((c.bS_le_bS (c.cut_le s)).trans (c.bS_le_fIdx s)))

private lemma bS_cut_le_fIdx (s : ℕ) : c.bS (c.cut s) ≤ c.fIdx s := (c.bS_le_bS (c.cut_le s)).trans (c.bS_le_fIdx s)

/-- **The Gram diagonal of the forward use of a sub-step is positive.** -/
private lemma gram_pos (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    0 < GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thL a) (c.fIdx s) (c.fIdx s) := by
  have hφ := tPhiE_wf hl
  set f : (Fin a → ℝ) → ℝ := fun ξ => inpM (fun _ => 1) (pwFun c.tPhiE) (c.thL a) a (c.fIdx s) (c.zL a ξ) with hf
  have hfp : PB f := pb_inp_zG c.tMat c.tTr (fun _ => 1) hφ _ _
  have hint := hfp.integrable_mul hfp
  unfold GenX.gramG
  show 0 < ∫ ξ, f ξ * f ξ ∂(stdPi a)
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg _) hint, pos_iff_ne_zero]
  refine fun h0 => c.pos_h1 hT hact hdact hl hs (a := a) (c.bS_cut_le_fIdx s |>.trans hfa.le) hX
    (eg (fun b : Fin (c.fIdx s) => pg (c.thL a) 4 b b)) (measure_mono_null (fun ξ hξ => ?_) h0)
  have hξ' : 0 < c.h1F (eg (c.zL a ξ)) (eg (fun b : Fin (c.fIdx s) => pg (c.thL a) 4 b b)) s := hξ
  simp only [Function.mem_support, hf, c.inp_fwd hact hdact hs hfa.le, Ops.relu, ne_eq, mul_self_eq_zero]
  rw [max_eq_left hξ'.le]
  exact hξ'.ne'

/-- **The limit row of the forward use of a sub-step is nonzero** (nonzero input): its Gram diagonal is positive,
    so the Cholesky row has a nonzero entry. -/
private lemma row_ne (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    ∃ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.fIdx s) i ≠ 0 := by
  have hφ := tPhiE_wf hl
  have hKk : c.fIdx s < c.K := c.fIdx_lt_K hs
  by_contra hall
  push Not at hall
  refine cholRec_diag_ne (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thL a))
    (k := c.fIdx s) (fun t ht hc => ?_) (c.gram_pos hT hact hdact hl hs hfa hX) ?_
  · rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hfa ht.le]
    obtain ⟨r', rfl⟩ := c.cls_fwd hc
    rcases inv_fwd hl ht hfa hKk (by rw [c.tMat_fIdx, c.tMat_fIdx]) with h | h
    · have := hall ⟨c.fIdx r', ht.trans hfa⟩
      simpa [ecf, ht, hc, h] using this
    · exact h
  · rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hfa le_rfl]
    have := hall ⟨c.fIdx s, hfa⟩
    simpa [ecf] using this

/-- **No atom of h2 after one step** (nonzero input): h2_s is a nonzero linear form plus ξ_d times a function that does
    not read ξ_d. -/
private lemma null_h2 (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | c.h2F (eg (c.zL a ξ)) m s = 0} = 0 := by
  have hda : c.d < a := (c.d_lt_fIdx s).trans hfa
  set jd : Fin a := ⟨c.d, hda⟩ with hjd
  have hθ1 : ∀ s t, pg (c.thL a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  have hD : IsDG jd (fun ξ => dterm c.tMat c.tTr (c.thL a) (c.sL a ξ) (c.fIdx s)) := by
    refine isDG_dterm _ _ fun t ht hc => ?_
    obtain ⟨q, rfl, hqN, hqB⟩ := c.cls_opp_fwd hc
    exact c.isDG_sg_bwd hT hact hdact hl hda q (by rw [← c.N_eq_P hT]; exact hqN) hqB (ht.trans hfa)
  obtain ⟨GD, hGD, hGDi, hGDe⟩ := hD
  have hsplit : ∀ ξ : Fin a → ℝ, eg (c.zL a ξ) (c.fIdx s)
      = ∑ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.fIdx s) i * ξ i + ξ jd * GD ξ := fun ξ => by
    rw [eg_apply _ hfa]
    unfold zL
    rw [zG_split (c.thL a) hθ1 hfa ξ, show dterm c.tMat c.tTr (c.thL a) (c.sL a ξ) (c.fIdx s) = ξ jd * GD ξ from hGDe ξ]
  set B : (Fin a → ℝ) → ℝ := fun ξ => GD ξ - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (m (c.pIdx r s) * (c.dl (c.ex r) (m (c.outIdx r)) * heav (eg (c.zL a ξ) (c.fIdx r)))) with hB
  have hr : ∀ r ∈ Finset.range (c.cut s), r < c.P ∧ c.fIdx r < a := fun r hr =>
    ⟨c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr),
      (c.fIdx_lt_fIdx (c.lt_of_cut (Finset.mem_range.1 hr))).trans hfa⟩
  have hBm : Measurable B := by
    refine hGD.1.sub (measurable_const.mul (Finset.measurable_sum _ fun r _ => measurable_const.mul
      (measurable_const.mul (measurable_const.mul (PB.heav (c.pb_eg_zL hl (a := a) (i := c.fIdx r)).1).1))))
  have hBj : ∀ ξ x, B (Function.update ξ jd x) = B ξ := fun ξ x => by
    simp only [hB, hGDi]
    congr 2
    refine Finset.sum_congr rfl fun r hr' => ?_
    obtain ⟨hrP, hra⟩ := hr r hr'
    simp only [eg_apply _ hra, hjd, c.zL_fwd_ind hT hact hdact hl hrP hra hda]
  have hid : ∀ ξ : Fin a → ℝ, c.h2F (eg (c.zL a ξ)) m s
      = ∑ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.fIdx s) i * ξ i + ξ jd * B ξ := fun ξ => by
    rw [c.h2F_t1 hT hs, hsplit ξ, eg_apply _ hda]
    have : c.zL a ξ ⟨c.d, hda⟩ = ξ jd := c.zE_col (a := a) (j := c.d) le_rfl hda ξ
    rw [this]
    simp only [hB, hdact]
    rw [Finset.mul_sum, mul_sub, Finset.mul_sum, ← add_sub_assoc]
    congr 1
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => by ring
  have : {ξ : Fin a → ℝ | c.h2F (eg (c.zL a ξ)) m s = 0} =
      {ξ | ∑ i : Fin a, ecf c.tMat c.tTr (c.thL a) (c.fIdx s) i * ξ i + ξ jd * B ξ = 0} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, hid]
  rw [this]
  exact stdPi_lin_add_null (c.row_ne hT hact hdact hl hs hfa hX) jd
    (c.ecf_lt_o _ (show c.d < c.o by unfold o; omega) (c.o_le_fIdx s)) hBm hBj

/-! ### The assembly of `KinksOK` from the atoms of h1 and h2 -/

section Assembly

private lemma stepOf_lt_nb {k : ℕ} (hK : k < c.K) : c.stepOf k < c.nb := by
  have hpos : 0 < c.bsz * c.nb := Nat.mul_pos c.bsz_pos (by unfold nb; have := c.P_pos; omega)
  unfold stepOf
  rw [Nat.div_lt_iff_lt_mul c.bsz_pos]
  unfold K at hK
  rw [Nat.mul_comm]
  omega

private lemma stepOf_le_nb {k : ℕ} (hK : k ≤ c.K) : c.stepOf k ≤ c.nb := by
  have : c.stepOf k < c.nb ∨ k = c.K := by
    rcases hK.lt_or_eq with h | h
    · exact Or.inl (c.stepOf_lt_nb h)
    · exact Or.inr h
  rcases this with h | rfl
  · exact h.le
  · unfold stepOf K o
    rw [Nat.add_sub_cancel_left, Nat.mul_div_cancel_left _ c.bsz_pos]

private lemma stepOf_lt_nb_of_pos {k : ℕ} (hk : c.o ≤ k) (hK : k ≤ c.K) (hp : 0 < c.posOf k) : c.stepOf k < c.nb := by
  by_contra h
  have h1 := c.bsz_mul_le (not_lt.1 h)
  have h2 := c.decode hk
  unfold K at hK
  omega

private lemma bS_stepOf_le {k : ℕ} (hk : c.o ≤ k) : c.bS (c.stepOf k) ≤ k := by
  have := c.decode hk
  unfold bS
  omega

private lemma nk_d2E_of {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {a : ℕ} {v : Ω → Fin (a + a) → ℝ} (s : ℕ)
    (h0 : ∀ r < c.cut s, μ {ω | (c.h2E a r).eval (v ω) = 0} = 0) (hs : μ {ω | (c.h2E a s).eval (v ω) = 0} = 0) :
    (c.d2E a s).NoKinkAtom μ v :=
  nk_mul2E (nk_mul2E (nk_fnE _ (nk_momE _)) (nk_vE_of s h0)) (nk_step (nk_h2E_of s h0) hs)

variable (h1n : ∀ r, r < c.nb → ∀ a, c.bS (c.cut r) ≤ a →
    stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} = 0)
  (h2n : ∀ r, r < c.nb → ∀ a, c.fIdx r < a → stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} = 0)
include h1n h2n

/-- **`KinksOK` from the atoms of h1 and h2**: every kink of every instruction and every moment is a step of some
    h1_r (no atom at stages from bS (cut r)) or h2_r (no atom at stages after fIdx r). -/
private theorem kinksOK_of_atoms : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K := by
  have hcut : ∀ {r s : ℕ}, r < c.cut s → c.bS (c.cut r) ≤ c.bS s := fun {r s} hr =>
    (c.bS_le_bS (c.cut_le r)).trans (c.bS_le_bS (c.lt_of_cut hr).le)
  constructor
  · intro a ha
    unfold tPhiE
    split_ifs with h1 h2
    · have hs := c.stepOf_lt_nb ha
      have hdec : a = c.fIdx (c.stepOf a) := by
        have := c.decode h1.1
        rw [h1.2] at this
        unfold fIdx
        omega
      refine nk_reluE (nk_h1E_of _ fun r hr => h1n r (c.cut_lt_nb hr hs) a ?_)
      exact (hcut hr).trans ((c.bS_le_fIdx _).trans hdec.ge)
    · have hs := c.stepOf_lt_nb ha
      have hdec : a = c.bIdx (c.stepOf a) := by
        have := c.decode h2.1
        rw [h2.2.1] at this
        unfold bIdx
        omega
      have hf : ∀ r ≤ c.stepOf a, c.fIdx r < a := fun r hr => by
        rw [hdec]
        rcases hr.lt_or_eq with h | h
        · exact (c.fIdx_lt_fIdx h).trans (c.fIdx_lt_bIdx _)
        · rw [h]
          exact c.fIdx_lt_bIdx _
      exact nk_d2E_of _ (fun r hr => h2n r (c.cut_lt_nb hr hs) a (hf r (c.lt_of_cut hr).le))
        (h2n _ hs a (hf _ le_rfl))
    · exact noKink_cstE _ _ 1
  · intro b hb
    have hs := c.stepOf_le_nb hb
    unfold tPsiE
    split_ifs with h1 h2 h3
    · have hbS := c.bS_stepOf_le h1.1
      have hr1 : c.posOf b < c.stepOf b := lt_of_lt_of_le h1.2.2 (c.cut_le _)
      refine nk_mul2E (nk_reluE (nk_h1E_of _ fun r hr => h1n r ?_ b ?_))
        (nk_reluE (nk_h1E_of _ fun r hr => h1n r ?_ b ?_))
      · have := c.lt_of_cut hr
        omega
      · exact (hcut hr).trans ((c.bS_le_bS (hr1.le)).trans hbS)
      · have := c.lt_of_cut hr
        omega
      · exact (hcut hr).trans hbS
    · have hpos : 0 < c.posOf b := by rw [h2.2]; omega
      have hs' := c.stepOf_lt_nb_of_pos h2.1 hb hpos
      have hdec : b = c.outIdx (c.stepOf b) := by
        have := c.decode h2.1
        rw [h2.2] at this
        unfold outIdx
        omega
      have hf : ∀ r < c.cut (c.stepOf b), c.fIdx r < b := fun r hr => by
        rw [hdec]
        exact (c.fIdx_lt_fIdx (c.lt_of_cut hr)).trans (c.fIdx_lt_outIdx _)
      exact nk_mul2E (nk_vE_of _ fun r hr => h2n r (c.cut_lt_nb hr hs') b (hf r hr))
        (nk_reluE (nk_h2E_of _ fun r hr => h2n r (c.cut_lt_nb hr hs') b (hf r hr)))
    · have hpos : 0 < c.posOf b := by omega
      have hs' := c.stepOf_lt_nb_of_pos h3.1 hb hpos
      have hdec := c.decode h3.1
      have hfs : c.fIdx (c.stepOf b) < b := by
        unfold fIdx
        omega
      have hr1 : c.posOf b - (c.N + 2) < c.stepOf b := c.lt_of_cut h3.2.2.2
      have hr1nb : c.posOf b - (c.N + 2) < c.nb := hr1.trans hs'
      have hf1 : ∀ r ≤ c.posOf b - (c.N + 2), c.fIdx r < b := fun r hr =>
        ((c.fIdx_lt_fIdx (hr.trans_lt hr1)).trans hfs)
      refine nk_mul2E (nk_d2E_of _ (fun r hr => h2n r ((c.lt_of_cut hr).trans hr1nb) b (hf1 r (c.lt_of_cut hr).le))
        (h2n _ hr1nb b (hf1 _ le_rfl)))
        (nk_d2E_of _ (fun r hr => h2n r (c.cut_lt_nb hr hs') b ((c.fIdx_lt_fIdx (c.lt_of_cut hr)).trans hfs))
        (h2n _ hs' b hfs))
    · exact noKink_cstE _ _ 0

end Assembly

section Final

variable (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
include hT hact hdact hl

private lemma atom_h1 {r a : ℕ} (hr : r < c.nb) (ha : c.bS (c.cut r) ≤ a) (hX : ∃ j : Fin c.d, c.X (c.ex r) j ≠ 0) :
    stdPi a {ξ | (c.h1E a r).eval (c.lpt a ξ) = 0} = 0 := by
  have := c.null_h1 hT hact hdact hl hr ha hX (eg fun b : Fin a => momStar c.tMat c.tTr (fun _ => 1)
    (pwFun c.tPhiE) (pwFun c.tPsiE) c.K b)
  convert this using 2
  ext ξ
  simp only [Set.mem_ofPred_eq]
  unfold lpt
  rw [limPt_eq, eval_h1E hact hdact]

private lemma atom_h2 {r a : ℕ} (hr : r < c.nb) (hfa : c.fIdx r < a) (hX : ∃ j : Fin c.d, c.X (c.ex r) j ≠ 0) :
    stdPi a {ξ | (c.h2E a r).eval (c.lpt a ξ) = 0} = 0 := by
  have := c.null_h2 hT hact hdact hl hr hfa hX (eg fun b : Fin a => momStar c.tMat c.tTr (fun _ => 1)
    (pwFun c.tPhiE) (pwFun c.tPsiE) c.K b)
  convert this using 2
  ext ξ
  simp only [Set.mem_ofPred_eq]
  unfold lpt
  rw [limPt_eq, eval_h2E hact hdact]

/-- **One step of the relu batch program has no atom at its kinks when every input is nonzero**, for any batch (repeated
    inputs, conflicting labels, vanishing ℓ'), evaluation inputs included, and no freshness hypothesis. -/
theorem kinksOK_one_step (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K :=
  kinksOK_of_atoms
    (fun _ hr _ ha => c.atom_h1 hT hact hdact hl hr ha (hX _ (Nat.mod_lt _ c.P_pos)))
    (fun _ hr _ hfa => c.atom_h2 hT hact hdact hl hr hfa (hX _ (Nat.mod_lt _ c.P_pos)))

end Final

end Rows

/-- **One training step of the relu batch program: `KinksOK` holds exactly when every input is nonzero.** For T = 1 the
    no-atom hypothesis of the piecewise master theorem needs only the nonzero-input condition of
    `not_kinksOK_of_zero_input`, whatever the batch (repeated or dependent inputs, conflicting labels, ℓ' vanishing). -/
theorem batch_relu_kinksOK_one_step {c : Cfg} (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, Lip (c.dl b)) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K ↔ ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0 :=
  ⟨fun hKO b hb => by
    by_contra h
    exact c.not_kinksOK_of_zero_input (by omega) hb (fun j => by
      by_contra hj
      exact h ⟨j, hj⟩) hKO,
   c.kinksOK_one_step hT hact hdact hl⟩

end Cfg

end TensorEngine.BatchLimit
