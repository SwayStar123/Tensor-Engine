/- Rank-based tail constants: a sum with at most m' nonzero terms costs `rSum m'` (`CvR.sum_ite`), the empirical Cholesky
   entry (a, b) needs `rChol` only to depth rank b + 1 (`cholRec_cvr_rank`; rank = earlier uses of the class), and the
   parameter norm after one more instruction is a union bound over the entries the new row adds (`CvR.union_norm`). -/
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.RatesGeneral.TailChol

open MeasureTheory TensorEngine.Programs

noncomputable section

namespace TensorEngine.RatesGen

/-! ### Union bounds over a finite family of events -/

lemma measure_finset_iUnion_ofReal {α ι : Type*} [MeasurableSpace α] (ν : Measure α) (E : ι → Set α)
    (S : Finset ι) {m : ℕ} (hS : S.card ≤ m) {b : ℝ} (hb : 0 ≤ b) (h : ∀ i ∈ S, ν (E i) ≤ ENNReal.ofReal b) :
    ν (⋃ i ∈ S, E i) ≤ ENNReal.ofReal (m * b) := by
  refine (measure_biUnion_finset_le S E).trans ?_
  calc ∑ i ∈ S, ν (E i) ≤ ∑ _i ∈ S, ENNReal.ofReal b := Finset.sum_le_sum h
    _ = ENNReal.ofReal (S.card * b) := by
      rw [Finset.sum_const, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
    _ ≤ ENNReal.ofReal (m * b) :=
      ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (by exact_mod_cast hS) hb)

/-! ### Sums with few nonzero terms -/

section Sum

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {x : RC}

/-- Σ_i (if P i then X_i else 0) with at most m' guarded terms. -/
lemma CvR.sum_ite {m m' : ℕ} {X : Fin m → ∀ n, Ω n → ℝ} {c : Fin m → ℝ} (P : Fin m → Prop) [DecidablePred P]
    (h : ∀ i, P i → CvR μ (X i) (c i) x) (hx : x.Nn) (hcard : (Finset.univ.filter P).card ≤ m') :
    CvR μ (fun n ω => ∑ i, if P i then X i n ω else 0) (∑ i, if P i then c i else 0) (rSum m' x) := by
  intro n hn t ht
  set S := Finset.univ.filter P with hS
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rcases S.eq_empty_or_nonempty with hE | hne
  · have : {ω | t ≤ |∑ i, (if P i then X i n ω else 0) - ∑ i, (if P i then c i else 0)|} =
        (∅ : Set (Ω n)) := by
      ext ω
      have e1 : ∀ f : Fin m → ℝ, ∑ i, (if P i then f i else 0) = 0 := fun f => by
        rw [← Finset.sum_filter, ← hS, hE, Finset.sum_empty]
      simp [e1, not_le.mpr ht]
    rw [this, measure_empty]
    exact bot_le
  have hm' : 0 < m' := lt_of_lt_of_le (Finset.card_pos.mpr hne) hcard
  have hm'r : (0 : ℝ) < m' := by exact_mod_cast hm'
  have htm : 0 < t / m' := by positivity
  have hnt : 0 < (n : ℝ) * (t / m') ^ 2 := by positivity
  have hb : 0 ≤ x.A / (n * (t / m') ^ 2) + x.B / n := by
    have := hx.1
    have := hx.2
    positivity
  have hsub : {ω | t ≤ |∑ i, (if P i then X i n ω else 0) - ∑ i, (if P i then c i else 0)|} ⊆
      ⋃ i ∈ S, {ω | t / m' ≤ |X i n ω - c i|} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    have h1 : |∑ i, (if P i then X i n ω else 0) - ∑ i, (if P i then c i else 0)| ≤
        ∑ i ∈ S, |X i n ω - c i| := by
      rw [← Finset.sum_filter, ← Finset.sum_filter, ← Finset.sum_sub_distrib]
      exact Finset.abs_sum_le_sum_abs _ _
    have h2 : ∑ i ∈ S, |X i n ω - c i| < ∑ _i ∈ S, t / m' :=
      Finset.sum_lt_sum_of_nonempty hne fun i hi => hcon i hi
    rw [Finset.sum_const, nsmul_eq_mul] at h2
    have h3 : (S.card : ℝ) * (t / m') ≤ t := by
      rw [mul_div_assoc', div_le_iff₀ hm'r]
      have : (S.card : ℝ) ≤ m' := by exact_mod_cast hcard
      nlinarith
    exact absurd (hω : t ≤ _) (not_le.mpr ((h1.trans_lt h2).trans_le h3))
  refine (measure_mono hsub).trans ((measure_finset_iUnion_ofReal (μ n) _ S hcard hb fun i hi =>
    h i (Finset.mem_filter.1 hi).2 n hn _ htm).trans (le_of_eq ?_))
  congr 1
  unfold rSum
  field_simp

end Sum

/-! ### The parameter norm after one more instruction -/

section Union

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma norm_growP_lt {k : ℕ} {θ θ₀ : GenX.ParG k} {r r₀ : Fin (k + 1) → Fin 5 → ℝ} {τ : ℝ} (hτ : 0 < τ)
    (hθ : ‖θ - θ₀‖ < τ) (hr : ∀ t q, |r t q - r₀ t q| < τ) : ‖GenX.growP θ r - GenX.growP θ₀ r₀‖ < τ := by
  refine (pi_norm_lt_iff hτ).2 fun s => (pi_norm_lt_iff hτ).2 fun t => (pi_norm_lt_iff hτ).2 fun q => ?_
  rw [Real.norm_eq_abs]
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · simpa [GenX.growP, Fin.snoc_last] using hr t q
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simpa [GenX.growP, Fin.snoc_castSucc, Fin.snoc_last] using hτ
    · have h := (((norm_le_pi_norm ((θ - θ₀) s' t') q).trans (norm_le_pi_norm ((θ - θ₀) s') t')).trans
        (norm_le_pi_norm (θ - θ₀) s')).trans_lt hθ
      simpa [GenX.growP, Fin.snoc_castSucc, Real.norm_eq_abs] using h

/-- ‖θ̂_(k+1) − θ*_(k+1)‖: the old norm (tails R) and the entries of the new row (`GenX.growP`; the padding is
    exact). Slot q of row entries t with `P q t` has tails x q (the others are equal on both sides); at most m
    entries in slots 0 to 2, one in slots 3 and 4. -/
theorem CvR.union_norm {k : ℕ} {θ : ∀ n, Ω n → GenX.ParG k} {θ₀ : GenX.ParG k}
    {r : ∀ n, Ω n → Fin (k + 1) → Fin 5 → ℝ} {r₀ : Fin (k + 1) → Fin 5 → ℝ} {R : RC} {x : Fin 5 → RC} {m : ℕ}
    (P : Fin 5 → Fin (k + 1) → Prop) [∀ q, DecidablePred (P q)] (hR : R.Nn) (hx : ∀ q, (x q).Nn)
    (hθ : CvR μ (fun n ω => ‖θ n ω - θ₀‖) 0 R)
    (hr : ∀ q t, P q t → CvR μ (fun n ω => r n ω t q) (r₀ t q) (x q))
    (hfix : ∀ q t, ¬ P q t → ∀ n ω, r n ω t q = r₀ t q)
    (h0 : (Finset.univ.filter (P 0)).card ≤ m) (h1 : (Finset.univ.filter (P 1)).card ≤ m)
    (h2 : (Finset.univ.filter (P 2)).card ≤ m) (h3 : (Finset.univ.filter (P 3)).card ≤ 1)
    (h4 : (Finset.univ.filter (P 4)).card ≤ 1) :
    CvR μ (fun n ω => ‖GenX.growP (θ n ω) (r n ω) - GenX.growP θ₀ r₀‖) 0
      (rUnion R (rUnion (rScale m (rUnion (x 0) (rUnion (x 1) (x 2)))) (rUnion (x 3) (x 4)))) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hnt : 0 < (n : ℝ) * t ^ 2 := by positivity
  set b : Fin 5 → ℝ := fun q => (x q).A / (n * t ^ 2) + (x q).B / n with hbdef
  have hb : ∀ q, 0 ≤ b q := fun q => by
    have := (hx q).1
    have := (hx q).2
    simp only [hbdef]
    positivity
  set c : Fin 5 → ℕ := ![m, m, m, 1, 1] with hc
  have hcard : ∀ q, (Finset.univ.filter (P q)).card ≤ c q := by
    intro q
    fin_cases q
    exacts [h0, h1, h2, h3, h4]
  set F : Fin 5 → Set (Ω n) := fun q =>
    ⋃ s ∈ Finset.univ.filter (P q), {ω | t ≤ |r n ω s q - r₀ s q|} with hF
  have hFle : ∀ q, μ n (F q) ≤ ENNReal.ofReal (c q * b q) := fun q =>
    measure_finset_iUnion_ofReal (μ n) _ _ (hcard q) (hb q) fun s hs => by
      simpa [hbdef] using hr q s (Finset.mem_filter.1 hs).2 n hn t ht
  have hsub : {ω | t ≤ |‖GenX.growP (θ n ω) (r n ω) - GenX.growP θ₀ r₀‖ - 0|} ⊆
      {ω | t ≤ |‖θ n ω - θ₀‖ - 0|} ∪ ⋃ q, F q := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_union, Set.mem_iUnion, hF, Finset.mem_filter, Finset.mem_univ, true_and, not_or,
      not_exists, Set.mem_ofPred_eq, not_le] at hcon
    obtain ⟨hold, hnew⟩ := hcon
    have hω' : t ≤ |‖GenX.growP (θ n ω) (r n ω) - GenX.growP θ₀ r₀‖ - 0| := hω
    refine absurd hω' (not_le.mpr ?_)
    rw [sub_zero, abs_norm]
    refine norm_growP_lt ht (by simpa [abs_norm] using hold) fun s q => ?_
    by_cases hP : P q s
    · exact hnew q s hP
    · rw [hfix q s hP n ω, sub_self, abs_zero]
      exact ht
  have hbR : 0 ≤ R.A / (n * t ^ 2) + R.B / n := by
    have := hR.1
    have := hR.2
    positivity
  have hnew : μ n (⋃ q, F q) ≤ ENNReal.ofReal (∑ q, c q * b q) := by
    refine (measure_iUnion_fintype_le _ _).trans ?_
    rw [ENNReal.ofReal_sum_of_nonneg fun q _ => mul_nonneg (Nat.cast_nonneg _) (hb q)]
    exact Finset.sum_le_sum fun q _ => hFle q
  refine (measure_union_ofReal (μ n) hsub hbR (Finset.sum_nonneg fun q _ =>
    mul_nonneg (Nat.cast_nonneg _) (hb q)) (by simpa using hθ n hn t ht) hnew).trans (le_of_eq ?_)
  congr 1
  simp only [Fin.sum_univ_five, hc, hbdef, rUnion, rScale]
  simp
  field_simp
  ring

end Union

/-! ### Class ranks -/

/-- The number of earlier uses of the class of b. -/
def rk {N : ℕ} (cl : ℕ → Fin N) (b : ℕ) : ℕ := ((Finset.range b).filter fun u => cl u = cl b).card

lemma card_filter_fin {b : ℕ} (p : ℕ → Prop) [DecidablePred p] :
    (Finset.univ.filter fun t : Fin b => p t).card = ((Finset.range b).filter p).card := by
  refine Finset.card_bij (fun t _ => (t : ℕ)) (fun t ht => ?_) (fun t _ t' _ h => Fin.ext h) fun u hu => ?_
  · simpa using ht
  · simp only [Finset.mem_filter, Finset.mem_range] at hu
    exact ⟨⟨u, hu.1⟩, by simpa using hu.2, rfl⟩

lemma rk_le {N : ℕ} (cl : ℕ → Fin N) (b : ℕ) : rk cl b ≤ b :=
  (Finset.card_filter_le _ _).trans (Finset.card_range b).le

/-- An earlier use of the same class has a smaller rank. -/
lemma rk_succ_le {N : ℕ} (cl : ℕ → Fin N) {t b : ℕ} (htb : t < b) (h : cl t = cl b) : rk cl t + 1 ≤ rk cl b := by
  have hsub : insert t ((Finset.range t).filter fun u => cl u = cl t) ⊆
      (Finset.range b).filter fun u => cl u = cl b := by
    intro u hu
    rw [Finset.mem_insert] at hu
    rcases hu with rfl | hu
    · simpa [htb] using h
    · simp only [Finset.mem_filter, Finset.mem_range] at hu ⊢
      exact ⟨hu.1.trans htb, hu.2.trans h⟩
  have hc : (insert t ((Finset.range t).filter fun u => cl u = cl t)).card = rk cl t + 1 :=
    Finset.card_insert_of_notMem (by simp)
  rw [← hc]
  exact Finset.card_le_card hsub

/-- Every use k < K counts itself and its earlier uses among the uses of its class in the first K. -/
lemma rk_succ_le_cMax {N : ℕ} (cl : ℕ → Fin N) {k K : ℕ} (hk : k < K) : rk cl k + 1 ≤ cMax cl K := by
  have hsub : insert k ((Finset.range k).filter fun u => cl u = cl k) ⊆
      (Finset.range K).filter fun u => cl u = cl k := by
    intro u hu
    rw [Finset.mem_insert] at hu
    rcases hu with rfl | hu
    · simpa using hk
    · simp only [Finset.mem_filter, Finset.mem_range] at hu ⊢
      exact ⟨hu.1.trans hk, hu.2⟩
  refine le_trans ?_ (Finset.le_sup (f := fun k => ((Finset.range K).filter fun u => cl u = cl k).card)
    (Finset.mem_range.2 hk))
  have hc : (insert k ((Finset.range k).filter fun u => cl u = cl k)).card = rk cl k + 1 :=
    Finset.card_insert_of_notMem (by simp)
  rw [← hc]
  exact Finset.card_le_card hsub

/-! ### Cholesky entries at their class rank -/

section Entries

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
variable {N : ℕ} (cl : ℕ → Fin N) {Γ : ∀ n, Ω n → ℕ → ℕ → ℝ} {Γs : ℕ → ℕ → ℝ} {g : RC} {lam Θ : ℝ}

/-- Σ_{t<b} (guarded) L_bt L_at with at most j guarded terms, each with tails `rChol j`. -/
private lemma cvr_gram_sum_rank {a b j : ℕ} (hj : (Finset.univ.filter fun t : Fin b => cl t = cl a).card ≤ j)
    (hrowb : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ j))
    (hrowa : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t)
      (rChol g lam Θ j))
    (hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ) (hbda : ∀ t < b, |cholRec cl Γs a t| ≤ Θ) :
    CvR μ (fun n ω => ∑ t : Fin b, if cl t = cl a then cholRec cl (Γ n ω) b t * cholRec cl (Γ n ω) a t else 0)
      (∑ t : Fin b, if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0)
      (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ)) :=
  CvR.sum_ite (X := fun (t : Fin b) n ω => cholRec cl (Γ n ω) b t * cholRec cl (Γ n ω) a t)
    (c := fun (t : Fin b) => cholRec cl Γs b t * cholRec cl Γs a t) (fun t : Fin b => cl t = cl a)
    (fun t h => (hrowb t t.isLt h).mul (hrowa t t.isLt h) (hbdb t t.isLt) (hbda t t.isLt)
      (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j))
    (rMul_nonneg Θ Θ (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j)) hj

/-- The diagonal entry L̂_bb = √(Γ̂_bb − Σ_{t<b} L̂_bt²) from the j ≥ rank b earlier entries of its row. -/
lemma chol_diag_cvr_rank (hg : g.Nn) (hlam : 0 < lam) {b j : ℕ} (hj : rk cl b ≤ j)
    (hΓ : CvR μ (fun n ω => Γ n ω b b) (Γs b b) g)
    (hrow : ∀ t < b, cl t = cl b → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ j))
    (hbd : ∀ t < b, |cholRec cl Γs b t| ≤ Θ) (hpiv : lam ≤ cholRec cl Γs b b) :
    CvR μ (fun n ω => cholRec cl (Γ n ω) b b) (cholRec cl Γs b b) (rSqrt (rRes g lam Θ j) lam) := by
  have hn := rMul_nonneg Θ Θ (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j)
  refine CvR.congr (fun n ω => (cholRec_diag cl (Γ n ω) b).symm) ?_
  rw [cholRec_diag] at hpiv ⊢
  refine CvR.sqrt (CvR.sub hΓ ?_ hg (rSum_nonneg j hn)) hlam hpiv
  have hs := CvR.sum_ite (m' := j) (X := fun (t : Fin b) n ω => cholRec cl (Γ n ω) b t ^ 2)
    (c := fun (t : Fin b) => cholRec cl Γs b t ^ 2) (fun t : Fin b => cl t = cl b)
    (fun t h => by
      have := (hrow t t.isLt h).mul (hrow t t.isLt h) (hbd t t.isLt) (hbd t t.isLt) (rChol_nonneg g lam Θ j)
        (rChol_nonneg g lam Θ j)
      simpa only [← sq] using this) hn (by rw [card_filter_fin (fun t => cl t = cl b)]; exact hj)
  exact hs

/-- An off-diagonal entry L̂_ab = (Γ̂_ab − Σ_{t<b} L̂_bt L̂_at) / L̂_bb, b < a in one class, with j ≥ rank b. -/
lemma chol_off_cvr_rank (hg : g.Nn) (hlam : 0 < lam) {a b j : ℕ} (hab : b < a) (hm : cl b = cl a)
    (hj : rk cl b ≤ j) (hΓ : CvR μ (fun n ω => Γ n ω a b) (Γs a b) g)
    (hrowa : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t)
      (rChol g lam Θ j))
    (hrowb : ∀ t < b, cl t = cl a → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
      (rChol g lam Θ j))
    (hdiag : CvR μ (fun n ω => cholRec cl (Γ n ω) b b) (cholRec cl Γs b b) (rSqrt (rRes g lam Θ j) lam))
    (hbda : ∀ t < b, |cholRec cl Γs a t| ≤ Θ) (hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ)
    (hbdab : |cholRec cl Γs a b| ≤ Θ) (hbdbb : |cholRec cl Γs b b| ≤ Θ) (hpiv : lam ≤ cholRec cl Γs b b) :
    CvR μ (fun n ω => cholRec cl (Γ n ω) a b) (cholRec cl Γs a b)
      (rMul (rRes g lam Θ j) (rInv (rSqrt (rRes g lam Θ j) lam) lam) (Θ ^ 2) lam⁻¹) := by
  have hdef := cholRec_lt_same cl Γs hab hm
  have hpos : 0 < cholRec cl Γs b b := hlam.trans_le hpiv
  have hnum : |Γs a b - ∑ t : Fin b, if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0| ≤ Θ ^ 2 := by
    have e : Γs a b - ∑ t : Fin b, (if cl t = cl a then cholRec cl Γs b t * cholRec cl Γs a t else 0) =
        cholRec cl Γs a b * cholRec cl Γs b b := by
      rw [hdef]
      field_simp
    rw [e, abs_mul, sq]
    exact mul_le_mul hbdab hbdbb (abs_nonneg _) ((abs_nonneg _).trans hbdab)
  have hinv : |(cholRec cl Γs b b)⁻¹| ≤ lam⁻¹ := by
    rw [abs_inv, abs_of_pos hpos]
    exact inv_anti₀ hlam hpiv
  have hresn := rRes_nonneg hg lam Θ j
  have hsq := rSqrt_nonneg lam hresn
  have hcard : (Finset.univ.filter fun t : Fin b => cl t = cl a).card ≤ j := by
    rw [← hm, card_filter_fin (fun t => cl t = cl b)]
    exact hj
  refine CvR.congr (fun n ω => (by rw [cholRec_lt_same cl (Γ n ω) hab hm, div_eq_mul_inv])) ?_
  rw [hdef, div_eq_mul_inv]
  exact CvR.mul (CvR.sub hΓ (cvr_gram_sum_rank cl hcard hrowb hrowa hbdb hbda) hg
    (rSum_nonneg j (rMul_nonneg Θ Θ (rChol_nonneg g lam Θ j) (rChol_nonneg g lam Θ j))))
    (CvR.inv hdiag hlam (by rwa [abs_of_pos hpos]) hsq) hnum hinv hresn (rInv_nonneg lam hsq)

/-- The off-diagonal part of row k of the Cholesky coefficients (columns t < k): `rChol` to depth rank k, with only
    the pivots of the earlier uses u < k of k's class bounded below by lam (the diagonal entry k may have a zero
    limit pivot). -/
theorem cholRec_cvr_rank_lt (hg : g.Nn) (hΓ : ∀ a b, CvR μ (fun n ω => Γ n ω a b) (Γs a b) g) (k : ℕ)
    (hlam : 0 < lam) (hpiv : ∀ u < k, cl u = cl k → lam ≤ cholRec cl Γs u u)
    (hbd : ∀ a ≤ k, ∀ b ≤ a, b < k → |cholRec cl Γs a b| ≤ Θ) :
    ∀ t < k, CvR μ (fun n ω => cholRec cl (Γ n ω) k t) (cholRec cl Γs k t) (rChol g lam Θ (rk cl k)) := by
  have hnn := rChol_nonneg g lam Θ
  have key : ∀ a, a ≤ k → cl a = cl k → ∀ b ≤ a, b < k →
      CvR μ (fun n ω => cholRec cl (Γ n ω) a b) (cholRec cl Γs a b) (rChol g lam Θ (rk cl b + 1)) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro hak hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    intro hba hbk
    have hrowa : ∀ t < b, cl t = cl b → CvR μ (fun n ω => cholRec cl (Γ n ω) a t) (cholRec cl Γs a t)
        (rChol g lam Θ (rk cl b)) := fun t ht htb =>
      (ihb t ht (by omega) (by omega)).mono (rChol_mono_j g lam Θ (rk_succ_le cl ht htb)).1
        (rChol_mono_j g lam Θ (rk_succ_le cl ht htb)).2
    rcases lt_or_eq_of_le hba with hlt | rfl
    · by_cases hm : cl b = cl a
      · have hmk : cl b = cl k := hm.trans hma
        have hrowb : ∀ t < b, cl t = cl b → CvR μ (fun n ω => cholRec cl (Γ n ω) b t) (cholRec cl Γs b t)
            (rChol g lam Θ (rk cl b)) := fun t ht htb =>
          (iha b hlt (by omega) hmk t ht.le (by omega)).mono (rChol_mono_j g lam Θ (rk_succ_le cl ht htb)).1
            (rChol_mono_j g lam Θ (rk_succ_le cl ht htb)).2
        have hbdb : ∀ t < b, |cholRec cl Γs b t| ≤ Θ := fun t ht => hbd b (by omega) t ht.le (by omega)
        have hdiag := chol_diag_cvr_rank cl hg hlam le_rfl (hΓ b b) hrowb hbdb (hpiv b hbk hmk)
        have hoff := chol_off_cvr_rank cl hg hlam hlt hm le_rfl (hΓ a b)
          (fun t ht h => hrowa t ht (h.trans hm.symm)) (fun t ht h => hrowb t ht (h.trans hm.symm)) hdiag
          (fun t ht => hbd a hak t (by omega) (by omega)) hbdb (hbd a hak b hba hbk)
          (hbd b (by omega) b le_rfl hbk) (hpiv b hbk hmk)
        exact hoff.mono (rOff_le_rChol g lam Θ _).1 (rOff_le_rChol g lam Θ _).2
      · refine CvR.congr (fun n ω => (cholRec_lt_ne cl (Γ n ω) hlt hm).symm) ?_
        rw [cholRec_lt_ne cl Γs hlt hm]
        exact (CvR.const 0).mono (hnn _).1 (hnn _).2
    · have hdiag := chol_diag_cvr_rank cl hg hlam le_rfl (hΓ b b) (fun t ht htb => hrowa t ht htb)
        (fun t ht => hbd b hak t ht.le (by omega)) (hpiv b hbk hma)
      exact hdiag.mono (rSqrt_le_rChol g lam Θ _).1 (rSqrt_le_rChol g lam Θ _).2
  intro t htk
  by_cases hc : cl t = cl k
  · have h := rk_succ_le cl htk hc
    exact (key k le_rfl rfl t htk.le htk).mono (rChol_mono_j g lam Θ h).1 (rChol_mono_j g lam Θ h).2
  · refine CvR.congr (fun n ω => (cholRec_lt_ne cl (Γ n ω) htk hc).symm) ?_
    rw [cholRec_lt_ne cl Γs htk hc]
    exact (CvR.const 0).mono (hnn _).1 (hnn _).2

/-- Row k of the Cholesky coefficients of a Gram matrix with entry tails g, every pivot of k's class at most k at least
    lam > 0 and every entry at most k bounded by Θ: `rChol` to depth rank k + 1 (entry (a, b) needs only depth
    rank b + 1). -/
theorem cholRec_cvr_rank (hg : g.Nn) (hΓ : ∀ a b, CvR μ (fun n ω => Γ n ω a b) (Γs a b) g) (k : ℕ)
    (hlam : 0 < lam) (hpiv : ∀ u ≤ k, cl u = cl k → lam ≤ cholRec cl Γs u u)
    (hbd : ∀ a ≤ k, ∀ b ≤ a, |cholRec cl Γs a b| ≤ Θ) :
    ∀ t, CvR μ (fun n ω => cholRec cl (Γ n ω) k t) (cholRec cl Γs k t) (rChol g lam Θ (rk cl k + 1)) := by
  have hnn := rChol_nonneg g lam Θ
  have hlt := cholRec_cvr_rank_lt cl hg hΓ k hlam (fun u hu => hpiv u hu.le)
    (fun a ha b hb _ => hbd a ha b hb)
  intro t
  rcases lt_trichotomy t k with htk | rfl | htk
  · exact (hlt t htk).mono (rChol_mono_j g lam Θ (Nat.le_succ _)).1 (rChol_mono_j g lam Θ (Nat.le_succ _)).2
  · exact (chol_diag_cvr_rank cl hg hlam le_rfl (hΓ t t) (fun u hu _ => hlt u hu)
      (fun u hu => hbd t le_rfl u hu.le) (hpiv t le_rfl rfl)).mono (rSqrt_le_rChol g lam Θ _).1
      (rSqrt_le_rChol g lam Θ _).2
  · refine CvR.congr (fun n ω => (cholRec_gt cl (Γ n ω) htk).symm) ?_
    rw [cholRec_gt cl Γs htk]
    exact (CvR.const 0).mono (hnn _).1 (hnn _).2

end Entries

end TensorEngine.RatesGen
