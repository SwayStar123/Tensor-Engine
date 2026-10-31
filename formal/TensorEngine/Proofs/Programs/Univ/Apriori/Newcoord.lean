/- A-priori bounds for the universality programme (task 41), G8 part 1: the new coordinate of a program row
   `g_α = (σ/√n) Σ_β W(κ_β) X_β` is tame when the inputs `X_β` are (Golikov–Yang J.3, new-coordinate step). The
   scaled partials of `g_α` split into a sum `Σ_β w_β z_β` and a one-entry remainder; the sum's moments are
   bounded by expanding the power, cancelling each product with `cancel_bound` and counting with
   `integral_sum_pow_le`. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Cancel
import TensorEngine.Proofs.Programs.Univ.Apriori.Count
import TensorEngine.Proofs.Programs.Univ.Apriori.Program

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ} {m : ℕ → ℝ}

/-! ### Monomials of an index tuple -/

section Monomial

/-- The exponent of the entry `e` in `∏ l, W (κ (f l))`. -/
def monoExp {q : ℕ} (κ : Fin n → Idx M n) (f : Fin q → Fin n) (e : Idx M n) : ℕ :=
  (Finset.univ.filter fun l => κ (f l) = e).card

theorem prod_eq_prod_pow {q : ℕ} (κ : Fin n → Idx M n) (f : Fin q → Fin n) (W : Idx M n → ℝ) :
    ∏ l, W (κ (f l)) = ∏ e, W e ^ monoExp κ f e := by
  rw [← Finset.prod_fiberwise Finset.univ (fun l => κ (f l)) fun l => W (κ (f l))]
  refine Finset.prod_congr rfl fun e _ => ?_
  rw [Finset.prod_congr rfl fun l hl => by rw [(Finset.mem_filter.1 hl).2], Finset.prod_const, monoExp]

theorem sum_monoExp {q : ℕ} (κ : Fin n → Idx M n) (f : Fin q → Fin n) : ∑ e, monoExp κ f e = q := by
  have := Finset.card_eq_sum_card_fiberwise (s := (Finset.univ : Finset (Fin q))) (t := Finset.univ)
    (f := fun l => κ (f l)) fun _ _ => Finset.mem_univ _
  simpa [monoExp] using this.symm

theorem card_monoExp_one {q : ℕ} {κ : Fin n → Idx M n} (hκ : Function.Injective κ) (f : Fin q → Fin n) :
    (Finset.univ.filter fun e => monoExp κ f e = 1).card
      = (Finset.univ.filter fun β => (Finset.univ.filter (f · = β)).card = 1).card := by
  have hκβ : ∀ β, monoExp κ f (κ β) = (Finset.univ.filter (f · = β)).card := fun β => by
    simp only [monoExp, hκ.eq_iff]
  have : (Finset.univ.filter fun e => monoExp κ f e = 1)
      = (Finset.univ.filter fun β => (Finset.univ.filter (f · = β)).card = 1).image κ := by
    ext e
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image]
    constructor
    · intro h
      obtain ⟨l, hl⟩ : ∃ l, κ (f l) = e := by
        obtain ⟨l, hl⟩ := Finset.card_pos.1 (by omega : 0 < monoExp κ f e)
        exact ⟨l, (Finset.mem_filter.1 hl).2⟩
      subst hl
      exact ⟨f l, by rwa [← hκβ], rfl⟩
    · rintro ⟨β, hβ, rfl⟩
      rwa [hκβ]
  rw [this, Finset.card_image_of_injective _ hκ]

theorem card_monoExp_one_le {q : ℕ} (κ : Fin n → Idx M n) (f : Fin q → Fin n) :
    (Finset.univ.filter fun e => monoExp κ f e = 1).card ≤ q := by
  calc (Finset.univ.filter fun e => monoExp κ f e = 1).card
      = ∑ e ∈ Finset.univ.filter fun e => monoExp κ f e = 1, monoExp κ f e := by
        rw [Finset.card_eq_sum_ones]
        exact Finset.sum_congr rfl fun e he => ((Finset.mem_filter.1 he).2).symm
    _ ≤ ∑ e, monoExp κ f e := Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
    _ = q := sum_monoExp κ f

end Monomial

/-! ### Scaled partials of the new coordinate -/

section Decomposition

variable {X : Fin n → (Idx M n → ℝ) → ℝ}

/-- The scaled partials of `(s/√n) Σ_β W(κ_β) X_β`: the sum with the derivatives on `X_β`, plus the entries of `es`
    that hit some `κ_β`. -/
theorem spd_newcoord (hn : 1 ≤ n) (hX : ∀ β, ContDiff ℝ ∞ (X β)) (κ : Fin n → Idx M n) (s : ℝ)
    (es : List (Idx M n)) :
    spd es (fun W => s / Real.sqrt n * ∑ β, W (κ β) * X β W)
      = fun W => ∑ β, s / Real.sqrt n * W (κ β) * spd es (X β) W
          + s * ∑ i : Fin es.length, ∑ β, if es.get i = κ β then spd (es.eraseIdx i) (X β) W else 0 := by
  have hc : ∀ β, ContDiff ℝ ∞ fun W : Idx M n → ℝ => W (κ β) * X β W := fun β =>
    (contDiff_apply ℝ ℝ (κ β)).mul (hX β)
  rw [spd_const_mul _ (ContDiff.sum fun β _ => hc β) es, spd_sum Finset.univ (fun β _ => hc β) es]
  have h : ∀ β, spd es (fun W => W (κ β) * X β W) = _ := fun β => spd_coord_mul (κ β) (hX β) es
  simp_rw [h]
  funext W
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have hcomm : ∑ i : Fin es.length, ∑ β, (if es.get i = κ β then spd (es.eraseIdx i) (X β) W else 0)
      = ∑ β, ∑ i : Fin es.length, if es.get i = κ β then spd (es.eraseIdx i) (X β) W else 0 :=
    Finset.sum_comm
  rw [hcomm, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun β _ => ?_
  field_simp

/-- At most one `κ_β` equals the entry `e`, so the sum of the `Y_β` with `e = κ_β` has the moments of one `Y_β`. -/
theorem momLe_sum_ite {P : Measure (Idx M n → ℝ)} [IsProbabilityMeasure P] {q : ℕ} {B : ℝ}
    {κ : Fin n → Idx M n} (hκ : Function.Injective κ) (e : Idx M n) {Y : Fin n → (Idx M n → ℝ) → ℝ}
    (h : ∀ β, MomLe P (Y β) q B) :
    MomLe P (fun W => ∑ β, if e = κ β then Y β W else 0) q (max B 1) := by
  by_cases he : ∃ β₀, e = κ β₀
  · obtain ⟨β₀, rfl⟩ := he
    have : (fun W => ∑ β, if κ β₀ = κ β then Y β W else 0) = Y β₀ := by
      funext W
      simp [hκ.eq_iff]
    rw [this]
    exact (h β₀).mono (le_max_left _ _)
  · have : (fun W => ∑ β, if e = κ β then Y β W else 0) = fun _ => (0 : ℝ) := by
      funext W
      simp [fun β => not_exists.1 he β]
    rw [this]
    refine MomLe.of_le (g := fun _ => 1) continuous_const (integrable_const _) (fun W => ?_) (by simp)
    rcases q with _ | q <;> simp

end Decomposition

/-! ### The moment of the main sum -/

section MainSum

variable {z : Fin n → (Idx M n → ℝ) → ℝ}

/-- The power of a sum as the sum over all index tuples of the products. -/
theorem sum_pow_eq_sum_prod {R : Type*} [CommSemiring R] (x : Fin n → R) (q : ℕ) :
    (∑ β, x β) ^ q = ∑ f : Fin q → Fin n, ∏ l, x (f l) := by
  rw [← Fin.prod_const, Finset.prod_univ_sum]
  simp [Fintype.piFinset_univ]

/-- Each product of `Q` terms `(s/√n) W(κ_{f l}) z_{f l}` is a monomial times a product of the `z`. -/
theorem prod_newcoord_term {Q : ℕ} (κ : Fin n → Idx M n) (s : ℝ) (f : Fin Q → Fin n) (W : Idx M n → ℝ) :
    ∏ l, s / Real.sqrt n * W (κ (f l)) * z (f l) W
      = (s / Real.sqrt n) ^ Q * ((∏ e, W e ^ monoExp κ f e) * ∏ l, z (f l) W) := by
  rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib, Finset.prod_const, prod_eq_prod_pow]
  simp only [Finset.card_univ, Fintype.card_fin]
  ring

/-- The `Q`-th moment of `Σ_β (s/√n) W(κ_β) z_β` is bounded uniformly in the class, given `L²` bounds on the
    scaled partials (of order ≤ `Q`) of every product of `Q` of the `z`. -/
theorem integrable_integral_sum_newcoord (hn : 1 ≤ n) {κ : Fin n → Idx M n} (hκ : Function.Injective κ)
    (s : ℝ) (Q : ℕ) {B : ℝ} (hB : 0 ≤ B) (hz : ∀ β, ContDiff ℝ ∞ (z β))
    (hZ : ∀ f : Fin Q → Fin n, ∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) →
      ∀ es : List (Idx M n), es.length ≤ Q → MomLe (prodLaw ν') (spd es fun W => ∏ l, z (f l) W) 2 B)
    {ν : Idx M n → Measure ℝ} (hν : ∀ e, InClass m (ν e)) :
    Integrable (fun W => (∑ β, s / Real.sqrt n * W (κ β) * z β W) ^ Q) (prodLaw ν) ∧
      ∫ W, (∑ β, s / Real.sqrt n * W (κ β) * z β W) ^ Q ∂prodLaw ν
        ≤ |s| ^ Q * (momC m Q + B) / 2 * Q.factorial := by
  set sn : ℝ := (Real.sqrt n)⁻¹ with hsn
  have hsn0 : 0 ≤ sn := inv_nonneg.2 (Real.sqrt_nonneg _)
  have hsn1 : sn ≤ 1 := inv_le_one_of_one_le₀ (by simpa using hn)
  have hcancel : ∀ f : Fin Q → Fin n,
      Integrable (fun W => (∏ e, W e ^ monoExp κ f e) * ∏ l, z (f l) W) (prodLaw ν) ∧
        |∫ W, (∏ e, W e ^ monoExp κ f e) * ∏ l, z (f l) W ∂prodLaw ν|
          ≤ sn ^ (Finset.univ.filter fun e => monoExp κ f e = 1).card * (momC m Q + B) / 2 := fun f => by
    refine cancel_bound hn Q B _ _ _ (contDiff_prod fun l _ => hz (f l)) rfl ?_
      (fun ν' hν' es hes => hZ f ν' hν' es (hes.trans (card_monoExp_one_le κ f))) ν hν
    rw [sum_monoExp]
    have := card_monoExp_one_le κ f
    omega
  have hint : ∀ f : Fin Q → Fin n,
      Integrable (fun W => ∏ l, s / Real.sqrt n * W (κ (f l)) * z (f l) W) (prodLaw ν) := fun f => by
    simp_rw [prod_newcoord_term κ s f]
    exact (hcancel f).1.const_mul _
  have hbound : ∀ f : Fin Q → Fin n,
      |∫ W, ∏ l, s / Real.sqrt n * W (κ (f l)) * z (f l) W ∂prodLaw ν|
        ≤ |s| ^ Q * (momC m Q + B) / 2 * ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card := fun f => by
    simp_rw [prod_newcoord_term κ s f]
    rw [integral_const_mul, abs_mul]
    set k := (Finset.univ.filter fun e => monoExp κ f e = 1).card with hk
    have h2 : 2 * (Finset.univ.image f).card ≤ Q + k := by
      rw [hk, card_monoExp_one hκ]
      exact two_mul_card_image_le f
    have hpow : sn ^ (Q + k) ≤ ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card := by
      have : ((n : ℝ)⁻¹) = sn ^ 2 := by
        rw [hsn, inv_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
      rw [this, ← pow_mul, mul_comm]
      exact pow_le_pow_of_le_one hsn0 hsn1 (by omega)
    have hmc : 0 ≤ momC m Q + B := by
      have : 0 ≤ momC m Q := by unfold momC; positivity
      linarith
    have hs : |(s / Real.sqrt n) ^ Q| = |s| ^ Q * sn ^ Q := by
      rw [abs_pow, div_eq_mul_inv, abs_mul, abs_of_nonneg hsn0, mul_pow]
    calc |(s / Real.sqrt n) ^ Q| * |∫ W, (∏ e, W e ^ monoExp κ f e) * ∏ l, z (f l) W ∂prodLaw ν|
        ≤ |s| ^ Q * sn ^ Q * (sn ^ k * (momC m Q + B) / 2) := by
          rw [hs]
          exact mul_le_mul_of_nonneg_left (hcancel f).2 (by positivity)
      _ = |s| ^ Q * (momC m Q + B) / 2 * sn ^ (Q + k) := by ring
      _ ≤ _ := by gcongr
  refine ⟨?_, ?_⟩
  · simp_rw [sum_pow_eq_sum_prod]
    exact integrable_finsetSum _ fun f _ => hint f
  · exact integral_sum_pow_le hn (fun β W => s / Real.sqrt n * W (κ β) * z β W) Q _ hint hbound

end MainSum

/-! ### The new coordinate is tame -/

section Newcoord

variable {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

theorem isProbabilityMeasure_prodLaw {ν : Idx M n → Measure ℝ} (hν : ∀ e, InClass m (ν e)) :
    IsProbabilityMeasure (prodLaw ν) := by
  have : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
  unfold prodLaw
  infer_instance

theorem injective_entryT (k : ℕ) (α : Fin n) : Function.Injective fun β : Fin n => entryT mat tr k α β := by
  intro a b h
  unfold entryT at h
  split_ifs at h <;> simpa using h

theorem abs_pow_le_one_add (t : ℝ) (q : ℕ) : |t| ^ q ≤ 1 + t ^ (2 * q) := by
  have h : t ^ (2 * q) = |t| ^ (2 * q) := by
    rw [pow_mul, pow_mul, sq_abs]
  rcases le_or_gt |t| 1 with h1 | h1
  · have := pow_le_one₀ (abs_nonneg t) h1 (n := q)
    have : 0 ≤ t ^ (2 * q) := by rw [h]; positivity
    linarith
  · rw [h]
    have := pow_le_pow_right₀ h1.le (by omega : q ≤ 2 * q)
    linarith

theorem momLe_add {P : Measure (Idx M n → ℝ)} [IsProbabilityMeasure P] {q : ℕ} {F G : (Idx M n → ℝ) → ℝ}
    {B₁ B₂ : ℝ} (hF : Continuous F) (hG : Continuous G) (h₁ : MomLe P F q B₁) (h₂ : MomLe P G q B₂) :
    MomLe P (fun W => F W + G W) q (3 ^ q * (1 + (B₁ + B₂))) := by
  have h := MomLe.sum (P := P) (κ := Bool) (F := fun b => if b then F else G) (B := fun b => if b then B₁ else B₂)
    (fun b => by cases b <;> simpa) fun b => by cases b <;> simpa
  simp only [Fintype.sum_bool, Fintype.card_bool, ite_true, Bool.false_eq_true, ite_false, Nat.cast_ofNat] at h
  convert h using 2
  norm_num

/-- **Golikov–Yang J.3, new coordinate.** If the nonlinear inputs `φ_k(G^k_β)` are tame, so is the next coordinate
    `g^k_α = (σ_k/√n) Σ_β W(κ_{αβ}) φ_k(G^k_β)`. -/
theorem newcoord_tame {k : ℕ}
    (hX : Tame m (fun n (β : Fin n) W => φ k (gvarsT mat tr σ φ n k W β))) :
    Tame m (fun n (α : Fin n) W => gvarsT mat tr σ φ n (k + 1) W α (Fin.last k)) := by
  have hG : ∀ n (α : Fin n), (fun W : Idx M n → ℝ => gvarsT mat tr σ φ n (k + 1) W α (Fin.last k))
      = fun W => σ k / Real.sqrt n * ∑ β, W (entryT mat tr k α β) * φ k (gvarsT mat tr σ φ n k W β) :=
    fun n α => funext fun W => gvarsT_last n k W α
  refine ⟨fun n α => ?_, fun R q => ?_⟩
  · beta_reduce
    rw [hG]
    exact contDiff_const.mul (ContDiff.sum fun β _ => (contDiff_apply ℝ ℝ _).mul (hX.1 n β))
  obtain ⟨BX, hBX⟩ := hX.2 R q
  obtain ⟨BZ, hBZ⟩ := (Tame.prod_fin (2 * q) (hX.shift R)).2 (2 * q) 2
  set mx := max BX 1 with hmx
  have hmx0 : 0 ≤ mx := (zero_le_one.trans (le_max_right _ _))
  set C := |σ k| ^ (2 * q) * (momC m (2 * q) + |BZ|) / 2 * (2 * q).factorial with hC
  refine ⟨3 ^ q * (1 + ((1 + C) + |σ k| ^ q * (((R : ℝ) + 1) ^ q * (1 + R * mx)))),
    fun n ν hν α es hes => ?_⟩
  have hn : 1 ≤ n := α.pos
  have hprob := isProbabilityMeasure_prodLaw hν
  set κ : Fin n → Idx M n := fun β => entryT mat tr k α β with hκ
  have hz : ∀ β, ContDiff ℝ ∞ (spd es fun W => φ k (gvarsT mat tr σ φ n k W β)) := fun β => (hX.1 n β).spd es
  beta_reduce
  rw [hG, spd_newcoord hn (X := fun β W => φ k (gvarsT mat tr σ φ n k W β)) (fun β => hX.1 n β) κ (σ k) es]
  -- the sum
  have hcont : Continuous fun W : Idx M n → ℝ => ∑ β, σ k / Real.sqrt n * W (κ β)
      * spd es (fun W => φ k (gvarsT mat tr σ φ n k W β)) W :=
    continuous_finsetSum _ fun β _ => (continuous_const.mul (continuous_apply _)).mul (hz β).continuous
  have hT : MomLe (prodLaw ν) (fun W => ∑ β, σ k / Real.sqrt n * W (κ β)
      * spd es (fun W => φ k (gvarsT mat tr σ φ n k W β)) W) q (1 + C) := by
    have hZ : ∀ f : Fin (2 * q) → Fin n, ∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) →
        ∀ es' : List (Idx M n), es'.length ≤ 2 * q → MomLe (prodLaw ν')
          (spd es' fun W => ∏ l, spd es (fun W => φ k (gvarsT mat tr σ φ n k W (f l))) W) 2 |BZ| :=
      fun f ν' hν' es' hes' => (hBZ n ν' hν' (fun l => (f l, ⟨es, hes⟩)) es' hes').mono (le_abs_self _)
    obtain ⟨hi, hle⟩ := integrable_integral_sum_newcoord hn (injective_entryT k α) (σ k) (2 * q) (abs_nonneg BZ)
      hz hZ hν
    refine MomLe.of_le (g := fun W => 1 + (∑ β, σ k / Real.sqrt n * W (κ β)
      * spd es (fun W => φ k (gvarsT mat tr σ φ n k W β)) W) ^ (2 * q)) hcont ((integrable_const _).add hi)
      (fun W => abs_pow_le_one_add _ q) ?_
    rw [integral_add (integrable_const _) hi]
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
    linarith
  -- the remainder
  have hRc : ∀ i : Fin es.length, Continuous fun W : Idx M n → ℝ => ∑ β,
      if es.get i = κ β then spd (es.eraseIdx i) (fun W => φ k (gvarsT mat tr σ φ n k W β)) W else 0 :=
    fun i => continuous_finsetSum _ fun β _ => by
      split_ifs
      exacts [((hX.1 n β).spd _).continuous, continuous_const]
  have hR : MomLe (prodLaw ν) (fun W => σ k * ∑ i : Fin es.length, ∑ β,
      if es.get i = κ β then spd (es.eraseIdx i) (fun W => φ k (gvarsT mat tr σ φ n k W β)) W else 0) q
      (|σ k| ^ q * (((R : ℝ) + 1) ^ q * (1 + R * mx))) := by
    have hsum := MomLe.sum (P := prodLaw ν) (κ := Fin es.length) hRc fun i => momLe_sum_ite (B := BX)
      (injective_entryT k α) (es.get i)
      (Y := fun β => spd (es.eraseIdx i) fun W => φ k (gvarsT mat tr σ φ n k W β))
      fun β => hBX n ν hν β _ ((List.length_eraseIdx_le es _).trans hes)
    refine (MomLe.const_mul le_rfl (continuous_finsetSum _ fun i _ => hRc i) hsum).mono ?_
    have hl : (es.length : ℝ) ≤ R := by exact_mod_cast hes
    simp only [Fintype.card_fin, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    gcongr
  exact momLe_add hcont (continuous_const.mul (continuous_finsetSum _ fun i _ => hRc i)) hT hR

end Newcoord

end TensorEngine.Programs.Univ
