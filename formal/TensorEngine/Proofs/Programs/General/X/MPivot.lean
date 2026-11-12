/- Later-use pivots of NETSOR⊤+ programs.

   * Structure of the row map (any parameters): the state of instruction s at stage u is the state at stage s + 1
     with the parameters and the row restricted (`stG_castLE`); so it does not depend on the row coordinates after
     s (`stG_update_lt`), and the G-var coordinate of instruction j is affine in the row coordinate j with slope its
     pivot (`zG_update_self`); the direction coordinate is the Gram-Schmidt recursion (`sg_dir_rec`).
   * Gram-Schmidt in L² (`pivot_sq_eq`): when the limit pivots of the earlier uses of u's class are nonzero, the
     limit directions are L²-orthonormal and L*_uu² = E res_u(ξ)², res_u the Gram-Schmidt residual (`resStar`).
   * Later-use pivot lemma (`pivot_ne_of_dep`): if moreover the limit input of u depends on a row coordinate j
     that comes after every earlier use of u's class, the pivot of u is nonzero. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### Restriction of the row map -/

/-- Restrict a parameter array to its first m rows and columns. -/
def restrP {u m : ℕ} (h : m ≤ u) (θ : ParG u) : ParG m := fun a b => θ (Fin.castLE h a) (Fin.castLE h b)

lemma pg_restrP {u m : ℕ} (h : m ≤ u) (θ : ParG u) (q : Fin 5) {s t : ℕ} (hs : s < m) (ht : t < m) :
    pg (restrP h θ) q s t = pg θ q s t := by
  unfold pg restrP
  rw [dif_pos hs, dif_pos ht, dif_pos (lt_of_lt_of_le hs h), dif_pos (lt_of_lt_of_le ht h)]
  rfl

/-- The state of instruction c at stage u is its state at stage m ≥ c + 1 (parameters and row restricted). -/
theorem stG_castLE {m : ℕ} : ∀ (u : ℕ) (h : m ≤ u) (θ : ParG u) (e : Fin u → ℝ) (c : Fin m),
    stG mat tr σ φ u θ e (Fin.castLE h c) = stG mat tr σ φ m (restrP h θ) (fun i => e (Fin.castLE h i)) c := by
  intro u h
  induction u, h using Nat.le_induction with
  | base => intro θ e c; rfl
  | succ u hmu ih =>
      intro θ e c
      have hc : (Fin.castLE (hmu.trans (Nat.le_succ u)) c : Fin (u + 1)) = Fin.castSucc (Fin.castLE hmu c) := rfl
      have hstep : stG mat tr σ φ (u + 1) θ e (Fin.castSucc (Fin.castLE hmu c))
          = stG mat tr σ φ u (restP θ) (Fin.init e) (Fin.castLE hmu c) := by
        simp only [stG, Fin.snoc_castSucc]
      have hθ : restrP hmu (restP θ) = restrP (hmu.trans (Nat.le_succ u)) θ := rfl
      have he : (fun i => (Fin.init e : Fin u → ℝ) (Fin.castLE hmu i)) = fun i => e (Fin.castLE (hmu.trans (Nat.le_succ u)) i) := rfl
      show stG mat tr σ φ (u + 1) θ e (Fin.castLE (hmu.trans (Nat.le_succ u)) c) = _
      rw [hc, hstep, ih (restP θ) (Fin.init e) c, hθ, he]

/-- The state of instruction s does not depend on the row coordinates after s. -/
lemma stG_update_lt {u : ℕ} (θ : ParG u) (e : Fin u → ℝ) (j : Fin u) (x : ℝ) (s : Fin u) (hs : s < j) (q : Fin 2) :
    stG mat tr σ φ u θ (Function.update e j x) s q = stG mat tr σ φ u θ e s q := by
  have h : (s : ℕ) + 1 ≤ u := s.isLt
  have hcs : s = Fin.castLE h (Fin.last s) := rfl
  rw [hcs, stG_castLE, stG_castLE]
  congr 2
  funext i
  have : (Fin.castLE h i : Fin u) ≠ j := by
    intro hij
    have := congrArg Fin.val hij
    simp only [Fin.coe_castLE] at this
    have := i.isLt
    omega
  rw [Function.update_of_ne this]

/-- The G-var coordinate of instruction j is affine in the row coordinate j, with slope its pivot. -/
lemma zG_update_self {u : ℕ} (θ : ParG u) (e : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    zG mat tr σ φ u θ (Function.update e j x) j = zG mat tr σ φ u θ e j + pg θ 0 j j * (x - e j) := by
  have h : (j : ℕ) + 1 ≤ u := j.isLt
  have hcs : j = Fin.castLE h (Fin.last j) := rfl
  unfold zG
  rw [hcs, stG_castLE, stG_castLE]
  set θ' := restrP h θ
  set e₁ : Fin (j + 1) → ℝ := fun i => Function.update e (Fin.castLE h (Fin.last j)) x (Fin.castLE h i)
  set e₀ : Fin (j + 1) → ℝ := fun i => e (Fin.castLE h i)
  have hinit : (Fin.init e₁ : Fin j → ℝ) = Fin.init e₀ := by
    funext i
    simp only [Fin.init, e₁, e₀]
    rw [Function.update_of_ne]
    intro hij
    have := congrArg Fin.val hij
    simp at this
    have := i.isLt
    omega
  have hlast : e₁ (Fin.last j) = x := by simp [e₁]
  have hlast0 : e₀ (Fin.last j) = e (Fin.castLE h (Fin.last j)) := rfl
  have hst : ∀ (e' : Fin (j + 1) → ℝ), stG mat tr σ φ (j + 1) θ' e' (Fin.last j) 0
      = newG mat tr θ' (stG mat tr σ φ j (restP θ') (Fin.init e')) (eg e') := by
    intro e'
    simp only [stG, Fin.snoc_last]
    rfl
  rw [hst, hst, hinit]
  have heg : ∀ s : ℕ, s < (j : ℕ) → eg e₁ s = eg e₀ s := by
    intro s hs
    have h1 : eg e₁ s = eg (Fin.init e₁) s := (eg_init e₁ hs).symm
    have h2 : eg e₀ s = eg (Fin.init e₀) s := (eg_init e₀ hs).symm
    rw [h1, h2, hinit]
  unfold newG
  have hgam : ∀ s : Fin j, gamRow mat tr θ' (stG mat tr σ φ j (restP θ') (Fin.init e₀)) (eg e₁) s
      = gamRow mat tr θ' (stG mat tr σ φ j (restP θ') (Fin.init e₀)) (eg e₀) s := fun s =>
    gamRow_congr mat tr (fun t _ q => rfl) (fun t _ => rfl) (heg s s.isLt)
  simp only [hgam]
  have haRow : ∀ ev : ℕ → ℝ, aRow mat tr θ' (stG mat tr σ φ j (restP θ') (Fin.init e₀)) ev j
      = ev j - ∑ t : Fin j, if cls mat tr t = oppClass mat tr j then
          pg θ' 1 j t * sg (stG mat tr σ φ j (restP θ') (Fin.init e₀)) 1 t else 0 := fun ev => rfl
  rw [haRow, haRow, eg_last, eg_last, hlast, hlast0,
    pg_restrP h θ 0 (Nat.lt_succ_self j) (Nat.lt_succ_self j)]
  simp only [Fin.coe_castLE, Fin.val_last]
  ring

/-! ### Gram-Schmidt for a symmetric positive bilinear form -/

section GS

variable {E : Type*} [AddCommGroup E] [Module ℝ E] (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) {N : ℕ} (c : ℕ → Fin N) (X D : ℕ → E)

lemma bil_ite_right (x y : E) (p : Prop) [Decidable p] : B x (if p then y else 0) = if p then B x y else 0 := by
  split_ifs <;> simp

lemma bil_sum_ite_right {s : ℕ} (x : E) (w : ℕ → ℝ) (u : ℕ) :
    B x (∑ t : Fin s, if c t = c u then w t • D t else 0) = ∑ t : Fin s, if c t = c u then w t * B x (D t) else 0 := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [bil_ite_right, map_smul, smul_eq_mul]

lemma bil_sum_ite_left {s : ℕ} (x : E) (w : ℕ → ℝ) (u : ℕ) :
    B (∑ t : Fin s, if c t = c u then w t • D t else 0) x = ∑ t : Fin s, if c t = c u then w t * B (D t) x else 0 := by
  rw [map_sum, LinearMap.sum_apply]
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs <;> simp

variable {B c X D}

/-- The orthonormality step: B(D r, Σ_(t<s, class) w_t D_t) = w_r when the D_t (t < s, class) are orthonormal. -/
lemma bil_orth_sum {u s r : ℕ} (hrs : r < s) (hr : c r = c u)
    (horth : ∀ t < s, c t = c u → ∀ t2 < s, c t2 = c u → B (D t) (D t2) = if t = t2 then 1 else 0)
    (w : ℕ → ℝ) :
    B (D r) (∑ t : Fin s, if c t = c u then w t • D t else 0) = w r := by
  rw [bil_sum_ite_right]
  rw [Finset.sum_eq_single ⟨r, hrs⟩]
  · simp only [hr, if_true]
    rw [horth r hrs hr r hrs hr, if_pos rfl, mul_one]
  · intro t _ ht
    split_ifs with hc
    · rw [horth r hrs hr t t.isLt hc, if_neg (fun h => ht (Fin.ext h.symm)), mul_zero]
    · rfl
  · intro h
    exact absurd (Finset.mem_univ _) h

variable (B c X D)

/-- **Gram-Schmidt for a symmetric positive bilinear form.** With Γ_ab = B(X_a, X_b), L = `cholRec` c Γ, and D_s the
    normalised residuals of the earlier members of u's class (all with nonzero pivots), the residual of X_u has
    B-square L_uu². -/
theorem gs_bilin (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x) {u : ℕ}
    (hL : ∀ s < u, c s = c u → cholRec c (fun a b => B (X a) (X b)) s s ≠ 0)
    (hD : ∀ s < u, c s = c u → D s = (cholRec c (fun a b => B (X a) (X b)) s s)⁻¹ •
      (X s - ∑ t : Fin s, if c t = c u then cholRec c (fun a b => B (X a) (X b)) s t • D t else 0)) :
    B (X u - ∑ s : Fin u, if c s = c u then cholRec c (fun a b => B (X a) (X b)) u s • D s else 0)
      (X u - ∑ s : Fin u, if c s = c u then cholRec c (fun a b => B (X a) (X b)) u s • D s else 0)
      = cholRec c (fun a b => B (X a) (X b)) u u ^ 2 := by
  set Γ : ℕ → ℕ → ℝ := fun a b => B (X a) (X b) with hΓ
  set L := cholRec c Γ with hLdef
  -- the invariant, by strong induction
  have key : ∀ s, s ≤ u → c s = c u →
      (∀ t < s, c t = c u → ∀ t2 < s, c t2 = c u → B (D t) (D t2) = if t = t2 then 1 else 0) ∧
      (∀ a, s ≤ a → a ≤ u → c a = c u → ∀ t < s, c t = c u → B (X a) (D t) = L a t) ∧
      B (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0)
        (X s - ∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = Γ s s - ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    intro hsu hsc
    have hO : ∀ t < s, c t = c u → ∀ t2 < s, c t2 = c u → B (D t) (D t2) = if t = t2 then 1 else 0 := by
      intro t ht htc t2 ht2 htc2
      rcases lt_trichotomy t t2 with hlt | heq | hgt
      · obtain ⟨O, A, -⟩ := ih t2 ht2 (ht2.le.trans hsu) htc2
        have hD2 := hD t2 (lt_of_lt_of_le ht2 hsu) htc2
        rw [hB, hD2, map_smul, LinearMap.smul_apply, map_sub, LinearMap.sub_apply, smul_eq_mul,
          A t2 le_rfl (ht2.le.trans hsu) htc2 t hlt htc, bil_sum_ite_left, if_neg (Nat.ne_of_lt hlt)]
        have h := bil_orth_sum hlt htc O (fun r => L t2 r)
        rw [bil_sum_ite_right] at h
        have : (∑ r : Fin t2, if c r = c u then L t2 r * B (D r) (D t) else 0) = L t2 t := by
          rw [← h]
          refine Finset.sum_congr rfl fun r _ => ?_
          split_ifs with hr
          · rw [hB]
          · rfl
        rw [this, sub_self, mul_zero]
      · subst heq
        rw [if_pos rfl]
        obtain ⟨O, A, hRR⟩ := ih t ht (ht.le.trans hsu) htc
        have hD2 := hD t (lt_of_lt_of_le ht hsu) htc
        have hLt := hL t (lt_of_lt_of_le ht hsu) htc
        rw [hD2]
        simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
        rw [hRR]
        have hnn : 0 ≤ Γ t t - ∑ r : Fin t, if c r = c u then L t r ^ 2 else 0 := by
          rw [← hRR]; exact hpos _
        have hsq : L t t ^ 2 = Γ t t - ∑ r : Fin t, if c r = c u then L t r ^ 2 else 0 := by
          have hdiag : L t t = Real.sqrt (Γ t t - ∑ r : Fin t, if c r = c t then L t r ^ 2 else 0) := by
            rw [hLdef, cholRec_diag]
          rw [hdiag, htc, Real.sq_sqrt hnn]
        rw [← hsq]
        field_simp
      · obtain ⟨O, A, -⟩ := ih t ht (ht.le.trans hsu) htc
        have hD2 := hD t (lt_of_lt_of_le ht hsu) htc
        rw [hD2, map_smul, LinearMap.smul_apply, map_sub, LinearMap.sub_apply, smul_eq_mul,
          A t le_rfl (ht.le.trans hsu) htc t2 hgt htc2, bil_sum_ite_left, if_neg (Nat.ne_of_gt hgt)]
        have h := bil_orth_sum hgt htc2 O (fun r => L t r)
        rw [bil_sum_ite_right] at h
        have : (∑ r : Fin t, if c r = c u then L t r * B (D r) (D t2) else 0) = L t t2 := by
          rw [← h]
          refine Finset.sum_congr rfl fun r _ => ?_
          split_ifs with hr
          · rw [hB]
          · rfl
        rw [this, sub_self, mul_zero]
    have hA : ∀ a, s ≤ a → a ≤ u → c a = c u → ∀ t < s, c t = c u → B (X a) (D t) = L a t := by
      intro a hsa hau hac t ht htc
      obtain ⟨O, A, -⟩ := ih t ht (ht.le.trans hsu) htc
      have hD2 := hD t (lt_of_lt_of_le ht hsu) htc
      have hta : t < a := lt_of_lt_of_le ht hsa
      rw [hD2, map_smul, smul_eq_mul, map_sub, bil_sum_ite_right]
      have hsum : (∑ r : Fin t, if c r = c u then L t r * B (X a) (D r) else 0)
          = ∑ r : Fin t, if c r = c a then L t r * L a r else 0 := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [hac]
        split_ifs with hr
        · rw [A a hta.le hau hac r r.isLt hr]
        · rfl
      rw [hsum, hLdef, cholRec_lt_same c Γ hta (htc.trans hac.symm), div_eq_inv_mul]
    refine ⟨hO, hA, ?_⟩
    have hXS : B (X s) (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
      rw [bil_sum_ite_right]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with htc
      · rw [hA s le_rfl hsu hsc t t.isLt htc, sq]
      · rfl
    have hSS : B (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        (∑ t : Fin s, if c t = c u then L s t • D t else 0)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by
      rw [bil_sum_ite_left]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with htc
      · rw [bil_orth_sum t.isLt htc hO (fun r => L s r), sq]
      · rfl
    have hSX : B (∑ t : Fin s, if c t = c u then L s t • D t else 0) (X s)
        = ∑ t : Fin s, if c t = c u then L s t ^ 2 else 0 := by rw [hB, hXS]
    have hXX : B (X s) (X s) = Γ s s := rfl
    simp only [map_sub, LinearMap.sub_apply]
    rw [hXS, hSS, hSX, hXX]
    ring
  obtain ⟨-, -, hRR⟩ := key u le_rfl rfl
  rw [hRR, hLdef, cholRec_diag, Real.sq_sqrt]
  rw [← hRR]
  exact hpos _

end GS

/-! ### The direction recursion at any stage -/

lemma stG_lt_eq {u s : ℕ} (hs : s < u) (θ : ParG u) (e : Fin u → ℝ) (t : Fin s) (q : Fin 2) :
    stG mat tr σ φ s (restP (restrP (Nat.succ_le_of_lt hs) θ))
        (Fin.init (fun i => e (Fin.castLE (Nat.succ_le_of_lt hs) i))) t q
      = stG mat tr σ φ u θ e ⟨t, t.isLt.trans hs⟩ q := by
  have h := stG_castLE mat tr σ φ u (Nat.succ_le_of_lt hs) θ e (Fin.castSucc t)
  have h2 : stG mat tr σ φ (s + 1) (restrP (Nat.succ_le_of_lt hs) θ) (fun i => e (Fin.castLE (Nat.succ_le_of_lt hs) i))
      (Fin.castSucc t) = stG mat tr σ φ s (restP (restrP (Nat.succ_le_of_lt hs) θ))
        (Fin.init (fun i => e (Fin.castLE (Nat.succ_le_of_lt hs) i))) t := by
    simp only [stG, Fin.snoc_castSucc]
  rw [← h2, ← h]
  rfl

/-- The direction coordinate of instruction s at any later stage u: dir_s = λ_s (x̃^s − Σ_(t<s, class) L_st dir_t). -/
lemma sg_dir_rec {u s : ℕ} (hs : s < u) (θ : ParG u) (e : Fin u → ℝ) :
    sg (stG mat tr σ φ u θ e) 1 s = pg θ 3 s s * (inpM σ φ θ u s (zG mat tr σ φ u θ e)
      - ∑ t : Fin s, if cls mat tr t = cls mat tr s then pg θ 0 s t * sg (stG mat tr σ φ u θ e) 1 t else 0) := by
  have h : s + 1 ≤ u := Nat.succ_le_of_lt hs
  set θ' := restrP h θ with hθ'
  set e' : Fin (s + 1) → ℝ := fun i => e (Fin.castLE h i) with he'
  set S := stG mat tr σ φ s (restP θ') (Fin.init e') with hS
  have h1 : sg (stG mat tr σ φ u θ e) 1 s = newD mat tr σ φ θ' S := by
    rw [sg, dif_pos hs]
    have hc : (⟨s, hs⟩ : Fin u) = Fin.castLE h (Fin.last s) := rfl
    rw [hc, stG_castLE]
    simp only [stG, Fin.snoc_last]
    rfl
  rw [h1]
  unfold newD
  rw [pg_restrP h θ 3 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  congr 2
  · unfold inpM
    rw [dif_pos le_rfl, dif_pos hs.le]
    congr 2
    · funext b
      rw [pg_restrP h θ 4 (b.isLt.trans (Nat.lt_succ_self s)) (b.isLt.trans (Nat.lt_succ_self s))]
    · funext c
      exact stG_lt_eq mat tr σ φ hs θ e (Fin.castLE le_rfl c) 0
  · refine Finset.sum_congr rfl fun t _ => ?_
    rw [pg_restrP h θ 0 (Nat.lt_succ_self s) (t.isLt.trans (Nat.lt_succ_self s))]
    have hsg : sg S 1 t = sg (stG mat tr σ φ u θ e) 1 t := by
      rw [sg_of_lt S 1 t, sg, dif_pos (t.isLt.trans hs), hS, stG_lt_eq mat tr σ φ hs θ e t 1]
    rw [hsg]

/-! ### Pseudo-Lipschitz functions of the Gaussian row form a module; E[f g] is a bilinear form on it -/

/-- The pseudo-Lipschitz functions of ξ ∈ ℝ^u. -/
def plSub (u : ℕ) : Submodule ℝ ((Fin u → ℝ) → ℝ) where
  carrier := {f | Plx f}
  add_mem' := fun ha hb => Plx.add ha hb
  zero_mem' := plx_const 0
  smul_mem' := fun c _ hf => (plx_const c).mul hf

lemma integrable_mul_plx {u : ℕ} {f g : (Fin u → ℝ) → ℝ} (hf : Plx f) (hg : Plx g) :
    Integrable (fun ξ => f ξ * g ξ) (stdPi u) := by
  obtain ⟨L, p, h⟩ := (hf.mul hg).pl
  exact integrable_stdPi_of_growth h.continuous.aestronglyMeasurable fun ξ => h.growth ξ

/-- B(f, g) = E[f(ξ) g(ξ)], ξ ~ N(0, I_u), on pseudo-Lipschitz functions. -/
def l2Form (u : ℕ) : plSub u →ₗ[ℝ] plSub u →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun f g => ∫ ξ, (f : (Fin u → ℝ) → ℝ) ξ * (g : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u))
    (fun f1 f2 g => by
      simp only [Submodule.coe_add, Pi.add_apply, add_mul]
      exact integral_add (integrable_mul_plx f1.2 g.2) (integrable_mul_plx f2.2 g.2))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, mul_assoc]
      exact integral_const_mul c _)
    (fun f g1 g2 => by
      simp only [Submodule.coe_add, Pi.add_apply, mul_add]
      exact integral_add (integrable_mul_plx f.2 g1.2) (integrable_mul_plx f.2 g2.2))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
      rw [← integral_const_mul]
      congr 1
      funext ξ
      ring)

lemma l2Form_apply {u : ℕ} (f g : plSub u) :
    l2Form u f g = ∫ ξ, (f : (Fin u → ℝ) → ℝ) ξ * (g : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) := rfl

lemma l2Form_symm (u : ℕ) : ∀ f g : plSub u, l2Form u f g = l2Form u g f := fun f g => by
  simp only [l2Form_apply]
  congr 1
  funext ξ
  ring

lemma l2Form_self_nonneg (u : ℕ) : ∀ f : plSub u, 0 ≤ l2Form u f f := fun f => by
  rw [l2Form_apply]
  exact integral_nonneg fun ξ => mul_self_nonneg _

/-- A pseudo-Lipschitz f with E f(ξ)² = 0 vanishes at every row (continuous, N(0, I_u) has full support). -/
lemma eq_zero_of_integral_mul_self {u : ℕ} {f : (Fin u → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    (h : ∫ ξ, f ξ * f ξ ∂(stdPi u) = 0) (ξ : Fin u → ℝ) : f ξ = 0 := by
  by_contra hy
  have := isOpenPosMeasure_stdPi u
  have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := ξ)
    (hf.continuous.mul hf.continuous) (integrable_sq_of_pl hf) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
  simp only [Pi.mul_apply] at hp
  linarith

/-! ### Gram-Schmidt in L² for the limit row map, and the later-use pivot lemma -/

variable (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {φ}

/-- A limit parameter of instruction k read from any later stage m: the row `newRowStar` created at stage k. -/
lemma pg_star_new {K k m t : ℕ} (hkm : k < m) (ht : t < k + 1) (q : Fin 5) :
    pg (thetaStarG mat tr σ φ ψ K m) q k t
      = newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) ⟨t, ht⟩ q := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hkm) q (Nat.lt_succ_self k) ht]
  show pg (growP (thetaStarG mat tr σ φ ψ K k) _) q k t = _
  rw [pg_growP_new _ _ q ht]

/-- The Cholesky coefficients of the stage-k limit Gram matrix are the limit parameters `pg θ 0`, read at any later
    stage. -/
lemma pg_star_own_chol {K k m t : ℕ} (hkm : k < m) (ht : t ≤ k) :
    pg (thetaStarG mat tr σ φ ψ K m) 0 k t
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t := by
  rw [pg_star_new mat tr σ ψ hkm (Nat.lt_succ_of_le ht)]
  rfl

/-- A pivot of a use whose matrix is used again is inverted in the limit parameters `pg θ 3`. -/
lemma pg_star_own_inv {K k m : ℕ} (hkm : k < m) (hl : usedLater mat K k) :
    pg (thetaStarG mat tr σ φ ψ K m) 3 k k
      = (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k)⁻¹ := by
  rw [pg_star_new mat tr σ ψ hkm (Nat.lt_succ_self k)]
  simp [newRowStar, hl]

/-- The limit parameters of the earlier stages, read at stage u, are the stage-u Cholesky quantities. -/
lemma pg_star_chol_of_cont {K u s t : ℕ} (hGC : GramCont mat tr σ φ ψ K u) (hs : s < u) (ht : t ≤ s) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 s t
      = cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s t :=
  (pg_star_own_chol mat tr σ ψ hs ht).trans
    (cholRec_congr (cls mat tr) s (fun c d hc hd => (gramGM_stage_of_cont mat tr σ hGC hs.le hc hd).symm) t)

lemma pg_star_chol (hφ : JointPL φ) {K u s t : ℕ} (hs : s < u) (ht : t ≤ s) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 s t
      = cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s t :=
  pg_star_chol_of_cont mat tr σ ψ (gramCont_of_jointPL mat tr σ hφ) hs ht

lemma pg_star_inv_of_cont {K u s : ℕ} (hGC : GramCont mat tr σ φ ψ K u) (hs : s < u) (hu : u < K)
    (hm : mat u = mat s) :
    pg (thetaStarG mat tr σ φ ψ K u) 3 s s
      = (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s)⁻¹ :=
  (pg_star_own_inv mat tr σ ψ hs ⟨u, Finset.mem_Ioo.2 ⟨hs, hu⟩, hm⟩).trans
    (congrArg _ (cholRec_congr (cls mat tr) s
      (fun c d hc hd => (gramGM_stage_of_cont mat tr σ hGC hs.le hc hd).symm) s))

lemma pg_star_inv (hφ : JointPL φ) {K u s : ℕ} (hs : s < u) (hu : u < K) (hm : mat u = mat s) :
    pg (thetaStarG mat tr σ φ ψ K u) 3 s s
      = (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s)⁻¹ :=
  pg_star_inv_of_cont mat tr σ ψ (gramCont_of_jointPL mat tr σ hφ) hs hu hm

/-- **Gram-Schmidt in L².** If the limit pivots of the earlier uses of u's class are nonzero (u < K), the limit
    pivot of u is the L² norm of its Gram-Schmidt residual: L*_uu² = E res_u(ξ)². -/
theorem pivot_sq_eq (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s ≠ 0) :
    ∫ ξ, resStar mat tr σ φ ψ K u ξ * resStar mat tr σ φ ψ K u ξ ∂(stdPi u)
      = cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ^ 2 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  have hXpl : ∀ a, Plx fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ) := fun a => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ a).pl_at
    exact LocPL.of_pl h
  have hDpl : ∀ s, Plx fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s := fun s => by
    obtain ⟨L, p, h⟩ := (locPL_sg (locPL_stGM mat tr σ φ hφ u θ) 1 s).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun a => ⟨fun ξ => inpM σ φ θ u a (zG mat tr σ φ u θ ξ), hXpl a⟩
  let D : ℕ → plSub u := fun s => ⟨fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s, hDpl s⟩
  have hΓ : (fun a b => l2Form u (X a) (X b)) = gramG mat tr σ φ u θ := rfl
  have hgs := gs_bilin (l2Form u) (cls mat tr) X D
    (l2Form_symm u) (l2Form_self_nonneg u)
    (u := u) (by rw [hΓ]; exact hprev)
    (fun s hs hc => by
      rw [hΓ]
      apply Subtype.ext
      funext ξ
      simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
        Finset.sum_apply, smul_eq_mul]
      rw [sg_dir_rec mat tr σ φ hs θ ξ, pg_star_inv mat tr σ ψ hφ hs hu ((cls_eq_iff mat tr).1 hc).1.symm]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [hc]
      split_ifs with htc
      · rw [pg_star_chol mat tr σ ψ hφ hs t.isLt.le]
        simp [hθ]
      · simp)
  rw [hΓ] at hgs
  rw [← hgs, l2Form_apply]
  congr 1
  funext ξ
  simp only [X, D, Submodule.coe_sub, Submodule.coe_sum, Pi.sub_apply, Finset.sum_apply]
  unfold resStar
  congr 2 <;>
  · refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs <;> simp [hθ]

/-- **Later-use pivot lemma.** If the earlier pivots of u's class are nonzero, and the limit input of u depends on
    a Gaussian row coordinate j that comes after every earlier use of u's class, the pivot of u is nonzero. -/
theorem pivot_ne_of_dep (hφ : JointPL φ) {K u j : ℕ} (hu : u < K) (hju : j < u)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s ≠ 0)
    (hj : ∀ s < u, cls mat tr s = cls mat tr u → s < j)
    (hdep : ∃ (ξ : Fin u → ℝ) (x : ℝ),
      inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u
          (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x))
        ≠ inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  obtain ⟨ξ, x, hx⟩ := hdep
  -- the residual changes with ξ_j: the earlier directions do not depend on it
  have hres : resStar mat tr σ φ ψ K u (Function.update ξ ⟨j, hju⟩ x) ≠ resStar mat tr σ φ ψ K u ξ := by
    unfold resStar
    have hsum : (∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
            * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x)) 1 s else 0)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
            * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 s else 0 := by
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs with hc
      · rw [sg_of_lt, sg_of_lt, stG_update_lt mat tr σ φ _ ξ ⟨j, hju⟩ x s (hj s s.isLt hc)]
      · rfl
    rw [hsum]
    intro h
    exact hx (by linarith)
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K u
  -- the earlier pivots nonzero, so the pivot is the L² norm of the residual
  by_contra h0
  have hsq := pivot_sq_eq mat tr σ ψ hφ hu hprev
  rw [h0] at hsq
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at hsq
  exact hres ((eq_zero_of_integral_mul_self hpl hsq _).trans (eq_zero_of_integral_mul_self hpl hsq ξ).symm)

end TensorEngine.Programs.GenX
