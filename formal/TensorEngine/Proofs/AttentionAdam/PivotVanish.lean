/- With two or more positions, a step-1 forward pivot of W_O vanishes in the limit, for every configuration.

   The step-1 W_V events G_q(κ v̂_0) = E[ψ(v̂_0 c) H_q], c = Σ_p κ_p H_p, are proportional in q: H_q − λ_q c is
   uncorrelated with c, hence (Gaussian) independent of it and averages out (`integral_mul_perp`, from the reflection
   symmetry of the image law). So G_q(κ y) = λ_q g(y) for one function g (`Ostar_prop`) and the step-1 inputs
   A_1p = Σ_q P_1,pq (V_0q − η λ_q g(v̂_0)) add at most one direction to span{V_0q} = span{A_0q}: either A_10 or A_11
   is a fixed combination of the earlier inputs of its class (`pivot_zero_of_comb`), so `step1_pivot_vanishes`. -/
import TensorEngine.Proofs.AttentionAdam.StepOne
import TensorEngine.Proofs.Blocks.GaussRows

open MeasureTheory Finset Matrix

noncomputable section

namespace TensorEngine.Programs

/-! ### Linear functionals of the standard Gaussian -/

/-- **An uncorrelated linear functional averages out**: E[f(k·ξ) (r·ξ)] = 0 when k·r = 0 (k, r read through an
    injective coordinate map). -/
theorem integral_mul_perp {d K : ℕ} (e : Fin d → Fin K) (he : Function.Injective e) (k r : Fin d → ℝ)
    (hkr : ∑ b, k b * r b = 0) (f : ℝ → ℝ) (hf : Measurable f) :
    ∫ ξ, f (∑ b, k b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdPi K) = 0 := by
  set P : Matrix (Fin d) (Fin K) ℝ := Matrix.of fun b l => if l = e b then 1 else 0
  have hP : ∀ ξ : Fin K → ℝ, P *ᵥ ξ = fun b => ξ (e b) := fun ξ => by
    funext b
    simp [P, Matrix.mulVec, dotProduct]
  have hPP : P * P.transpose = 1 := by
    ext b b'
    simp only [P, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, mul_ite, mul_one, mul_zero,
      Matrix.one_apply]
    rw [sum_eq_single (e b) (fun l _ hl => by simp [hl]) (by simp)]
    simp [he.eq_iff]
  set M₁ : Matrix (Fin 2) (Fin d) ℝ := Matrix.of fun i b => ![k b, r b] i
  set M₂ : Matrix (Fin 2) (Fin d) ℝ := Matrix.of fun i b => ![k b, -r b] i
  have hM : (M₁ * P) * (M₁ * P).transpose = (M₂ * P) * (M₂ * P).transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul,
      Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [M₁, M₂, Matrix.mul_apply, hkr, mul_comm (r _) (k _), sum_neg_distrib]
  set G : (Fin 2 → ℝ) → ℝ := fun y => f (y 0) * y 1
  have hG : Measurable G := (hf.comp (measurable_pi_apply 0)).mul (measurable_pi_apply 1)
  have h₁ := Blocks.integral_mulVec_stdG (M₁ * P) G hG
  have h₂ := Blocks.integral_mulVec_stdG (M₂ * P) G hG
  rw [hM, ← h₂] at h₁
  have hv : ∀ (M : Matrix (Fin 2) (Fin d) ℝ) ξ, (M * P) *ᵥ ξ = M *ᵥ fun b => ξ (e b) := fun M ξ => by
    rw [← Matrix.mulVec_mulVec, hP]
  simp only [G, hv, M₁, M₂, Matrix.mulVec, dotProduct, Matrix.of_apply] at h₁
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, neg_mul, sum_neg_distrib, mul_neg,
    integral_neg] at h₁
  change ∫ ξ, f (∑ b, k b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K))
    = -∫ ξ, f (∑ b, k b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K)) at h₁
  change ∫ ξ, f (∑ b, k b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K)) = 0
  linarith

namespace GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **A fixed combination of earlier inputs of the class has a zero limit pivot** (at any stage u, any parameters):
    the converse of `limit_span_of_pivot_zero`, from `pivot_zero_of_span` in L². -/
theorem pivot_zero_of_comb (hφ : JointPL φ) {u a m : ℕ} (θ : ParG u) (F : Fin m → ℕ) (hF : ∀ i, F i < a)
    (hc : ∀ i, cls mat tr (F i) = cls mat tr a) (γ : Fin m → ℝ)
    (h : ∀ ξ, inpM σ φ θ u a (zG mat tr σ φ u θ ξ) = ∑ i, γ i * inpM σ φ θ u (F i) (zG mat tr σ φ u θ ξ)) :
    cholRec (cls mat tr) (gramG mat tr σ φ u θ) a a = 0 := by
  have hXpl : ∀ b, Plx fun ξ => inpM σ φ θ u b (zG mat tr σ φ u θ ξ) := fun b => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ b).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun b => ⟨fun ξ => inpM σ φ θ u b (zG mat tr σ φ u θ ξ), hXpl b⟩
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := fun f g => by
    simp only [l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2Form u f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  refine pivot_zero_of_span (l2Form u) (cls mat tr) X hsymm hpos (fun s => ∑ i, if F i = s then γ i else 0) ?_
  apply Subtype.ext
  funext ξ
  simp only [X, Submodule.coe_sum, Finset.sum_apply, apply_ite (fun f : plSub u => (f : (Fin u → ℝ) → ℝ) ξ),
    Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, ZeroMemClass.coe_zero, Pi.zero_apply, h ξ, sum_mul]
  have hx : ∀ x : Fin a, (if cls mat tr x = cls mat tr a then
      ∑ i, (if F i = x then γ i else 0) * inpM σ φ θ u x (zG mat tr σ φ u θ ξ) else 0)
      = ∑ i, if (⟨F i, hF i⟩ : Fin a) = x then γ i * inpM σ φ θ u (F i) (zG mat tr σ φ u θ ξ) else 0 := by
    intro x
    split_ifs with hcx
    · refine sum_congr rfl fun i _ => ?_
      by_cases hi : F i = x
      · simp only [hi, ↓reduceIte]
      · simp only [hi, ↓reduceIte, show ¬ (⟨F i, hF i⟩ : Fin a) = x from fun h' => hi (congrArg Fin.val h'),
          zero_mul]
    · refine (sum_eq_zero fun i _ => ?_).symm
      simp only [show ¬ (⟨F i, hF i⟩ : Fin a) = x from fun h' => hcx (h' ▸ hc i), ↓reduceIte]
  rw [sum_congr rfl fun x _ => hx x, sum_comm]
  simp only [sum_ite_eq, mem_univ, ↓reduceIte]

end GenX

namespace AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} (c : Cfg S d) (T : ℕ)

/-! ### The step-1 W_V events are proportional across positions -/

/-- The token coefficients of c = Σ_p κ_p H_p on the embedding coordinates. -/
def kTok (κ : Fin S → ℝ) (b : Fin d) : ℝ := ∑ p, κ p * c.x p b

/-- λ_q = ⟨x_q, k⟩/‖k‖²: the regression coefficient of H_q on c. -/
def lam (κ : Fin S → ℝ) (q : Fin S) : ℝ := (∑ b, c.x q b * kTok c κ b) / ∑ b, kTok c κ b * kTok c κ b

/-- c = Σ_p κ_p H_p on the Gaussian row. -/
def cTok (κ : Fin S → ℝ) (ξ : Fin (K S d T) → ℝ) : ℝ := ∑ b, kTok c κ b * ξ ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩

/-- g(y) = E[ψ(y c) c]. -/
def gStep (κ : Fin S → ℝ) (y : ℝ) : ℝ :=
  ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * cTok c T κ ξ) * cTok c T κ ξ ∂(stdPi (K S d T))

lemma sum_hTok (κ : Fin S → ℝ) (y : ℝ) (ξ : Fin (K S d T) → ℝ) :
    ∑ p, κ p * y * hTok c T p ξ = y * cTok c T κ ξ := by
  simp only [hTok, cTok, kTok, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun b _ => sum_congr rfl fun p _ => by ring

lemma emb_inj (T : ℕ) : Function.Injective fun b : Fin d => (⟨idx (.emb b : Slot S d), emb_lt_K T b⟩ : Fin (K S d T)) :=
  fun b b' h => by
    have := idx_inj (congrArg Fin.val h)
    simpa using this

variable {c T}

/-- **The step-1 W_V events are proportional across positions**: G_q(κ y) = λ_q g(y). -/
lemma Ostar_prop (hc : Reg c) (κ : Fin S → ℝ) (q : Fin S) (y : ℝ) :
    Ostar c T (.fwd 2 q) 1 (fun k => κ (unflat k).2 * y) = lam c κ q * gStep c T κ y := by
  rw [Ostar_fwd]
  simp only [unflat_pair, sum_hTok]
  set e : Fin d → Fin (K S d T) := fun b => ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩
  set r : Fin d → ℝ := fun b => c.x q b - lam c κ q * kTok c κ b
  have hsplit : ∀ ξ, hTok c T q ξ = lam c κ q * cTok c T κ ξ + ∑ b, r b * ξ (e b) := fun ξ => by
    simp only [hTok, cTok, r, e, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun b _ => by ring
  have hperp : ∑ b, kTok c κ b * r b = 0 := by
    simp only [r, mul_sub, sum_sub_distrib]
    by_cases h0 : ∑ b, kTok c κ b * kTok c κ b = 0
    · have hk : ∀ b, kTok c κ b = 0 := fun b => by
        have := (sum_eq_zero_iff_of_nonneg fun b _ => mul_self_nonneg (kTok c κ b)).1 h0 b (mem_univ _)
        exact mul_self_eq_zero.1 this
      simp [hk]
    · have h2 : ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = ∑ b, c.x q b * kTok c κ b := by
        rw [show ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = lam c κ q * ∑ b, kTok c κ b * kTok c κ b from by
          rw [mul_sum]
          exact sum_congr rfl fun _ _ => by ring]
        exact div_mul_cancel₀ _ h0
      rw [h2, sub_eq_zero]
      exact sum_congr rfl fun _ _ => mul_comm _ _
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have hcT : Plx (cTok c T κ) :=
    LocPL.finset_sum (F := fun b _ ξ => kTok c κ b * ξ ⟨_, emb_lt_K T b⟩) _ fun _ _ => (plx_const _).mul (plx_coord _)
  have hR : Plx fun ξ => ∑ b, r b * ξ (e b) :=
    LocPL.finset_sum (F := fun b _ ξ => r b * ξ (e b)) _ fun _ _ => (plx_const _).mul (plx_coord _)
  have hF : Plx fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => y * cTok c T κ ξ) :=
    LocPL.comp_pl hL (F := fun _ _ ξ => y * cTok c T κ ξ) fun _ => (plx_const _).mul hcT
  have hf : Measurable fun z => AdamMlp.adS c.adam (fun _ : Fin 1 => y * z) :=
    (hL.continuous.comp (continuous_pi fun _ => continuous_const.mul continuous_id)).measurable
  simp only [hsplit, mul_add]
  rw [integral_add (by simpa only [mul_left_comm] using (integrable_mul_plx hF hcT).const_mul (lam c κ q))
    (integrable_mul_plx hF hR)]
  have h0 := integral_mul_perp e (emb_inj T) (kTok c κ) r hperp _ hf
  simp only [gStep, ← integral_const_mul]
  rw [show (∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * cTok c T κ ξ) * ∑ b, r b * ξ (e b) ∂(stdPi (K S d T))) = 0
    from h0, add_zero]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)

/-! ### The vanishing pivot -/

variable (c T) in
/-- The step-0 limit input of W_O at q at stage u: A_0q = Σ_r P_0,qr V_0r. -/
lemma inp_fo0_rows {u : ℕ} (q : Fin S) (hs : idx (.fo 0 q : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo 0 q : Slot S d))
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = ∑ r, causalSoftmaxRow q (fun k => pMom c T u (idx (.sc 0 q k : Slot S d))) r
        * pRow c T u ξ (idx (.fw 2 r : Slot S d)) := by
  rw [inp_stage c T hs]
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR, z_sc, z_zf0, mul_zero, sub_zero, Fin.isValue]

lemma cls_fo_fo (T t t' : ℕ) (p p' : Fin S) :
    cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) = cls (aMat S d T) (aTr S d) (idx (.fo t' p' : Slot S d)) :=
  (cls_eq_iff _ _).2 ⟨by rw [aMat_fo, aMat_fo], by rw [aTr_fo, aTr_fo]⟩

/-- A causal row at position 0 reads position 0 only. -/
lemma sum_causal_zero {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (s : Fin S → ℝ) (F : Fin S → ℝ) :
    ∑ q, causalSoftmaxRow p₀ s q * F q = causalSoftmaxRow p₀ s p₀ * F p₀ :=
  Fintype.sum_eq_single p₀ fun q hq => by
    rw [causalSoftmaxRow_masked _ _ _ fun h => hq (Fin.ext (by have := Fin.le_def.1 h; omega)), zero_mul]

/-- A causal row at position 1 reads positions 0 and 1 only. -/
lemma sum_causal_one {p₀ p₁ : Fin S} (h₀ : (p₀ : ℕ) = 0) (h₁ : (p₁ : ℕ) = 1) (s : Fin S → ℝ) (F : Fin S → ℝ) :
    ∑ q, causalSoftmaxRow p₁ s q * F q = causalSoftmaxRow p₁ s p₀ * F p₀ + causalSoftmaxRow p₁ s p₁ * F p₁ :=
  Fintype.sum_eq_add p₀ p₁ (fun h => by simp [h] at h₀; omega) fun q ⟨hq₀, hq₁⟩ => by
    rw [causalSoftmaxRow_masked _ _ _ fun h => by
      have := Fin.le_def.1 h
      exact hq₀ (Fin.ext (by have : (q : ℕ) ≠ 1 := fun e => hq₁ (Fin.ext (by omega)); omega)), zero_mul]

/-- **With two or more positions a step-1 forward pivot of W_O vanishes**, for every configuration (`Reg` only):
    the limit inputs A_10, A_11 are not both outside the span of the earlier inputs of their class. -/
theorem step1_pivot_vanishes (hc : Reg c) (hS : 2 ≤ S) :
    ¬ (pPiv c T (idx (.fo 1 ⟨0, by omega⟩ : Slot S d)) ∧ pPiv c T (idx (.fo 1 ⟨1, by omega⟩ : Slot S d))) := by
  rintro ⟨hp₀, hp₁⟩
  set p₀ : Fin S := ⟨0, by omega⟩
  set p₁ : Fin S := ⟨1, by omega⟩
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.fo 1 p₁ : Slot S d)
  set i₀₀ := idx (.fo 0 p₀ : Slot S d)
  set i₀₁ := idx (.fo 0 p₁ : Slot S d)
  set i₁₀ := idx (.fo 1 p₀ : Slot S d)
  have h₀₀ : i₀₀ < i₁₀ := idx_lt_idx (by simp [Slot.major])
  have h₀₁ : i₀₁ < i₁₀ := idx_lt_idx (by simp [Slot.major])
  have h₁₀ : i₁₀ < u := Nat.add_lt_add_left (by simp [Slot.minor, p₀, p₁]) _
  -- the inputs at stage u in the rows V_0r, the coordinate y of v̂_0 and g = gStep
  set X : ℕ → (Fin u → ℝ) → ℝ := fun s ξ => GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
    (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
  set V : Fin S → (Fin u → ℝ) → ℝ := fun r ξ => pRow c T u ξ (idx (.fw 2 r : Slot S d))
  set κ := kap c T u
  set g : (Fin u → ℝ) → ℝ := fun ξ => gStep c T κ (pRow c T u ξ (idx (.bo 0 : Slot S d)))
  set P₀ := fun q r => causalSoftmaxRow q (fun k => pMom c T u (idx (.sc 0 q k : Slot S d))) r
  set P₁ := fun q r => causalSoftmaxRow q (fun k => pMom c T u (idx (.sc 1 q k : Slot S d))) r
  have hX₀₀ : ∀ ξ, X i₀₀ ξ = P₀ p₀ p₀ * V p₀ ξ := fun ξ => by
    simp only [X, i₀₀, inp_fo0_rows c T p₀ (h₀₀.trans h₁₀).le]
    exact sum_causal_zero rfl _ _
  have hX₀₁ : ∀ ξ, X i₀₁ ξ = P₀ p₁ p₀ * V p₀ ξ + P₀ p₁ p₁ * V p₁ ξ := fun ξ => by
    simp only [X, i₀₁, inp_fo0_rows c T p₁ (h₀₁.trans h₁₀).le]
    exact sum_causal_one rfl rfl _ _
  have hX₁₀ : ∀ ξ, X i₁₀ ξ = P₁ p₀ p₀ * (V p₀ ξ - c.adam.η * (lam c κ p₀ * g ξ)) := fun ξ => by
    simp only [X, i₁₀, inp_fo1 c T p₀ h₁₀.le, Ostar_prop hc]
    exact sum_causal_zero rfl _ _
  have hX₁₁ : ∀ ξ, X u ξ = P₁ p₁ p₀ * (V p₀ ξ - c.adam.η * (lam c κ p₀ * g ξ))
      + P₁ p₁ p₁ * (V p₁ ξ - c.adam.η * (lam c κ p₁ * g ξ)) := fun ξ => by
    simp only [X, u, inp_fo1 c T p₁ le_rfl, Ostar_prop hc]
    exact sum_causal_one rfl rfl _ _
  have hd₀ : P₀ p₀ p₀ ≠ 0 := (softmax_diag_pos _ _).ne'
  have hd₁ : P₀ p₁ p₁ ≠ 0 := (softmax_diag_pos _ _).ne'
  have he : P₁ p₀ p₀ ≠ 0 := (softmax_diag_pos _ _).ne'
  by_cases hηl : c.adam.η * lam c κ p₀ = 0
  -- A_10 = (P_1,00/P_0,00) A_00
  · refine hp₀ ?_
    rw [← stage_piv hφ h₁₀]
    refine pivot_zero_of_comb _ _ _ hφ _ ![i₀₀] (fun i => by fin_cases i; exact h₀₀)
      (fun i => by fin_cases i; exact cls_fo_fo T 0 1 p₀ p₀) ![P₁ p₀ p₀ / P₀ p₀ p₀] fun ξ => ?_
    change X i₁₀ ξ = _
    simp only [Fin.sum_univ_one, Matrix.cons_val_zero]
    change X i₁₀ ξ = P₁ p₀ p₀ / P₀ p₀ p₀ * X i₀₀ ξ
    rw [hX₁₀, hX₀₀, ← mul_assoc, hηl, zero_mul, sub_zero]
    field_simp
  -- A_11 is a combination of A_00, A_01 and A_10
  · obtain ⟨hη, hl⟩ := mul_ne_zero_iff.1 hηl
    refine hp₁ (pivot_zero_of_comb _ _ _ hφ _ ![i₀₀, i₀₁, i₁₀]
      (fun i => by fin_cases i; exacts [h₀₀.trans h₁₀, h₀₁.trans h₁₀, h₁₀])
      (fun i => by fin_cases i <;> exact cls_fo_fo T _ _ _ _)
      ![P₁ p₁ p₀ / P₀ p₀ p₀ - P₁ p₁ p₁ * P₀ p₁ p₀ / (P₀ p₀ p₀ * P₀ p₁ p₁)
          - (P₁ p₁ p₀ * lam c κ p₀ + P₁ p₁ p₁ * lam c κ p₁) / (lam c κ p₀ * P₀ p₀ p₀),
        P₁ p₁ p₁ / P₀ p₁ p₁, (P₁ p₁ p₀ * lam c κ p₀ + P₁ p₁ p₁ * lam c κ p₁) / (lam c κ p₀ * P₁ p₀ p₀)]
      fun ξ => ?_)
    change X u ξ = _
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons]
    change X u ξ = _ * X i₀₀ ξ + _ * X i₀₁ ξ + _ * X i₁₀ ξ
    rw [hX₁₁, hX₀₀, hX₀₁, hX₁₀]
    field_simp
    ring

/-- **The pivot hypothesis of `limits_of_pivots` fails for S ≥ 2 and T ≥ 1**, for every configuration. -/
theorem step1_pivots_fail (hc : Reg c) (hS : 2 ≤ S) (hT : 1 ≤ T) :
    ¬ ∀ t', 1 ≤ t' → (∀ p : Fin S, idx (.fo t' p : Slot S d) < K S d T → pPiv c T (idx (.fo t' p : Slot S d))) ∧
      (idx (.bo t' : Slot S d) < K S d T → pPiv c T (idx (.bo t' : Slot S d))) := fun hP =>
  step1_pivot_vanishes hc hS ⟨(hP 1 le_rfl).1 _ (idx_lt_base_of (by simp only [Slot.major]; omega)),
    (hP 1 le_rfl).1 _ (idx_lt_base_of (by simp only [Slot.major]; omega))⟩

end AttentionAdam.Prog

end TensorEngine.Programs
