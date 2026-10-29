/- With two or more positions, a step-1 forward pivot of W_O vanishes in the limit, for every configuration.

   The step-1 W_V events G_q(κ v̂_0) = E[ψ(v̂_0 c) H_q], c = Σ_p κ_p H_p, are proportional in q: H_q − λ_q c is
   uncorrelated with c, hence (Gaussian) independent of it and averages out (`Blocks.integral_mul_perp`, from the
   reflection symmetry of the image law). So G_q(κ y) = λ_q g(y) for one function g (`Ostar_prop`) and the step-1 inputs
   A_1p = Σ_q P_1,pq (V_0q − η λ_q g(v̂_0)) add at most one direction to span{V_0q} = span{A_0q}: either A_10 or A_11
   is a fixed combination of the earlier inputs of its class (`GenX.pivot_zero_of_comb`), so `step1_pivot_vanishes`. -/
import TensorEngine.Proofs.AttentionAdam.StepOne
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs

/-- **Projecting w onto v**: E[f(k·ξ_e) w·ξ_e] = l E[f(k·ξ_e) v·ξ_e] when w − l v ⊥ every k_i (e injective). -/
lemma integral_proj_lin {N n t : ℕ} {e : Fin n → Fin N} (he : Function.Injective e) (k : Fin t → Fin n → ℝ)
    (f : (Fin t → ℝ) → ℝ) (hf : Measurable f) (hF : GenX.Plx fun ξ => f fun i => ∑ b, k i b * ξ (e b))
    {v w : Fin n → ℝ} (l : ℝ) (h : ∀ i, ∑ b, k i b * (w b - l * v b) = 0) :
    ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, w b * ξ (e b) ∂(stdPi N)
      = l * ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, v b * ξ (e b) ∂(stdPi N) := by
  have hlin : ∀ a : Fin n → ℝ, GenX.Plx fun ξ : Fin N → ℝ => ∑ b, a b * ξ (e b) := fun a =>
    LocPL.finset_sum (F := fun b _ ξ => a b * ξ (e b)) _ fun _ _ => (GenX.plx_const _).mul (GenX.plx_coord _)
  have hw : ∀ ξ : Fin N → ℝ, ∑ b, w b * ξ (e b) = l * ∑ b, v b * ξ (e b) + ∑ b, (w b - l * v b) * ξ (e b) :=
    fun ξ => by
      rw [mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
  simp only [hw, mul_add]
  rw [integral_add (by simpa only [mul_left_comm] using (GenX.integrable_mul_plx hF (hlin v)).const_mul l)
    (GenX.integrable_mul_plx hF (hlin _)), Blocks.integral_mul_perp e he k _ h f hf, add_zero, ← integral_const_mul]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)

namespace AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} (c : Cfg S d) (T : ℕ)

/-! ### The step-1 W_V events are proportional across positions -/

/-- The token coefficients of c = Σ_p κ_p H_p on the embedding coordinates. -/
def kTok (κ : Fin S → ℝ) (b : Fin d) : ℝ := ∑ p, κ p * c.x p b

/-- λ_q = ⟨x_q, k⟩/‖k‖²: the regression coefficient of H_q on c. -/
def lam (κ : Fin S → ℝ) (q : Fin S) : ℝ := (∑ b, c.x q b * kTok c κ b) / ∑ b, kTok c κ b * kTok c κ b

/-- c = Σ_p κ_p H_p on the Gaussian row. -/
def cTok (κ : Fin S → ℝ) : (Fin (K S d T) → ℝ) → ℝ := eTok S T (kTok c κ)

/-- g(y) = E[ψ(y c) c]. -/
def gStep (κ : Fin S → ℝ) (y : ℝ) : ℝ :=
  ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * cTok c T κ ξ) * cTok c T κ ξ ∂(stdPi (K S d T))

lemma sum_hTok (κ : Fin S → ℝ) (y : ℝ) (ξ : Fin (K S d T) → ℝ) :
    ∑ p, κ p * y * hTok c T p ξ = y * cTok c T κ ξ := by
  simp only [hTok, cTok, eTok, kTok, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun b _ => sum_congr rfl fun p _ => by ring

lemma emb_inj (T : ℕ) : Function.Injective fun b : Fin d => (⟨idx (.emb b : Slot S d), emb_lt_K T b⟩ : Fin (K S d T)) :=
  fun b b' h => by
    have := idx_inj (congrArg Fin.val h)
    simpa using this

lemma eTok_add_smul (v w : Fin d → ℝ) (r : ℝ) (ξ : Fin (K S d T) → ℝ) :
    eTok S T (fun b => v b + r * w b) ξ = eTok S T v ξ + r * eTok S T w ξ := by
  simp only [eTok, add_mul, sum_add_distrib, mul_sum, mul_assoc]

variable {T}

/-- **Projecting w onto v**: E[f(k·ξ) w·ξ] = l E[f(k·ξ) v·ξ] when w − l v ⊥ every k_i. -/
lemma integral_proj {t : ℕ} (k : Fin t → Fin d → ℝ) (f : (Fin t → ℝ) → ℝ) (hf : Measurable f)
    (hF : Plx fun ξ => f fun i => eTok S T (k i) ξ) {v w : Fin d → ℝ} (l : ℝ)
    (h : ∀ i, ∑ b, k i b * (w b - l * v b) = 0) :
    ∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T w ξ ∂(stdPi (K S d T))
      = l * ∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T v ξ ∂(stdPi (K S d T)) :=
  integral_proj_lin (emb_inj T) k f hf hF l h

variable {c}

/-- x_q − λ_q k ⊥ k. -/
lemma kTok_perp (κ : Fin S → ℝ) (q : Fin S) : ∑ b, kTok c κ b * (c.x q b - lam c κ q * kTok c κ b) = 0 := by
  simp only [mul_sub, sum_sub_distrib]
  by_cases h0 : ∑ b, kTok c κ b * kTok c κ b = 0
  · have hk : ∀ b, kTok c κ b = 0 := fun b =>
      mul_self_eq_zero.1 ((sum_eq_zero_iff_of_nonneg fun b _ => mul_self_nonneg (kTok c κ b)).1 h0 b (mem_univ _))
    simp [hk]
  · have h2 : ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = ∑ b, c.x q b * kTok c κ b := by
      rw [show ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = lam c κ q * ∑ b, kTok c κ b * kTok c κ b from by
        rw [mul_sum]
        exact sum_congr rfl fun _ _ => by ring]
      exact div_mul_cancel₀ _ h0
    rw [h2, sub_eq_zero]
    exact sum_congr rfl fun _ _ => mul_comm _ _

/-- **The step-1 W_V events are proportional across positions**: G_q(κ y) = λ_q g(y). -/
lemma Ostar_prop (hc : Reg c) (κ : Fin S → ℝ) (q : Fin S) (y : ℝ) :
    Ostar c T (.fwd 2 q) 1 (fun k => κ (unflat k).2 * y) = lam c κ q * gStep c T κ y := by
  rw [Ostar_fwd]
  simp only [unflat_pair, sum_hTok]
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have := integral_proj (S := S) (T := T) ![kTok c κ] (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => y * v 0))
    (hL.continuous.comp (continuous_pi fun _ => continuous_const.mul (continuous_apply 0))).measurable
    (LocPL.comp_pl hL (F := fun _ _ ξ => y * eTok S T (kTok c κ) ξ) fun _ => (plx_const _).mul (plx_eTok S T _))
    (lam c κ q) (v := kTok c κ) (w := c.x q) fun i => by
      fin_cases i
      exact kTok_perp κ q
  simpa [gStep, cTok, hTok] using this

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
  set κ := kapW c (pMom c T u) 0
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

end AttentionAdam.Prog

end TensorEngine.Programs
