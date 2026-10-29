/- The forward inputs of W_O in the ideal attention Adam program as exact combinations of earlier inputs of their
   class, at every step and every moment vector m.

   The step-t input is A_tp = Σ_q P_tpq (V_0q − η N_tq) (P_t = `attnW m t`). The Adam history of the W_V use at q is
   κ_r,q Y_r (κ = `kapW`, Y_r one scalar per row and step), so Σ_q a_q N_tq is `evt` of a along the history Y: an
   expectation over g ~ N(0, I_d) reading the tokens through k_r = Σ_q κ_r,q x_q only (`sum_zf2_evt`, `integral_tok`).
   Under `StructRel` (the event of P_tp − Σ_(p'<p) γ_p' P_tp' equals Σ_(t'<t) the events of Σ_p' δ_t'p' P_t'p' along
   every history) A_tp is Σ_p' γ_p' A_tp' + Σ_(t'<t) Σ_p' δ_t'p' A_t'p' plus a combination of the V_0q, which are
   combinations of the A_0q (P_0 lower triangular with a positive diagonal): `fo_rel`. The orthogonality relation
   `PerpRel` (w_p − Σ γ_p' w_p' ⊥ every k_r) gives `StructRel` with δ = 0 (`structRel_of_perp`, by
   `Blocks.integral_mul_perp`); it holds at t = 1 when x_0·k_0 ≠ 0 (`perpRel_one`) and at every t when the loss reads
   position 0 only (`perpRel_loss0`). -/
import TensorEngine.Proofs.AttentionAdam.PivotVanish

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} (T : ℕ)

/-! ### The W_V events in token space -/

open Matrix in
/-- **The embedding coordinates of the Gaussian row are a standard Gaussian in token space**:
    E[f(k_i·ξ)_i] = E[f(k_i·g)_i], g ~ N(0, I_d). -/
lemma integral_tok {ι : Type*} [Fintype ι] [DecidableEq ι] (k : ι → Fin d → ℝ) (f : (ι → ℝ) → ℝ) (hf : Measurable f) :
    ∫ ξ, f (fun i => eTok S T (k i) ξ) ∂(stdPi (K S d T)) = ∫ g, f (fun i => ∑ b, k i b * g b) ∂(stdPi d) := by
  set e : Fin d → Fin (K S d T) := fun b => ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩
  set P : Matrix (Fin d) (Fin (K S d T)) ℝ := Matrix.of fun b l => if l = e b then 1 else 0
  have hPP : P * P.transpose = 1 := by
    ext b b'
    simp only [P, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, mul_ite, mul_one, mul_zero,
      Matrix.one_apply]
    rw [sum_eq_single (e b) (fun l _ hl => by simp [hl]) (by simp)]
    simp [(emb_inj (S := S) T).eq_iff, e]
  set A : Matrix ι (Fin d) ℝ := Matrix.of k
  have h₁ := Blocks.integral_mulVec_stdG (A * P) f hf
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul,
    ← Blocks.integral_mulVec_stdG A f hf] at h₁
  have hv : ∀ ξ : Fin (K S d T) → ℝ, (A * P) *ᵥ ξ = fun i => eTok S T (k i) ξ := fun ξ => by
    rw [← Matrix.mulVec_mulVec]
    funext i
    simp [A, P, Matrix.mulVec, dotProduct, eTok, e]
  simp only [hv] at h₁
  exact h₁

variable (c) in
/-- The step-t W_V event of the token combination a along the history y at moments m:
    E[Σ_(s<t) adS(y_r k_r·g)_(r ≤ s) (Σ_q a_q x_q)·g], g ~ N(0, I_d), k_r = `kTok c (kapW c m r)`. -/
def evt (m : ℕ → ℝ) (t : ℕ) (y : ℕ → ℝ) (a : Fin S → ℝ) : ℝ :=
  ∫ g, (∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) => y r * ∑ b, kTok c (kapW c m r) b * g b)
    * ∑ b, kTok c a b * g b ∂(stdPi d)

lemma measurable_hist (hc : Reg c) {t : ℕ} (y : ℕ → ℝ) : Measurable fun v : Fin t → ℝ =>
    ∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) => y r * v ⟨r, lt_of_lt_of_le r.isLt s.isLt⟩ := by
  refine (continuous_finsetSum _ fun s _ => ?_).measurable
  obtain ⟨L, hL⟩ := adS_pl hc (s + 1)
  exact hL.continuous.comp (continuous_pi fun r => continuous_const.mul (continuous_apply _))

/-- `evt` on the Gaussian row of the program. -/
lemma evt_eq (hc : Reg c) (m : ℕ → ℝ) (t : ℕ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    evt c m t y a = ∫ ξ, (∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) => y r * cTok c T (kapW c m r) ξ)
      * cTok c T a ξ ∂(stdPi (K S d T)) := by
  set f : (Option (Fin t) → ℝ) → ℝ := fun v => (∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) =>
    y r * v (some ⟨r, lt_of_lt_of_le r.isLt s.isLt⟩)) * v none
  have h1 : Measurable fun (v : Option (Fin t) → ℝ) (i : Fin t) => v (some i) :=
    Measurable.of_eval fun i => measurable_pi_apply (some i)
  have hf : Measurable f := ((measurable_hist hc y).comp h1).mul (measurable_pi_apply none)
  exact (integral_tok T (fun i : Option (Fin t) => i.elim (kTok c a) fun r => kTok c (kapW c m r)) f hf).symm

variable (c) in
/-- `evt` reads κ_r for r < t only. -/
lemma evt_congr {m m' : ℕ → ℝ} {t : ℕ} (h : ∀ r < t, kapW c m r = kapW c m' r) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    evt c m t y a = evt c m' t y a := by
  unfold evt
  refine integral_congr_ae (Filter.Eventually.of_forall fun g => congrArg (· * _) (sum_congr rfl fun s _ => ?_))
  refine congrArg _ (funext fun r => ?_)
  rw [h r (lt_of_lt_of_le r.isLt s.isLt)]

variable (c) in
/-- `evt` reads y_r for r < t only. -/
lemma evt_hist {m : ℕ → ℝ} {t : ℕ} {y y' : ℕ → ℝ} (h : ∀ r < t, y r = y' r) (a : Fin S → ℝ) :
    evt c m t y a = evt c m t y' a := by
  unfold evt
  refine integral_congr_ae (Filter.Eventually.of_forall fun g => congrArg (· * _) (sum_congr rfl fun s _ => ?_))
  refine congrArg _ (funext fun r => ?_)
  rw [h r (lt_of_lt_of_le r.isLt s.isLt)]

/-- **The W_V events average out along directions orthogonal to every k_r**. -/
lemma evt_perp (hc : Reg c) {m : ℕ → ℝ} {t : ℕ} {a : Fin S → ℝ}
    (ha : ∀ r < t, ∑ b, kTok c a b * kTok c (kapW c m r) b = 0) (y : ℕ → ℝ) : evt c m t y a = 0 :=
  Blocks.integral_mul_perp id Function.injective_id (fun r : Fin t => kTok c (kapW c m r)) (kTok c a)
    (fun r => by simpa only [mul_comm] using ha r r.isLt) _ (measurable_hist hc y)

/-- The zero history has no event. -/
lemma evt_zero (m : ℕ → ℝ) (t : ℕ) (a : Fin S → ℝ) : evt c m t 0 a = 0 := by
  simp only [evt, Pi.zero_apply, zero_mul]
  exact Blocks.integral_mul_perp id Function.injective_id Fin.elim0 (kTok c a) (fun i => i.elim0)
    (fun _ => ∑ s : Fin t, AdamMlp.adS c.adam fun _ : Fin (s + 1) => (0 : ℝ)) measurable_const

lemma kTok_sub (P : Fin S → Fin S → ℝ) (p : Fin S) (γ : Fin S → ℝ) (b : Fin d) :
    kTok c (fun q => P p q - ∑ p', γ p' * P p' q) b = kTok c (P p) b - ∑ p', γ p' * kTok c (P p') b := by
  simp only [kTok, sub_mul, sum_sub_distrib, sum_mul, mul_sum]
  rw [sum_comm (s := univ) (t := univ)]
  exact congrArg _ (sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring)

/-! ### The structural relation -/

variable (c) in
/-- **The structural relation at (t, p)**: for some a = P_tp − Σ_(p'<p) γ_p' P_tp' (P_t = `attnW m t`) and
    b_t' = Σ_p' δ_t'p' P_t'p', the step-t W_V event of a equals Σ_(t'<t) the step-t' events of b_t' along every
    W_V history y. -/
def StructRel (t : ℕ) (p : Fin S) (m : ℕ → ℝ) : Prop :=
  ∃ γ : Fin S → ℝ, (∀ p', p ≤ p' → γ p' = 0) ∧ ∃ δ : ℕ → Fin S → ℝ, ∀ y : ℕ → ℝ,
    evt c m t y (fun q => attnW (d := d) m t p q - ∑ p', γ p' * attnW (d := d) m t p' q)
      = ∑ t' : Fin t, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)

/-- `StructRel` at (t, p) reads the moments below step t's W_O forward uses only. -/
lemma structRel_congr {t : ℕ} {p : Fin S} {m m' : ℕ → ℝ} (h : Agree (base S d (8 + 10 * t)) m m') :
    StructRel c t p m ↔ StructRel c t p m' := by
  have hA : ∀ t' ≤ t, attnW (S := S) (d := d) m t' = attnW m' t' := fun t' ht' => attnW_congr h (by omega)
  have hE : ∀ t' ≤ t, ∀ y a, evt c m t' y a = evt c m' t' y a := fun t' ht' y a =>
    evt_congr c (fun r hr => kapW_congr c h (by omega)) y a
  have hS : ∀ (δ : ℕ → Fin S → ℝ) y, ∑ t' : Fin t, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)
      = ∑ t' : Fin t, evt c m' t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m' t' p' q) := fun δ y =>
    sum_congr rfl fun t' _ => by rw [hA t' t'.isLt.le, hE t' t'.isLt.le]
  constructor <;> rintro ⟨γ, hγ0, δ, hγ⟩ <;> refine ⟨γ, hγ0, δ, fun y => ?_⟩
  · rw [← hA t le_rfl, ← hE t le_rfl, ← hS, hγ y]
  · rw [hA t le_rfl, hE t le_rfl, hS, hγ y]

variable {m U : ℕ → ℝ}

/-! ### The inputs and the W_V events at moments m -/

lemma aR_ideal (t : ℕ) (p : Fin S) :
    aR c U (idealZ c (Ostar c T) U m) t p = ∑ q, attnW (d := d) m t p q
      * (U (idx (.fw 2 q : Slot S d)) - c.adam.η * idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d))) := by
  simp only [aR, pR, scR, xR, z_sc, attnW]
  rfl

/-- The step-r W_V gradient at q is κ_r,q Y_r. -/
lemma gVR_ideal (r : ℕ) (q : Fin S) :
    gVR c U (idealZ c (Ostar c T) U m) r q = kapW c m r q
      * (U (idx (.bo r : Slot S d)) - c.adam.η * idealZ c (Ostar c T) U m (idx (.za r : Slot S d))) := by
  simp only [gVR, gAR, fR, pR, scR, z_sc, z_fm, kapW, attnW, sum_mul]
  exact sum_congr rfl fun p _ => by ring

/-- **The W_V events read the tokens through the k_r**: for the history κ_r,q' y_r,
    Σ_q a_q G_q,t = E[Σ_(s<t) adS(y_r (k_r·ξ))_(r ≤ s) (Σ_q a_q x_q)·ξ]. -/
lemma sum_Ostar_fwd (hc : Reg c) (t : ℕ) (κ : ℕ → Fin S → ℝ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    ∑ q, a q * Ostar c T (.fwd 2 q) t (fun k => κ (unflat k).1 (unflat k).2 * y (unflat k).1)
      = ∫ ξ, (∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) => y r * cTok c T (κ r) ξ) * cTok c T a ξ
        ∂(stdPi (K S d T)) := by
  set x : Fin (t * S) → ℝ := fun k => κ (unflat k).1 (unflat k).2 * y (unflat k).1
  set F : (Fin (K S d T) → ℝ) → ℝ := fun ξ => Uf c t (fun k => x k * hTok c T (unflat k).2 ξ)
  have hFG : ∀ ξ, F ξ = ∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) => y r * cTok c T (κ r) ξ :=
    fun ξ => by
      simp only [F, Uf, rankSMap, blockOf]
      refine sum_congr rfl fun s _ => congrArg _ (funext fun r => ?_)
      simp only [x, unflat_pair]
      exact sum_hTok c T _ _ ξ
  obtain ⟨L, -, hL⟩ := Uf_lip hc t
  have hF : Plx F := LocPL.comp_pl (ψ := Uf c t) (Lψ := L) (pψ := 0) (fun x x' => by simpa using hL x x')
    (F := fun k _ ξ => x k * hTok c T (unflat k).2 ξ) fun k => (plx_const _).mul (plx_hTok c T _)
  have hsum : ∀ ξ, ∑ q, a q * hTok c T q ξ = cTok c T a ξ := fun ξ => by simpa using sum_hTok c T a 1 ξ
  simp only [Ostar_fwd_t, ← integral_const_mul]
  rw [← integral_finsetSum _ fun q _ => (integrable_mul_plx hF (plx_hTok c T q)).const_mul (a q)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  change ∑ q, a q * (F ξ * hTok c T q ξ) = (∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) =>
    y r * cTok c T (κ r) ξ) * cTok c T a ξ
  rw [← hFG, ← hsum, mul_sum]
  exact sum_congr rfl fun q _ => by ring

/-- The W_V events of the history κ_r,q' y_r at moments m are `evt`. -/
lemma sum_Ostar_evt (hc : Reg c) (t : ℕ) (y : ℕ → ℝ) (a : Fin S → ℝ) :
    ∑ q, a q * Ostar c T (.fwd 2 q) t (fun k => kapW c m (unflat k).1 (unflat k).2 * y (unflat k).1)
      = evt c m t y a := by
  rw [sum_Ostar_fwd T hc t (kapW c m) y a, evt_eq T hc]

/-- **The step-t W_V events at moments m**: Σ_q a_q N_tq = `evt` along Y_r = v̂_r − η za_r. -/
lemma sum_zf2_evt (hc : Reg c) (t : ℕ) (a : Fin S → ℝ) :
    ∑ q, a q * idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d)) = evt c m t (fun r => U (idx (.bo r : Slot S d))
      - c.adam.η * idealZ c (Ostar c T) U m (idx (.za r : Slot S d))) a := by
  rw [← sum_Ostar_evt T hc]
  refine sum_congr rfl fun q _ => congrArg _ ?_
  rw [z_zf]
  congr 1
  funext k
  simp only [oHist, lft_two, gVR_ideal]

/-- **The step-t relation**: under the event identity of `StructRel`,
    A_tp = Σ_p' γ_p' A_tp' + Σ_(t'<t) Σ_p' δ_t'p' A_t'p' + Σ_q e_q V_0q. -/
lemma aR_rel (hc : Reg c) {t : ℕ} (p : Fin S) (γ : Fin S → ℝ) (δ : ℕ → Fin S → ℝ)
    (h : ∀ y, evt c m t y (fun q => attnW (d := d) m t p q - ∑ p', γ p' * attnW (d := d) m t p' q)
      = ∑ t' : Fin t, evt c m t' y (fun q => ∑ p', δ t' p' * attnW (d := d) m t' p' q)) :
    aR c U (idealZ c (Ostar c T) U m) t p = ∑ p', γ p' * aR c U (idealZ c (Ostar c T) U m) t p'
      + ∑ t' : Fin t, ∑ p', δ t' p' * aR c U (idealZ c (Ostar c T) U m) t' p'
      + ∑ q, (attnW (d := d) m t p q - ∑ p', γ p' * attnW (d := d) m t p' q
        - ∑ t' : Fin t, ∑ p', δ t' p' * attnW (d := d) m t' p' q) * U (idx (.fw 2 q : Slot S d)) := by
  set V : Fin S → ℝ := fun q => U (idx (.fw 2 q : Slot S d))
  set N : ℕ → Fin S → ℝ := fun t q => idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d))
  set a : Fin S → ℝ := fun q => attnW (d := d) m t p q - ∑ p', γ p' * attnW (d := d) m t p' q
  set B : ℕ → Fin S → ℝ := fun t' q => ∑ p', δ t' p' * attnW (d := d) m t' p' q
  have hl : ∀ t' (Γ : Fin S → ℝ), ∑ p', Γ p' * aR c U (idealZ c (Ostar c T) U m) t' p'
      = ∑ q, (∑ p', Γ p' * attnW (d := d) m t' p' q) * (V q - c.adam.η * N t' q) := fun t' Γ => by
    simp only [aR_ideal, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have key : ∑ q, a q * N t q = ∑ t' : Fin t, ∑ q, B t' q * N t' q := by
    simp only [N, sum_zf2_evt T hc]
    exact h _
  have hAB : aR c U (idealZ c (Ostar c T) U m) t p - ∑ p', γ p' * aR c U (idealZ c (Ostar c T) U m) t p'
      = ∑ q, a q * V q - c.adam.η * ∑ q, a q * N t q := by
    rw [aR_ideal, hl]
    simp only [a, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun q _ => by ring
  have hC : ∑ t' : Fin t, ∑ p', δ t' p' * aR c U (idealZ c (Ostar c T) U m) t' p'
      = ∑ t' : Fin t, ∑ q, B t' q * V q - c.adam.η * ∑ t' : Fin t, ∑ q, B t' q * N t' q := by
    simp only [hl, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hD : ∑ q, (a q - ∑ t' : Fin t, B t' q) * V q = ∑ q, a q * V q - ∑ t' : Fin t, ∑ q, B t' q * V q := by
    rw [sum_comm (s := univ) (t := univ), ← sum_sub_distrib]
    exact sum_congr rfl fun q _ => by rw [sub_mul, sum_mul]
  change _ = _ + _ + ∑ q, (a q - ∑ t' : Fin t, B t' q) * V q
  linear_combination hAB - hC - hD - c.adam.η * key

/-- The W_V rows are fixed combinations of the step-0 inputs: V_0 = P_0⁻¹ A_0. -/
lemma fwV_comb (m : ℕ → ℝ) : ∃ α : Fin S → Fin S → ℝ, ∀ (U : ℕ → ℝ) (q : Fin S),
    U (idx (.fw 2 q : Slot S d)) = ∑ q', α q q' * aR c U (idealZ c (Ostar c T) U m) 0 q' := by
  set M : Matrix (Fin S) (Fin S) ℝ := Matrix.of (attnW (d := d) m 0)
  have hlow : M.IsLowerTriangular := fun i j hij =>
    causalSoftmaxRow_masked _ _ _ (not_le.2 (OrderDual.toDual_lt_toDual.1 hij))
  have hdet : IsUnit M.det := by
    rw [Matrix.det_of_isLowerTriangular M hlow, isUnit_iff_ne_zero]
    exact prod_ne_zero_iff.2 fun i _ => (softmax_diag_pos i _).ne'
  refine ⟨(M⁻¹ : Matrix (Fin S) (Fin S) ℝ), fun U q => ?_⟩
  set V : Fin S → ℝ := fun q => U (idx (.fw 2 q : Slot S d))
  have hA : ∀ q', aR c U (idealZ c (Ostar c T) U m) 0 q' = M.mulVec V q' := fun q' => by
    simp only [aR_ideal, z_zf0, mul_zero, sub_zero]
    rfl
  simp only [hA]
  have h := congrFun (Matrix.mulVec_mulVec V M⁻¹ M) q
  rw [Matrix.nonsing_inv_mul M hdet, Matrix.one_mulVec] at h
  simpa only [Matrix.mulVec, dotProduct] using h.symm

/-! ### The relation -/

lemma sum_fin_ite {u N : ℕ} (g : ℕ → ℝ) :
    ∑ s : Fin u, (if (s : ℕ) = N then g s else 0) = if N < u then g N else 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun s => if s = N then g s else 0), sum_ite_eq']
  simp only [mem_range]

/-- **The forward inputs of W_O are exact combinations of earlier inputs of their class**: for t ≥ 1 and moments m
    satisfying `StructRel`, the ideal input A_tp is, at every row v, a combination of the inputs of the earlier uses
    of its class (A_tp', p' < p, A_t'p', t' < t, and A_0q), with coefficients depending on m only. -/
theorem fo_rel (hc : Reg c) {t : ℕ} (ht : 1 ≤ t) (p : Fin S) (m : Fin (idx (.fo t p : Slot S d)) → ℝ)
    (hrel : StructRel c t p (eg m)) :
    ∃ β : ℕ → ℝ, ∀ v : Fin (idx (.fo t p : Slot S d)) → ℝ, idealPhi c (Ostar c T) (idx (.fo t p : Slot S d)) m v
      = ∑ s : Fin (idx (.fo t p : Slot S d)), if cls (aMat S d T) (aTr S d) s
          = cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) then
        β s * idealPhi c (Ostar c T) s (fun b : Fin s => m (Fin.castLE s.isLt.le b))
          (fun b => v (Fin.castLE s.isLt.le b))
      else 0 := by
  obtain ⟨γ, hγ0, δ, hγ⟩ := hrel
  obtain ⟨α, hα⟩ := fwV_comb T (c := c) (eg m)
  set ε : Fin S → ℝ := fun q' => ∑ q, (attnW (d := d) (eg m) t p q - ∑ p', γ p' * attnW (d := d) (eg m) t p' q
    - ∑ t' : Fin t, ∑ p', δ t' p' * attnW (d := d) (eg m) t' p' q) * α q q'
  set β : ℕ → ℝ := fun s => ∑ p', (if s = idx (.fo t p' : Slot S d) then γ p' else 0)
    + ∑ t' : Fin t, ∑ p', (if s = idx (.fo t' p' : Slot S d) then δ t' p' else 0)
    + ∑ q', (if s = idx (.fo 0 q' : Slot S d) then ε q' else 0)
  refine ⟨β, fun v => ?_⟩
  set Z := idealZ c (Ostar c T) (eg v) (eg m)
  have hfo : ∀ t' p', phiRow c (idx (.fo t' p' : Slot S d)) (eg v) Z = aR c (eg v) Z t' p' := fun t' p' => by
    simp only [phiRow, dec_idx, phiSlot]
  have hcls : ∀ (s t' : ℕ) (p' : Fin S), s = idx (.fo t' p' : Slot S d) →
      cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) := by
    rintro _ t' p' rfl
    exact cls_fo_fo T t' t p' p
  -- only the earlier uses of the class carry a coefficient
  have hterm : ∀ s : Fin (idx (.fo t p : Slot S d)),
      (if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) then
        β s * idealPhi c (Ostar c T) s (fun b : Fin s => m (Fin.castLE s.isLt.le b))
          (fun b => v (Fin.castLE s.isLt.le b)) else 0) = β s * phiRow c s (eg v) Z := fun s => by
    split_ifs with hcl
    · rw [idealPhi_restrict]
    · have hβ : β s = 0 := by
        simp only [β]
        rw [sum_eq_zero fun p' _ => ite_eq_right fun h => hcl (hcls _ t p' h),
          sum_eq_zero fun (t' : Fin t) _ => sum_eq_zero fun p' _ => ite_eq_right fun h => hcl (hcls _ t' p' h),
          sum_eq_zero fun q' _ => ite_eq_right fun h => hcl (hcls _ 0 q' h), add_zero, add_zero]
      rw [hβ, zero_mul]
  -- an earlier use contributes its input
  have hearly : ∀ t' (p' : Fin S) (w : ℝ), idx (.fo t' p' : Slot S d) < idx (.fo t p : Slot S d) →
      ∑ s : Fin (idx (.fo t p : Slot S d)), (if (s : ℕ) = idx (.fo t' p' : Slot S d) then
        w * phiRow c s (eg v) Z else 0) = w * aR c (eg v) Z t' p' := fun t' p' w h => by
    rw [sum_fin_ite (fun s => w * phiRow c s (eg v) Z), hfo, ite_eq_left h]
  have h1 : ∑ s : Fin (idx (.fo t p : Slot S d)), ∑ p', (if (s : ℕ) = idx (.fo t p' : Slot S d) then
      γ p' * phiRow c s (eg v) Z else 0) = ∑ p', γ p' * aR c (eg v) Z t p' := by
    rw [sum_comm]
    refine sum_congr rfl fun p' _ => ?_
    by_cases h : idx (.fo t p' : Slot S d) < idx (.fo t p : Slot S d)
    · exact hearly t p' _ h
    · rw [sum_fin_ite (fun s => γ p' * phiRow c s (eg v) Z), ite_eq_right h]
      have hp : p ≤ p' := by
        simp only [idx, base, Slot.major, Slot.minor] at h
        exact Fin.le_def.2 (by omega)
      rw [hγ0 p' hp, zero_mul]
  have h2 : ∑ s : Fin (idx (.fo t p : Slot S d)), ∑ t' : Fin t, ∑ p', (if (s : ℕ) = idx (.fo t' p' : Slot S d) then
      δ t' p' * phiRow c s (eg v) Z else 0) = ∑ t' : Fin t, ∑ p', δ t' p' * aR c (eg v) Z t' p' := by
    rw [sum_comm]
    refine sum_congr rfl fun t' _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun p' _ => hearly t' p' _ (idx_lt_idx (by simp only [Slot.major]; omega))
  have h3 : ∑ s : Fin (idx (.fo t p : Slot S d)), ∑ q', (if (s : ℕ) = idx (.fo 0 q' : Slot S d) then
      ε q' * phiRow c s (eg v) Z else 0) = ∑ q', ε q' * aR c (eg v) Z 0 q' := by
    rw [sum_comm]
    exact sum_congr rfl fun q' _ => hearly 0 q' _ (idx_lt_idx (by simp only [Slot.major]; omega))
  rw [sum_congr rfl fun s _ => hterm s]
  simp only [β, add_mul, sum_mul, ite_mul, zero_mul, sum_add_distrib, h1, h2, h3]
  change phiRow c (idx (.fo t p : Slot S d)) (eg v) Z = _
  rw [hfo, aR_rel T hc p γ δ hγ]
  congr 1
  simp only [hα (eg v), mul_sum, ε, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-! ### The orthogonality relation: a sufficient condition for `StructRel` -/

variable (c) in
/-- **The orthogonality relation at (t, p)**: w_p − Σ_(p'<p) γ_p' w_p' ⊥ k_r for every r < t, w_p = Σ_q P_tpq x_q
    and k_r = Σ_q κ_r,q x_q (`kTok`). -/
def PerpRel (t : ℕ) (p : Fin S) (m : ℕ → ℝ) : Prop :=
  ∃ γ : Fin S → ℝ, (∀ p', p ≤ p' → γ p' = 0) ∧ ∀ r < t,
    ∑ b, (kTok c (attnW (d := d) m t p) b - ∑ p', γ p' * kTok c (attnW (d := d) m t p') b)
      * kTok c (kapW c m r) b = 0

/-- **Orthogonality gives `StructRel`** with no earlier steps (δ = 0): the step-t event of a vanishes. -/
lemma structRel_of_perp (hc : Reg c) {t : ℕ} {p : Fin S} {m : ℕ → ℝ} (h : PerpRel c t p m) : StructRel c t p m := by
  obtain ⟨γ, hγ0, hγ⟩ := h
  refine ⟨γ, hγ0, fun _ _ => 0, fun y => ?_⟩
  rw [evt_perp hc (fun r hr => by simpa only [kTok_sub] using hγ r hr) y]
  refine (sum_eq_zero fun t' _ => evt_perp hc (fun r _ => ?_) y).symm
  simp [kTok]

variable (c)

/-- The causal row at position 0 is the point mass at 0, so w_0 = x_0. -/
lemma kTok_attnW_zero {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (m : ℕ → ℝ) (t : ℕ) :
    kTok c (attnW (d := d) m t p₀) = c.x p₀ := by
  have h1 : causalSoftmaxRow p₀ (fun k => m (idx (.sc t p₀ k : Slot S d))) p₀ = 1 := by
    simpa [causalSoftmaxRow_sum] using
      (sum_causal_zero h₀ (fun k => m (idx (.sc t p₀ k : Slot S d))) fun _ => 1).symm
  funext b
  simp only [kTok, attnW]
  rw [sum_causal_zero h₀, h1, one_mul]

/-- `PerpRel` with γ supported on position 0 when every k_r ⊥ w_p − g x_0. -/
lemma perpRel_zero {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) {t : ℕ} {p : Fin S} (hp : 1 ≤ (p : ℕ)) {m : ℕ → ℝ} (g : ℝ)
    (h : ∀ r < t, ∑ b, (kTok c (attnW (d := d) m t p) b - g * c.x p₀ b) * kTok c (kapW c m r) b = 0) :
    PerpRel c t p m := by
  refine ⟨fun p' => if p' = p₀ then g else 0, fun p' hp' => ite_eq_right fun h' => ?_, fun r hr => ?_⟩
  · subst h'
    exact absurd (Fin.le_def.1 hp') (by omega)
  · simpa only [ite_mul, zero_mul, sum_ite_eq', mem_univ, ↓reduceIte, kTok_attnW_zero c h₀] using h r hr

/-- **`PerpRel` at step 1** for every p ≥ 1 when x_0·k_0 ≠ 0. -/
theorem perpRel_one {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) {p : Fin S} (hp : 1 ≤ (p : ℕ)) (m : ℕ → ℝ)
    (hk : ∑ b, c.x p₀ b * kTok c (kapW c m 0) b ≠ 0) : PerpRel c 1 p m := by
  refine perpRel_zero c h₀ hp ((∑ b, kTok c (attnW (d := d) m 1 p) b * kTok c (kapW c m 0) b)
    / ∑ b, c.x p₀ b * kTok c (kapW c m 0) b) fun r hr => ?_
  obtain rfl : r = 0 := by omega
  simp only [sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum]
  rw [div_mul_cancel₀ _ hk, sub_self]

/-- **`PerpRel` at every step** for every p ≥ 1 when the loss reads position 0 only: every k_r ∝ x_0. -/
theorem perpRel_loss0 {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (hdl : ∀ p ≠ p₀, c.dl p = 0) (t : ℕ) {p : Fin S}
    (hp : 1 ≤ (p : ℕ)) (m : ℕ → ℝ) : PerpRel c t p m := by
  have hk : ∀ r, kTok c (kapW c m r) = fun b => kapW c m r p₀ * c.x p₀ b := fun r => by
    have hκ : ∀ q, kapW c m r q = if q = p₀ then kapW c m r p₀ else 0 := fun q => by
      split_ifs with hq
      · rw [hq]
      · simp only [kapW]
        refine sum_eq_zero fun p' _ => ?_
        by_cases hp' : p' = p₀
        · subst hp'
          rw [attnW, causalSoftmaxRow_masked _ _ _ fun h => hq (Fin.ext (by have := Fin.le_def.1 h; omega)),
            zero_mul]
        · rw [hdl p' hp', Pi.zero_apply, mul_zero]
    funext b
    simp only [kTok]
    rw [sum_eq_single p₀ (fun q _ hq => by rw [hκ q, ite_eq_right hq, zero_mul]) (by simp)]
  set x₀ := c.x p₀
  set w := kTok c (attnW (d := d) m t p)
  refine perpRel_zero c h₀ hp ((∑ b, w b * x₀ b) / ∑ b, x₀ b * x₀ b) fun r _ => ?_
  simp only [hk, mul_left_comm _ (kapW c m r p₀), ← mul_sum]
  by_cases h0 : ∑ b, x₀ b * x₀ b = 0
  · have hx : ∀ b, x₀ b = 0 := fun b =>
      mul_self_eq_zero.1 ((sum_eq_zero_iff_of_nonneg fun b _ => mul_self_nonneg (x₀ b)).1 h0 b (mem_univ _))
    simp [hx]
  · simp only [sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum]
    rw [div_mul_cancel₀ _ h0, sub_self, mul_zero]

/-! ### Step 2 -/

section StepTwo

variable [NeZero S]

/-- `PerpRel` fails at position 0 when ⟨x_0, k_0⟩ ≠ 0 (w_0 = x_0 and no earlier position). -/
lemma not_perpRel_zero {t : ℕ} (ht : 1 ≤ t) {m : ℕ → ℝ} (hk : ∑ b, c.x 0 b * kTok c (kapW c m 0) b ≠ 0) :
    ¬ PerpRel c t 0 m := by
  rintro ⟨γ, hγ0, hγ⟩
  have hz : ∀ p', γ p' = 0 := fun p' => hγ0 p' (Fin.zero_le _)
  have h := hγ 0 ht
  simp only [hz, zero_mul, sum_const_zero, sub_zero, kTok_attnW_zero c (Fin.val_zero S)] at h
  exact hk h

/-- The step-2 determinant ⟨x_0, k_0⟩⟨w_1, k_1⟩ − ⟨x_0, k_1⟩⟨w_1, k_0⟩, w_1 = Σ_q P_2,1q x_q. -/
def detTwo (hS : 1 < S) (m : ℕ → ℝ) : ℝ :=
  (∑ b, c.x 0 b * kTok c (kapW c m 0) b) * (∑ b, kTok c (attnW (d := d) m 2 ⟨1, hS⟩) b * kTok c (kapW c m 1) b)
    - (∑ b, c.x 0 b * kTok c (kapW c m 1) b) * (∑ b, kTok c (attnW (d := d) m 2 ⟨1, hS⟩) b * kTok c (kapW c m 0) b)

variable {c} {hS : 1 < S} {m : ℕ → ℝ}

lemma kTok_one_ne (h : detTwo c hS m ≠ 0) : kTok c (kapW c m 1) ≠ 0 := fun h0 => h (by simp [detTwo, h0])

/-- `PerpRel` fails at (2, 1) when the step-2 determinant is nonzero. -/
lemma not_perpRel_det (h : detTwo c hS m ≠ 0) : ¬ PerpRel c 2 ⟨1, hS⟩ m := by
  rintro ⟨γ, hγ0, hγ⟩
  have hs : ∀ b, ∑ p', γ p' * kTok c (attnW (d := d) m 2 p') b = γ 0 * c.x 0 b := fun b => by
    rw [Fintype.sum_eq_single 0 fun p' hp' => by
      rw [hγ0 p' (Fin.le_def.2 (Nat.one_le_iff_ne_zero.2 fun e => hp' (Fin.ext e))), zero_mul],
      kTok_attnW_zero c (Fin.val_zero S)]
  have h0 := hγ 0 (by omega)
  have h1 := hγ 1 (by omega)
  simp only [hs, sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum, sub_eq_zero] at h0 h1
  exact h (by rw [detTwo, h0, h1]; ring)

/-- `PerpRel` holds at (2, p), p ≥ 2, when the step-2 determinant is nonzero: w_p is a combination of x_0 and
    w_1 modulo the orthogonal complement of k_0, k_1 (Cramer's rule). -/
lemma perpRel_det {p : Fin S} (hp : 2 ≤ (p : ℕ)) (h : detTwo c hS m ≠ 0) :
    PerpRel c 2 p m := by
  set X : ℕ → ℝ := fun r => ∑ b, c.x 0 b * kTok c (kapW c m r) b
  set W : ℕ → ℝ := fun r => ∑ b, kTok c (attnW (d := d) m 2 ⟨1, hS⟩) b * kTok c (kapW c m r) b
  set A : ℕ → ℝ := fun r => ∑ b, kTok c (attnW (d := d) m 2 p) b * kTok c (kapW c m r) b
  have hD : X 0 * W 1 - X 1 * W 0 ≠ 0 := h
  set g0 := (A 0 * W 1 - A 1 * W 0) / (X 0 * W 1 - X 1 * W 0)
  set g1 := (X 0 * A 1 - X 1 * A 0) / (X 0 * W 1 - X 1 * W 0)
  set p₁ : Fin S := ⟨1, hS⟩
  have h01 : (0 : Fin S) ≠ p₁ := fun e => by simp [Fin.ext_iff, p₁] at e
  refine ⟨fun p' => if p' = 0 then g0 else if p' = p₁ then g1 else 0, fun p' hp' => ?_, fun r hr => ?_⟩
  · have hp'' := Fin.le_def.1 hp'
    have n0 : p' ≠ 0 := fun e => by
      rw [e, Fin.val_zero] at hp''
      omega
    have n1 : p' ≠ p₁ := fun e => by
      rw [e] at hp''
      simp only [p₁] at hp''
      omega
    simp [n0, n1]
  have hs : ∀ b, ∑ p', (if p' = 0 then g0 else if p' = p₁ then g1 else 0) * kTok c (attnW (d := d) m 2 p') b
      = g0 * c.x 0 b + g1 * kTok c (attnW (d := d) m 2 p₁) b := fun b => by
    rw [Fintype.sum_eq_add 0 p₁ h01 fun p' ⟨n0, n1⟩ => by simp [n0, n1], kTok_attnW_zero c (Fin.val_zero S)]
    simp [h01.symm]
  simp only [hs, sub_mul, add_mul, sum_sub_distrib, sum_add_distrib, mul_assoc, ← mul_sum]
  change A r - (g0 * X r + g1 * W r) = 0
  rw [sub_eq_zero, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, eq_div_iff hD]
  interval_cases r <;> ring

end StepTwo

end TensorEngine.Programs.AttentionAdam.Prog
