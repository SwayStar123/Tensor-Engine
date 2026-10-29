/- The forward inputs of W_O in the ideal attention Adam program as exact combinations of earlier inputs of their
   class, at every step and every moment vector m.

   The step-t input is A_tp = Σ_q P_tpq (V_0q − η N_tq) (P_t = `attnW m t`). The Adam history of the W_V use at q is
   κ_r,q Y_r (κ = `kapW`, Y_r one scalar per row and step), so the event N_tq = E[F(k_0·ξ, …, k_(t−1)·ξ) H_q] reads
   the tokens through the directions k_r = Σ_q κ_r,q x_q only, and Σ_q a_q N_tq = 0 whenever Σ_q a_q x_q ⊥ every k_r
   (`sum_zf2_perp`, by `Blocks.integral_mul_perp`). Under `StructRel` (w_p − Σ_(p'<p) γ_p' w_p' ⊥ every k_r,
   w_p = Σ_q P_tpq x_q) A_tp is Σ_(p'<p) γ_p' A_tp' plus a combination of the V_0q, which are combinations of the A_0q
   (P_0 lower triangular with a positive diagonal): `fo_rel`. `StructRel` holds at t = 1 when x_0·k_0 ≠ 0
   (`structRel_one`) and at every t when the loss reads position 0 only (`structRel_loss0`). -/
import TensorEngine.Proofs.AttentionAdam.PivotVanish

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} (c : Cfg S d)

/-- The structural relation at (t, p): w_p − Σ_(p'<p) γ_p' w_p' ⊥ k_r for every r < t, w_p = Σ_q P_tpq x_q and
    k_r = Σ_q κ_r,q x_q (`kTok`). -/
def StructRel (t : ℕ) (p : Fin S) (m : ℕ → ℝ) : Prop :=
  ∃ γ : Fin S → ℝ, (∀ p', p ≤ p' → γ p' = 0) ∧ ∀ r < t,
    ∑ b, (kTok c (attnW (d := d) m t p) b - ∑ p', γ p' * kTok c (attnW (d := d) m t p') b)
      * kTok c (kapW c m r) b = 0

variable {c} in
/-- `StructRel` at (t, p) reads the moments below step t's W_O forward uses only. -/
lemma structRel_congr {t : ℕ} {p : Fin S} {m m' : ℕ → ℝ} (h : Agree (base S d (8 + 10 * t)) m m') :
    StructRel c t p m ↔ StructRel c t p m' := by
  have hA := attnW_congr (S := S) (d := d) h (t := t) (by omega)
  have hK : ∀ r < t, kapW c m r = kapW c m' r := fun r hr => kapW_congr c h (by omega)
  constructor <;> rintro ⟨γ, hγ0, hγ⟩ <;> refine ⟨γ, hγ0, fun r hr => ?_⟩
  · rw [← hA, ← hK r hr]
    exact hγ r hr
  · rw [hA, hK r hr]
    exact hγ r hr

variable {c} (T : ℕ) {m U : ℕ → ℝ}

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

/-- **The W_V events average out along directions orthogonal to every k_r**: Σ_q a_q N_tq = 0 when
    Σ_q a_q x_q ⊥ k_r for all r < t. -/
lemma sum_zf2_perp (hc : Reg c) {t : ℕ} (a : Fin S → ℝ)
    (ha : ∀ r < t, ∑ b, kTok c a b * kTok c (kapW c m r) b = 0) :
    ∑ q, a q * idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d)) = 0 := by
  set Y : ℕ → ℝ := fun r => U (idx (.bo r : Slot S d)) - c.adam.η * idealZ c (Ostar c T) U m (idx (.za r : Slot S d))
  set G : (Fin t → ℝ) → ℝ := fun y => ∑ s : Fin t, AdamMlp.adS c.adam fun r : Fin (s + 1) =>
    Y r * y ⟨r, lt_of_lt_of_le r.isLt s.isLt⟩
  have hN : ∀ q, idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d))
      = Ostar c T (.fwd 2 q) t (fun k => kapW c m (unflat k).1 (unflat k).2 * Y (unflat k).1) := fun q => by
    rw [z_zf]
    congr 1
    funext k
    simp only [oHist, lft_two, gVR_ideal, Y]
  have hG : Measurable G := by
    refine (continuous_finsetSum _ fun s _ => ?_).measurable
    obtain ⟨L', hL'⟩ := adS_pl hc (s + 1)
    exact hL'.continuous.comp (continuous_pi fun r => continuous_const.mul (continuous_apply _))
  simp only [hN]
  rw [sum_Ostar_fwd T hc t (kapW c m) Y a]
  exact Blocks.integral_mul_perp _ (emb_inj (S := S) T) (fun r => kTok c (kapW c m r)) (kTok c a)
    (fun r => by simpa only [mul_comm] using ha r r.isLt) G hG

/-- **The step-t relation**: under the orthogonality of `StructRel`, A_tp = Σ_p' γ_p' A_tp' + Σ_q a_q V_0q. -/
lemma aR_rel (hc : Reg c) {t : ℕ} (p : Fin S) (γ : Fin S → ℝ)
    (hγ : ∀ r < t, ∑ b, (kTok c (attnW (d := d) m t p) b - ∑ p', γ p' * kTok c (attnW (d := d) m t p') b)
      * kTok c (kapW c m r) b = 0) :
    aR c U (idealZ c (Ostar c T) U m) t p = ∑ p', γ p' * aR c U (idealZ c (Ostar c T) U m) t p'
      + ∑ q, (attnW (d := d) m t p q - ∑ p', γ p' * attnW (d := d) m t p' q) * U (idx (.fw 2 q : Slot S d)) := by
  set P := attnW (d := d) m t
  set V : Fin S → ℝ := fun q => U (idx (.fw 2 q : Slot S d))
  set N : Fin S → ℝ := fun q => idealZ c (Ostar c T) U m (idx (.zf 2 t q : Slot S d))
  set s : Fin S → ℝ := fun q => ∑ p', γ p' * P p' q
  have hkey : ∑ q, (P p q - s q) * N q = 0 := by
    refine sum_zf2_perp T hc _ fun r hr => ?_
    rw [← hγ r hr]
    refine sum_congr rfl fun b _ => congrArg (· * _) ?_
    simp only [kTok, s, sub_mul, sum_sub_distrib, sum_mul, mul_sum]
    rw [sum_comm (s := univ) (t := univ)]
    exact congrArg _ (sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring)
  have hs : ∑ q, s q * (V q - c.adam.η * N q) = ∑ p', γ p' * ∑ q, P p' q * (V q - c.adam.η * N q) := by
    simp only [s, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp only [aR_ideal]
  change ∑ q, P p q * (V q - c.adam.η * N q) = ∑ p', γ p' * ∑ q, P p' q * (V q - c.adam.η * N q)
    + ∑ q, (P p q - s q) * V q
  rw [← hs]
  calc ∑ q, P p q * (V q - c.adam.η * N q)
      = ∑ q, (s q * (V q - c.adam.η * N q) + (P p q - s q) * V q - c.adam.η * ((P p q - s q) * N q)) :=
        sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hkey, mul_zero, sub_zero]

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
    of its class (A_tp', p' < p, and A_0q), with coefficients depending on m only. -/
theorem fo_rel (hc : Reg c) {t : ℕ} (ht : 1 ≤ t) (p : Fin S) (m : Fin (idx (.fo t p : Slot S d)) → ℝ)
    (hrel : StructRel c t p (eg m)) :
    ∃ β : ℕ → ℝ, ∀ v : Fin (idx (.fo t p : Slot S d)) → ℝ, idealPhi c (Ostar c T) (idx (.fo t p : Slot S d)) m v
      = ∑ s : Fin (idx (.fo t p : Slot S d)), if cls (aMat S d T) (aTr S d) s
          = cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) then
        β s * idealPhi c (Ostar c T) s (fun b : Fin s => m (Fin.castLE s.isLt.le b))
          (fun b => v (Fin.castLE s.isLt.le b))
      else 0 := by
  obtain ⟨γ, hγ0, hγ⟩ := hrel
  obtain ⟨α, hα⟩ := fwV_comb T (c := c) (eg m)
  set δ : Fin S → ℝ := fun q' => ∑ q, (attnW (d := d) (eg m) t p q - ∑ p', γ p' * attnW (d := d) (eg m) t p' q)
    * α q q'
  set β : ℕ → ℝ := fun s => ∑ p', (if s = idx (.fo t p' : Slot S d) then γ p' else 0)
    + ∑ q', (if s = idx (.fo 0 q' : Slot S d) then δ q' else 0)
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
          sum_eq_zero fun q' _ => ite_eq_right fun h => hcl (hcls _ 0 q' h), add_zero]
      rw [hβ, zero_mul]
  have h1 : ∑ s : Fin (idx (.fo t p : Slot S d)), ∑ p', (if (s : ℕ) = idx (.fo t p' : Slot S d) then
      γ p' * phiRow c s (eg v) Z else 0) = ∑ p', γ p' * aR c (eg v) Z t p' := by
    rw [sum_comm]
    refine sum_congr rfl fun p' _ => ?_
    rw [sum_fin_ite (fun s => γ p' * phiRow c s (eg v) Z), hfo]
    split_ifs with h
    · rfl
    · have hp : p ≤ p' := by
        simp only [idx, base, Slot.major, Slot.minor] at h
        exact Fin.le_def.2 (by omega)
      rw [hγ0 p' hp, zero_mul]
  have h2 : ∑ s : Fin (idx (.fo t p : Slot S d)), ∑ q', (if (s : ℕ) = idx (.fo 0 q' : Slot S d) then
      δ q' * phiRow c s (eg v) Z else 0) = ∑ q', δ q' * aR c (eg v) Z 0 q' := by
    rw [sum_comm]
    refine sum_congr rfl fun q' _ => ?_
    rw [sum_fin_ite (fun s => δ q' * phiRow c s (eg v) Z), hfo,
      ite_eq_left (idx_lt_idx (by simp only [Slot.major]; omega))]
  rw [sum_congr rfl fun s _ => hterm s]
  simp only [β, add_mul, sum_mul, ite_mul, zero_mul, sum_add_distrib, h1, h2]
  change phiRow c (idx (.fo t p : Slot S d)) (eg v) Z = _
  rw [hfo, aR_rel T hc p γ hγ]
  congr 1
  simp only [hα (eg v), mul_sum, δ, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-! ### Sufficient conditions for `StructRel` -/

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

/-- `StructRel` with γ supported on position 0 when every k_r ⊥ w_p − g x_0. -/
lemma structRel_zero {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) {t : ℕ} {p : Fin S} (hp : 1 ≤ (p : ℕ)) {m : ℕ → ℝ} (g : ℝ)
    (h : ∀ r < t, ∑ b, (kTok c (attnW (d := d) m t p) b - g * c.x p₀ b) * kTok c (kapW c m r) b = 0) :
    StructRel c t p m := by
  refine ⟨fun p' => if p' = p₀ then g else 0, fun p' hp' => ite_eq_right fun h' => ?_, fun r hr => ?_⟩
  · subst h'
    exact absurd (Fin.le_def.1 hp') (by omega)
  · simpa only [ite_mul, zero_mul, sum_ite_eq', mem_univ, ↓reduceIte, kTok_attnW_zero c h₀] using h r hr

/-- **`StructRel` at step 1** for every p ≥ 1 when x_0·k_0 ≠ 0. -/
theorem structRel_one {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) {p : Fin S} (hp : 1 ≤ (p : ℕ)) (m : ℕ → ℝ)
    (hk : ∑ b, c.x p₀ b * kTok c (kapW c m 0) b ≠ 0) : StructRel c 1 p m := by
  refine structRel_zero c h₀ hp ((∑ b, kTok c (attnW (d := d) m 1 p) b * kTok c (kapW c m 0) b)
    / ∑ b, c.x p₀ b * kTok c (kapW c m 0) b) fun r hr => ?_
  obtain rfl : r = 0 := by omega
  simp only [sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum]
  rw [div_mul_cancel₀ _ hk, sub_self]

/-- **`StructRel` at every step** for every p ≥ 1 when the loss reads position 0 only: every k_r ∝ x_0. -/
theorem structRel_loss0 {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (hdl : ∀ p ≠ p₀, c.dl p = 0) (t : ℕ) {p : Fin S}
    (hp : 1 ≤ (p : ℕ)) (m : ℕ → ℝ) : StructRel c t p m := by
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
  refine structRel_zero c h₀ hp ((∑ b, w b * x₀ b) / ∑ b, x₀ b * x₀ b) fun r _ => ?_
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

/-- `StructRel` fails at position 0 when ⟨x_0, k_0⟩ ≠ 0 (w_0 = x_0 and no earlier position). -/
lemma not_structRel_zero {t : ℕ} (ht : 1 ≤ t) {m : ℕ → ℝ} (hk : ∑ b, c.x 0 b * kTok c (kapW c m 0) b ≠ 0) :
    ¬ StructRel c t 0 m := by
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

/-- `StructRel` fails at (2, 1) when the step-2 determinant is nonzero. -/
lemma not_structRel_det (h : detTwo c hS m ≠ 0) : ¬ StructRel c 2 ⟨1, hS⟩ m := by
  rintro ⟨γ, hγ0, hγ⟩
  have hs : ∀ b, ∑ p', γ p' * kTok c (attnW (d := d) m 2 p') b = γ 0 * c.x 0 b := fun b => by
    rw [Fintype.sum_eq_single 0 fun p' hp' => by
      rw [hγ0 p' (Fin.le_def.2 (Nat.one_le_iff_ne_zero.2 fun e => hp' (Fin.ext e))), zero_mul],
      kTok_attnW_zero c (Fin.val_zero S)]
  have h0 := hγ 0 (by omega)
  have h1 := hγ 1 (by omega)
  simp only [hs, sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum, sub_eq_zero] at h0 h1
  exact h (by rw [detTwo, h0, h1]; ring)

/-- `StructRel` holds at (2, p), p ≥ 2, when the step-2 determinant is nonzero: w_p is a combination of x_0 and
    w_1 modulo the orthogonal complement of k_0, k_1 (Cramer's rule). -/
lemma structRel_det {p : Fin S} (hp : 2 ≤ (p : ℕ)) (h : detTwo c hS m ≠ 0) :
    StructRel c 2 p m := by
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
