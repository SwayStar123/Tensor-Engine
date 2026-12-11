/- Positivity of the limit own updates of the vector groups at small base lr: the embedding, the readout and the
   gains, for every step t < T.

   The own update of a vector parameter is entrywise (`AdamNet/VecPos.lean`): at η = 0 its direction at a limit row is
   −lr · adS₁(G) times the input with G = Σ_p L_p R_p the step-0 gradient at the same row, so what must be positive is
   the second moment of G (not the Gram product of `InitPos.lean`). For the embedding the right factors and for the
   readout the left factors are constants, so G is a combination of the other factor and the Gram product of
   `witness_gramPos` is E[G²]. For a gain it suffices that G is not a.e. zero (`exists_eventually_gain_pos`): for the
   final gain G = Σ_p dz_p ẑ_p moves linearly with a readout row's init ξ_(R_o) with slope Σ_p ℓ_po ẑ_p
   (`gF_not_ae_zero`), for the block gains with the coordinate of a transposed use (`witness_initPos_bwd`). -/
import TensorEngine.Proofs.AdamNet.VecPos
import TensorEngine.Proofs.Transformer.InitBwd
import TensorEngine.Proofs.Transformer.ScaleLr

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet InProb

variable {c : Cfg}

/-- The step-0 limit rows of the left (right) gradient factors of vector parameter v at zero lr. -/
abbrev facL (c : Cfg) (T : ℕ) (v : Vec c.L c.d c.O) :=
  (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).vgrad v).l

abbrev facR (c : Cfg) (T : ℕ) (v : Vec c.L c.d c.O) :=
  (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).vgrad v).r

/-- ℓ_q(o) = ℓ_q'(f_q)_o at the zero-lr limit outputs. -/
abbrev dl0 (c : Cfg) (T : ℕ) (o : Fin c.O) (q : Fin c.S) : ℝ :=
  (c.scaleLr 0).dl q (fun j => ms0 (c.scaleLr 0) T (.f q j)) o

lemma ownLim_embed_scaleLr (η : ℝ) (T t : ℕ) (q : Fin c.S) :
    ownLim (c.scaleLr η) T t .embed q = ((tfNet c).scaleLr η).vownStar T (fun a : Fin c.d => Vec.emb a)
      (fun a => RE.cst (c.x q a)) t := by
  show (tfNet (c.scaleLr η)).vownStar T _ _ t = _
  rw [tfNet_scaleLr]
  rfl

lemma eventually_embed_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t .embed q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  have hO := Net.outerPL_star T hr0
  obtain ⟨a, hgp⟩ := (witness_gramPos hw T).2.2.1
  have hL := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad (.emb a) q).1)
  have hR := fun a => Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad (.emb a) q).2)
  have hG := integral_sq_pos_of_gram_const_right hL
    (R := (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).vgrad (.emb a)).r)
    (b := fun q => c.x q a) (fun ξ q => Net.reR_cst _ _ _ _ _) hgp
  have hreg := tfNet_reg hw.reg
  obtain ⟨p, hp⟩ := exists_sq_pos_diag (D := c.d) (R := fun a' => (tfNet (c.scaleLr 0)).rowsAt T
    ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).vgrad (.emb a')).r)
    (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.emb a))) hL.meas hR (w := -c.lr .embed)
    (neg_ne_zero.2 (hw.lr _).ne') ⟨a, not_ae_zero_of_integral_sq_pos hG⟩
  have hpos : 0 < (tfNet c).vownDir T (fun a : Fin c.d => Vec.emb a) (fun a => RE.cst (c.x p a)) t 0 := by
    rw [Net.vownDir_zero hreg tfNet_wf hw.β₁ ht, ← tfNet_scaleLr c 0]
    exact hp
  filter_upwards [Net.eventually_vownStar_pos hreg tfNet_wf ht _ (rs := fun a => RE.cst (c.x p a))
    (fun _ => trivial) hpos] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t .embed q) (mem_univ p))
  rw [ownLim_embed_scaleLr]
  exact hη

lemma ownLim_readout_scaleLr (η : ℝ) (T t : ℕ) (q : Fin c.S) :
    ownLim (c.scaleLr η) T t .readout q = (∑ o, ((tfNet c).scaleLr η).vownMean T (fun _ : Fin 1 => Vec.rd o)
      (fun _ => RE.row (Tag.z q)) t ^ 2) / c.O := by
  show (∑ o, (tfNet (c.scaleLr η)).vownMean T _ _ t ^ 2) / ((c.scaleLr η).O : ℝ) = _
  rw [tfNet_scaleLr]
  rfl

lemma eventually_readout_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t .readout q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  have hO := Net.outerPL_star T hr0
  obtain ⟨o, hgp⟩ : ∃ o : Fin c.O, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).vgrad (.rd o)).l
      ((tfNet (c.scaleLr 0)).vgrad (.rd o)).r := (witness_gramPos hw T).2.2.2.2
  have hR : L2Vec _ (facR c T (.rd o)) := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad (.rd o) q).2)
  have hℓ : ∀ ξ q, facL c T (.rd o) ξ q = dl0 c T o q := fun ξ q => by
    show row0 (c.scaleLr 0) T (.scl (fun u => (c.scaleLr 0).dl q u o) (Tag.f q) (.cst 1)) ξ = _
    simp only [row0, Net.reR_scl, Net.reR_cst, mul_one]
    exact congrArg (fun u => (c.scaleLr 0).dl q u o) (funext fun j => momR_f T q j ξ)
  have hG := integral_sq_pos_of_gram_const_left hR hℓ hgp
  simp_rw [hℓ] at hG
  have hreg := tfNet_reg hw.reg
  obtain ⟨p, hp⟩ : ∃ p : Fin c.S, ∫ ξ, adS₁ ((tfNet c).acfg ((tfNet c).veps (.rd o)))
      (∑ q, dl0 c T o q * facR c T (.rd o) ξ q) * facR c T (.rd o) ξ p ∂(stdPi ((tfNet (c.scaleLr 0)).K T)) ≠ 0 :=
    exists_integral_ne_zero (R := facR c T (.rd o)) (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.rd o))) hR
      (not_ae_zero_of_integral_sq_pos hG)
  have hV : ∀ ξ, (tfNet (c.scaleLr 0)).vOuterR ((tfNet (c.scaleLr 0)).uStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ)
      ((tfNet (c.scaleLr 0)).zStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ) (.rd o) 0 =
      ∑ q, dl0 c T o q * facR c T (.rd o) ξ q := fun ξ =>
    sum_congr rfl fun q _ => by
      rw [← hℓ ξ q]
      rfl
  have key : ∫ ξ, ∑ _d : Fin 1, -(tfNet c).vlr (.rd o) * adS₁ ((tfNet c).acfg ((tfNet c).veps (.rd o)))
      ((tfNet (c.scaleLr 0)).vOuterR ((tfNet (c.scaleLr 0)).uStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ)
        ((tfNet (c.scaleLr 0)).zStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ) (.rd o) 0) *
      (tfNet (c.scaleLr 0)).reR ((tfNet (c.scaleLr 0)).uStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ)
        ((tfNet (c.scaleLr 0)).zStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ) 0 (RE.row (Tag.z p))
      ∂(stdPi ((tfNet (c.scaleLr 0)).K T)) ≠ 0 := by
    simp only [Fin.sum_univ_one, hV, mul_assoc]
    rw [integral_const_mul]
    exact mul_ne_zero (neg_ne_zero.2 (hw.lr _).ne') hp
  have hne : (tfNet c).vownDirMean T (fun _ : Fin 1 => Vec.rd o) (fun _ => RE.row (Tag.z p)) t 0 ≠ 0 := by
    rw [Net.vownDirMean_zero hreg tfNet_wf hw.β₁ ht, ← tfNet_scaleLr c 0]
    exact key
  filter_upwards [Net.eventually_vownMean_ne hreg tfNet_wf ht (fun _ : Fin 1 => Vec.rd o)
    (rs := fun _ => RE.row (Tag.z p)) (fun _ => trivial) hne] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t .readout q) (mem_univ p))
  rw [ownLim_readout_scaleLr]
  exact div_pos (lt_of_lt_of_le (sq_pos_of_ne_zero hη) (single_le_sum (f := fun o' => ((tfNet c).scaleLr η).vownMean T
    (fun _ : Fin 1 => Vec.rd o') (fun _ => RE.row (Tag.z p)) t ^ 2) (fun o' _ => sq_nonneg _) (mem_univ o)))
    (Nat.cast_pos.2 (Fin.pos o))


/-! ### The gains -/

/-- The coordinate of the zero-lr Gaussian row holding the init of readout row o. -/
abbrev rdIdx (c : Cfg) (T : ℕ) (o : Fin c.O) : Fin ((tfNet (c.scaleLr 0)).K T) :=
  ⟨(tfNet (c.scaleLr 0)).vslot (.rd o), Net.vslot_lt_K T _⟩

/-- **The final gain's step-0 gradient G = Σ_p dz_p ẑ_p is not a.e. zero** (some ℓ_p'(f_p)_o ≠ 0): with
    dz_p = Σ_o ℓ_po ξ_(R_o) and ẑ_p independent of every ξ_(R_o), G moves linearly with ξ_(R_o) with slope
    Σ_p ℓ_po ẑ_p, whose second moment is positive by Gram(x_L) ⪰ I. -/
lemma gF_not_ae_zero (T : ℕ) (hw : Witness c) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfNet (c.scaleLr 0)).K T)), ∑ q : Fin c.S, facL c T .gF ξ q * facR c T .gF ξ q = 0 := by
  obtain ⟨hc0, hz0, o, p₀, hℓ0, -⟩ := hw.zeroLr T
  have hjinj : ∀ o', rdIdx c T o' = rdIdx c T o ↔ o' = o := fun o' => by
    simp only [Fin.mk.injEq]
    exact ⟨fun h => Vec.rd.inj ((Fintype.equivFin _).injective (Fin.ext h)), fun h => by rw [h]⟩
  refine sum_not_ae_zero T hc0 (fl := fun q => .row (.dz q))
    (fr := fun q => nrm c.εN (.msx (Fin.last c.L) q) (.row (.x (Fin.last c.L) q))) (fun _ => trivial)
    (fun _ => ⟨pl_sN hc0.εN, trivial⟩) (rdIdx c T o) (w := fun q => dl0 c T o q) (fun q ζ x => ?_)
    (fun q ζ x => row0_update_rd T hz0 o (by simp [nrm, RE.Reads, Tag.Back]) (by simp [nrm, RE.ReadsV]) ζ x) ?_
  · have e : ∀ o', xiV (c.scaleLr 0) T (.rd o') (Function.update ζ (rdIdx c T o) x) =
        xiV (c.scaleLr 0) T (.rd o') ζ + if o' = o then x - ζ (rdIdx c T o) else 0 := fun o' => by
      by_cases ho : o' = o
      · subst ho
        simp
      · simp [Function.update_of_ne (fun h => ho ((hjinj o').1 h)), ho]
    rw [row0_dz, row0_dz]
    simp_rw [e, mul_add, sum_add_distrib, mul_ite, mul_zero, sum_ite_eq' univ o]
    simp
  · refine (pos_of_gram T (fun w => gram_x T hc0 hz0 hw.tokens (Fin.last c.L) w)
      (fun q => sN_pos hc0.εN (ms0 (c.scaleLr 0) T (.msx (Fin.last c.L) q))) p₀ (w := fun q => dl0 c T o q)
      hℓ0).trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ζ => congrArg (· ^ 2)
        (sum_congr rfl fun q _ => ?_)))
    rw [row0_nrm (c := c.scaleLr 0) T (ms := .msx (Fin.last c.L) q) rfl]
    rfl

/-- **A gain whose step-0 gradient Σ_p L_p R_p is not a.e. zero at zero lr** has, at some position p, a positive limit
    own update for all small η > 0 (`exists_sq_pos_diag`, `AdamNet/Cont.lean`). -/
lemma exists_eventually_gain_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (v : Vec c.L c.d c.O)
    (hrs : ∀ p, (((tfNet (c.scaleLr 0)).vgrad v).r p).Reg (tfNet c).Bdd)
    (hG : ¬ ∀ᵐ ξ ∂(stdPi ((tfNet (c.scaleLr 0)).K T)), ∑ q, facL c T v ξ q * facR c T v ξ q = 0) :
    ∃ p, ∀ᶠ η in 𝓝[>] (0 : ℝ),
      0 < ((tfNet c).scaleLr η).vownStar T (fun _ : Fin 1 => v) (fun _ => ((tfNet (c.scaleLr 0)).vgrad v).r p) t := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  have hO := Net.outerPL_star T hr0
  have hL : L2Vec _ (facL c T v) := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad v q).1)
  have hR : L2Vec _ (facR c T v) := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad v q).2)
  have hreg := tfNet_reg hw.reg
  obtain ⟨p, hp⟩ := exists_sq_pos_diag (D := 1) (R := fun _ => facR c T v) (Net.stepReg_acfg hreg hw.β₁ (hreg.veps v))
    hL.meas (fun _ => hR) (w := -c.lr (Vec.group c v)) (neg_ne_zero.2 (hw.lr _).ne') ⟨0, hG⟩
  have hpos : 0 < (tfNet c).vownDir T (fun _ : Fin 1 => v) (fun _ => ((tfNet (c.scaleLr 0)).vgrad v).r p) t 0 := by
    rw [Net.vownDir_zero hreg tfNet_wf hw.β₁ ht (fun _ : Fin 1 => v) (fun _ => ((tfNet (c.scaleLr 0)).vgrad v).r p),
      ← tfNet_scaleLr c 0]
    exact hp
  exact ⟨p, Net.eventually_vownStar_pos hreg tfNet_wf ht _ (fun _ => hrs p) hpos⟩

lemma eventually_gainF_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t .gainF q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht .gF (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩)
    (gF_not_ae_zero T hw)
  filter_upwards [hp] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t .gainF q) (mem_univ p))
  show 0 < (tfNet (c.scaleLr η)).vownStar T _ _ t
  rw [tfNet_scaleLr]
  exact hη

lemma eventually_gainA_pos (hw : Witness c) (hH : 0 < c.H) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.gainA l) q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht (.gA l) (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩)
    ((witness_initPos_bwd T hw).2.2.1 hH l)
  filter_upwards [hp] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t (.gainA l) q)
    (mem_univ p))
  show 0 < (tfNet (c.scaleLr η)).vownStar T _ _ t
  rw [tfNet_scaleLr]
  exact hη

lemma eventually_gainM_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.gainM l) q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht (.gM l) (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩)
    ((witness_initPos_bwd T hw).2.2.2 l)
  filter_upwards [hp] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t (.gainM l) q)
    (mem_univ p))
  show 0 < (tfNet (c.scaleLr η)).vownStar T _ _ t
  rw [tfNet_scaleLr]
  exact hη

end TensorEngine.Programs.Transformer
