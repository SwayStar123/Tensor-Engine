/- Positivity of the limit own updates of the vector groups at small base lr (task 44, B6): the embedding, the readout
   and the final gain, for every step t < T.

   The own update of a vector parameter is entrywise (`AdamNet/VecPos.lean`): at η = 0 its direction at a limit row is
   −lr · adS₁(G) times the input with G = Σ_p L_p R_p the step-0 gradient at the same row, so what must be positive is
   the second moment of G (not the Gram product of `InitPos.lean`). For the embedding the right factors and for the
   readout the left factors are constants, so G is a combination of the other factor and the Gram product of
   `witness_gramPos` is E[G²]. For the final gain G = Σ_p dz_p ẑ_p = Σ_o ξ_(R_o) H_o with H_o = Σ_p ℓ_po ẑ_p
   independent of every readout init (`row0_update_rd`), so G ≡ 0 would force H_o ≡ 0, against Gram(x_L) ⪰ I. -/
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
  have hG := integral_sq_pos_of_gram_const_right hL (R := (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0
    ((tfNet (c.scaleLr 0)).vgrad (.emb a)).r) (b := fun q => c.x q a) (fun ξ q => Net.reR_cst _ _ _ _ _) hgp
  have hreg := tfNet_reg hw.reg
  obtain ⟨p, hp⟩ := exists_sq_pos_diag (D := c.d) (R := fun a' => (tfNet (c.scaleLr 0)).rowsAt T
    ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).vgrad (.emb a')).r)
    (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.emb a))) hL.meas hR (w := -c.lr .embed)
    (neg_ne_zero.2 (hw.lr _).ne') ⟨a, not_ae_zero_of_integral_sq_pos hG⟩
  have hpos : 0 < (tfNet c).vownDir T (fun a : Fin c.d => Vec.emb a) (fun a => RE.cst (c.x p a)) t 0 := by
    rw [Net.vownDir_zero hreg tfNet_wf hw.β₁ ht, ← tfNet_scaleLr c 0]
    exact hp
  filter_upwards [Net.eventually_vownStar_pos hreg tfNet_wf ht _ (rs := fun a => RE.cst (c.x p a)) (fun _ => trivial) hpos] with η hη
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
  obtain ⟨p, hp⟩ : ∃ p : Fin c.S, ∫ ξ, adS₁ ((tfNet c).acfg ((tfNet c).veps (.rd o))) (∑ q, dl0 c T o q * facR c T (.rd o) ξ q)
      * facR c T (.rd o) ξ p ∂(stdPi ((tfNet (c.scaleLr 0)).K T)) ≠ 0 :=
    exists_integral_ne_zero (R := facR c T (.rd o)) (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.rd o))) hR
      (not_ae_zero_of_integral_sq_pos hG)
  have hV : ∀ ξ, (tfNet (c.scaleLr 0)).vOuterR ((tfNet (c.scaleLr 0)).uStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ)
      ((tfNet (c.scaleLr 0)).zStar T ((tfNet (c.scaleLr 0)).Ostar T) ξ) (.rd o) 0 =
      ∑ q, dl0 c T o q * facR c T (.rd o) ξ q := fun ξ =>
    sum_congr rfl fun q _ => by rw [← hℓ ξ q]; rfl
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


/-! ### The final gain -/

section Gain

variable (T : ℕ)

/-- A step-0 row outside `Back` that reads no readout row does not move with the init ξ_(R_o) of a readout row (zero lr). -/
lemma row0_update_rd (hz : ∀ g, c.lr g = 0) (o : Fin c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.Reads fun b => ¬ b.Back) (heV : e.ReadsV (· ≠ .rd o)) (ξ : Fin ((tfNet c).K T) → ℝ) (x : ℝ) :
    row0 c T e (Function.update ξ ⟨(tfNet c).vslot (.rd o), Net.vslot_lt_K T _⟩ x) = row0 c T e ξ := by
  refine Net.reR0_indep (zeroLr c hz) (.rd o) (rowClosed c o) (fun b k e hb h => fwd_input o hb h)
    (fun b b' k e e' hb h _ => ?_) (fun b b' k e e' _ h hidx => ?_) he heV fun j hj => ?_
  · rcases h with ⟨-, h'⟩ | ⟨h, -⟩
    · exact fwdUse_of h'
    · exact absurd h (not_bwd_of_fwdUse hb)
  · rcases h with ⟨h, h'⟩ | ⟨-, h'⟩
    · have := (tfNet c).N.mono b b' (by
        have h1 := rk_fwd h
        have h2 := rk_bwd h'
        simp only [tfNet, numbering_rk]
        omega)
      omega
    · exact fwdUse_of h'
  · rw [Function.update_of_ne (fun h => hj (congrArg Fin.val h))]

/-- The coordinate of the zero-lr Gaussian row holding the init of readout row o. -/
abbrev rdIdx (c : Cfg) (T : ℕ) (o : Fin c.O) : Fin ((tfNet (c.scaleLr 0)).K T) :=
  ⟨(tfNet (c.scaleLr 0)).vslot (.rd o), Net.vslot_lt_K T _⟩

/-- H_o = Σ_p ℓ_po ẑ_p: the slope of the final gain's step-0 gradient in ξ_(R_o). -/
abbrev gainSlope (c : Cfg) (T : ℕ) (o : Fin c.O) (ξ : Fin ((tfNet (c.scaleLr 0)).K T) → ℝ) : ℝ :=
  ∑ q : Fin c.S, dl0 c T o q * facR c T .gF ξ q

/-- **The final gain's step-0 gradient G = Σ_p dz_p ẑ_p is not a.e. zero** (some ℓ_p'(f_p)_o ≠ 0): with
    dz_p = Σ_o ℓ_po ξ_(R_o) and ẑ_p independent of every ξ_(R_o), G moves linearly with ξ_(R_o) with slope
    H_o = Σ_p ℓ_po ẑ_p, whose second moment is positive by Gram(x_L) ⪰ I. -/
lemma gF_not_ae_zero (hw : Witness c) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfNet (c.scaleLr 0)).K T)), ∑ q : Fin c.S, facL c T .gF ξ q * facR c T .gF ξ q = 0 := by
  have hc0 := hw.reg.scaleLr 0
  have hz0 : ∀ g, (c.scaleLr 0).lr g = 0 := fun _ => zero_mul _
  intro hae
  have := GenX.isOpenPosMeasure_stdPi ((tfNet (c.scaleLr 0)).K T)
  obtain ⟨p₀, o, hdl⟩ := hw.dl_ne
  have hℓ0 : dl0 c T o p₀ ≠ 0 := by
    have h0 : (fun j => ms0 (c.scaleLr 0) T (.f p₀ j)) = fun _ => 0 :=
      funext fun j => fStar_zero T hc0 hz0 p₀ j
    show (c.scaleLr 0).dl p₀ (fun j => ms0 (c.scaleLr 0) T (.f p₀ j)) o ≠ 0
    rw [h0]
    exact hdl
  have hRrow : ∀ ξ (q : Fin c.S), facR c T .gF ξ q = NormNet.sN c.εN (ms0 (c.scaleLr 0) T (.msx (Fin.last c.L) q)) *
      row0 (c.scaleLr 0) T (.row (.x (Fin.last c.L) q)) ξ := fun ξ q => by
    show row0 (c.scaleLr 0) T (nrm c.εN (.msx (Fin.last c.L) q) (.row (.x (Fin.last c.L) q))) ξ = _
    simp only [nrm, row0, Net.reR_scl]
    exact congrArg (fun m => NormNet.sN c.εN m * _) (momR_msx (c := c.scaleLr 0) T (Fin.last c.L) q ξ)
  have hLexp : ∀ ξ (q : Fin c.S), facL c T .gF ξ q = ∑ o', dl0 c T o' q * ξ (rdIdx c T o') :=
    fun ξ q => row0_dz (c := c.scaleLr 0) T q ξ
  have hRinv : ∀ ξ x (q : Fin c.S), facR c T .gF (Function.update ξ (rdIdx c T o) x) q = facR c T .gF ξ q :=
    fun ξ x q => row0_update_rd T hz0 o (e := nrm c.εN (.msx (Fin.last c.L) q) (.row (.x (Fin.last c.L) q)))
      (by simp [nrm, RE.Reads, Tag.Back]) (by simp [nrm, RE.ReadsV]) ξ x
  have hGexp : ∀ ξ, ∑ q : Fin c.S, facL c T .gF ξ q * facR c T .gF ξ q =
      ∑ o', ξ (rdIdx c T o') * gainSlope c T o' ξ := fun ξ => by
    calc _ = ∑ q : Fin c.S, ∑ o', ξ (rdIdx c T o') * (dl0 c T o' q * facR c T .gF ξ q) :=
          sum_congr rfl fun q _ => by
            rw [hLexp, sum_mul]
            exact sum_congr rfl fun o' _ => by ring
      _ = _ := by
          rw [sum_comm]
          exact sum_congr rfl fun o' _ => by rw [gainSlope, mul_sum]
  have hjinj : ∀ o', rdIdx c T o' = rdIdx c T o ↔ o' = o := fun o' => by
    simp only [Fin.mk.injEq]
    exact ⟨fun h => Vec.rd.inj ((Fintype.equivFin _).injective (Fin.ext h)), fun h => by rw [h]⟩
  have hupd : ∀ ξ x, ∑ q : Fin c.S, facL c T .gF (Function.update ξ (rdIdx c T o) x) q *
      facR c T .gF (Function.update ξ (rdIdx c T o) x) q =
      ∑ q : Fin c.S, facL c T .gF ξ q * facR c T .gF ξ q + (x - ξ (rdIdx c T o)) * gainSlope c T o ξ := fun ξ x => by
    have hH' : ∀ o', gainSlope c T o' (Function.update ξ (rdIdx c T o) x) = gainSlope c T o' ξ := fun o' => by
      simp only [gainSlope, hRinv]
    rw [hGexp, hGexp]
    simp only [hH']
    have e : ∀ o', Function.update ξ (rdIdx c T o) x (rdIdx c T o') * gainSlope c T o' ξ =
        ξ (rdIdx c T o') * gainSlope c T o' ξ +
          (if o' = o then (x - ξ (rdIdx c T o)) * gainSlope c T o ξ else 0) := fun o' => by
      by_cases ho : o' = o
      · subst ho
        simp
        ring
      · simp [Function.update_of_ne (fun h => ho ((hjinj o').1 h)), ho]
    simp_rw [e]
    rw [sum_add_distrib, sum_ite_eq' univ o]
    simp
  have hGc : Continuous fun ξ => ∑ q : Fin c.S, facL c T .gF ξ q * facR c T .gF ξ q := by
    refine continuous_finsetSum _ fun q _ => ?_
    obtain ⟨L1, p1, h1⟩ := pl_row0 T hc0 (e := .row (.dz q)) trivial
    obtain ⟨L2, p2, h2⟩ := pl_row0 T hc0 (e := nrm c.εN (.msx (Fin.last c.L) q) (.row (.x (Fin.last c.L) q)))
      ⟨pl_sN hc0.εN, trivial⟩
    exact h1.continuous.mul h2.continuous
  have hG0 := congrFun ((hGc.ae_eq_iff_eq (stdPi ((tfNet (c.scaleLr 0)).K T)) continuous_const).1 hae)
  have hH0 : ∀ ξ, gainSlope c T o ξ = 0 := fun ξ => by
    have h1 := hupd ξ (ξ (rdIdx c T o) + 1)
    rw [hG0, hG0] at h1
    simpa using h1.symm
  have hpos := pos_of_gram T (fun w => gram_x T hc0 hz0 hw.tokens (Fin.last c.L) w)
    (σ := fun q => NormNet.sN c.εN (ms0 (c.scaleLr 0) T (.msx (Fin.last c.L) q)))
    (fun q => sN_pos hc0.εN _) p₀ (w := fun q => dl0 c T o q) hℓ0
  refine absurd hpos (not_lt.2 (le_of_eq ?_))
  refine (integral_congr_ae (g := fun _ => (0 : ℝ)) (Filter.Eventually.of_forall fun ζ => ?_)).trans (integral_zero _ _)
  have e : ∑ q : Fin c.S, dl0 c T o q * (NormNet.sN c.εN (ms0 (c.scaleLr 0) T (.msx (Fin.last c.L) q)) *
      row0 (c.scaleLr 0) T (.row (.x (Fin.last c.L) q)) ζ) = gainSlope c T o ζ :=
    sum_congr rfl fun q _ => by rw [hRrow]
  show (∑ q : Fin c.S, dl0 c T o q * (_ * row0 (c.scaleLr 0) T (.row (.x (Fin.last c.L) q)) ζ)) ^ 2 = 0
  rw [e, hH0 ζ]
  norm_num

end Gain

lemma ownLim_gainF_scaleLr (η : ℝ) (T t : ℕ) (q : Fin c.S) :
    ownLim (c.scaleLr η) T t .gainF q = ((tfNet c).scaleLr η).vownStar T (fun _ : Fin 1 => Vec.gF)
      (fun _ => nrm c.εN (.msx (Fin.last c.L) q) (.row (.x (Fin.last c.L) q))) t := by
  show (tfNet (c.scaleLr η)).vownStar T _ _ t = _
  rw [tfNet_scaleLr]
  rfl

lemma eventually_gainF_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t .gainF q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  have hO := Net.outerPL_star T hr0
  have hL : L2Vec _ (facL c T .gF) := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad .gF q).1)
  have hR : L2Vec _ (facR c T .gF) := Net.l2Vec_rows (T := T) hr0 hO 0 (fun q => (hr0.vgrad .gF q).2)
  have hreg := tfNet_reg hw.reg
  have key := exists_sq_pos_diag (D := 1) (R := fun _ => facR c T .gF)
    (Net.stepReg_acfg hreg hw.β₁ (hreg.veps .gF)) hL.meas (fun _ => hR) (w := -c.lr .gainF)
    (neg_ne_zero.2 (hw.lr _).ne') ⟨0, gF_not_ae_zero T hw⟩
  obtain ⟨p, hp⟩ : ∃ p : Fin c.S, _ := key
  have hpos : 0 < (tfNet c).vownDir T (fun _ : Fin 1 => Vec.gF)
      (fun _ => nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))) t 0 := by
    rw [Net.vownDir_zero hreg tfNet_wf hw.β₁ ht, ← tfNet_scaleLr c 0]
    exact hp
  filter_upwards [Net.eventually_vownStar_pos hreg tfNet_wf ht _
    (rs := fun _ => nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p)))
    (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩) hpos] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t .gainF q) (mem_univ p))
  rw [ownLim_gainF_scaleLr]
  exact hη

end TensorEngine.Programs.Transformer
