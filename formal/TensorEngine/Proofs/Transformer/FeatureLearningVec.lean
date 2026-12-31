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

open AdamNet InProb GenX

variable {c : Cfg}

local notation "φ" => FNet.fw (tfZ c)

/-- The zero-lr network is the network scaled by 0. -/
lemma net_zero : (tfF c).net.scaleLr 0 = (tfZ c).net := (FNet.net_scaleLr _ _).symm

/-- A positive zero-lr direction (second moment of Σ_d −lr_d adS₁(G_d) row_(rs d), G_d the step-0 gradient of vs d)
    gives a positive limit own update for all small η > 0. -/
lemma eventually_vown_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec c.L c.d c.O)
    (rs : Fin D → RE (tfF c).GTag (Vec c.L c.d c.O)) (hrs : ∀ d, (rs d).Reg (tfF c).net.Bdd)
    (hpos : 0 < ∫ ξ, (∑ d, -(tfF c).net.vlr (vs d) * adS₁ ((tfF c).net.acfg ((tfF c).net.veps (vs d)))
      ((tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ) ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ)
        (vs d) 0) * row0 c T (rs d) ξ) ^ 2 ∂(stdPi ((tfZ c).net.K T))) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ((tfF c).net.scaleLr η).vownStar T vs rs t := by
  refine Net.eventually_vownStar_pos (tfF_netReg hw.reg) tfF_netWf ht vs hrs ?_
  rw [Net.vownDir_zero (tfF_netReg hw.reg) tfF_netWf hw.β₁ ht, net_zero]
  exact hpos

/-- The same for the mean update: a nonzero zero-lr mean direction gives a nonzero limit mean own update. -/
lemma eventually_vownMean_ne (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec c.L c.d c.O)
    (rs : Fin D → RE (tfF c).GTag (Vec c.L c.d c.O)) (hrs : ∀ d, (rs d).Reg (tfF c).net.Bdd)
    (hne : ∫ ξ, ∑ d, -(tfF c).net.vlr (vs d) * adS₁ ((tfF c).net.acfg ((tfF c).net.veps (vs d)))
      ((tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ) ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ)
        (vs d) 0) * row0 c T (rs d) ξ ∂(stdPi ((tfZ c).net.K T)) ≠ 0) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), ((tfF c).net.scaleLr η).vownMean T vs rs t ≠ 0 := by
  refine Net.eventually_vownMean_ne (tfF_netReg hw.reg) tfF_netWf ht vs hrs ?_
  rw [Net.vownDirMean_zero (tfF_netReg hw.reg) tfF_netWf hw.β₁ ht, net_zero]
  exact hne

/-! ### The embedding -/

lemma vOuterR_emb (T : ℕ) (a : Fin c.d) (ξ : Fin ((tfZ c).net.K T) → ℝ) :
    (tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ) ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ)
      (.emb a) 0 = ∑ q, c.x q a * row0 c T (.row (.inl (.ad (.x 0 q)))) ξ := by
  refine (sum_gv_emb (fun L R => row0 c T L ξ * row0 c T R ξ) a).trans (sum_congr rfl fun q _ => ?_)
  simp [row0, Net.reR_bmul, Net.reR_cst]

lemma l2Vec_const {T : ℕ} (hr : (tfZ c).net.Reg) (hO : (tfZ c).net.OuterPL ((tfZ c).net.Ostar T)) (b : Fin c.S → ℝ) :
    L2Vec (stdPi ((tfZ c).net.K T)) fun (_ : Fin ((tfZ c).net.K T) → ℝ) (q : Fin c.S) => b q := by
  have := Net.l2Vec_rows (T := T) hr hO 0 (f := fun q => (RE.cst (b q) : GRE c)) (fun _ => trivial)
  convert this using 2
  ext q
  simp [Net.reR_cst]

lemma eventually_embed_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t .embed q := by
  have hr0 := tfZ_netReg hw.reg
  have hO := Net.outerPL_star T hr0.pw
  obtain ⟨a, hgp⟩ := (witness_gramPos hw T).2.2.1
  have hP := (GramPos.iff_pairs (fun f _ => sum_gv_emb f a)).1 hgp
  have hLp : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) =>
      row0 c T (.bmul (kerFn fun _ => c.x q a) (.vpar (.emb a)) (.row (.inl (.ad (.x 0 q)))) : GRE c) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0
      (f := fun q => (.bmul (kerFn fun _ => c.x q a) (.vpar (.emb a)) (.row (.inl (.ad (.x 0 q)))) : GRE c))
      fun q => ⟨kerFn_wf ⟨0, le_rfl, fun x y => by simp⟩, ⟨⟨⟨|c.x q a|, fun _ => by simp [eval_kerFn]⟩,
          kerFn_lipWF ⟨0, le_rfl, fun x y => by simp⟩⟩, kerFn_stepFree _⟩, trivial, trivial⟩
  have hL : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) => row0 c T (.row (.inl (.ad (.x 0 q)))) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0 (fun _ => trivial)
  have hG := integral_sq_pos_of_gram_const_right hLp (R := fun ξ (_ : Fin c.S) => row0 c T (RE.cst 1) ξ)
    (b := fun _ => 1) (fun ξ q => by simp [row0, Net.reR_cst]) hP
  have hreg := tfF_netReg hw.reg
  have hGne : ¬ ∀ᵐ ξ ∂(stdPi ((tfZ c).net.K T)), ∑ q, row0 c T (.row (.inl (.ad (.x 0 q)))) ξ * c.x q a = 0 := by
    intro hae
    refine not_ae_zero_of_integral_sq_pos hG (hae.mono fun ξ h => ?_)
    simp only [row0, Net.reR_bmul, eval_kerFn, Net.reR_cst, mul_one] at h ⊢
    simpa only [mul_comm] using h
  obtain ⟨p, hp⟩ := exists_sq_pos_diag (D := c.d) (L := fun ξ q => row0 c T (.row (.inl (.ad (.x 0 q)))) ξ)
    (R := fun a' _ q => c.x q a') (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.emb a))) hL.meas
    (fun a' => l2Vec_const hr0 hO _) (w := -c.lr .embed) (neg_ne_zero.2 (hw.lr _).ne') ⟨a, hGne⟩
  have hpos : 0 < ∫ ξ, (∑ d, -(tfF c).net.vlr (Vec.emb d) * adS₁ ((tfF c).net.acfg ((tfF c).net.veps (Vec.emb d)))
      ((tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ) ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ)
        (Vec.emb d) 0) * row0 c T (RE.cst (c.x p d)) ξ) ^ 2 ∂(stdPi ((tfZ c).net.K T)) := by
    refine lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ => congrArg (· ^ 2)
      (sum_congr rfl fun d _ => ?_)))
    rw [vOuterR_emb]
    simp only [mul_comm (c.x _ d)]
    simp only [row0, Net.reR_cst]
    rfl
  filter_upwards [eventually_vown_pos hw ht (fun a : Fin c.d => Vec.emb a) (fun a => RE.cst (c.x p a))
    (fun _ => trivial) hpos] with η hη
  exact lt_of_lt_of_le hη (single_le_sum (fun q _ => ownLimOf_nonneg _ T t .embed q) (mem_univ p))

/-! ### The readout -/

lemma row0_rdL (hc : Reg c) (T : ℕ) (o : Fin c.O) (q : Fin c.S) (ξ : Fin ((tfZ c).net.K T) → ℝ) :
    row0 c T (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f q o))) (.row (φ (.z q)))) ξ =
      c.dl q (fun j => ms0 c T (φ (.f q j))) o * row0 c T (.row (φ (.z q))) ξ := by
  rw [row0, Net.reR_scl, ← row0, ← ms0_ad_f T hc]
  simp only [Net.momR_zStar (FNet.ins_ad_mom (F := tfZ c) (a := .f q o) rfl)]

lemma vOuterR_rd (hc : Reg c) (T : ℕ) (o : Fin c.O) (ξ : Fin ((tfZ c).net.K T) → ℝ) :
    (tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ) ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ)
      (.rd o) 0 = ∑ q, c.dl q (fun j => ms0 c T (φ (.f q j))) o * row0 c T (.row (φ (.z q))) ξ := by
  refine (sum_gv_rd (fun L R => row0 c T L ξ * row0 c T R ξ) o).trans (sum_congr rfl fun q _ => ?_)
  rw [row0_rdL hc]
  simp [row0, Net.reR_cst]

lemma eventually_readout_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t .readout q := by
  have hr0 := tfZ_netReg hw.reg
  have hO := Net.outerPL_star T hr0.pw
  obtain ⟨o, hgp⟩ := (witness_gramPos hw T).2.2.2.2
  have hP := (GramPos.iff_pairs (fun f _ => sum_gv_rd f o)).1 hgp
  have hLp : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) =>
      row0 c T (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f q o))) (.row (φ (.z q))) : GRE c) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0 (f := fun q => (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f q o)))
      (.row (φ (.z q))) : GRE c)) fun q => ⟨(plx_coord 0).pl, trivial⟩
  have hR : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) => row0 c T (.row (φ (.z q)) : GRE c) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0 (fun _ => trivial)
  have hG := integral_sq_pos_of_gram_const_right hLp (R := fun ξ (_ : Fin c.S) => row0 c T (RE.cst 1) ξ)
    (b := fun _ => 1) (fun ξ q => by simp [row0, Net.reR_cst]) hP
  have hreg := tfF_netReg hw.reg
  have hGne : ¬ ∀ᵐ ξ ∂(stdPi ((tfZ c).net.K T)),
      ∑ q, c.dl q (fun j => ms0 c T (φ (.f q j))) o * row0 c T (.row (φ (.z q))) ξ = 0 := by
    intro hae
    refine not_ae_zero_of_integral_sq_pos hG (hae.mono fun ξ h => ?_)
    simpa [row0_rdL hw.reg, row0, Net.reR_cst] using h
  obtain ⟨p, hp⟩ := exists_integral_ne_zero (Net.stepReg_acfg hreg hw.β₁ (hreg.veps (.rd o))) hR hGne
  have hne := eventually_vownMean_ne hw ht (fun _ : Fin 1 => Vec.rd o) (fun _ => RE.row (φ (.z p)))
    (fun _ => trivial) (by
      simp only [Fin.sum_univ_one, vOuterR_rd hw.reg, mul_assoc]
      rw [integral_const_mul]
      exact mul_ne_zero (neg_ne_zero.2 (hw.lr _).ne') hp)
  filter_upwards [hne] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLimOf_nonneg _ T t .readout q) (mem_univ p))
  exact div_pos (lt_of_lt_of_le (sq_pos_of_ne_zero hη) (single_le_sum (f := fun o' => ((tfF c).net.scaleLr η).vownMean T
    (fun _ : Fin 1 => Vec.rd o') (fun _ => RE.row (φ (.z p))) t ^ 2) (fun o' _ => sq_nonneg _) (mem_univ o)))
    (Nat.cast_pos.2 (Fin.pos o))

/-! ### The gains -/

/-- The normalised stream row of a gain's gradient. -/
abbrev nrmRE (c : Cfg) (ms x : FTag c.L c.H c.S c.O) : GRE c :=
  .scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => FNet.fw (tfZ c) ms) (.row (FNet.fw (tfZ c) x))

/-- **A gain whose step-0 gradient Σ_p L_p R_p is not a.e. zero at zero lr** has, at some position p, a positive
    limit own update for all small η > 0 (`exists_sq_pos_diag`, `AdamNet/VecPos.lean`). -/
lemma exists_eventually_gain_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (v : Vec c.L c.d c.O)
    {Lr Rr : Fin c.S → GRE c}
    (hs : ∀ f : GRE c → GRE c → ℝ, ∑ i, f (((tfZ c).net.vgrad v).l i) (((tfZ c).net.vgrad v).r i) = ∑ p, f (Lr p) (Rr
      p))
    (hLr : ∀ p, (Lr p).Reg (tfZ c).net.Bdd) (hRr : ∀ p, (Rr p).Reg (tfZ c).net.Bdd)
    (hG : ¬ ∀ᵐ ξ ∂(stdPi ((tfZ c).net.K T)), ∑ q, row0 c T (Lr q) ξ * row0 c T (Rr q) ξ = 0) :
    ∃ p, ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ((tfF c).net.scaleLr η).vownStar T (fun _ : Fin 1 => v) (fun _ => Rr p) t := by
  have hr0 := tfZ_netReg hw.reg
  have hO := Net.outerPL_star T hr0.pw
  have hL : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) => row0 c T (Lr q) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0 hLr
  have hR : L2Vec (stdPi ((tfZ c).net.K T)) fun ξ (q : Fin c.S) => row0 c T (Rr q) ξ :=
    Net.l2Vec_rows (T := T) hr0 hO 0 hRr
  have hreg := tfF_netReg hw.reg
  obtain ⟨p, hp⟩ := exists_sq_pos_diag (D := 1) (R := fun _ ξ q => row0 c T (Rr q) ξ)
    (L := fun ξ q => row0 c T (Lr q) ξ) (Net.stepReg_acfg hreg hw.β₁ (hreg.veps v)) hL.meas (fun _ => hR)
    (w := -c.lr (Vec.group c v)) (neg_ne_zero.2 (hw.lr _).ne') ⟨0, hG⟩
  refine ⟨p, eventually_vown_pos hw ht (fun _ : Fin 1 => v) (fun _ => Rr p) (fun _ => hRr p) ?_⟩
  refine lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ => congrArg (· ^ 2)
    (sum_congr rfl fun d _ => ?_)))
  rw [show (tfZ c).net.vOuterR ((tfZ c).net.uStar T ((tfZ c).net.Ostar T) ξ)
      ((tfZ c).net.zStar T ((tfZ c).net.Ostar T) ξ) v 0 = ∑ q, row0 c T (Lr q) ξ * row0 c T (Rr q) ξ from
    hs (fun L R => row0 c T L ξ * row0 c T R ξ)]
  rfl

/-- The coordinate of the zero-lr Gaussian row holding the init of readout row o. -/
abbrev rdIdx (c : Cfg) (T : ℕ) (o : Fin c.O) : Fin ((tfZ c).net.K T) :=
  ⟨(tfZ c).net.vslot (.rd o), Net.vslot_lt_K T _⟩

/-- **The final gain's step-0 gradient G = Σ_p dz_p ẑ_p is not a.e. zero** (some ℓ_p'(f_p)_o ≠ 0): with
    dz_p = Σ_o ℓ_po ξ_(R_o) and ẑ_p independent of every ξ_(R_o), G moves linearly with ξ_(R_o) with slope
    Σ_p ℓ_po ẑ_p, whose second moment is positive by Gram(x_L) ⪰ I. -/
lemma gF_not_ae_zero (T : ℕ) (hw : Witness c) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfZ c).net.K T)), ∑ q : Fin c.S, row0 c T (.row (.inl (.ad (.z q)))) ξ *
      row0 c T (.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx (Fin.last c.L) q))
        (.row (φ (.x (Fin.last c.L) q)))) ξ = 0 := by
  obtain ⟨o, p₀, hℓ0, -⟩ := hw.top T
  have hjinj : ∀ o', rdIdx c T o' = rdIdx c T o ↔ o' = o := fun o' => by
    simp only [Fin.mk.injEq]
    exact ⟨fun h => Vec.rd.inj ((Fintype.equivFin _).injective (Fin.ext h)), fun h => by rw [h]⟩
  refine sum_not_ae_zero T hw.reg (fl := fun q => .row (.inl (.ad (.z q))))
    (fr := fun q => .scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx (Fin.last c.L) q))
      (.row (φ (.x (Fin.last c.L) q)))) (fun _ => trivial) (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩) (rdIdx c T o)
    (w := fun q => c.dl q (fun j => ms0 c T (φ (.f q j))) o) (fun q ζ x => ?_)
    (fun q ζ x => row0_update_rd T o (by simp [RE.Reads, GBack]) (by simp [RE.ReadsV]) ζ x) ?_
  · have e : ∀ o', xiV c T (.rd o') (Function.update ζ (rdIdx c T o) x) =
        xiV c T (.rd o') ζ + if o' = o then x - ζ (rdIdx c T o) else 0 := fun o' => by
      by_cases ho : o' = o
      · subst ho
        simp
      · simp [Function.update_of_ne (fun h => ho ((hjinj o').1 h)), ho]
    rw [row0_ad_z, row0_ad_z]
    simp_rw [ms0_ad_f T hw.reg, e, mul_add, sum_add_distrib, mul_ite, mul_zero, sum_ite_eq' univ o]
    simp
  · refine (pos_of_gram T (fun w => gram_x T hw.reg hw.tokens (Fin.last c.L) w)
      (fun q => sN_pos hw.reg.εN (ms0 c T (φ (.msx (Fin.last c.L) q)))) p₀ (w := fun q => c.dl q
        (fun j => ms0 c T (φ (.f q j))) o) hℓ0).trans_eq (integral_congr_ae (Eventually.of_forall fun ζ =>
      congrArg (· ^ 2) (sum_congr rfl fun q _ => ?_)))
    rw [row0_nrm T (ms := .msx (Fin.last c.L) q) rfl]

lemma eventually_gainF_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t .gainF q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht .gF (Lr := fun q => .row (.inl (.ad (.z q)))) (Rr := fun q =>
    nrmRE c (.msx (Fin.last c.L) q) (.x (Fin.last c.L) q))
    sum_gv_gF (fun _ => trivial)
    (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩) (gF_not_ae_zero T hw)
  filter_upwards [hp] with η hη
  exact lt_of_lt_of_le hη (single_le_sum (fun q _ => ownLimOf_nonneg _ T t .gainF q) (mem_univ p))

lemma eventually_gainA_pos (hw : Witness c) (hH : 0 < c.H) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.gainA l) q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht (.gA l) (Lr := fun q => .row (.inl (.ad (.a l q)))) (Rr := fun q
    => nrmRE c (.msx l.castSucc q) (.x l.castSucc q))
    (sum_gv_gA · l) (fun _ => trivial)
    (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩) (fun h => (witness_initPos_bwd T hw).2.2.1 hH l
      (h.mono fun ξ hξ => (sum_gv_gA (fun L R => row0 c T L ξ * row0 c T R ξ) l).trans hξ))
  filter_upwards [hp] with η hη
  exact lt_of_lt_of_le hη (single_le_sum (fun q _ => ownLimOf_nonneg _ T t (.gainA l) q) (mem_univ p))

lemma eventually_gainM_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.gainM l) q := by
  obtain ⟨p, hp⟩ := exists_eventually_gain_pos hw ht (.gM l) (Lr := fun q => .row (.inl (.ad (.b l q)))) (Rr := fun q
    => nrmRE c (.msy l q) (.y l q))
    (sum_gv_gM · l) (fun _ => trivial)
    (fun _ => ⟨pl_sN hw.reg.εN, trivial⟩) (fun h => (witness_initPos_bwd T hw).2.2.2 l
      (h.mono fun ξ hξ => (sum_gv_gM (fun L R => row0 c T L ξ * row0 c T R ξ) l).trans hξ))
  filter_upwards [hp] with η hη
  exact lt_of_lt_of_le hη (single_le_sum (fun q _ => ownLimOf_nonneg _ T t (.gainM l) q) (mem_univ p))

end TensorEngine.Programs.Transformer
