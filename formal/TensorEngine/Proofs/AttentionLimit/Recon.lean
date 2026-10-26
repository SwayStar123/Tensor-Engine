/- Gram-Schmidt identities of the limit row map of a linear-coefficient program (any `Numbering`, any `Regular`,
   `WellOrdered` spec), with zero pivots allowed (`Programs.gs_bilin0` in L² of the Gaussian row):
   * the input of a use that is used again later is its Cholesky combination of the directions of its class, at every
     Gaussian row (`inp_recon`; a zero pivot leaves a residual of zero mean square, which is continuous, hence 0);
   * the limit Gram of two inputs of one class is the Cholesky product (`gam_chol`, `gam_chol_diag`), so the Gaussian
     parts `gauss a` of a class have the Gram of their inputs (`lin_gauss`);
   * a G-var is its Gaussian part plus, for Ż coefficients along Cholesky rows of earlier opposite uses, the inputs of
     those uses (`Z_gauss`): Yang's W Wᵀ x / n ≈ x without knowing the Cholesky factor;
   * linear forms evaluated on the G-vars (`ins`) and their covariances with a coordinate (`cov`, `cxA_cov`);
   * a use with a zero input has a zero G-var and no direction (`Z_zero`). -/
import TensorEngine.Proofs.AttentionLimit.Chol
import TensorEngine.Proofs.Programs.Degenerate.GS

set_option linter.unusedSectionVars false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm

open Heads.Fz RE

variable {Tag : Type} [Fintype Tag] [DecidableEq Tag] {N : Numbering Tag} {W : ℕ} {sp : Spec Tag W}

local notation "Row" => Fin (nIns N) → ℝ

/-- The input of instruction s at the horizon stage. -/
abbrev XI (N : Numbering Tag) (sp : Spec Tag W) (s : ℕ) (ζ : Fin (nIns N) → ℝ) : ℝ :=
  GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) s (ZRow N sp ζ)

/-- The direction of instruction s at the horizon stage. -/
abbrev DI (N : Numbering Tag) (sp : Spec Tag W) (s : ℕ) (ζ : Fin (nIns N) → ℝ) : ℝ :=
  sg (GenX.stG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) ζ) 1 s

/-- The limit Cholesky factor of the horizon inputs. -/
abbrev LI (N : Numbering Tag) (sp : Spec Tag W) : ℕ → ℕ → ℝ :=
  cholRec (cls (pMat N sp) (pTr N sp))
    (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)))

variable (hR : Regular (N := N) sp)
include hR

lemma plx_XI (s : ℕ) : GenX.Plx fun ζ : Row => XI N sp s ζ := by
  obtain ⟨L, p, h⟩ := (GenX.locPL_inp_zGM (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (jointPL_phiF hR)
    (thF N sp (nIns N)) s).pl_at
  exact LocPL.of_pl h

lemma plx_DI (s : ℕ) : GenX.Plx fun ζ : Row => DI N sp s ζ := by
  obtain ⟨L, p, h⟩ := (locPL_sg (GenX.locPL_stGM (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp)
    (jointPL_phiF hR) (nIns N) (thF N sp (nIns N))) 1 s).pl_at
  exact LocPL.of_pl h

/-- **Gram-Schmidt at the horizon, zero pivots allowed**, for an instruction u of the program: (1) the input of u has
    covariance L_us with the direction of every earlier s of its class; (2) the input of u is the Cholesky combination
    of the directions of its class, at every Gaussian row, if u is used again later. -/
theorem gs_horizon {u : ℕ} (hu : u < nIns N) :
    (∀ s < u, cls (pMat N sp) (pTr N sp) s = cls (pMat N sp) (pTr N sp) u →
      ∫ ζ, XI N sp u ζ * DI N sp s ζ ∂(stdPi (nIns N)) = LI N sp u s) ∧
    (usedLater (pMat N sp) (nIns N) u → ∀ ζ, XI N sp u ζ
      = (∑ t : Fin u, if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) u then
          LI N sp u t * DI N sp t ζ else 0) + LI N sp u u * DI N sp u ζ) ∧
    LI N sp u u ^ 2 = GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) u u
      - ∑ t : Fin u, if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) u then LI N sp u t ^ 2 else 0 := by
  have hφ := jointPL_phiF hR
  set θ := thF N sp (nIns N) with hθ
  let X : ℕ → GenX.plSub (nIns N) := fun a => ⟨fun ζ => XI N sp a ζ, plx_XI hR a⟩
  let D : ℕ → GenX.plSub (nIns N) := fun s => ⟨fun ζ => DI N sp s ζ, plx_DI hR s⟩
  have hΓ : gramB (GenX.l2Form (nIns N)) X
      = GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) θ := rfl
  have hlam : ∀ s < nIns N, usedLater (pMat N sp) (nIns N) s →
      GenX.pg θ 3 s s = (LI N sp s s)⁻¹ := fun s hs hU => by
    rw [GenX.pg_star_lam _ _ _ _ _ hφ hs, if_pos hU, GenX.pg_star_chol _ _ _ _ hφ hs le_rfl]
  have hdir : ∀ s < nIns N, usedLater (pMat N sp) (nIns N) s → ∀ ζ, DI N sp s ζ = (LI N sp s s)⁻¹ *
      (XI N sp s ζ - ∑ t : Fin s, if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) s then
        LI N sp s t * DI N sp t ζ else 0) := fun s hs hU ζ => by
    dsimp only [DI, XI, LI]
    rw [GenX.sg_dir_rec _ _ _ _ hs θ ζ, hlam s hs hU]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs
    · rw [GenX.pg_star_chol _ _ _ _ hφ hs t.isLt.le]
    · rfl
  have hD : ∀ s < u, cls (pMat N sp) (pTr N sp) s = cls (pMat N sp) (pTr N sp) u →
      D s = (cholRec (cls (pMat N sp) (pTr N sp)) (gramB (GenX.l2Form (nIns N)) X) s s)⁻¹ •
        (X s - ∑ t : Fin s, if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) u then
          cholRec (cls (pMat N sp) (pTr N sp)) (gramB (GenX.l2Form (nIns N)) X) s t • D t else 0) := by
    intro s hs hc
    have hU : usedLater (pMat N sp) (nIns N) s :=
      ⟨u, Finset.mem_Ioo.2 ⟨hs, hu⟩, ((GenX.cls_eq_iff _ _).1 hc).1.symm⟩
    rw [hΓ]
    apply Subtype.ext
    funext ζ
    simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    rw [hdir s (hs.trans hu) hU ζ, ← hc]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> rfl
  have hsymm : ∀ f g, GenX.l2Form (nIns N) f g = GenX.l2Form (nIns N) g f := fun f g => by
    simp only [GenX.l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ GenX.l2Form (nIns N) f f := fun f => by
    rw [GenX.l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  obtain ⟨hA, -, hRes, hRes'⟩ := gs_bilin0 (GenX.l2Form (nIns N)) (cls (pMat N sp) (pTr N sp)) X hsymm hpos D hD
  rw [hΓ] at hA hRes hRes'
  refine ⟨fun s hs hc => hA s hs hc u le_rfl rfl hs, fun hU ζ => ?_, ?_⟩
  swap
  · have h1 := hRes u le_rfl rfl
    rw [hRes' u le_rfl rfl] at h1
    exact h1.symm
  by_cases h0 : LI N sp u u = 0
  · set res : GenX.plSub (nIns N) := X u - ∑ t : Fin u, if cls (pMat N sp) (pTr N sp) t
        = cls (pMat N sp) (pTr N sp) u then LI N sp u t • D t else 0 with hres
    have hint : ∫ ξ, (res : Row → ℝ) ξ * (res : Row → ℝ) ξ ∂(stdPi (nIns N)) = 0 := by
      rw [← GenX.l2Form_apply, hres, hRes u le_rfl rfl]
      simp only [LI] at h0
      rw [h0]
      ring
    have hres0 : ∀ ξ, (res : Row → ℝ) ξ = 0 := by
      obtain ⟨Lr, p, hpl⟩ := res.2.pl
      by_contra hne
      obtain ⟨y, hy⟩ := not_forall.1 hne
      have := GenX.isOpenPosMeasure_stdPi (nIns N)
      have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi (nIns N)) (x := y)
        (hpl.continuous.mul hpl.continuous) (GenX.integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _)
        (mul_ne_zero hy hy)
      simp only [Pi.mul_apply] at hp
      linarith
    have hval : (res : Row → ℝ) ζ = XI N sp u ζ - ∑ t : Fin u, if cls (pMat N sp) (pTr N sp) t
        = cls (pMat N sp) (pTr N sp) u then LI N sp u t * DI N sp t ζ else 0 := by
      simp only [hres, X, D, Submodule.coe_sub, Submodule.coe_sum, Pi.sub_apply, Finset.sum_apply]
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> rfl
    rw [h0, zero_mul, add_zero]
    linarith [hres0 ζ]
  · rw [hdir u hu hU ζ, mul_inv_cancel_left₀ h0, add_sub_cancel]

/-! ### At tag level -/

lemma LA_eq_LI (a b : Tag) (hb : N.idx b ≤ N.idx a) : LA N sp a b = LI N sp (N.idx a) (N.idx b) :=
  LA_chol hR (N.lt_card a) hb

/-- **The input of a use is the Cholesky combination of the directions of its class** (zero pivots allowed). -/
theorem inp_recon (hW : WellOrdered N sp) (b : Tag) (hc : sp.cst b (mstar N sp) = 0)
    (hu : usedLater (pMat N sp) (nIns N) (N.idx b)) (ζ : Row) :
    ∑ c, sp.inp b (mstar N sp) c * ZF N sp c ζ
      = ∑ v ∈ sameBefore N sp b, LA N sp b v * DA N sp v ζ + LA N sp b b * DA N sp b ζ := by
  have h := (gs_horizon hR (N.lt_card b)).2.1 hu ζ
  rw [show XI N sp (N.idx b) ζ = sp.cst b (mstar N sp) + ∑ c, sp.inp b (mstar N sp) c * ZF N sp c ζ from
    inpM_eq hW b ζ, hc, zero_add] at h
  rw [h, sameSum_eq N sp b (fun t => LI N sp (N.idx b) t * DI N sp t ζ), LA_eq_LI hR b b le_rfl]
  congr 1
  refine Finset.sum_congr rfl fun v hv => ?_
  rw [LA_eq_LI hR b v (Finset.mem_filter.1 hv).2.1.le]

/-- A later use of the same class makes b used later. -/
lemma usedLater_same {a b : Tag} (hb : b ∈ sameBefore N sp a) : usedLater (pMat N sp) (nIns N) (N.idx b) := by
  have hb' := (Finset.mem_filter.1 hb).2
  exact ⟨N.idx a, Finset.mem_Ioo.2 ⟨hb'.1, N.lt_card a⟩, ((GenX.cls_eq_iff _ _).1 hb'.2).1.symm⟩

/-- A later use of the opposite class makes b used later. -/
lemma usedLater_opp {a b : Tag} (hb : b ∈ oppBefore N sp a) : usedLater (pMat N sp) (nIns N) (N.idx b) := by
  have hb' := (Finset.mem_filter.1 hb).2
  exact ⟨N.idx a, Finset.mem_Ioo.2 ⟨hb'.1, N.lt_card a⟩, ((GenX.cls_eq_opp_iff _ _).1 hb'.2).1.symm⟩

/-- **The limit Gram of two inputs of one class is the Cholesky product** (zero pivots allowed). -/
theorem gam_chol (a b : Tag) (hb : b ∈ sameBefore N sp a) :
    GamA N sp a b = ∑ v ∈ sameBefore N sp b, LA N sp a v * LA N sp b v + LA N sp a b * LA N sp b b := by
  have hb' := (Finset.mem_filter.1 hb).2
  have hcov := (gs_horizon hR (N.lt_card a)).1
  have hrec := (gs_horizon hR (N.lt_card b)).2.1 (usedLater_same hR hb)
  have hint : ∀ t, Integrable (fun ζ => XI N sp (N.idx a) ζ * DI N sp t ζ) (stdPi (nIns N)) := fun t =>
    GenX.integrable_mul_plx (plx_XI hR _) (plx_DI hR t)
  have h1 : GamA N sp a b = ∫ ζ, XI N sp (N.idx a) ζ * XI N sp (N.idx b) ζ ∂(stdPi (nIns N)) := rfl
  have h2 : ∀ ζ, XI N sp (N.idx a) ζ * XI N sp (N.idx b) ζ
      = (∑ t : Fin (N.idx b), if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx b) then
          LI N sp (N.idx b) t * (XI N sp (N.idx a) ζ * DI N sp t ζ) else 0)
        + LI N sp (N.idx b) (N.idx b) * (XI N sp (N.idx a) ζ * DI N sp (N.idx b) ζ) := fun ζ => by
    rw [hrec ζ, mul_add, Finset.mul_sum]
    congr 1
    · refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> ring
    · ring
  rw [h1]
  simp_rw [h2]
  rw [integral_add (integrable_finsetSum _ fun t _ => by
      split_ifs
      · exact (hint t).const_mul _
      · exact integrable_zero _ _ _) ((hint _).const_mul _),
    integral_finsetSum _ fun t _ => by
      split_ifs
      · exact (hint t).const_mul _
      · exact integrable_zero _ _ _, integral_const_mul,
    hcov (N.idx b) hb'.1 hb'.2]
  have h3 : ∀ t : Fin (N.idx b), (∫ ζ, (if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx b) then
        LI N sp (N.idx b) t * (XI N sp (N.idx a) ζ * DI N sp t ζ) else 0) ∂(stdPi (nIns N)))
      = if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx b) then
        LI N sp (N.idx a) t * LI N sp (N.idx b) t else 0 := fun t => by
    split_ifs with hc
    · rw [integral_const_mul, hcov t (t.isLt.trans hb'.1) (hc.trans hb'.2), mul_comm]
    · simp
  simp_rw [h3]
  rw [sameSum_eq N sp b (fun t => LI N sp (N.idx a) t * LI N sp (N.idx b) t), LA_eq_LI hR a b hb'.1.le,
    LA_eq_LI hR b b le_rfl, mul_comm (LI N sp (N.idx b) (N.idx b))]
  congr 1
  refine Finset.sum_congr rfl fun v hv => ?_
  have hv' := (Finset.mem_filter.1 hv).2
  rw [LA_eq_LI hR a v (hv'.1.trans hb'.1).le, LA_eq_LI hR b v hv'.1.le]

omit hR in
lemma gam_comm (a b : Tag) : GamA N sp a b = GamA N sp b a := by
  unfold GamA GenX.gramG
  congr 1
  funext ζ
  exact mul_comm _ _

/-- The diagonal Cholesky identity. -/
theorem gam_chol_diag (a : Tag) :
    GamA N sp a a = ∑ v ∈ sameBefore N sp a, LA N sp a v ^ 2 + LA N sp a a ^ 2 := by
  have h := (gs_horizon hR (N.lt_card a)).2.2
  rw [sameSum_eq N sp a (fun t => LI N sp (N.idx a) t ^ 2)] at h
  rw [LA_eq_LI hR a a le_rfl, h]
  have : ∑ v ∈ sameBefore N sp a, LA N sp a v ^ 2 = ∑ v ∈ sameBefore N sp a, LI N sp (N.idx a) (N.idx v) ^ 2 :=
    Finset.sum_congr rfl fun v hv => by rw [LA_eq_LI hR a v (Finset.mem_filter.1 hv).2.1.le]
  rw [this]
  ring

/-! ### Gaussian parts and Ż terms as linear forms -/

/-- The Gaussian part of the G-var of a: its Cholesky row on the coordinates of its class. -/
def gauss (N : Numbering Tag) (sp : Spec Tag W) (a : Tag) : Tag → ℝ :=
  ∑ v ∈ sameBefore N sp a, LA N sp a v • bs v + LA N sp a a • bs a

omit hR in
lemma gauss_apply (a c : Tag) :
    gauss N sp a c = (if c ∈ sameBefore N sp a then LA N sp a c else 0) + if c = a then LA N sp a a else 0 := by
  simp only [gauss, Pi.add_apply, sum_bs_apply, Pi.smul_apply, bs_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]

omit hR in
lemma not_mem_sameBefore_self (a : Tag) : a ∉ sameBefore N sp a := by
  simp [sameBefore]

omit hR in
/-- A sum against the Gaussian part of b over a set containing b and its earlier class members. -/
lemma sum_gauss (b : Tag) (s : Finset Tag) (hs : ∀ v, v ∈ sameBefore N sp b ∨ v = b → v ∈ s) (f : Tag → ℝ) :
    ∑ u ∈ s, gauss N sp b u * f u = ∑ v ∈ sameBefore N sp b, LA N sp b v * f v + LA N sp b b * f b := by
  simp only [gauss_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul]
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  congr 1
  · refine Finset.sum_congr ?_ fun v _ => rfl
    ext v
    simp only [Finset.mem_filter]
    exact ⟨fun h => h.2, fun h => ⟨hs v (Or.inl h), h⟩⟩
  · rw [Finset.filter_eq' s b, if_pos (hs b (Or.inr rfl)), Finset.sum_singleton]

/-- **The Gaussian parts of a class have the Gram of their inputs.** -/
theorem lin_gauss (a b : Tag) (hb : b ∈ sameBefore N sp a) : lin (gauss N sp a) (gauss N sp b) = GamA N sp a b := by
  rw [lin, sum_gauss b Finset.univ (fun _ _ => Finset.mem_univ _), gam_chol hR a b hb]
  congr 1
  · refine Finset.sum_congr rfl fun v hv => ?_
    have hva := sameBefore_trans hv hb
    rw [gauss_apply, if_pos hva, if_neg (by rintro rfl; exact not_mem_sameBefore_self _ hva), add_zero, mul_comm]
  · rw [gauss_apply, if_pos hb, if_neg (by rintro rfl; exact not_mem_sameBefore_self _ hb), add_zero, mul_comm]

theorem lin_gauss_self (a : Tag) : lin (gauss N sp a) (gauss N sp a) = GamA N sp a a := by
  rw [lin, sum_gauss a Finset.univ (fun _ _ => Finset.mem_univ _), gam_chol_diag hR a]
  congr 1
  · refine Finset.sum_congr rfl fun v hv => ?_
    rw [gauss_apply, if_pos hv, if_neg (by rintro rfl; exact not_mem_sameBefore_self _ hv), add_zero, sq]
  · rw [gauss_apply, if_neg (not_mem_sameBefore_self a), if_pos rfl, zero_add, sq]

/-- A G-var with no Ż coefficients is its Gaussian part. -/
theorem Z_gauss0 (hW : WellOrdered N sp) (a : Tag) (hcx : ∀ u ∈ oppBefore N sp a, cxA N sp a u = 0) (ζ : Row) :
    ZF N sp a ζ = ev N (gauss N sp a) ζ := by
  rw [ZA_decomp hR a ζ, ev, gauss, lin_add, lin_sum, lin_smul, lin_bs,
    Finset.sum_eq_zero (s := oppBefore N sp a) fun u hu => by rw [hcx u hu, zero_mul], add_zero]
  congr 1
  exact Finset.sum_congr rfl fun v _ => by rw [lin_smul, lin_bs]

/-! ### Linear forms in the G-vars: evaluation and covariances -/

omit hR in
/-- A linear form evaluated on the G-var row. -/
def ins (N : Numbering Tag) (sp : Spec Tag W) (v : Tag → ℝ) (ζ : Fin (nIns N) → ℝ) : ℝ := ∑ c, v c * ZF N sp c ζ

/-- The covariance of the coordinate of u with a linear form in the G-vars. -/
def cov (N : Numbering Tag) (sp : Spec Tag W) (v : Tag → ℝ) (u : Tag) : ℝ :=
  ∑ c, v c * ∫ ζ, Xc (N := N) u ζ * ZF N sp c ζ ∂(stdPi (nIns N))

omit hR in
lemma ins_bs (a : Tag) (ζ : Row) : ins N sp (bs a) ζ = ZF N sp a ζ := by simp [ins, bs, Pi.single_apply]
omit hR in
lemma ins_add (v v' : Tag → ℝ) (ζ : Row) : ins N sp (v + v') ζ = ins N sp v ζ + ins N sp v' ζ := by
  simp [ins, add_mul, Finset.sum_add_distrib]
omit hR in
lemma ins_sub (v v' : Tag → ℝ) (ζ : Row) : ins N sp (v - v') ζ = ins N sp v ζ - ins N sp v' ζ := by
  simp [ins, sub_mul, Finset.sum_sub_distrib]
omit hR in
lemma ins_smul (r : ℝ) (v : Tag → ℝ) (ζ : Row) : ins N sp (r • v) ζ = r * ins N sp v ζ := by
  simp [ins, Finset.mul_sum, mul_assoc]
omit hR in
lemma ins_sum {ι : Type*} (s : Finset ι) (v : ι → Tag → ℝ) (ζ : Row) :
    ins N sp (∑ i ∈ s, v i) ζ = ∑ i ∈ s, ins N sp (v i) ζ := by
  simp only [ins, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm
omit hR in
lemma ins_zero (ζ : Row) : ins N sp 0 ζ = 0 := by simp [ins]

omit hR in
lemma cov_bs (a u : Tag) : cov N sp (bs a) u = ∫ ζ, Xc (N := N) u ζ * ZF N sp a ζ ∂(stdPi (nIns N)) := by
  simp [cov, bs, Pi.single_apply]
omit hR in
lemma cov_add (v v' : Tag → ℝ) (u : Tag) : cov N sp (v + v') u = cov N sp v u + cov N sp v' u := by
  simp [cov, add_mul, Finset.sum_add_distrib]
omit hR in
lemma cov_sub (v v' : Tag → ℝ) (u : Tag) : cov N sp (v - v') u = cov N sp v u - cov N sp v' u := by
  simp [cov, sub_mul, Finset.sum_sub_distrib]
omit hR in
lemma cov_smul (r : ℝ) (v : Tag → ℝ) (u : Tag) : cov N sp (r • v) u = r * cov N sp v u := by
  simp [cov, Finset.mul_sum, mul_assoc]
omit hR in
lemma cov_sum {ι : Type*} (s : Finset ι) (v : ι → Tag → ℝ) (u : Tag) :
    cov N sp (∑ i ∈ s, v i) u = ∑ i ∈ s, cov N sp (v i) u := by
  simp only [cov, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm
omit hR in
lemma cov_zero (u : Tag) : cov N sp 0 u = 0 := by simp [cov]

/-- The covariance of a coordinate with a G-var that is a linear form is its coefficient. -/
lemma cov_ev (hW : WellOrdered N sp) {a : Tag} {α : Tag → ℝ} (ha : ∀ ζ, ZF N sp a ζ = ev N α ζ) (u : Tag) :
    cov N sp (bs a) u = α u := by
  rw [cov_bs, Ct_ev hR hW ha]

/-- The Ż coefficient is the covariance with the input form. -/
lemma cxA_cov (hW : WellOrdered N sp) (a u : Tag) (hc : sp.cst a (mstar N sp) = 0) :
    cxA N sp a u = cov N sp (sp.inp a (mstar N sp)) u := cxA_eq hR hW a u hc

omit hR in
lemma ev_add (α β : Tag → ℝ) (ζ : Row) : ev N (α + β) ζ = ev N α ζ + ev N β ζ := lin_add _ _ _
omit hR in
lemma ev_sub (α β : Tag → ℝ) (ζ : Row) : ev N (α - β) ζ = ev N α ζ - ev N β ζ := lin_sub _ _ _
omit hR in
lemma ev_smul (r : ℝ) (α : Tag → ℝ) (ζ : Row) : ev N (r • α) ζ = r * ev N α ζ := lin_smul _ _ _
omit hR in
lemma ev_sum {ι : Type*} (s : Finset ι) (α : ι → Tag → ℝ) (ζ : Row) :
    ev N (∑ i ∈ s, α i) ζ = ∑ i ∈ s, ev N (α i) ζ := lin_sum _ _ _

/-- **Gaussian parts of one class have the Gram of their inputs**, in any order. -/
theorem lin_gauss_cls_eq (a b : Tag) (h : cls (pMat N sp) (pTr N sp) (N.idx a) = cls (pMat N sp) (pTr N sp) (N.idx b)) :
    lin (gauss N sp a) (gauss N sp b) = GamA N sp a b := by
  rcases lt_trichotomy (N.idx b) (N.idx a) with hba | hab | hab
  · exact lin_gauss hR a b (Finset.mem_filter.2 ⟨Finset.mem_univ _, hba, h.symm⟩)
  · rw [N.inj hab]
    exact lin_gauss_self hR a
  · rw [lin_comm, lin_gauss hR b a (Finset.mem_filter.2 ⟨Finset.mem_univ _, hab, h⟩), gam_comm]

omit hR in
/-- The Gaussian part of a lives on the coordinates of its class. -/
lemma gauss_cls (a c : Tag) (h : cls (pMat N sp) (pTr N sp) (N.idx c) ≠ cls (pMat N sp) (pTr N sp) (N.idx a)) :
    gauss N sp a c = 0 := by
  rw [gauss_apply, if_neg (fun hc => h (Finset.mem_filter.1 hc).2.2), if_neg (by rintro rfl; exact h rfl), add_zero]

omit hR in
/-- Gaussian parts of two classes are orthogonal. -/
lemma lin_gauss_cls (a b : Tag) (h : cls (pMat N sp) (pTr N sp) (N.idx a) ≠ cls (pMat N sp) (pTr N sp) (N.idx b)) :
    lin (gauss N sp a) (gauss N sp b) = 0 := by
  refine Finset.sum_eq_zero fun c _ => ?_
  by_cases hc : cls (pMat N sp) (pTr N sp) (N.idx c) = cls (pMat N sp) (pTr N sp) (N.idx b)
  · rw [gauss_cls a c (hc.trans_ne h.symm), mul_zero]
  · rw [gauss_cls b c hc, zero_mul]

/-- **A G-var is its Gaussian part plus Ż terms that are inputs of the opposite class** (Yang's W Wᵀ x / n ≈ x):
    if the coefficients of a on its opposite class are Σ_j w_j times the Gaussian parts of earlier opposite uses b_j,
    the Ż term of a is Σ_j w_j times the inputs of the b_j. -/
theorem Z_gauss (hW : WellOrdered N sp) (a : Tag) {ι : Type*} (J : Finset ι) (b : ι → Tag) (w : ι → ℝ)
    (hb : ∀ j ∈ J, b j ∈ oppBefore N sp a) (hc : ∀ j ∈ J, sp.cst (b j) (mstar N sp) = 0)
    (hcx : ∀ u ∈ oppBefore N sp a, cxA N sp a u = ∑ j ∈ J, w j * gauss N sp (b j) u) (ζ : Row) :
    ZF N sp a ζ = ev N (gauss N sp a) ζ + ∑ j ∈ J, w j * ins N sp (sp.inp (b j) (mstar N sp)) ζ := by
  have hsub : ∀ j ∈ J, ∀ v, v ∈ sameBefore N sp (b j) ∨ v = b j → v ∈ oppBefore N sp a := by
    intro j hj v hv
    have hb' := (Finset.mem_filter.1 (hb j hj)).2
    rcases hv with hv | rfl
    · have hv' := (Finset.mem_filter.1 hv).2
      exact Finset.mem_filter.2 ⟨Finset.mem_univ _, hv'.1.trans hb'.1, hv'.2.trans hb'.2⟩
    · exact hb j hj
  rw [ZA_decomp hR a ζ, ev, gauss, lin_add, lin_sum, lin_smul, lin_bs]
  congr 1
  · congr 1
    exact Finset.sum_congr rfl fun v _ => by rw [lin_smul, lin_bs]
  · rw [Finset.sum_congr rfl fun u hu => by rw [hcx u hu, Finset.sum_mul], Finset.sum_comm]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [ins, inp_recon hR hW (b j) (hc j hj) (usedLater_opp hR (hb j hj)) ζ]
    have h := sum_gauss (b j) _ (hsub j hj) (fun u => DA N sp u ζ)
    rw [Finset.sum_congr rfl fun u _ => mul_assoc (w j) (gauss N sp (b j) u) (DA N sp u ζ), ← Finset.mul_sum, h]

/-- **A use with a zero input has a zero G-var and no direction.** -/
theorem Z_zero (hW : WellOrdered N sp) (a : Tag) (hc : sp.cst a (mstar N sp) = 0)
    (hi : sp.inp a (mstar N sp) = 0) (ζ : Row) : ZF N sp a ζ = 0 ∧ DA N sp a ζ = 0 := by
  have hX : ∀ ζ, XI N sp (N.idx a) ζ = 0 := fun ζ => by
    rw [show XI N sp (N.idx a) ζ = sp.cst a (mstar N sp) + ∑ c, sp.inp a (mstar N sp) c * ZF N sp c ζ from
      inpM_eq hW a ζ, hc, hi]
    simp
  have hG : ∀ v, GamA N sp a v = 0 := fun v => by
    show ∫ ζ, XI N sp (N.idx a) ζ * XI N sp (N.idx v) ζ ∂(stdPi (nIns N)) = 0
    simp [hX]
  have hL : ∀ k, ∀ v ∈ sameBefore N sp a, N.idx v = k → LA N sp a v = 0 := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
    intro v hv hk
    rw [LA_off hR a v hv, hG, Finset.sum_eq_zero fun c hc' => by
      rw [ih (N.idx c) (hk ▸ (Finset.mem_filter.1 hc').2.1) c (sameBefore_trans hc' hv) rfl, mul_zero]]
    simp
  have hLaa : LA N sp a a = 0 := by
    rw [LA_diag hR a, hG, Finset.sum_eq_zero fun v hv => by rw [hL _ v hv rfl]; ring]
    simp
  have hcx : ∀ u, cxA N sp a u = 0 := fun u => by
    rw [cxA_eq hR hW a u hc, hi]
    simp
  refine ⟨?_, DA_zero hR hW a hLaa ζ⟩
  rw [ZA_decomp hR a ζ, Finset.sum_eq_zero fun v hv => by rw [hL _ v hv rfl, zero_mul], hLaa,
    Finset.sum_eq_zero fun u _ => by rw [hcx u, zero_mul]]
  ring

end TensorEngine.Programs.AttnNet.Gm

end
