/- The limit moments of a linear-coefficient program from the limit row map (no finite-width argument).

   For a program with `Regular`, `WellOrdered` spec the row map of the FROZEN program (inputs read at the limit moments)
   at the horizon stage K = |Tag| gives every G-var as a function `ZF a` of ξ ~ N(0, I_K), and
   * the input of a tag is its constant part plus its linear form evaluated on the `ZF` (`inpM_eq`);
   * the limit moment of a tag is the bilinear form of its two forms against the Gram table `Gt a b = E[ZF a ZF b]`
     (`mstar_eq_bil`), so the moments of the program are Gram computations of the row map. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionHeads.FrozenEval
import TensorEngine.Proofs.Programs.General.X.MCalc

set_option linter.deprecated false
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet.RE

open GenX Heads.Fz
open AttnNet (Spec WellOrdered Regular Numbering lev mt nIns pMat pTr pPhi pPsi pPhi_at pPsi_at msStab_phi
  avgStab_psi jointPL_psi)

variable {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W)

/-- The limit parameters of the frozen program at stage u (horizon |Tag|). -/
abbrev thF (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (pPsi N sp) (nIns N) u

/-- The G-var of tag a at the horizon stage, as a function of ξ ~ N(0, I_K). -/
def ZF (a : Tag) (ζ : Fin (nIns N) → ℝ) : ℝ :=
  GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) ζ ⟨N.idx a, N.lt_card a⟩

/-- The limit Gram table of the G-vars. -/
def Gt (a b : Tag) : ℝ := ∫ ζ, ZF N sp a ζ * ZF N sp b ζ ∂(stdPi (nIns N))

/-- The bilinear form of two linear forms against the Gram table. -/
def bil (c c' : Tag → ℝ) : ℝ := ∑ a, ∑ b, c a * c' b * Gt N sp a b

variable {N sp}

lemma jointPL_phiF (hR : Regular (N := N) sp) : JointPL (phiF N sp) :=
  jointPL_phiFrozen (pMat N sp) (pTr N sp) (fun _ => 1) (fun k _ => msStab_phi sp hR.cst hR.inp _)

section Eval

variable (hW : WellOrdered N sp)
include hW

/-- The input of tag a at the horizon stage: its constant part plus its linear form on the G-vars. -/
lemma inpM_eq (a : Tag) (ζ : Fin (nIns N) → ℝ) :
    GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx a)
        (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) ζ)
      = sp.cst a (mstar N sp) + ∑ b, sp.inp a (mstar N sp) b * ZF N sp b ζ := by
  unfold GenX.inpM
  rw [dif_pos (N.lt_card a).le]
  show (1 : ℝ) * _ = _
  rw [one_mul, phiF_at hW a]
  congr 1
  unfold lev
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases hb : N.rk b < N.rk a
  · congr 1
    have h1 := N.mono b a hb
    simp only [eg, dif_pos h1]
    rfl
  · rw [hW.inp_supp a _ b (not_lt.1 hb), zero_mul, zero_mul]

end Eval


section Mom

variable (hR : Regular (N := N) sp) (hW : WellOrdered N sp)
include hR hW

omit [Fintype Tag] hR hW in
lemma continuous_eg {k : ℕ} (j : ℕ) : Continuous fun u : Fin k → ℝ => eg u j := by
  unfold eg
  by_cases h : j < k
  · simp only [dif_pos h]
    exact continuous_apply _
  · simp only [dif_neg h]
    exact continuous_const

lemma plx_ZF (a : Tag) : Plx fun ζ => ZF N sp a ζ := by
  have hφ := jointPL_phiF hR
  obtain ⟨L, p, h⟩ := (GenX.locPL_stGM (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) hφ (nIns N) (thF N sp (nIns N))
    ⟨N.idx a, N.lt_card a⟩ 0).pl_at
  exact LocPL.of_pl h

lemma integrable_ZZ (a b : Tag) :
    Integrable (fun ζ => ZF N sp a ζ * ZF N sp b ζ) (stdPi (nIns N)) :=
  integrable_mul_plx (plx_ZF hR hW a) (plx_ZF hR hW b)

omit hW in
/-- The linear form c evaluated on the G-var row of a stage-b0 row map is the form on the horizon stage. -/
lemma lev_stage (a : Tag) (c : Tag → ℝ) (hc : ∀ b, N.rk a ≤ N.rk b → c b = 0) (ζ : Fin (nIns N) → ℝ) :
    lev N c (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a) (thF N sp (N.idx a))
        (GenX.restrRow (N.lt_card a).le ζ))
      = ∑ b, c b * ZF N sp b ζ := by
  unfold lev
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases hb : N.rk b < N.rk a
  · congr 1
    have h1 := N.mono b a hb
    simp only [eg, dif_pos h1]
    exact (GenX.zG_stage (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (pPsi N sp) (K := nIns N)
      (N.lt_card a).le ζ ⟨N.idx b, h1⟩).symm
  · rw [hc b (not_lt.1 hb), zero_mul, zero_mul]

/-- The limit moment of tag a as a Gaussian integral over the horizon stage. -/
lemma mstar_eq_int (a : Tag) :
    mstar N sp a = ∫ ζ, (∑ b, sp.pa a (mstar N sp) b * ZF N sp b ζ)
        * (∑ b, sp.pb a (mstar N sp) b * ZF N sp b ζ) ∂(stdPi (nIns N)) := by
  have hφ := jointPL_phiF hR
  have hb0 : N.idx a < nIns N := N.lt_card a
  show GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a) = _
  unfold GenX.momStar
  have h4 : ∀ c < N.idx a, GenX.pg (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp)
      (nIns N) (N.idx a)) 4 c c
      = GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c :=
    fun c hc => GenX.pg_star4_eq (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) hc
  have hT : thF N sp (N.idx a) = GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp)
      (nIns N) (N.idx a) :=
    GenX.thetaStar_frozen (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (N.idx a) hb0.le
  have hZ : GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (N.idx a)
        (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a))
      = GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a)
        (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) :=
    (GenX.zG_frozen (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) hb0.le _ h4).symm
  have hm : (fun c : Fin (N.idx a) => GenX.pg (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp)
        (pPsi N sp) (nIns N) (N.idx a)) 4 c c)
      = fun c : Fin (N.idx a) => GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp)
        (nIns N) c := funext fun c => h4 c c.isLt
  have hpa : sp.pa a (mt N fun c' : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c')
      = sp.pa a (mstar N sp) :=
    funext fun c => hW.pa_dep a _ _ (fun b hb => mt_star_eq N sp a b hb) c
  have hpb : sp.pb a (mt N fun c' : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c')
      = sp.pb a (mstar N sp) :=
    funext fun c => hW.pb_dep a _ _ (fun b hb => mt_star_eq N sp a b hb) c
  have hfun : ∀ ξ : Fin (N.idx a) → ℝ,
      pPsi N sp (N.idx a) (fun c : Fin (N.idx a) => GenX.pg (GenX.thetaStarG (pMat N sp) (pTr N sp)
          (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) 4 c c)
        (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (N.idx a)
          (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) ξ)
      = lev N (sp.pa a (mstar N sp)) (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a)
          (thF N sp (N.idx a)) ξ)
        * lev N (sp.pb a (mstar N sp)) (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a)
          (thF N sp (N.idx a)) ξ) := by
    intro ξ
    rw [hm, pPsi_at, hpa, hpb, hZ, hT]
  simp_rw [hfun]
  have hcont : Continuous fun ξ : Fin (N.idx a) → ℝ =>
      lev N (sp.pa a (mstar N sp)) (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a)
          (thF N sp (N.idx a)) ξ)
        * lev N (sp.pb a (mstar N sp)) (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a)
          (thF N sp (N.idx a)) ξ) := by
    have hz := GenX.continuous_zGM (pMat N sp) (pTr N sp) (fun _ => 1) hφ (thF N sp (N.idx a))
    have hl : ∀ c : Tag → ℝ, Continuous fun ξ : Fin (N.idx a) → ℝ => lev N c
        (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (N.idx a) (thF N sp (N.idx a)) ξ) := fun c => by
      unfold lev
      exact continuous_finset_sum _ fun b _ => continuous_const.mul ((continuous_eg _).comp hz)
    exact (hl _).mul (hl _)
  rw [← integral_restr hb0.le hcont]
  congr 1
  funext ζ
  rw [lev_stage (hR := hR) a (sp.pa a (mstar N sp)) (fun b hb => hW.pa_supp a _ b hb) ζ,
    lev_stage (hR := hR) a (sp.pb a (mstar N sp)) (fun b hb => hW.pb_supp a _ b hb) ζ]

lemma int_bil (c c' : Tag → ℝ) :
    ∫ ζ, (∑ b, c b * ZF N sp b ζ) * (∑ b, c' b * ZF N sp b ζ) ∂(stdPi (nIns N)) = bil N sp c c' := by
  have h1 : ∀ ζ : Fin (nIns N) → ℝ, (∑ b, c b * ZF N sp b ζ) * (∑ b, c' b * ZF N sp b ζ)
      = ∑ a, ∑ b, c a * c' b * (ZF N sp a ζ * ZF N sp b ζ) := fun ζ => by
    rw [Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  simp_rw [h1]
  rw [integral_finset_sum _ fun a _ => integrable_finset_sum _ fun b _ => (integrable_ZZ hR hW a b).const_mul _]
  unfold bil Gt
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finset_sum _ fun b _ => (integrable_ZZ hR hW a b).const_mul _]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [integral_const_mul]

/-- **The limit moment of a tag is the bilinear form of its two forms against the Gram table.** -/
theorem mstar_eq_bil (a : Tag) :
    mstar N sp a = bil N sp (sp.pa a (mstar N sp)) (sp.pb a (mstar N sp)) := by
  rw [mstar_eq_int hR hW a, int_bil hR hW]

end Mom


section Lin

variable (hR : Regular (N := N) sp) (hW : WellOrdered N sp)
include hR hW

/-- The coordinate of tag b of the Gaussian row. -/
abbrev Xc (b : Tag) (ζ : Fin (nIns N) → ℝ) : ℝ := eg ζ (N.idx b)

omit hR hW in
lemma plx_Xc (b : Tag) : Plx fun ζ : Fin (nIns N) → ℝ => Xc (N := N) b ζ := by
  have : (fun ζ : Fin (nIns N) → ℝ => Xc (N := N) b ζ) = fun ζ => ζ ⟨N.idx b, N.lt_card b⟩ := by
    funext ζ
    exact eg_fin ζ (N.lt_card b)
  rw [this]
  exact plx_coord _

omit hR hW in
lemma integral_Xc_mul [DecidableEq Tag] (b b' : Tag) :
    ∫ ζ, Xc (N := N) b ζ * Xc (N := N) b' ζ ∂(stdPi (nIns N)) = if b = b' then 1 else 0 := by
  have h1 : ∀ ζ : Fin (nIns N) → ℝ, Xc (N := N) b ζ * Xc (N := N) b' ζ
      = ζ ⟨N.idx b, N.lt_card b⟩ * ζ ⟨N.idx b', N.lt_card b'⟩ := fun ζ => by
    simp only [Xc, eg_fin ζ (N.lt_card b), eg_fin ζ (N.lt_card b')]
  simp_rw [h1]
  rw [integral_coord_mul]
  by_cases h : b = b'
  · subst h
    simp
  · have : (⟨N.idx b, N.lt_card b⟩ : Fin (nIns N)) ≠ ⟨N.idx b', N.lt_card b'⟩ := fun e =>
      h (N.inj (Fin.mk.inj e))
    simp [this, h]

/-- The Gram table of two explicit linear forms in the coordinates. -/
lemma Gt_lin [DecidableEq Tag] {a b : Tag} {α β : Tag → ℝ}
    (ha : ∀ ζ, ZF N sp a ζ = ∑ c, α c * Xc (N := N) c ζ) (hb : ∀ ζ, ZF N sp b ζ = ∑ c, β c * Xc (N := N) c ζ) :
    Gt N sp a b = ∑ c, α c * β c := by
  unfold Gt
  simp_rw [ha, hb, Finset.sum_mul_sum]
  have hint : ∀ c c' : Tag, Integrable (fun ζ : Fin (nIns N) → ℝ => α c * Xc (N := N) c ζ * (β c' * Xc (N := N) c' ζ))
      (stdPi (nIns N)) := fun c c' => by
    have := integrable_mul_plx (plx_Xc (N := N) c) (plx_Xc (N := N) c')
    exact (this.const_mul (α c * β c')).congr (ae_of_all _ fun ζ => by ring)
  rw [integral_finset_sum _ fun c _ => integrable_finset_sum _ fun c' _ => hint c c']
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [integral_finset_sum _ fun c' _ => hint c c']
  have h2 : ∀ c' : Tag, ∫ ζ : Fin (nIns N) → ℝ, α c * Xc (N := N) c ζ * (β c' * Xc (N := N) c' ζ) ∂(stdPi (nIns N))
      = α c * β c' * (if c = c' then 1 else 0) := fun c' => by
    rw [← integral_Xc_mul c c', ← integral_const_mul]
    congr 1
    funext ζ
    ring
  simp_rw [h2]
  simp

/-- The covariance of the coordinate of b with the G-var of c, for a linear G-var. -/
lemma Ct_lin [DecidableEq Tag] {c b : Tag} {α : Tag → ℝ} (hc : ∀ ζ, ZF N sp c ζ = ∑ c', α c' * Xc (N := N) c' ζ) :
    ∫ ζ, Xc (N := N) b ζ * ZF N sp c ζ ∂(stdPi (nIns N)) = α b := by
  simp_rw [hc, Finset.mul_sum]
  have hint : ∀ c' : Tag, Integrable (fun ζ : Fin (nIns N) → ℝ => Xc (N := N) b ζ * (α c' * Xc (N := N) c' ζ))
      (stdPi (nIns N)) := fun c' => by
    have := integrable_mul_plx (plx_Xc (N := N) b) (plx_Xc (N := N) c')
    exact (this.const_mul (α c')).congr (ae_of_all _ fun ζ => by ring)
  rw [integral_finset_sum _ fun c' _ => hint c']
  have h2 : ∀ c' : Tag, ∫ ζ : Fin (nIns N) → ℝ, Xc (N := N) b ζ * (α c' * Xc (N := N) c' ζ) ∂(stdPi (nIns N))
      = α c' * (if b = c' then 1 else 0) := fun c' => by
    rw [← integral_Xc_mul b c', ← integral_const_mul]
    congr 1
    funext ζ
    ring
  simp_rw [h2]
  simp

end Lin

section Bil

lemma bil_add_left (c₁ c₂ c' : Tag → ℝ) : bil N sp (c₁ + c₂) c' = bil N sp c₁ c' + bil N sp c₂ c' := by
  simp only [bil, Pi.add_apply, add_mul, Finset.sum_add_distrib]

lemma bil_add_right (c c₁ c₂ : Tag → ℝ) : bil N sp c (c₁ + c₂) = bil N sp c c₁ + bil N sp c c₂ := by
  simp only [bil, Pi.add_apply, mul_add, add_mul, Finset.sum_add_distrib]

lemma bil_sub_left (c₁ c₂ c' : Tag → ℝ) : bil N sp (c₁ - c₂) c' = bil N sp c₁ c' - bil N sp c₂ c' := by
  simp only [bil, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]

lemma bil_sub_right (c c₁ c₂ : Tag → ℝ) : bil N sp c (c₁ - c₂) = bil N sp c c₁ - bil N sp c c₂ := by
  simp only [bil, Pi.sub_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]

lemma bil_smul_left (r : ℝ) (c c' : Tag → ℝ) : bil N sp (r • c) c' = r * bil N sp c c' := by
  simp only [bil, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

lemma bil_smul_right (r : ℝ) (c c' : Tag → ℝ) : bil N sp c (r • c') = r * bil N sp c c' := by
  simp only [bil, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

lemma bil_zero_left (c' : Tag → ℝ) : bil N sp 0 c' = 0 := by simp [bil]

lemma bil_zero_right (c : Tag → ℝ) : bil N sp c 0 = 0 := by simp [bil]

lemma bil_sum_left {ι : Type*} (s : Finset ι) (c : ι → Tag → ℝ) (c' : Tag → ℝ) :
    bil N sp (∑ i ∈ s, c i) c' = ∑ i ∈ s, bil N sp (c i) c' := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [bil_zero_left]
  | insert i s hi ih => rw [Finset.sum_insert hi, Finset.sum_insert hi, bil_add_left, ih]

lemma bil_sum_right {ι : Type*} (s : Finset ι) (c : Tag → ℝ) (c' : ι → Tag → ℝ) :
    bil N sp c (∑ i ∈ s, c' i) = ∑ i ∈ s, bil N sp c (c' i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [bil_zero_right]
  | insert i s hi ih => rw [Finset.sum_insert hi, Finset.sum_insert hi, bil_add_right, ih]

lemma bil_comm (c c' : Tag → ℝ) : bil N sp c c' = bil N sp c' c := by
  unfold bil Gt
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  rw [mul_comm (c b)]
  congr 1
  congr 1
  funext ζ
  exact mul_comm _ _

lemma bil_single [DecidableEq Tag] (a b : Tag) : bil N sp (bs a) (bs b) = Gt N sp a b := by
  simp only [bil, bs, Pi.single_apply]
  simp

end Bil

end TensorEngine.Programs.AttnNet.RE

end
