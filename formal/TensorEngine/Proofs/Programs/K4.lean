/- K4: the used-once NETSOR master theorem (`Limits.netsor_master`: nested product sample space `PSpace`,
   law `progLaw`, limit `gaussIter`/`progVar`) as a special case of the general theorem with matrix reuse
   (`netsor_master_reuse`: flat family `matsLaw`, limit `limStage`).

   * `matsLaw_map_toPS`: the first k matrices of the flat family, nested, have the law `progLaw` when the first
     k instructions use distinct matrices (`toPS`); hence `progLaw_map_gvars`: the two sample-space
     presentations of a used-once program give the same law of the G-vars at every width n.
   * `limStage_used_once`: for such programs the limit coefficient matrix is diagonal with diagonal
     √(progVar) (the limit G-vars are independent N(0, progVar)); `integral_limStage_used_once`: the two
     presentations of the limit agree, E ψ(limStage ξ) = gaussIter (progVar) ψ.
   * `netsor_master_of_reuse`: `Limits.netsor_master`, re-derived from `netsor_master_reuse`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.MasterThm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M)

/-! ### The law of one matrix of the flat family -/

/-- Selecting the coordinates g b of an iid N(0, 1) family (g injective) gives an iid N(0, 1) family. -/
lemma stdG_map_comp {A B : Type*} [Fintype A] [Fintype B] {g : B → A} (hg : Function.Injective g) :
    (stdG A).map (fun x b => x (g b)) = stdG B := by
  have hind : iIndepFun (fun b (x : A → ℝ) => x (g b)) (stdG A) :=
    (iIndepFun_pi (X := fun _ (y : ℝ) => y) (μ := fun _ : A => gaussianReal 0 1)
      (fun _ => aemeasurable_id)).precomp hg
  rw [(iIndepFun_iff_map_fun_eq_pi_map (fun b => (measurable_pi_apply (g b)).aemeasurable)).1 hind]
  show _ = Measure.pi fun _ : B => gaussianReal 0 1
  congr 1
  funext b
  exact map_coord (g b)

/-- Matrix w of the family as a linear map of the whole family. -/
def blkLin {n : ℕ} (w : Fin M) : (Idx M n → ℝ) →ₗ[ℝ] (Fin n → Fin n → ℝ) where
  toFun Ws := blk Ws w
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

lemma measurable_blk {n : ℕ} (w : Fin M) : Measurable fun Ws : Idx M n → ℝ => blk Ws w :=
  measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _

/-- Each matrix of the flat family has iid N(0, 1) entries. -/
theorem matsLaw_map_blk (n : ℕ) (w : Fin M) :
    (matsLaw M n).map (fun Ws => blk Ws w) = Limits.weightLaw n n := by
  rw [← stdG_idx]
  -- the rows are jointly Gaussian and uncorrelated, hence independent
  have hG : HasGaussianLaw (fun (Ws : Idx M n → ℝ) (i : Fin n) (l : Fin n) => Ws (w, i, l)) (stdG (Idx M n)) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG (Idx M n))).map_fun
      (LinearMap.toContinuousLinearMap (blkLin (n := n) w))
  have hrows : iIndepFun (fun (i : Fin n) (Ws : Idx M n → ℝ) (l : Fin n) => Ws (w, i, l)) (stdG (Idx M n)) :=
    hG.iIndepFun_of_covariance_eval (X := fun (i l : Fin n) (Ws : Idx M n → ℝ) => Ws (w, i, l))
      fun i j hij k l => by
      rw [cov_coord, ite_eq_right]
      intro h
      exact hij (congrArg (fun c : Idx M n => c.2.1) h)
  have hmeas : ∀ i, AEMeasurable (fun (Ws : Idx M n → ℝ) (l : Fin n) => Ws (w, i, l)) (stdG (Idx M n)) :=
    fun i => (measurable_pi_iff.2 fun _ => measurable_pi_apply _).aemeasurable
  have hblk : (fun Ws : Idx M n → ℝ => blk Ws w) = fun Ws i l => Ws (w, i, l) := rfl
  rw [hblk, (iIndepFun_iff_map_fun_eq_pi_map hmeas).1 hrows]
  show _ = Measure.pi fun _ : Fin n => stdG (Fin n)
  congr 1
  funext i
  exact stdG_map_comp (g := fun l : Fin n => ((w, i, l) : Idx M n)) fun a b h => by
    simpa using congrArg (fun c : Idx M n => c.2.2) h

/-! ### The nested presentation of the first j matrices -/

/-- The matrices of the first j instructions, nested as in `Limits.PSpace`. -/
def toPS (n : ℕ) : (j : ℕ) → (Idx M n → ℝ) → Limits.PSpace n j
  | 0 => fun _ => ()
  | j + 1 => fun Ws => (toPS n j Ws, blk Ws (mat j))

theorem measurable_toPS (n : ℕ) : ∀ j, Measurable (toPS mat n j)
  | 0 => measurable_const
  | j + 1 => (measurable_toPS n j).prodMk (measurable_blk (mat j))

lemma toPS_congr (n : ℕ) : ∀ (j : ℕ) (Ws Ws' : Idx M n → ℝ),
    (∀ c : Idx M n, (∃ r < j, mat r = c.1) → Ws c = Ws' c) → toPS mat n j Ws = toPS mat n j Ws'
  | 0, _, _, _ => rfl
  | j + 1, Ws, Ws', h => by
      show (toPS mat n j Ws, blk Ws (mat j)) = (toPS mat n j Ws', blk Ws' (mat j))
      refine Prod.ext (toPS_congr n j Ws Ws' fun c ⟨r, hr, hc⟩ => h c ⟨r, by omega, hc⟩) ?_
      funext i l
      exact h (mat j, i, l) ⟨j, by omega, rfl⟩

/-- The G-vars of the nested presentation are those of the flat one. -/
theorem gvars_toPS (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    ∀ (j : ℕ) (Ws : Idx M n → ℝ), Limits.gvars σ φ n j (toPS mat n j Ws) = gvarsR mat σ φ n j Ws
  | 0, _ => rfl
  | j + 1, Ws => by
      funext i
      show Fin.snoc (α := fun _ => ℝ) (Limits.gvars σ φ n j (toPS mat n j Ws) i)
          (Ops.linear (σ j / Real.sqrt n) (blk Ws (mat j))
            (fun l => φ j (Limits.gvars σ φ n j (toPS mat n j Ws) l)) i) = _
      rw [gvars_toPS σ φ n j Ws]
      rfl

/-- The first j matrices are independent of matrix `mat j` when the first j + 1 instructions use distinct
    matrices. -/
theorem indepFun_toPS_blk (n j : ℕ) (hinj : ∀ r < j, mat r ≠ mat j) :
    IndepFun (toPS mat n j) (fun Ws => blk Ws (mat j)) (matsLaw M n) := by
  classical
  rw [← stdG_idx]
  set S : Finset (Idx M n) := Finset.univ.filter fun c => ∃ r < j, mat r = c.1 with hS
  set T : Finset (Idx M n) := Finset.univ.filter fun c => c.1 = mat j with hT
  have hST : Disjoint S T := by
    rw [hS, hT, Finset.disjoint_filter]
    rintro c - ⟨r, hr, hc⟩ hcT
    exact hinj r hr (hc.trans hcT)
  have hind : iIndepFun (fun c (x : Idx M n → ℝ) => x c) (stdG (Idx M n)) :=
    iIndepFun_pi (X := fun _ (y : ℝ) => y) (μ := fun _ : Idx M n => gaussianReal 0 1) (fun _ => aemeasurable_id)
  have hi := hind.indepFun_finset S T hST fun c => measurable_pi_apply c
  let G : (S → ℝ) → Limits.PSpace n j := fun y => toPS mat n j (fun c => if h : c ∈ S then y ⟨c, h⟩ else 0)
  let H : (T → ℝ) → Fin n → Fin n → ℝ := fun y i l => y ⟨(mat j, i, l), by simp [hT]⟩
  have hG : Measurable G := by
    refine (measurable_toPS mat n j).comp (measurable_pi_iff.2 fun c => ?_)
    by_cases h : c ∈ S
    · simp only [h, ↓reduceDIte]
      exact measurable_pi_apply _
    · simp only [h, ↓reduceDIte]
      exact measurable_const
  have hH : Measurable H := measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have h1 : G ∘ (fun (x : Idx M n → ℝ) (c : S) => x c) = toPS mat n j := by
    funext Ws
    refine toPS_congr mat n j _ _ fun c hc => ?_
    have hcS : c ∈ S := by simp [hS, hc]
    simp [hcS]
  have h2 : H ∘ (fun (x : Idx M n → ℝ) (c : T) => x c) = fun Ws => blk Ws (mat j) := rfl
  have := hi.comp hG hH
  rwa [h1, h2] at this

/-- **The nested and the flat sample spaces agree.** If the first k instructions use distinct matrices, the
    first j ≤ k matrices of the flat family `matsLaw`, nested, have the law `progLaw n j` of
    `Limits.netsor_master`. -/
theorem matsLaw_map_toPS (n k : ℕ) (hinj : ∀ s j, s < j → j < k → mat s ≠ mat j) :
    ∀ j, j ≤ k → (matsLaw M n).map (toPS mat n j) = Limits.progLaw n j
  | 0, _ => by
      show (matsLaw M n).map (fun _ => ()) = Measure.dirac ()
      rw [Measure.map_const, measure_univ, one_smul]
  | j + 1, hj => by
      have ih := matsLaw_map_toPS n k hinj j (by omega)
      have hind := indepFun_toPS_blk mat n j fun r hr => hinj r j hr (by omega)
      have hprod := (indepFun_iff_map_prod_eq_prod_map_map (measurable_toPS mat n j).aemeasurable
        (measurable_blk (n := n) (mat j)).aemeasurable).1 hind
      rw [ih, matsLaw_map_blk] at hprod
      exact hprod

/-- **Law equality of the two presentations of a used-once program** (every width n): the G-vars of
    `Limits.gvars` under `Limits.progLaw` and of `gvarsR` under `matsLaw` have the same law, when the first k
    instructions use distinct matrices. -/
theorem progLaw_map_gvars (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφc : ∀ m, Continuous (φ m))
    (n k : ℕ) (hinj : ∀ s j, s < j → j < k → mat s ≠ mat j) :
    (Limits.progLaw n k).map (Limits.gvars σ φ n k) = (matsLaw M n).map (gvarsR mat σ φ n k) := by
  rw [← matsLaw_map_toPS mat n k hinj k le_rfl,
    Measure.map_map (Limits.measurable_gvars σ hφc n k) (measurable_toPS mat n k)]
  congr 1
  funext Ws
  exact gvars_toPS mat σ φ n k Ws

/-! ### The limit: diagonal `limStage`, and `gaussIter` -/

/-- E ψ(√v ⊙ ξ) under N(0, I_k) is the iterated Gaussian integral `gaussIter k v ψ` (ψ pseudo-Lipschitz). -/
theorem integral_scaled_eq_gaussIter {k : ℕ} (v : Fin k → NNReal) {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) :
    ∫ ξ, ψ (fun a => (NNReal.sqrt (v a) : ℝ) * ξ a) ∂(stdPi k) = Limits.gaussIter k v ψ := by
  rw [Limits.gaussIter_eq_integral k v ψ L p hψ]
  have hmap : (stdPi k).map (fun ξ a => (NNReal.sqrt (v a) : ℝ) * ξ a)
      = Measure.pi fun a => gaussianReal 0 (v a) := by
    rw [stdPi, Measure.pi_map_pi (fun a => (measurable_const_mul _).aemeasurable)]
    congr 1
    funext a
    exact (Limits.gaussianReal_eq_map_sqrt (v a)).symm
  rw [← hmap, integral_map (measurable_pi_iff.2 fun a => (measurable_pi_apply a).const_mul _).aemeasurable
    hψ.continuous.aestronglyMeasurable]

lemma sqrt_coe_toNNReal (x : ℝ) : Real.sqrt x = (NNReal.sqrt x.toNNReal : ℝ) := by
  rw [Real.coe_sqrt, Real.coe_toNNReal']
  rcases le_total 0 x with h | h
  · rw [max_eq_left h]
  · rw [max_eq_right h, Real.sqrt_zero, Real.sqrt_eq_zero'.2 h]

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- **For a used-once program the limit coefficient matrix is diagonal**, with diagonal √(progVar): the limit
    G-vars are independent N(0, progVar) as in `Limits.netsor_master`. -/
theorem limStage_used_once (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) :
    ∀ k, (∀ s j, s < j → j < k → mat s ≠ mat j) →
      limStage mat σ φ k = fun a b => if a = b then (NNReal.sqrt (Limits.progVar σ φ k a) : ℝ) else 0
  | 0, _ => funext fun a => a.elim0
  | k + 1, hinj => by
      have ih := limStage_used_once hφ k fun s j hs hj => hinj s j hs (by omega)
      have hmv : ∀ ξ : Fin k → ℝ, mv (limStage mat σ φ k) ξ
          = fun a => (NNReal.sqrt (Limits.progVar σ φ k a) : ℝ) * ξ a := by
        intro ξ
        funext a
        simp [mv, ih, ite_mul, Finset.sum_ite_eq]
      have hfresh : ∀ t < k, mat t ≠ mat k := fun t ht => hinj t k ht (by omega)
      -- the new diagonal entry
      have hdiag : cholRec mat (limGram σ φ (limStage mat σ φ k)) k k
          = (NNReal.sqrt (Limits.progVar σ φ (k + 1) (Fin.last k)) : ℝ) := by
        rw [cholRec_diag]
        have hsum : ∑ t : Fin k, (if mat t = mat k then
            cholRec mat (limGram σ φ (limStage mat σ φ k)) k t ^ 2 else 0) = 0 :=
          Finset.sum_eq_zero fun t _ => ite_eq_right (hfresh t t.isLt)
        rw [hsum, sub_zero]
        obtain ⟨L, p, hL⟩ := hφ k
        have hgram : limGram σ φ (limStage mat σ φ k) k k
            = σ k ^ 2 * Limits.gaussIter k (Limits.progVar σ φ k) (fun u => φ k u ^ 2) := by
          rw [← integral_scaled_eq_gaussIter (Limits.progVar σ φ k) hL.sq, ← integral_const_mul]
          simp only [limGram, inp, le_refl, ↓reduceDIte, Fin.castLE_refl, hmv]
          congr 1
          funext ξ
          ring
        rw [hgram, sqrt_coe_toNNReal]
        simp only [Limits.progVar, Fin.snoc_last]
      funext a b
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · simp only [limStage, Fin.lastCases_last]
        refine Fin.lastCases ?_ (fun b' => ?_) b
        · simp only [Fin.val_last, ite_true]
          exact hdiag
        · rw [ite_eq_right (Fin.castSucc_lt_last b').ne', Fin.val_castSucc,
            cholRec_lt_ne mat _ b'.isLt (hfresh b' b'.isLt)]
      · simp only [limStage, Fin.lastCases_castSucc]
        refine Fin.lastCases ?_ (fun b' => ?_) b
        · simp only [Fin.val_last, lt_irrefl, ↓reduceDIte]
          rw [ite_eq_right (Fin.castSucc_lt_last a').ne]
        · simp only [Fin.val_castSucc, b'.isLt, ↓reduceDIte, Fin.castSucc_inj]
          have hb : (⟨b', b'.isLt⟩ : Fin k) = b' := rfl
          rw [hb, ih]
          simp only [Limits.progVar, Fin.snoc_castSucc]

/-- **The two presentations of the limit agree** for a used-once program:
    E ψ(limStage k ξ) = `gaussIter k (progVar k) ψ` (ψ pseudo-Lipschitz). -/
theorem integral_limStage_used_once (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k : ℕ)
    (hinj : ∀ s j, s < j → j < k → mat s ≠ mat j) {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) :
    ∫ ξ, ψ (mv (limStage mat σ φ k) ξ) ∂(stdPi k) = Limits.gaussIter k (Limits.progVar σ φ k) ψ := by
  rw [← integral_scaled_eq_gaussIter (Limits.progVar σ φ k) hψ, limStage_used_once mat σ φ hφ k hinj]
  congr 1
  funext ξ
  congr 1
  funext a
  simp [mv, ite_mul, Finset.sum_ite_eq]

/-- The matrix assignment used to embed a used-once program of length k: instruction t < k uses matrix t. -/
def usedOnceMat (k : ℕ) (t : ℕ) : Fin (k + 1) := ⟨min t k, by omega⟩

lemma usedOnceMat_inj (k : ℕ) : ∀ s j, s < j → j < k → usedOnceMat k s ≠ usedOnceMat k j := by
  intro s j hs hj h
  have := congrArg Fin.val h
  simp only [usedOnceMat] at this
  omega

/-- **`Limits.netsor_master` as a corollary of `netsor_master_reuse`** (K4): the master theorem for
    NETSOR programs in which every matrix is used once, with its nested sample space and its limit
    `gaussIter (progVar)`, follows from the general theorem with matrix reuse (whose nondegeneracy hypothesis
    is vacuous here) through the law equality of the sample spaces and the diagonal limit. -/
theorem netsor_master_of_reuse (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) :
    ∀ k (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => Limits.progLaw n k {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n
        - Limits.gaussIter k (Limits.progVar σ φ k) ψ|}) atTop (𝓝 0) := by
  intro k ψ L p hψ ε hε
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  have hinj := usedOnceMat_inj k
  have h := netsor_master_reuse (usedOnceMat k) σ φ hφ k
    (nonDegenerate_of_used_once (usedOnceMat k) σ φ hinj) ψ L p hψ ε hε
  rw [integral_limStage_used_once (usedOnceMat k) σ φ hφ k hinj hψ] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  set c := Limits.gaussIter k (Limits.progVar σ φ k) ψ
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => ψ (G i))
      _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw (k + 1) n {Ws | ε ≤ |(∑ i, ψ (gvarsR (usedOnceMat k) σ φ n k Ws i)) / n - c|}
      = (matsLaw (k + 1) n).map (gvarsR (usedOnceMat k) σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsR (usedOnceMat k) σ (fun m => (hφc m).measurable) k) hS).symm
  have h2 : Limits.progLaw n k {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n - c|}
      = (Limits.progLaw n k).map (Limits.gvars σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (Limits.measurable_gvars σ hφc n k) hS).symm
  beta_reduce
  rw [h1, h2, progLaw_map_gvars (usedOnceMat k) σ hφc n k hinj]

end TensorEngine.Programs
