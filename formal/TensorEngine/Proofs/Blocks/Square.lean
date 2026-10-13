/- The square programs of `Programs` are the block programs of block size 1: the embedded program of the square
   spec is the original program (same matrices, orientations, scales, nonlinearities and moments), so the block
   theorems specialise to the square theorems (`square_master`). Also the default labelling of the embedded
   matrices (`Spec.mk'`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Block

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-- A block program with the default embedded labelling (block (w, a, b) is matrix index (w, a, b)). -/
abbrev Spec.mk' {D : ℕ} (M : ℕ) (dO dI : Fin M → ℕ) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (Φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → Fin D → ℝ)
    (Ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → ℝ) (hD : 0 < D) (hO : ∀ w, dO w ≤ D)
    (hI : ∀ w, dI w ≤ D) : Spec D where
  M := M
  dO := dO
  dI := dI
  mat := mat
  tr := tr
  σ := σ
  Φ := Φ
  Ψ := Ψ
  Mp := M * D * D
  lab := fun w a b => finProdFinEquiv (finProdFinEquiv (w, a), b)
  hD := hD
  hO := hO
  hI := hI
  lab_inj := by
    intro w w' a a' b b' _ _ _ _ h
    have h1 := finProdFinEquiv.injective h
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

/-- The square program (one n x n matrix per label, scalar nonlinearities) as a block program of block size 1. -/
def squareSpec {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : Spec 1 where
  M := M
  dO := fun _ => 1
  dI := fun _ => 1
  mat := mat
  tr := tr
  σ := σ
  Φ := fun k m u _ => φ k m (fun t => u t 0)
  Ψ := fun k m u => ψ k m (fun t => u t 0)
  Mp := M
  lab := fun w _ _ => w
  hD := Nat.one_pos
  hO := fun _ => le_rfl
  hI := fun _ => le_rfl
  lab_inj := fun w w' a a' b b' _ _ _ _ h => ⟨h, Subsingleton.elim _ _, Subsingleton.elim _ _⟩

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma square_eMat : eMat (squareSpec mat tr σ φ ψ) = mat := by
  funext e
  simp [eMat, squareSpec]

lemma square_eTr : eTr (squareSpec mat tr σ φ ψ) = tr := by
  funext e
  simp [eTr, squareSpec]

lemma square_eσ : eσ (squareSpec mat tr σ φ ψ) = σ := by
  funext e
  simp [eσ, squareSpec]

/-- The embedded input nonlinearity of the square spec is the original one. -/
lemma square_eφ : eφ (squareSpec mat tr σ φ ψ) = φ := by
  funext k m' u'
  have hv : ((squareSpec mat tr σ φ ψ).sub k).1.val < (squareSpec mat tr σ φ ψ).outD (k / (1 * 1)) ∧
      ((squareSpec mat tr σ φ ψ).sub k).2.val < (squareSpec mat tr σ φ ψ).inD (k / (1 * 1)) := by
    simp only [Spec.outD, Spec.inD, squareSpec]
    have h1 : ∀ x : Fin 1, x.val < (if tr (k / (1 * 1)) = true then 1 else 1) := fun x => by
      split_ifs <;> exact x.isLt
    exact ⟨h1 _, h1 _⟩
  unfold eφ
  rw [if_pos hv]
  simp only [squareSpec]
  have key : ∀ c, c = k → φ c (mrect 1 m' c) (fun t : Fin c => asmRow 1 u' t 0) = φ k m' u' := by
    intro c hc
    subst hc
    congr 1
    · funext t
      simp [mrect, rd, t.isLt]
    · funext t
      simp [asmRow, rd, t.isLt]
  exact key _ (by simp)

lemma square_eψ : eψ (squareSpec mat tr σ φ ψ) = ψ := by
  funext b m' u'
  unfold eψ
  by_cases hv : b % (1 * 1) = 0
  · rw [if_pos hv]
    simp only [squareSpec]
    have key : ∀ c, c = b → ψ c (mrect 1 m' c) (fun t : Fin c => asmRow 1 u' t 0) = ψ b m' u' := by
      intro c hc
      subst hc
      congr 1
      · funext t
        simp [mrect, rd, t.isLt]
      · funext t
        simp [asmRow, rd, t.isLt]
    exact key _ (by simp)
  · rw [Nat.mul_one] at hv
    exact absurd (Nat.mod_one b) hv


/-- The old master theorem's conclusion at horizon K (NETSOR⊤+, square matrices). -/
def SqMaster (K : ℕ) : Prop :=
  ∀ (F : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz F L p → ∀ ε > 0,
    Tendsto (fun n => matsLaw M n
        {Ws | ε ≤ |(∑ i, F (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
                  - ∫ ξ, F (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|})
      atTop (𝓝 0)

/-- The block test function of a function of the K embedded coordinates (block size 1). -/
def sqTest (K : ℕ) (F : (Fin (K * (1 * 1)) → ℝ) → ℝ) : (Fin K → Fin 1 → ℝ) → ℝ :=
  fun r => F (fun e => r ⟨e.1, by have := e.2; simpa using this⟩ 0)

lemma sqTest_asm (K : ℕ) (F : (Fin (K * (1 * 1)) → ℝ) → ℝ) (u : Fin (K * (1 * 1)) → ℝ) :
    sqTest K F (fun t => asmRow 1 u t) = F u := by
  unfold sqTest
  congr 1
  funext e
  have h1 : (e : ℕ) < K := by simpa using e.2
  have h2 : (e : ℕ) < K * (1 * 1) := e.2
  simp [asmRow, rd, h1, h2]


lemma sqTest_pl (K : ℕ) {F : (Fin (K * (1 * 1)) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p) :
    ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (blockFlat (sqTest K F)) L' p' := by
  let A : (Fin (K * 1) → ℝ) → (Fin (K * (1 * 1)) → ℝ) := fun v e =>
    v (finProdFinEquiv (⟨e.1, by have := e.2; simpa using this⟩, (0 : Fin 1)))
  have hA : ∀ v v', ‖A v - A v'‖ ≤ 1 * ‖v - v'‖ := by
    intro v v'
    exact (norm_sub_comp_le (fun e : Fin (K * (1 * 1)) =>
      finProdFinEquiv (⟨e.1, by have := e.2; simpa using this⟩, (0 : Fin 1))) v v').trans (le_of_eq (one_mul _).symm)
  have h := pl_comp_lin hF A 1 le_rfl (by funext e; rfl) hA
  refine ⟨|L| * 1 ^ (p + 1), p, ?_⟩
  convert h using 2
  rfl

lemma squareSpec_blockPL (hφ : JointPL φ) (hψ : JointPL ψ) : BlockPL (squareSpec mat tr σ φ ψ) := by
  intro k
  let A : (Fin (k + k * 1) → ℝ) → (Fin (k + k) → ℝ) := fun v =>
    Fin.append (viewM v) (fun t => viewB v t 0)
  have hA : ∀ v v', ‖A v - A v'‖ ≤ 1 * ‖v - v'‖ := by
    intro v v'
    rw [one_mul]
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
    refine Fin.addCases (fun t => ?_) (fun t => ?_) i
    · simp only [A, Pi.sub_apply, Fin.append_left, viewM, Real.norm_eq_abs]
      simpa using norm_le_pi_norm (v - v') (Fin.castAdd (k * 1) t)
    · simp only [A, Pi.sub_apply, Fin.append_right, viewB, Real.norm_eq_abs]
      simpa using norm_le_pi_norm (v - v') (Fin.natAdd k (finProdFinEquiv (t, (0 : Fin 1))))
  have hA0 : A 0 = 0 := by
    funext i
    refine Fin.addCases (fun t => ?_) (fun t => ?_) i
    · show Fin.append _ _ (Fin.castAdd k t) = 0
      rw [Fin.append_left]
      rfl
    · show Fin.append _ _ (Fin.natAdd k t) = 0
      rw [Fin.append_right]
      rfl
  refine ⟨fun b => ?_, ?_⟩
  · obtain ⟨L, p, h⟩ := hφ k
    refine ⟨|L| * 1 ^ (p + 1), p, ?_⟩
    convert pl_comp_lin h A 1 le_rfl hA0 hA using 2
    show φ k (viewM _) (fun t => viewB _ t 0) = _
    congr 1
    · funext b
      simp [A]
    · funext c
      exact (Fin.append_right (viewM _) (fun t => viewB _ t 0) c).symm
  · obtain ⟨L, p, h⟩ := hψ k
    refine ⟨|L| * 1 ^ (p + 1), p, ?_⟩
    convert pl_comp_lin h A 1 le_rfl hA0 hA using 2
    show ψ k (viewM _) (fun t => viewB _ t 0) = _
    congr 1
    · funext b
      simp [A]
    · funext c
      exact (Fin.append_right (viewM _) (fun t => viewB _ t 0) c).symm


theorem square_master_aux (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (hRS : RankStableG mat tr σ φ ψ (K * (1 * 1))) : SqMaster mat tr σ φ ψ (K * (1 * 1)) := by
  intro F L p hF ε hε
  have hPL := squareSpec_blockPL mat tr σ φ ψ hφ hψ
  have hRS' : RankStableG (eMat (squareSpec mat tr σ φ ψ)) (eTr (squareSpec mat tr σ φ ψ))
      (eσ (squareSpec mat tr σ φ ψ)) (eφ (squareSpec mat tr σ φ ψ)) (eψ (squareSpec mat tr σ φ ψ)) (K * (1 * 1)) := by
    rw [square_eMat, square_eTr, square_eσ, square_eφ, square_eψ]
    exact hRS
  have h := block_master (squareSpec mat tr σ φ ψ) hPL K hRS' (sqTest K F) (sqTest_pl K hF) ε hε
  refine h.congr fun m => ?_
  have hX : Meas (xM (eσ (squareSpec mat tr σ φ ψ)) (eφ (squareSpec mat tr σ φ ψ)) (eψ (squareSpec mat tr σ φ ψ))) :=
    meas_xM _ (jointPL_eφ _ hPL) (jointPL_eψ _ hPL)
  have hfm := measurable_blockTest (sqTest_pl K hF)
  have hgm : Measurable (fun Wd : DIdx (squareSpec mat tr σ φ ψ) m → ℝ =>
      (∑ j, sqTest K F (bvars (squareSpec mat tr σ φ ψ) m Wd K j)) / m) := by
    refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact hfm.comp ((measurable_pi_apply j).comp (measurable_bvars _ hX m K))
  rw [dense_event (squareSpec mat tr σ φ ψ) _ (fun Ws => (∑ j, sqTest K F (asmArr (emb (squareSpec mat tr σ φ ψ) m Ws K) K j)) / m)
    (fun Ws => by
      simp only [emb_eq_dense]) hgm _ ε]
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  have hemb : emb (squareSpec mat tr σ φ ψ) m Ws K = GenX.gvarsT mat tr (xM σ φ ψ) m (K * (1 * 1)) Ws := by
    unfold emb
    rw [square_eMat, square_eTr, square_eσ, square_eφ, square_eψ]
    rfl
  have e1 : (∑ j, sqTest K F (asmArr (emb (squareSpec mat tr σ φ ψ) m Ws K) K j))
      = ∑ i, F (GenX.gvarsT mat tr (xM σ φ ψ) m (K * (1 * 1)) Ws i) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hemb]
    exact sqTest_asm K F _
  have e2 : blockLimit (squareSpec mat tr σ φ ψ) K (sqTest K F)
      = ∫ ξ, F (zG mat tr σ φ (K * (1 * 1)) (thetaStarG mat tr σ φ ψ (K * (1 * 1)) (K * (1 * 1))) ξ)
          ∂(stdPi (K * (1 * 1))) := by
    unfold blockLimit blockZ
    simp only [square_eMat, square_eTr, square_eσ, square_eφ, square_eψ]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    exact sqTest_asm K F _
  rw [e1, e2]
  rfl


/-- **The square master theorem (NETSOR⊤+, `netsor_moment_master_theorem`) is the block theorem at block size 1.**
    The conclusion of `Programs.GenX.netsorGenM_master_deg` at every horizon K, derived from `block_master`
    applied to the square spec, whose embedded program is the original program (`square_eMat` … `square_eψ`). -/
theorem square_master (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ) (hRS : RankStableG mat tr σ φ ψ K) :
    SqMaster mat tr σ φ ψ K := by
  have e : K * (1 * 1) = K := by simp
  have h := square_master_aux mat tr σ φ ψ hφ hψ K (by rw [e]; exact hRS)
  rw [e] at h
  exact h


/-- The reshape of a block array of block size 1 back to the embedded array. -/
def unasm (n K : ℕ) (B : Fin n → Fin K → Fin 1 → ℝ) : Fin n → Fin (K * (1 * 1)) → ℝ :=
  fun i e => B i ⟨e.1, by have := e.2; simpa using this⟩ 0

lemma unasm_asmArr (n K : ℕ) (G : Fin n → Fin (K * (1 * 1)) → ℝ) : unasm n K (asmArr G K) = G := by
  funext i e
  have h1 : (e : ℕ) < K := by simpa using e.2
  have h2 : (e : ℕ) < K * (1 * 1) := e.2
  simp [unasm, asmArr, asmRow, rd, h1, h2]

lemma measurable_unasm (n K : ℕ) : Measurable (unasm n K) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun e =>
    (measurable_pi_apply _).comp ((measurable_pi_apply _).comp (measurable_pi_apply i))

/-- The exact resampling law of the square program (`netsor_general_resample_law` for the abstract input map
    `xM`) at horizon K * (1 * 1), derived from `block_resample_law` of the square spec. -/
theorem square_resample_law_aux (hφ : JointMeas φ) (hψ : JointMeas ψ) (n K : ℕ) :
    (matsLaw M n).map (GenX.gvarsT mat tr (xM σ φ ψ) n (K * (1 * 1)))
      = (Limits.weightLaw n (K * (1 * 1))).map (resGen mat tr (xM σ φ ψ) (K * (1 * 1))) := by
  have hX : Meas (xM σ φ ψ) := meas_xM' hφ hψ
  have hX' : Meas (xM (eσ (squareSpec mat tr σ φ ψ)) (eφ (squareSpec mat tr σ φ ψ))
      (eψ (squareSpec mat tr σ φ ψ))) := by
    rw [square_eσ, square_eφ, square_eψ]
    exact hX
  have hBM : BlockMeas (squareSpec mat tr σ φ ψ) := by
    intro k
    refine ⟨fun b => ?_, ?_⟩
    · show Measurable (fun p : (Fin k → ℝ) × (Fin k → Fin 1 → ℝ) => φ k p.1 (fun t => p.2 t 0))
      exact (hφ k).comp (measurable_fst.prodMk (measurable_pi_iff.2 fun t =>
        (measurable_pi_apply _).comp ((measurable_pi_apply t).comp measurable_snd)))
    · show Measurable (fun p : (Fin k → ℝ) × (Fin k → Fin 1 → ℝ) => ψ k p.1 (fun t => p.2 t 0))
      exact (hψ k).comp (measurable_fst.prodMk (measurable_pi_iff.2 fun t =>
        (measurable_pi_apply _).comp ((measurable_pi_apply t).comp measurable_snd)))
  have h := block_resample_law (squareSpec mat tr σ φ ψ) hBM n K
  have hemb : ∀ Ws : Idx (squareSpec mat tr σ φ ψ).Mp n → ℝ,
      emb (squareSpec mat tr σ φ ψ) n Ws K
        = unasm n K (bvars (squareSpec mat tr σ φ ψ) n (restrictW (squareSpec mat tr σ φ ψ) Ws) K) := by
    intro Ws
    rw [← emb_eq_dense, unasm_asmArr]
  have hres : Measurable (restrictW (squareSpec mat tr σ φ ψ) (m := n)) :=
    measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hb := measurable_bvars (squareSpec mat tr σ φ ψ) hX' n K
  have step1 : (matsLaw (squareSpec mat tr σ φ ψ).Mp n).map (emb (squareSpec mat tr σ φ ψ) n · K)
      = (Limits.weightLaw n (K * (1 * 1))).map (fun E =>
          unasm n K (asmArr (resGen (eMat (squareSpec mat tr σ φ ψ)) (eTr (squareSpec mat tr σ φ ψ))
            (xM (eσ (squareSpec mat tr σ φ ψ)) (eφ (squareSpec mat tr σ φ ψ)) (eψ (squareSpec mat tr σ φ ψ)))
            (K * (1 * 1)) E) K)) := by
    have e1 : (fun Ws : Idx (squareSpec mat tr σ φ ψ).Mp n → ℝ => emb (squareSpec mat tr σ φ ψ) n Ws K)
        = (unasm n K ∘ fun Wd => bvars (squareSpec mat tr σ φ ψ) n Wd K) ∘ restrictW (squareSpec mat tr σ φ ψ) := by
      funext Ws
      exact hemb Ws
    have s1 : (matsLaw (squareSpec mat tr σ φ ψ).Mp n).map (fun Ws : Idx (squareSpec mat tr σ φ ψ).Mp n → ℝ =>
        emb (squareSpec mat tr σ φ ψ) n Ws K)
        = ((denseLaw (squareSpec mat tr σ φ ψ) n).map (fun Wd => bvars (squareSpec mat tr σ φ ψ) n Wd K)).map
            (unasm n K) := by
      rw [Measure.map_map (measurable_unasm n K) hb, ← restrictW_law (squareSpec mat tr σ φ ψ) n,
        Measure.map_map ((measurable_unasm n K).comp hb) hres, e1]
    have hm2 : Measurable (fun E : Fin n → Fin (K * (1 * 1)) → ℝ =>
        asmArr (D := 1) (GenX.resGen (eMat (squareSpec mat tr σ φ ψ)) (eTr (squareSpec mat tr σ φ ψ))
          (xM (eσ (squareSpec mat tr σ φ ψ)) (eφ (squareSpec mat tr σ φ ψ)) (eψ (squareSpec mat tr σ φ ψ)))
          (K * (1 * 1)) E) K) :=
      (measurable_asmArr K).comp
        (measurable_resGen (eMat (squareSpec mat tr σ φ ψ)) (eTr (squareSpec mat tr σ φ ψ)) _ hX' (K * (1 * 1)))
    rw [s1, h, Measure.map_map (measurable_unasm n K) hm2]
    rfl
  simp only [unasm_asmArr] at step1
  have hemb2 : (fun Ws : Idx (squareSpec mat tr σ φ ψ).Mp n → ℝ => emb (squareSpec mat tr σ φ ψ) n Ws K)
      = GenX.gvarsT mat tr (xM σ φ ψ) n (K * (1 * 1)) := by
    funext Ws
    unfold emb
    rw [square_eMat, square_eTr, square_eσ, square_eφ, square_eψ]
    rfl
  rw [hemb2] at step1
  rw [square_eMat, square_eTr, square_eσ, square_eφ, square_eψ] at step1
  exact step1

/-- The exact resampling law of the square program at every horizon k (the case `k * (1 * 1) = k`). -/
theorem square_resample_law (hφ : JointMeas φ) (hψ : JointMeas ψ) (n k : ℕ) :
    (matsLaw M n).map (GenX.gvarsT mat tr (xM σ φ ψ) n k)
      = (Limits.weightLaw n k).map (resGen mat tr (xM σ φ ψ) k) := by
  have e : k * (1 * 1) = k := by simp
  have h := square_resample_law_aux mat tr σ φ ψ hφ hψ n k
  rw [e] at h
  exact h

end TensorEngine.Blocks
