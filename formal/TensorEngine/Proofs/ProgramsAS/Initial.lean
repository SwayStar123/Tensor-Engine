/- Programs with initial vectors: the law of the encoding, the exact encoding, and TP4 Thm 7.4 with no rank hypothesis
   (`iv_master_complete`): the encoding is a jointly pseudo-Lipschitz program, so `master_complete_of_momBdd` holds for
   it, and its bad events are the program's (`cvI_ivLaw`, `IV.avg_enc`, `IV.mom_enc`). The claims are in `InitialCor`. -/
import TensorEngine.Proofs.Programs.ClipMom.Netsor
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Proofs.ProgramsAS.Complete

open MeasureTheory Filter Topology
open scoped MatrixOrder ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate Programs
open Limits (PseudoLipschitz)

variable {M d : ℕ}

/-- A measurable statistic of (initial vectors, matrices) has the bad events of its encoding. -/
lemma cvI_ivLaw {μ : Fin d → ℝ} {S : Matrix (Fin d) (Fin d) ℝ} {I : (ℕ → ℝ≥0∞) → Prop}
    {X : ∀ n, (Fin n → Fin d → ℝ) × (Idx M n → ℝ) → ℝ} {c : ℝ} (hX : ∀ n, Measurable (X n))
    (h : CvI I (fun n => matsLaw (M + d) n) (fun n Ws => X n (IV.vOf μ (CFC.sqrt S) Ws, IV.restr Ws)) c) :
    CvI I (fun n => IV.ivLaw M n μ S) X c := fun ε hε =>
  (congrArg I (funext fun n => IV.ivLaw_apply μ S (measurableSet_le measurable_const ((hX n).sub_const c).abs))).mpr
    (h ε hε)

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ}
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

/-- **TP4 Thm 7.4 with Gaussian initial vectors, no rank hypothesis**: φ, ψ jointly pseudo-Lipschitz in
    (moments, v, g); pseudo-Lipschitz tests of (v_j, g_j), jointly pseudo-Lipschitz tests of (moments, v_j, g_j) and
    the moments have bad events in any rate ideal. -/
theorem iv_master_complete {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hφ : IV.JointPLV φ) (hψ : IV.JointPLV ψ) :
    (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvI I (fun n => IV.ivLaw M n μ S)
        (fun n q => (∑ j, f (Fin.append (q.1 j) (IV.gvarsV mat tr σ φ ψ n q.1 K q.2 j))) / n)
        (∫ ξ, f (IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(stdPi (d + K)))) ∧
    (∀ (h : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
        h (fun b => w (Fin.castAdd (d + K) b)) fun c => w (Fin.natAdd K c)) L p →
      CvI I (fun n => IV.ivLaw M n μ S)
        (fun n q => (∑ j, h (fun c : Fin K => IV.momV ψ q.1 (IV.gvarsV mat tr σ φ ψ n q.1 K q.2) c)
          (Fin.append (q.1 j) (IV.gvarsV mat tr σ φ ψ n q.1 K q.2 j))) / n)
        (∫ ξ, h (fun c : Fin K => IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K c)
          (IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(stdPi (d + K)))) ∧
    ∀ b ≤ K, CvI I (fun n => IV.ivLaw M n μ S)
      (fun n q => IV.momV ψ q.1 (IV.gvarsV mat tr σ φ ψ n q.1 K q.2) b)
      (IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K b) := by
  have hφE := IV.jointPL_encPhi μ (CFC.sqrt S) hφ
  have hψE := IV.jointPL_encPsi μ (CFC.sqrt S) hψ
  have hC := master_complete_of_momBdd (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) _ _ hI hφE hψE (d + K)
    (NoRank.netsor_moment_mom_bdd_jointPL _ _ _ _ _ hφE hψE (d + K))
  have hφm := IV.measurable_of_jointPLV hφ
  have hψm := IV.measurable_of_jointPLV hψ
  have hg : ∀ n, Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => IV.gvarsV mat tr σ φ ψ n q.1 K q.2 :=
    fun n => IV.measurable_gvarsV mat tr σ hψm hφm K
  have hrow : ∀ n j, Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
      Fin.append (q.1 j) (IV.gvarsV mat tr σ φ ψ n q.1 K q.2 j) := fun n j =>
    (Fin.continuous_append _ _).measurable.comp (((measurable_pi_apply j).comp measurable_fst).prodMk
      ((measurable_pi_apply j).comp (hg n)))
  have hm : ∀ n b, Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
      IV.momV ψ q.1 (IV.gvarsV mat tr σ φ ψ n q.1 K q.2) b := fun n => IV.measurable_momV hψm measurable_fst (hg n)
  have hG : ∀ n (Ws : Idx (M + d) n → ℝ) j,
      IV.encRow μ (CFC.sqrt S) (GenX.gvarsT (IV.encMat mat d) (IV.encTr tr d)
          (GenX.xM (IV.encSig σ d) (IV.encPhi μ (CFC.sqrt S) φ) (IV.encPsi μ (CFC.sqrt S) ψ)) n (d + K) Ws j) K
        = Fin.append (IV.vOf μ (CFC.sqrt S) Ws j)
          (IV.gvarsV mat tr σ φ ψ n (IV.vOf μ (CFC.sqrt S) Ws) K (IV.restr Ws) j) :=
    fun n Ws j => (congrArg (fun G : Fin n → Fin (d + K) → ℝ => IV.encRow μ (CFC.sqrt S) (G j) K)
      (IV.gvarsT_enc mat tr σ φ ψ μ (CFC.sqrt S) Ws K)).trans (IV.encRow_append μ (CFC.sqrt S) _ _)
  refine ⟨fun f L p hf => ?_, fun h L p hh => ?_, fun b hb => ?_⟩
  · obtain ⟨L', p', hf'⟩ := IV.pl_test_enc μ (CFC.sqrt S) hf
    refine cvI_ivLaw (fun n => (Finset.measurable_sum _ fun j _ =>
      hf.continuous.measurable.comp (hrow n j)).div_const _) ((hC.1 _ L' p' hf').congr fun n Ws => ?_)
    simp only [hG]
  · obtain ⟨L', p', hh'⟩ := (IV.plx_enc μ (CFC.sqrt S) hh).pl
    have hH : ∀ n j, Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
        h (fun c => IV.momV ψ q.1 (IV.gvarsV mat tr σ φ ψ n q.1 K q.2) c)
          (Fin.append (q.1 j) (IV.gvarsV mat tr σ φ ψ n q.1 K q.2 j)) := fun n j => by
      convert hh.continuous.measurable.comp ((Fin.continuous_append _ _).measurable.comp
        ((measurable_pi_iff.2 fun c : Fin K => hm n c).prodMk (hrow n j))) using 1
      funext q
      simp only [Function.comp_apply, Fin.append_left, Fin.append_right]
    have hmom : ∀ n (Ws : Idx (M + d) n → ℝ) (c : Fin K),
        eg (momV (IV.encPsi μ (CFC.sqrt S) ψ) (GenX.gvarsT (IV.encMat mat d) (IV.encTr tr d)
          (GenX.xM (IV.encSig σ d) (IV.encPhi μ (CFC.sqrt S) φ) (IV.encPsi μ (CFC.sqrt S) ψ)) n (d + K) Ws)) (d + c)
          = IV.momV ψ (IV.vOf μ (CFC.sqrt S) Ws)
            (IV.gvarsV mat tr σ φ ψ n (IV.vOf μ (CFC.sqrt S) Ws) K (IV.restr Ws)) c :=
      fun n Ws c => (eg_of_lt _ ⟨d + c, by omega⟩).trans (IV.mom_enc mat tr σ φ ψ μ (CFC.sqrt S) K Ws c.isLt.le)
    have hlim : (fun c : Fin K => eg (fun b : Fin (d + K) => GenX.momStar (IV.encMat mat d) (IV.encTr tr d)
        (IV.encSig σ d) (IV.encPhi μ (CFC.sqrt S) φ) (IV.encPsi μ (CFC.sqrt S) ψ) (d + K) b) (d + c))
        = fun c : Fin K => IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K c :=
      funext fun c => (eg_of_lt _ ⟨d + c, by omega⟩).trans rfl
    have := hC.2.1 (fun m w => h (fun c => eg m (d + c)) (IV.encRow μ (CFC.sqrt S) w K)) L' p' hh'
    rw [hlim] at this
    refine cvI_ivLaw (fun n => (Finset.measurable_sum _ fun j _ => hH n j).div_const _) (this.congr fun n Ws => ?_)
    simp only [hG, hmom]
  · exact cvI_ivLaw (fun n => hm n b)
      ((hC.2.2 (d + b) (by omega)).congr fun n Ws => IV.mom_enc mat tr σ φ ψ μ (CFC.sqrt S) K Ws hb)

end TensorEngine.ProgramsAS
