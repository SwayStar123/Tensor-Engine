/- The master theorem for NETSOR⊤+ programs with initial vectors, with bad events in any rate ideal: the encoding's
   inputs and moments are jointly pseudo-Lipschitz (`jointPL_encPhi`), its bad events are the program's
   (`ivLaw_apply`, `avg_enc`, `mom_enc`), so the rate-ideal master theorem of the encoding transfers
   (`iv_master_I`). Moment-free inputs need no rank hypothesis (`iv_rankStableI_of_momentFree`). -/
import TensorEngine.Proofs.Programs.Initial.Encode
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Rate.Rank

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped MatrixOrder ENNReal

noncomputable section

namespace TensorEngine.Programs.IV

open GenX Rate
open Limits (PseudoLipschitz)

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ} (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-! ### Pseudo-Lipschitz regularity of the encoding -/

lemma plx_encRow {a : ℕ} (K : ℕ) (c : Fin (d + K)) :
    Plx fun v : Fin (a + a) → ℝ => encRow μ A (fun c : Fin a => v (Fin.natAdd a c)) K c := by
  unfold encRow
  by_cases h : (c : ℕ) < d
  · simp only [dif_pos h]
    exact (plx_const _).add (LocPL.finset_sum _ fun l _ => (plx_const _).mul (plx_eg_right l))
  · simp only [dif_neg h]
    exact plx_eg_right _

/-- PL of (moments, row) ↦ f K (shifted moments) (`encRow` of the row), from joint PL of f. -/
lemma plx_enc {f : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ} (hf : JointPLV f) (K : ℕ) :
    Plx fun v : Fin ((d + K) + (d + K)) → ℝ => f K (fun c => eg (fun b => v (Fin.castAdd (d + K) b)) (d + c))
      (encRow μ A (fun c => v (Fin.natAdd (d + K) c)) K) := by
  obtain ⟨L, p, h⟩ := hf K
  have := LocPL.comp_pl h (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ v => Fin.append (fun c : Fin K => eg (fun b => v (Fin.castAdd (d + K) b)) (d + c))
      (encRow μ A (fun c => v (Fin.natAdd (d + K) c)) K) r) fun r => by
    induction r using Fin.addCases with
    | left i =>
      simp only [Fin.append_left]
      exact plx_eg_left _
    | right i =>
      simp only [Fin.append_right]
      exact plx_encRow μ A K i
  simp only [Fin.append_left, Fin.append_right] at this
  exact this

lemma jointPL_encPhi (hφ : JointPLV φ) : JointPL (encPhi μ A φ) := by
  intro a
  by_cases h : d ≤ a
  · obtain ⟨K, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [encPhi_add]
    exact (plx_enc μ A hφ K).pl
  · simp only [encPhi, if_neg h]
    exact (plx_const 1).pl

lemma jointPL_encPsi (hψ : JointPLV ψ) : JointPL (encPsi μ A ψ) := by
  intro a
  by_cases h : d ≤ a
  · obtain ⟨K, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [encPsi_add]
    exact (plx_enc μ A hψ K).pl
  · simp only [encPsi, if_neg h]
    exact (plx_const 0).pl

lemma plx_encRow_self (K : ℕ) (r : Fin (d + K)) : Plx fun w : Fin (d + K) → ℝ => encRow μ A w K r := by
  unfold encRow
  by_cases h : (r : ℕ) < d
  · simp only [dif_pos h]
    refine (plx_const _).add (LocPL.finset_sum _ fun l _ => (plx_const _).mul ?_)
    simp only [eg, dif_pos (show (l : ℕ) < d + K by omega)]
    exact plx_coord _
  · simp only [dif_neg h, eg, dif_pos r.isLt]
    exact plx_coord _

/-- A test function of (v, g) read on the encoding's rows. -/
lemma pl_test_enc {K : ℕ} {f : (Fin (d + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun w : Fin (d + K) → ℝ => f (encRow μ A w K)) L' p' :=
  Plx.pl (LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun r _ w => encRow μ A w K r) (plx_encRow_self μ A K))

/-! ### Moment-free programs -/

lemma momentFree_encPhi (h : MomentFreeV φ) : MomentFree (encPhi μ A φ) := by
  intro a m m' u
  unfold encPhi
  split_ifs
  · exact h _ _ _ _
  · rfl

/-- Moment-free inputs: the encoding is rank stable in every rate ideal. -/
lemma iv_rankStableI_of_momentFree {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) (hφ : JointPLV φ)
    (hψ : JointPLV ψ) (hMF : MomentFreeV φ) (K : ℕ) :
    RankStableI I (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) :=
  rankStableI_of_degMomentFree _ _ _ hI (jointPL_encPhi μ A hφ) (jointPL_encPsi μ A hψ)
    (degMomentFree_of_momentFree _ _ _ _ _ (momentFree_encPhi μ A hMF) _)

/-! ### The master theorem -/

lemma measurableSet_bad {Ω : Type*} [MeasurableSpace Ω] {X : Ω → ℝ} (hX : Measurable X) (ε c : ℝ) :
    MeasurableSet {ω | ε ≤ |X ω - c|} :=
  measurableSet_le measurable_const (hX.sub_const c).abs

/-- **Master theorem with initial vectors, bad events in a rate ideal.** Initial vectors with iid N(μ, S) rows
    (any S; √S = `CFC.sqrt S`) independent of the matrices, φ and ψ jointly pseudo-Lipschitz in (moments, v, g),
    the encoding rank stable in I. Then the test averages over the rows (v_j, g_j) and every moment have bad
    events in I against the encoding's limits. -/
theorem iv_master_I {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) (hφ : JointPLV φ) (hψ : JointPLV ψ)
    (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)
    (hR : RankStableI I (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ (CFC.sqrt S) φ)
      (encPsi μ (CFC.sqrt S) ψ) (d + K)) :
    (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      I fun n => ivLaw M n μ S {q | ε ≤ |(∑ j, f (Fin.append (q.1 j) (gvarsV mat tr σ φ ψ n q.1 K q.2 j))) / n
        - ∫ ξ, f (zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(stdPi (d + K))|}) ∧
    (∀ b ≤ K, ∀ ε > 0, I fun n => ivLaw M n μ S {q | ε ≤ |momV ψ q.1 (gvarsV mat tr σ φ ψ n q.1 K q.2) b
        - momLimV mat tr σ φ ψ μ (CFC.sqrt S) K b|}) := by
  have hφE := jointPL_encPhi μ (CFC.sqrt S) hφ
  have hψE := jointPL_encPsi μ (CFC.sqrt S) hψ
  have hOK := pivotsOKI_of_rankStableI _ _ _ hR (d + K)
  have hφm := measurable_of_jointPLV hφ
  have hψm := measurable_of_jointPLV hψ
  have hg : ∀ n, Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => gvarsV mat tr σ φ ψ n q.1 K q.2 :=
    fun n => measurable_gvarsV mat tr σ hψm hφm K
  refine ⟨fun f L p hf ε hε => ?_, fun b hb ε hε => ?_⟩
  · obtain ⟨L', p', hf'⟩ := pl_test_enc μ (CFC.sqrt S) hf
    have h := netsorGenM_master_I _ _ _ hI hφE hψE le_rfl hOK _ L' p' hf' ε hε
    refine (congrArg I (funext fun n => ?_)).mpr h
    have hX : Measurable fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
        (∑ j, f (Fin.append (q.1 j) (gvarsV mat tr σ φ ψ n q.1 K q.2 j))) / n :=
      (Finset.measurable_sum _ fun j _ => hf.continuous.measurable.comp
        (measurable_append ((measurable_pi_apply j).comp measurable_fst)
          ((measurable_pi_apply j).comp (hg n)))).div_const _
    rw [ivLaw_apply μ S (measurableSet_bad hX _ _)]
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq, Set.mem_preimage]
    rw [← avg_enc mat tr σ φ ψ μ (CFC.sqrt S) K f Ws]
    rfl
  · have h := netsorGenM_moments_I _ _ _ hI hφE hψE (d + K) hOK (b := d + b) (by omega) ε hε
    refine (congrArg I (funext fun n => ?_)).mpr h
    rw [ivLaw_apply μ S (measurableSet_bad (measurable_momV hψm measurable_fst (hg n) b) _ _)]
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq, Set.mem_preimage]
    rw [← mom_enc mat tr σ φ ψ μ (CFC.sqrt S) K Ws hb]
    rfl

end TensorEngine.Programs.IV
