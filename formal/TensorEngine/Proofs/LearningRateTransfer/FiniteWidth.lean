/- Learning-rate regularity of the executed SGD recursion at each finite width.
   Compact Lipschitz constants here may depend on the width and initialization. -/
import Mathlib.Analysis.Calculus.ContDiff.RCLike
import Mathlib.Topology.Algebra.MetricSpace.Lipschitz
import TensorEngine.Proofs.NetLaw.Lemmas

noncomputable section

open Set

namespace TensorEngine.Programs.GenX

private lemma local_mul {f g : ℝ → ℝ} (hf : LocallyLipschitz f) (hg : LocallyLipschitz g) :
    LocallyLipschitz (fun x => f x * g x) :=
  (show ContDiff ℝ 1 (fun p : ℝ × ℝ => p.1 * p.2) from
    contDiff_fst.mul contDiff_snd).locallyLipschitz.comp (hf.prodMk hg)

private lemma local_sum {ι : Type*} (s : Finset ι) {f : ι → ℝ → ℝ}
    (hf : ∀ i ∈ s, LocallyLipschitz (f i)) : LocallyLipschitz (fun x => ∑ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using LocallyLipschitz.const (0 : ℝ)
  | @insert i s hi ih =>
      simpa [Finset.sum_insert hi] using
        (hf i (Finset.mem_insert_self _ _)).add (ih (fun j hj => hf j (Finset.mem_insert_of_mem hj)))

private lemma Lip.local {f : ℝ → ℝ} (hf : Lip f) : LocallyLipschitz f := by
  obtain ⟨K, hK, hf⟩ := hf
  exact (LipschitzWith.of_dist_le_mul (K := ⟨K, hK⟩)
    (fun x y => by
      rw [Real.dist_eq, Real.dist_eq]
      exact hf x y)).locallyLipschitz

section Recursion

variable {act dact dl : ℝ → ℝ} {n : ℕ}
variable {U : ℝ → Fin n → Fin 2 → ℝ} {W : ℝ → Fin n → Fin n → ℝ} {v : ℝ → Fin n → ℝ}
variable (hU : ∀ i j, LocallyLipschitz (fun η => U η i j))
variable (hW : ∀ i j, LocallyLipschitz (fun η => W η i j))
variable (hv : ∀ i, LocallyLipschitz (fun η => v η i))
variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (x : Fin 2 → ℝ)

include hU in
private lemma local_netH1 (i : Fin n) : LocallyLipschitz (fun η => netH1 (U η) x i) := by
  simp only [netH1_apply]
  exact local_sum Finset.univ (fun j _ => local_mul (hU i j) (LocallyLipschitz.const _))

include hU hW ha in
private lemma local_netH2 (i : Fin n) : LocallyLipschitz (fun η => netH2 act (W η) (U η) x i) := by
  simp only [netH2_apply]
  exact local_mul (local_sum Finset.univ (fun j _ =>
    local_mul (hW i j) (ha.local.comp (local_netH1 hU x j)))) (LocallyLipschitz.const _)

include hU hW hv ha in
private lemma local_netOut : LocallyLipschitz (fun η => netOut act (W η) (U η) (v η) x) := by
  simp only [netOut_apply]
  exact local_mul (local_sum Finset.univ (fun j _ =>
    local_mul (hv j) (ha.local.comp (local_netH2 hU hW ha x j)))) (LocallyLipschitz.const _)

include hU hW hv ha hd hl in
private lemma local_netDelta2 (i : Fin n) :
    LocallyLipschitz (fun η => netDelta2 act dact dl (W η) (U η) (v η) x i) :=
  local_mul (local_mul (hl.local.comp (local_netOut hU hW hv ha x)) (hv i))
    (hd.local.comp (local_netH2 hU hW ha x i))

include hU hW hv ha hd hl in
private lemma local_netDx1 (i : Fin n) :
    LocallyLipschitz (fun η => netDx1 act dact dl (W η) (U η) (v η) x i) := by
  simp only [netDx1_apply]
  exact local_mul (local_sum Finset.univ (fun j _ =>
    local_mul (local_netDelta2 hU hW hv ha hd hl x j) (hW j i))) (LocallyLipschitz.const _)

include hU hW hv ha hd hl in
private lemma local_netStepU (i : Fin n) (j : Fin 2) :
    LocallyLipschitz (fun η => netStepU act dact dl η (W η) (U η) (v η) x i j) := by
  unfold netStepU netGradU
  exact (hU i j).sub (local_mul (local_mul LocallyLipschitz.id (LocallyLipschitz.const _))
    (local_mul (local_mul (local_mul (LocallyLipschitz.const _)
      (local_netDx1 hU hW hv ha hd hl x i)) (hd.local.comp (local_netH1 hU x i)))
      (LocallyLipschitz.const _)))

include hU hW hv ha hd hl in
private lemma local_netStepW (i j : Fin n) :
    LocallyLipschitz (fun η => netStepW act dact dl η (W η) (U η) (v η) x i j) := by
  unfold netStepW netGradW
  exact (hW i j).sub (local_mul (local_mul LocallyLipschitz.id (LocallyLipschitz.const _))
    (local_mul (local_mul (local_mul (LocallyLipschitz.const _)
      (local_netDelta2 hU hW hv ha hd hl x i)) (ha.local.comp (local_netH1 hU x j)))
      (LocallyLipschitz.const _)))

include hU hW hv ha hl in
private lemma local_netStepV (i : Fin n) :
    LocallyLipschitz (fun η => netStepV act dl η (W η) (U η) (v η) x i) := by
  unfold netStepV netGradV
  exact (hv i).sub (local_mul (local_mul LocallyLipschitz.id (LocallyLipschitz.const _))
    (local_mul (local_mul (hl.local.comp (local_netOut hU hW hv ha x))
      (LocallyLipschitz.const _)) (ha.local.comp (local_netH2 hU hW ha x i))))

end Recursion

/-- Every coordinate of the actual finite-width training state is locally Lipschitz in η. -/
theorem tState_locallyLipschitz {act dact dl : ℝ → ℝ} (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (T : ℕ) {n : ℕ} (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ) :
    (∀ i j, LocallyLipschitz (fun η => (tState act dact dl η T Ws t).1 i j)) ∧
    (∀ i j, LocallyLipschitz (fun η => (tState act dact dl η T Ws t).2.1 i j)) ∧
    (∀ i, LocallyLipschitz (fun η => (tState act dact dl η T Ws t).2.2 i)) := by
  induction t with
  | zero =>
      have h0 (η : ℝ) (i : Fin n) : tRw act dact dl η T Ws i 0 =
          gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ i :=
        congrFun (tG_zero_eq_gaussianColumn act dact dl η T n Ws) i
      have h1 (η : ℝ) (i : Fin n) : tRw act dact dl η T Ws i 1 =
          gaussianColumn Ws ⟨2, by unfold tK bsz; omega⟩ i :=
        congrFun (tG_one_eq_gaussianColumn act dact dl η T n Ws) i
      simp only [tState, h0, h1]
      exact ⟨fun _ _ => LocallyLipschitz.const _, fun _ _ => LocallyLipschitz.const _,
        fun _ => LocallyLipschitz.const _⟩
  | succ t ih =>
      exact ⟨local_netStepU ih.1 ih.2.1 ih.2.2 ha hd hl ![1, 0],
        local_netStepW ih.1 ih.2.1 ih.2.2 ha hd hl ![1, 0],
        local_netStepV ih.1 ih.2.1 ih.2.2 ha hl ![1, 0]⟩

/-- Finite-width compact η-Lipschitz regularity follows from the executed recursion, without a rate assumption. -/
theorem tExec_lipschitzOn_compact {act dact dl : ℝ → ℝ} (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (T : ℕ) {n : ℕ} (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ) (a b : ℝ) :
    ∃ K, LipschitzOnWith K (fun η => netOut act (tState act dact dl η T Ws t).2.1
      (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]) (Icc a b) := by
  obtain ⟨hU, hW, hv⟩ := tState_locallyLipschitz ha hd hl T Ws t
  exact LocallyLipschitzOn.exists_lipschitzOnWith_of_compact isCompact_Icc
    (local_netOut hU hW hv ha ![1, 0]).locallyLipschitzOn

/-- A continuous loss of the training-input output has a compact-interval minimizer at every width and time. -/
theorem tExec_exists_argmin {act dact dl : ℝ → ℝ} (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (T : ℕ) {n : ℕ} (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ)
    {loss : ℝ → ℝ} (hLoss : Continuous loss) {a b : ℝ} (hab : a ≤ b) :
    ∃ η ∈ Icc a b, ∀ ζ ∈ Icc a b,
      loss (netOut act (tState act dact dl η T Ws t).2.1
        (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]) ≤
      loss (netOut act (tState act dact dl ζ T Ws t).2.1
        (tState act dact dl ζ T Ws t).1 (tState act dact dl ζ T Ws t).2.2 ![1, 0]) := by
  obtain ⟨K, hK⟩ := tExec_lipschitzOn_compact ha hd hl T Ws t a b
  exact isCompact_Icc.exists_isMinOn (nonempty_Icc.2 hab) (hLoss.comp_continuousOn hK.continuousOn)

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.tState_locallyLipschitz
#print axioms TensorEngine.Programs.GenX.tExec_lipschitzOn_compact
#print axioms TensorEngine.Programs.GenX.tExec_exists_argmin
