/- A common innovation realizing prescribed probes of trained AdamNet inputs.
   The probe describes the initial matrix acting on the *current* input. -/
import TensorEngine.Proofs.TrainedSupport.Range
import TensorEngine.Proofs.AdamNet.ProductLimit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open TensorEngine.Programs.Outer (matM trM sigM ordM frz rowF zRow ket)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

/-- The innovation space of the program in productRow. -/
abbrev Noise (T : ℕ) := Fin (2 * net.K T) → ℝ

abbrev frozenR (T : ℕ) := frz (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
  ordM net.productKern (2 * net.K T)

abbrev fullR (T : ℕ) := ket (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
  ordM net.productKern (2 * net.K T) (2 * net.K T)

def raw (T : ℕ) (ξ : net.Noise T) := cols (2 * net.K T) (net.fullR T ξ)
def regR (T : ℕ) (ξ : net.Noise T) := events (2 * net.K T) (net.fullR T ξ)

/-- One choice per class, NOT per use. -/
structure Probe (T : ℕ) (w : Vec → ℝ) (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T)
    (ξ : net.Noise T) : Prop where
  seed : ∀ v, net.raw T ξ (net.vslot v) = w v
  fwd : ∀ {i k e t}, net.ins i = .fwd k e → t ≤ T →
    net.raw T ξ (net.slot i t) = a k false * net.productRow T t e (x k false)
  bwd : ∀ {i k e t}, net.ins i = .bwd k e → t ≤ T →
    net.raw T ξ (net.slot i t) = a k true * net.productRow T t e (x k true)

variable {net} {T j : ℕ}

private lemma phi_odd (hw : net.WF) (hj : j < net.K T) (ξ : net.Noise T) :
    let b := 2 * j + 1
    let H := net.frozenR T
    let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T) H
    H b (fun c : Fin b => Z ξ (Fin.castLE (by omega) c)) =
      net.phiR (net.raw T ξ) (net.regR T ξ) j := by
  intro b H Z
  let hb : b ≤ 2 * net.K T := by omega
  let u := fun c : Fin b => Z ξ (Fin.castLE hb c)
  have he : ordM b = 0 := ite_eq_right (by omega)
  change net.frozenR T b u = _
  rw [frozenR, Programs.Outer.frz_eq, Programs.Outer.vlim_of_order_zero _ he, productKern, dite_eq_right (by omega),
    show b / 2 = j by omega]
  have small (d : ℕ) (hd : d < j) : d < b / 2 := by omega
  have large (d : ℕ) (hd : d < j) : d < 2 * net.K T / 2 := by omega
  refine phiR_congr hw ?_ ?_
  · intro d hd
    rw [raw, cols, cols, dite_eq_left (small d hd), dite_eq_left (large d hd)]
    let c : Fin b := ⟨2 * d + 1, by omega⟩
    let c' : Fin (2 * net.K T) := ⟨2 * d + 1, by omega⟩
    trans Z ξ c'
    · exact Fin.append_left u (fun i : Fin b => H i fun l => u (Fin.castLE i.isLt.le l)) c
    · symm
      exact Fin.append_left (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
        Z ξ (Fin.castLE i.isLt.le l)) c'
  · intro d hd
    rw [regR, events, events, dite_eq_left (small d hd), dite_eq_left (large d hd)]
    let c : Fin b := ⟨2 * d, by omega⟩
    let c' : Fin (2 * net.K T) := ⟨2 * d, by omega⟩
    exact (Fin.append_right u (fun i : Fin b => H i fun l => u (Fin.castLE i.isLt.le l)) c).trans
      (Fin.append_right (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
        Z ξ (Fin.castLE i.isLt.le l)) c').symm

/-- Probe all slots including free-vector draws in the interleaved program. -/
private lemma probe_slots (hp : net.Poly) (hw : net.WF)
    (a : Fin (net.nMat T) → Bool → ℝ) (x : Fin (net.nMat T) → Bool → net.Noise T) :
    ∃ ξ, ∀ j, j < net.K T → let η := x (net.pMat T j) (net.pTr j)
      net.raw T ξ j = a (net.pMat T j) (net.pTr j) * net.phiR (net.raw T η) (net.regR T η) j := by
  have hφ := jointPL_phiMF (net.frozenR T) (Programs.Outer.frz_pl _ _ hp.kernPL _)
  obtain ⟨ξ, hξ⟩ := probe_classes (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
    hφ jointPL_psi0 (momentFree_phiMF _) a x
  refine ⟨ξ, fun j hj => ?_⟩
  have h : 2 * j + 1 < 2 * net.K T := by omega
  let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T)
    (net.frozenR T)
  have e : net.raw T ξ j = Z ξ ⟨2 * j + 1, h⟩ := by
    rw [raw, cols, dite_eq_left (by omega)]
    exact Fin.append_left (Z ξ) (fun i : Fin (2 * net.K T) => net.frozenR T i fun l =>
      Z ξ (Fin.castLE i.isLt.le l)) ⟨_, h⟩
  have eq := hξ _ h
  simp only [matM, trM, inpM, dite_eq_left h.le, sigM, ite_eq_right (show ¬(2 * j + 1) % 2 = 0 by omega),
    one_mul, phiMF, show (2 * j + 1) / 2 = j by omega] at eq
  exact e.trans (eq.trans (congrArg (_ * ·) (phi_odd hw hj _)))

/-- Reach all the probes at once. The actual history of every learned offset is retained. -/
theorem probe (hp : net.Poly) (hw : net.WF) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) :
    ∃ ξ, net.Probe T w a x ξ := by
  let extend {α : Type} [Zero α] (f : Mat → Bool → α) (g : Vec → α) (m : Fin (net.nMat T)) (b : Bool) :=
    if h : m.val < Fintype.card Mat then f ((Fintype.equivFin Mat).symm ⟨m, h⟩) b
    else if h : m.val - Fintype.card Mat < Fintype.card Vec then
      g ((Fintype.equivFin Vec).symm ⟨m.val - Fintype.card Mat, h⟩) else 0
  obtain ⟨ξ, hξ⟩ := probe_slots hp hw (extend a w) (extend x (fun _ => 0))
  refine ⟨ξ, fun v => ?_, fun {i k e t} hi ht => ?_, fun {i k e t} hi ht => ?_⟩
  · have h := hξ _ (vslot_lt_K T v)
    have hm : net.pMat T (net.vslot v) = net.freshIdx T (net.vslot v) := by
      simp only [pMat, lab_vslot]
    simp only [phiR, lab_vslot, hm, mul_one, extend, freshIdx, min_eq_left
      (vslot_lt_K (net := net) T v).le] at h
    simpa [vslot] using h
  · simpa [pMat_fwd T hi, pTr_fwd hi, phiR, lab_slot, hi, extend, matIdx, productRow, decode, raw, regR, fullR] using
      hξ _ (slot_lt_K ht i)
  · simpa [pMat_bwd T hi, pTr_bwd hi, phiR, lab_slot, hi, extend, matIdx, productRow, decode, raw, regR, fullR] using
      hξ _ (slot_lt_K ht i)

end TensorEngine.Programs.AdamNet.Net
