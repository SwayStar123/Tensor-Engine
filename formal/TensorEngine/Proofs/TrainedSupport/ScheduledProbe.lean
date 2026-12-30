/- Classwise control of the bare columns of the scheduled AdamW tape.
   A probe reads the *current* input, before applying retention to the output. -/
import TensorEngine.Proofs.TrainedSupport.Probe
import TensorEngine.Proofs.AdamNet.GaugeLimit

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open TensorEngine.Programs.Outer (matM trM sigM ordM frz rowF zRow ket)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec]
  {net : Net Tag Mat Vec} {σ : Schedule Mat Vec}

private lemma input_congr (hw : net.WF) {j : ℕ} {x y : Tape}
    (hu : ∀ i < j, x.1 i = y.1 i) (hz : ∀ i < j, x.2 i = y.2 i) :
    net.inputW σ j x = net.inputW σ j y := by
  rcases h : net.lab j with _ | ⟨a,t⟩
  · simp only [inputW, h]
  obtain rfl := slot_of_lab h
  have out (r : ℕ) (b : Tag) (hb : net.slot b r < net.slot a t) :
      net.outputW σ x r b = net.outputW σ y r b := by
    unfold outputW
    split <;> simp only [hu _ hb, hz _ hb]
  have vec (s : ℕ) (hs : s ≤ t) :
      (fun v => net.vecW σ x v s) = fun v => net.vecW σ y v s := by
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    funext v
    rw [vecW_eq, vecW_eq, initR_congr hu (fun w => vslot_lt_slot w a t)]
    congr 2
    refine Clock.offset_congr _ _ _ fun r hr => ?_
    have hlt := hr.trans_le hs
    have hf := funext fun b => out r b (slot_lt_slot_step hlt a b)
    have hm := funext fun b => momR_congr (net := net) hz (slot_lt_slot_step hlt a b)
    simp only [gradW, readW, hf, hm, ih r hr hlt.le]
  have read {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < net.N.rk a) :
      net.readW σ x t e = net.readW σ y t e := by
    unfold readW
    rw [vec t le_rfl]
    exact ev_congr hw _ (fun b hb => out t b (slot_lt_slot_rk hb t))
      (fun _ hb => momR_congr hz (slot_lt_slot_rk hb t)) he
  have hr := hw a
  simp only [inputW, h]
  cases hi : net.ins a <;> rw [hi] at hr <;> first | rfl | exact read hr

variable [Fintype Mat] (net) (σ)

abbrev frozenW (T : ℕ) := frz (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
  ordM (net.kernelW σ) (2 * net.K T)

def limitTape (T : ℕ) (ξ : net.Noise T) :=
  tape (2 * net.K T) (ket (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
    ordM (net.kernelW σ) (2 * net.K T) (2 * net.K T) ξ)

structure ProbeW (T : ℕ) (w : Vec → ℝ) (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T)
    (ξ : net.Noise T) : Prop where
  seed : ∀ v, (net.limitTape σ T ξ).1 (net.vslot v) = w v
  fwd : ∀ {i k e t}, net.ins i = .fwd k e → t ≤ T →
    (net.limitTape σ T ξ).1 (net.slot i t) = a k false * net.limitW σ T t e (x k false)
  bwd : ∀ {i k e t}, net.ins i = .bwd k e → t ≤ T →
    (net.limitTape σ T ξ).1 (net.slot i t) = a k true * net.limitW σ T t e (x k true)

variable {net σ} {T j : ℕ}

private lemma oddW (hw : net.WF) (hj : j < net.K T) (ξ : net.Noise T) :
    let b := 2 * j + 1
    let H := net.frozenW σ T
    let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T) H
    H b (fun c : Fin b => Z ξ (Fin.castLE (by omega) c)) =
      net.inputW σ j (net.limitTape σ T ξ) := by
  intro b H Z
  let hb : b ≤ 2 * net.K T := by omega
  let u := fun c : Fin b => Z ξ (Fin.castLE hb c)
  have he : ordM b = 0 := ite_eq_right (by omega)
  change net.frozenW σ T b u = _
  rw [frozenW, Programs.Outer.frz_eq, Programs.Outer.vlim_of_order_zero _ he, kernelW, dite_eq_right (by omega),
    show b / 2 = j by omega]
  have small (d : ℕ) (hd : d < j) : d < b / 2 := by omega
  have large (d : ℕ) (hd : d < j) : d < 2 * net.K T / 2 := by omega
  refine input_congr hw ?_ ?_
  · intro d hd
    simp only [limitTape, tape]
    rw [cols, cols, dite_eq_left (small d hd), dite_eq_left (large d hd)]
    let c : Fin b := ⟨2 * d + 1, by omega⟩
    let c' : Fin (2 * net.K T) := ⟨2 * d + 1, by omega⟩
    trans Z ξ c'
    · exact Fin.append_left u (fun i : Fin b => H i fun l => u (Fin.castLE i.isLt.le l)) c
    · symm
      exact Fin.append_left (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
        Z ξ (Fin.castLE i.isLt.le l)) c'
  · intro d hd
    simp only [limitTape, tape]
    rw [events, events, dite_eq_left (small d hd), dite_eq_left (large d hd)]
    let c : Fin b := ⟨2 * d, by omega⟩
    let c' : Fin (2 * net.K T) := ⟨2 * d, by omega⟩
    exact (Fin.append_right u (fun i : Fin b => H i fun l => u (Fin.castLE i.isLt.le l)) c).trans
      (Fin.append_right (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
        Z ξ (Fin.castLE i.isLt.le l)) c').symm

/-- Probe all slots including free-vector draws in the interleaved program. -/
private lemma probe_slotsW (hp : net.Poly) (hw : net.WF)
    (a : Fin (net.nMat T) → Bool → ℝ) (x : Fin (net.nMat T) → Bool → net.Noise T) :
    ∃ ξ, ∀ j, j < net.K T → let η := x (net.pMat T j) (net.pTr j)
      (net.limitTape σ T ξ).1 j = a (net.pMat T j) (net.pTr j) * net.inputW σ j (net.limitTape σ T η) := by
  have hφ := jointPL_phiMF (net.frozenW σ T) (Programs.Outer.frz_pl _ _ (hp.kernelW σ) _)
  obtain ⟨ξ, hξ⟩ := probe_classes (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1)
    hφ jointPL_psi0 (momentFree_phiMF _) a x
  refine ⟨ξ, fun j hj => ?_⟩
  have h : 2 * j + 1 < 2 * net.K T := by omega
  let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T)
    (net.frozenW σ T)
  have e : (net.limitTape σ T ξ).1 j = Z ξ ⟨2 * j + 1, h⟩ := by
    simp only [limitTape, tape]
    rw [cols, dite_eq_left (by omega)]
    exact Fin.append_left (Z ξ) (fun i : Fin (2 * net.K T) => net.frozenW σ T i fun l =>
      Z ξ (Fin.castLE i.isLt.le l)) ⟨_, h⟩
  have eq := hξ _ h
  simp only [matM, trM, inpM, dite_eq_left h.le, sigM, ite_eq_right (show ¬(2 * j + 1) % 2 = 0 by omega),
    one_mul, phiMF, show (2 * j + 1) / 2 = j by omega] at eq
  exact e.trans (eq.trans (congrArg (_ * ·) (oddW (σ := σ) hw hj _)))

/-- Reach all the probes at once. The actual history of every learned offset is retained. -/
theorem probeW (σ : Schedule Mat Vec) (hp : net.Poly) (hw : net.WF) (w : Vec → ℝ)
    (a : Mat → Bool → ℝ) (x : Mat → Bool → net.Noise T) :
    ∃ ξ, net.ProbeW σ T w a x ξ := by
  let extend {α : Type} [Zero α] (f : Mat → Bool → α) (g : Vec → α) (m : Fin (net.nMat T)) (b : Bool) :=
    if h : m.val < Fintype.card Mat then f ((Fintype.equivFin Mat).symm ⟨m, h⟩) b
    else if h : m.val - Fintype.card Mat < Fintype.card Vec then
      g ((Fintype.equivFin Vec).symm ⟨m.val - Fintype.card Mat, h⟩) else 0
  obtain ⟨ξ, hξ⟩ := probe_slotsW (σ := σ) hp hw (extend a w) (extend x (fun _ => 0))
  refine ⟨ξ, fun v => ?_, fun {i k e t} hi ht => ?_, fun {i k e t} hi ht => ?_⟩
  · have h := hξ _ (vslot_lt_K T v)
    have hm : net.pMat T (net.vslot v) = net.freshIdx T (net.vslot v) := by
      simp only [pMat, lab_vslot]
    simp only [inputW, lab_vslot, hm, mul_one, extend, freshIdx, min_eq_left
      (vslot_lt_K (net := net) T v).le] at h
    simpa [vslot] using h
  · simpa [pMat_fwd T hi, pTr_fwd hi, inputW, lab_slot, hi, extend, matIdx, limitW, decodeW, limitTape] using
      hξ _ (slot_lt_K ht i)
  · simpa [pMat_bwd T hi, pTr_bwd hi, inputW, lab_slot, hi, extend, matIdx, limitW, decodeW, limitTape] using
      hξ _ (slot_lt_K ht i)

end TensorEngine.Programs.AdamNet.Net
