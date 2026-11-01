/- Exact state histories used to prove compact equicontinuity of nonlinear training. -/
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityMatrix
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityAlgebra
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityOps
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityBounds
import TensorEngine.Proofs.LearningRateTransfer.BackpropUI
import TensorEngine.Proofs.LearningRateTransfer.TrainUniformBounds
import TensorEngine.Proofs.NetLaw.Lemmas

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.TrainEquicont

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep

variable (act dact dl : ℝ → ℝ) (T t n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (η : ℝ)

abbrev h1 := netH1 (tState act dact dl η T Ws t).1 ![1, 0]
abbrev h2 := netH2 act (tState act dact dl η T Ws t).2.1
  (tState act dact dl η T Ws t).1 ![1, 0]
abbrev readout := (tState act dact dl η T Ws t).2.2
abbrev output := netOut act (tState act dact dl η T Ws t).2.1
  (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
abbrev delta := netDelta2 act dact dl (tState act dact dl η T Ws t).2.1
  (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
abbrev backprop := netDx1 act dact dl (tState act dact dl η T Ws t).2.1
  (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]

lemma output_eq_avg : output act dact dl T t n Ws η =
    (∑ i, readout act dact dl T t n Ws η i * act (h2 act dact dl T t n Ws η i)) / n := by
  rw [output, netOut_apply, mul_one_div]

lemma delta_eq (i : Fin n) : delta act dact dl T t n Ws η i =
    dl (output act dact dl T t n Ws η) *
      (readout act dact dl T t n Ws η i * dact (h2 act dact dl T t n Ws η i)) := by
  unfold delta netDelta2
  ring

lemma h1_succ (i : Fin n) : h1 act dact dl T (t + 1) n Ws η i =
    h1 act dact dl T t n Ws η i - η *
      (backprop act dact dl T t n Ws η i * dact (h1 act dact dl T t n Ws η i)) := by
  have hn : 0 < n := Nat.zero_lt_of_lt i.isLt
  have h := step_h1 act dact dl hn (tState act dact dl η T Ws t).2.1
    (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 η i
  simpa only [h1, backprop, tState, mul_assoc] using h

lemma readout_succ (i : Fin n) : readout act dact dl T (t + 1) n Ws η i =
    readout act dact dl T t n Ws η i - η *
      (dl (output act dact dl T t n Ws η) * act (h2 act dact dl T t n Ws η i)) := by
  have hn : 0 < n := Nat.zero_lt_of_lt i.isLt
  have h := step_v act dl hn (tState act dact dl η T Ws t).2.1
    (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 η i
  simpa only [readout, output, h2, tState, mul_assoc] using h

lemma h2_history (ht : t ≤ T) (i : Fin n) : h2 act dact dl T t n Ws η i =
    Ops.linear (1 / Real.sqrt n) (blk Ws 0) (fun j => act (h1 act dact dl T t n Ws η j)) i -
      η * ∑ s : Fin t,
        ((∑ j, act (h1 act dact dl T s n Ws η j) * act (h1 act dact dl T t n Ws η j)) / n) *
          delta act dact dl T s n Ws η i := by
  have hi := tInv_all (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) t ht
  rw [h2, netH2_apply, hi.2.2.1]
  simp only [Ops.linear_apply]
  congr 2
  apply sum_congr rfl
  intro s _
  have hs := tInv_all (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) s (s.isLt.le.trans ht)
  simp_rw [h1, hs.1, delta, tInv_delta2 (s.isLt.le.trans ht) hs]

lemma backprop_history (ht : t ≤ T) (i : Fin n) : backprop act dact dl T t n Ws η i =
    Ops.linearT (1 / Real.sqrt n) (blk Ws 0) (delta act dact dl T t n Ws η) i -
      η * ∑ s : Fin t,
        ((∑ j, delta act dact dl T s n Ws η j * delta act dact dl T t n Ws η j) / n) *
          act (h1 act dact dl T s n Ws η i) := by
  have hi := tInv_all (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) t ht
  rw [backprop, netDx1_apply, hi.2.2.2]
  simp only [Ops.linearT_apply]
  congr 2
  apply sum_congr rfl
  intro s _
  have hs := tInv_all (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) s (s.isLt.le.trans ht)
  simp_rw [h1, hs.1, delta, tInv_delta2 (s.isLt.le.trans ht) hs]

lemma h1_zero : h1 act dact dl T 0 n Ws η =
    gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ := by
  have h := tG_zero_eq_gaussianColumn act dact dl η T n Ws
  funext i
  simpa only [h1, tState, netH1_apply, Fin.sum_univ_two, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_fin_one, mul_one, mul_zero, add_zero] using congrFun h i

lemma readout_zero : readout act dact dl T 0 n Ws η =
    gaussianColumn Ws ⟨2, by unfold tK bsz; omega⟩ :=
  tG_one_eq_gaussianColumn act dact dl η T n Ws

structure StateRegular (I : Set ℝ) (t : ℕ) : Prop where
  first : MsEquicont I (h1 act dact dl T t)
  last : MsEquicont I (readout act dact dl T t)
  second : MsEquicont I (h2 act dact dl T t)
  out : MsEquicont I (fun n Ws η _ => output act dact dl T t n Ws η)
  delta : MsEquicont I (delta act dact dl T t)
  backward : MsEquicont I (backprop act dact dl T t)

variable {act dact dl T}

/-- The actual training recursion is equicontinuous once its elementary readout
envelopes are supplied. The backward tails are obtained from the executed-program
limit theorem and upgraded uniformly only after backward equicontinuity is proved. -/
theorem regular_of_envelopes {I : Set ℝ} (hI : IsCompact I) {κ b : ℝ}
    (hκ : 0 ≤ κ) (hb : 0 ≤ b)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hIb : ∀ η ∈ I, |η| ≤ b)
    (hvUI : ∀ t ≤ T, UniformEmpUI I (readout act dact dl T t))
    (hδB : ∀ t ≤ T, UniformMsBound I (delta act dact dl T t))
    (hDB : ∀ t ≤ T, UniformMsBound I
      (fun n Ws η _ => dl (output act dact dl T t n Ws η))) :
    ∀ t ≤ T, StateRegular act dact dl T I t := by
  have haB (s : ℕ) : UniformMsBound I
      (fun n Ws η i => act (h1 act dact dl T s n Ws η i)) :=
    UniformMsBound.bounded (fun _ _ _ _ _ => hab _)
  have ha2B (s : ℕ) : UniformMsBound I
      (fun n Ws η i => act (h2 act dact dl T s n Ws η i)) :=
    UniformMsBound.bounded (fun _ _ _ _ _ => hab _)
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    intro ht
    have hfirstlast : MsEquicont I (h1 act dact dl T t) ∧
        MsEquicont I (readout act dact dl T t) := by
      cases t with
      | zero =>
        constructor
        · exact (MsEquicont.constant (fun n Ws => gaussianColumn Ws
            (⟨1, by unfold tK bsz; omega⟩ : Fin (tK T + 1)))).congr
            (fun n Ws η _ => (h1_zero act dact dl T n Ws η).symm)
        · exact (MsEquicont.constant (fun n Ws => gaussianColumn Ws
            (⟨2, by unfold tK bsz; omega⟩ : Fin (tK T + 1)))).congr
            (fun n Ws η _ => (readout_zero act dact dl T n Ws η).symm)
      | succ s =>
        have hs : s < T := Nat.lt_of_succ_le ht
        have hr := ih s (Nat.lt_succ_self s) hs.le
        have hdxUI : UniformEmpUI I (backprop act dact dl T s) :=
          uniformEmpUI_of_msEquicont hI hr.backward (fun η _ =>
            tState_dx1_empUI ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ η T hs)
        have hp := hr.backward.mul_bounded (hr.first.lipschitz hκ hd) hdxUI
          (fun _ _ _ _ _ => hdb _)
        have hpb := hdxUI.toUniformMsBound.mul_bounded
          (G := fun n Ws η i => dact (h1 act dact dl T s n Ws η i))
          hκ (fun _ _ _ _ _ => hdb _)
        have hU := hr.first.sub (hp.param_mul hpb hb hIb)
        have hq := hr.out.lipschitz hκ hl
        have hv := hq.scalar_mul (hr.second.lipschitz hκ ha) (hDB s hs.le) (ha2B s)
        have hvb := (hDB s hs.le).scalar_mul (ha2B s)
        have hV := hr.last.sub (hv.param_mul hvb hb hIb)
        exact ⟨hU.congr (fun n Ws η _ => by funext i; exact (h1_succ act dact dl T s n Ws η i).symm),
          hV.congr (fun n Ws η _ => by funext i; exact (readout_succ act dact dl T s n Ws η i).symm)⟩
    have hfirst := hfirstlast.1
    have hlast := hfirstlast.2
    have hact := hfirst.lipschitz hκ ha
    have hsecond : MsEquicont I (h2 act dact dl T t) := by
      have hbase := hact.matrix 0 false
      have hterm (s : Fin t) : MsEquicont I (fun n Ws η i =>
          ((∑ j, act (h1 act dact dl T s n Ws η j) * act (h1 act dact dl T t n Ws η j)) / n) *
            delta act dact dl T s n Ws η i) := by
        have hs := ih s s.isLt (s.isLt.le.trans ht)
        exact ((hs.first.lipschitz hκ ha).inner hact (haB s) (haB t)).scalar_mul
          hs.delta ((haB s).inner (haB t)) (hδB s (s.isLt.le.trans ht))
      have htermb (s : Fin t) : UniformMsBound I (fun n Ws η i =>
          ((∑ j, act (h1 act dact dl T s n Ws η j) * act (h1 act dact dl T t n Ws η j)) / n) *
            delta act dact dl T s n Ws η i) :=
        ((haB s).inner (haB t)).scalar_mul (hδB s (s.isLt.le.trans ht))
      have hsum := MsEquicont.finset_sum univ _ (fun s _ => hterm s)
      have hsumb := UniformMsBound.finset_sum univ _ (fun s _ => htermb s)
      exact (hbase.sub (hsum.param_mul hsumb hb hIb)).congr
        (fun n Ws η _ => by funext i; exact (h2_history act dact dl T t n Ws η ht i).symm)
    have hout : MsEquicont I (fun n Ws η _ => output act dact dl T t n Ws η) := by
      have h := hlast.inner (hsecond.lipschitz hκ ha) (hvUI t ht).toUniformMsBound (ha2B t)
      exact h.congr (fun n Ws η _ => by funext i; exact (output_eq_avg act dact dl T t n Ws η).symm)
    have hdelta : MsEquicont I (delta act dact dl T t) := by
      have hp := hlast.mul_bounded (hsecond.lipschitz hκ hd) (hvUI t ht)
        (fun _ _ _ _ _ => hdb _)
      have hpb := (hvUI t ht).toUniformMsBound.mul_bounded
        (G := fun n Ws η i => dact (h2 act dact dl T t n Ws η i))
        hκ (fun _ _ _ _ _ => hdb _)
      exact ((hout.lipschitz hκ hl).scalar_mul hp (hDB t ht) hpb).congr
        (fun n Ws η _ => by funext i; exact (delta_eq act dact dl T t n Ws η i).symm)
    have hback : MsEquicont I (backprop act dact dl T t) := by
      have hbase := hdelta.matrix 0 true
      have hterm (s : Fin t) : MsEquicont I (fun n Ws η i =>
          ((∑ j, delta act dact dl T s n Ws η j * delta act dact dl T t n Ws η j) / n) *
            act (h1 act dact dl T s n Ws η i)) := by
        have hs := ih s s.isLt (s.isLt.le.trans ht)
        exact (hs.delta.inner hdelta (hδB s (s.isLt.le.trans ht)) (hδB t ht)).scalar_mul
          (hs.first.lipschitz hκ ha) ((hδB s (s.isLt.le.trans ht)).inner (hδB t ht)) (haB s)
      have htermb (s : Fin t) : UniformMsBound I (fun n Ws η i =>
          ((∑ j, delta act dact dl T s n Ws η j * delta act dact dl T t n Ws η j) / n) *
            act (h1 act dact dl T s n Ws η i)) :=
        ((hδB s (s.isLt.le.trans ht)).inner (hδB t ht)).scalar_mul (haB s)
      have hsum := MsEquicont.finset_sum univ _ (fun s _ => hterm s)
      have hsumb := UniformMsBound.finset_sum univ _ (fun s _ => htermb s)
      exact (hbase.sub (hsum.param_mul hsumb hb hIb)).congr
        (fun n Ws η _ => by funext i; exact (backprop_history act dact dl T t n Ws η ht i).symm)
    exact ⟨hfirst, hlast, hsecond, hout, hdelta, hback⟩

/-- Every finite executed training trajectory has a deterministic mean-square
modulus on compact learning-rate sets outside events of vanishing probability.
All probabilistic envelopes are consequences of the original Gaussian law. -/
theorem tState_regular {I : Set ℝ} (hI : IsCompact I) {κ b : ℝ}
    (hκ : 0 ≤ κ) (hb : 0 ≤ b)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hIb : ∀ η ∈ I, |η| ≤ b) : ∀ t ≤ T, StateRegular act dact dl T I t :=
  regular_of_envelopes hI hκ hb ha hd hl hab hdb hIb
    (fun t _ => TrainBounds.tState_readout_uniformEmpUI hκ hab hdb hl hl0 T t hIb hb)
    (fun t _ => TrainBounds.tState_delta2_uniformMsBound hκ hab hdb hl hl0 T t hIb)
    (fun t _ => TrainBounds.tState_derivative_uniformMsBound hκ hab hdb hl hl0 T t hIb)

end TensorEngine.LearningRateTransfer.TrainEquicont

#print axioms TensorEngine.LearningRateTransfer.TrainEquicont.regular_of_envelopes
#print axioms TensorEngine.LearningRateTransfer.TrainEquicont.tState_regular
