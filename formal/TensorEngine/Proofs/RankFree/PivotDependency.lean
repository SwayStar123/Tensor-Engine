-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PivotReplay
import TensorEngine.Proofs.RankFree.PivotTransport

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Scalar slots on which a gate is constant may all be erased at once. -/
lemma erase_unread_slots {a b : ℕ} (f : Kernel a b) (u : Row a) (θ : Row b) :
    f (u, fun j => if reads f j true then θ j else 0) = f (u, θ) := by
  apply kernel_eq_of_reads
  · exact fun _ _ => rfl
  · intro j hj
    exact if_pos hj

lemma substituted_gate_reads {k n : ℕ} {t : ℕ} (ht : t < k) (E : Fin n → Row k) :
    P.checkInput ht E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, ht⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l) := by
  funext i
  exact erase_unread_slots (P.φ k) _ _

/-- The substituted gate is a statistic of the executed rows and answers. -/
lemma substituted_gate_on_answers {k n t : ℕ} (ht : t < k) (E : Fin n → Row k) :
    P.checkInput ht E =
      P.substitutedOn ht (P.resRows k n E) (GenX.ansS P.mat P.tr P.input k E) := by
  rw [substituted_gate_reads]
  funext i
  simp only [Program.substitutedOn, Program.checkColumn, Program.resAnswer, Program.resPivot,
    Pi.sub_apply, Pi.smul_apply, smul_eq_mul, GenX.colOf, dite_eq_left ht]

/-- Erratum: omit the innovation only for the substituted input, not the entire scalar prefix. -/
lemma substituted_input_omits {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hs : P.SinglePivot S t k) (n : ℕ) :
    OmitsColumn t (P.checkInput (n := n) hs.opposite.1) := by
  have ht : t < k := hs.opposite.1
  have hX := input_measurable P S h
  have hG : Measurable (P.resRows k n) := GenX.measurable_resGen P.mat P.tr P.input hX k
  have hA : Measurable (fun E : Fin n → Row k => P.resAnswer E t) :=
    GenX.measurable_colOf_of (GenX.measurable_ansS P.mat P.tr P.input hX k) t
  have hc : Measurable (fun E : Fin n → Row k => P.checkColumn t E) :=
    (GenX.measurable_colOf_of hG t).sub
      ((measurable_pivot_from_rows P hX t hG).smul hA)
  refine ⟨?_, ?_⟩
  · change Measurable (fun E : Fin n → Row k => P.checkInput ht E)
    simp only [substituted_gate_reads]
    apply measurable_pi_iff.2
    intro i
    let j : Fin k := ⟨t, ht⟩
    have hu : Measurable (fun E : Fin n → Row k =>
        Function.update (P.resRows k n E i) j (P.checkColumn t E i)) := by
      change Measurable ((fun p : Row k × ℝ => Function.update p.1 j p.2) ∘
        fun E : Fin n → Row k => (P.resRows k n E i, P.checkColumn t E i))
      exact measurable_update'.comp (((measurable_pi_apply i).comp hG).prodMk
        ((measurable_pi_apply i).comp hc))
    have he : Measurable (fun E : Fin n → Row k => fun l : Fin (count L P.stage k) =>
        P.emp (P.resRows k n E) l) :=
      measurable_pi_iff.2 fun l => (P.emp_measurable S h n k l).comp hG
    exact (h.gate k hk).1.comp (hu.prodMk he)
  · intro E E' hE
    have hr := (resRows_agree_outside_pivot P hs hk le_rfl E E' hE).1
    have hc' := checkColumn_omit P ht E E' hE
    rw [substituted_gate_reads, substituted_gate_reads, hc']
    funext i
    apply kernel_eq_of_reads
    · intro j _
      by_cases hj : j = ⟨t, ht⟩
      · subst j
        simp only [Function.update_self]
      · simp only [Function.update_of_ne hj]
        exact hr j (fun he => hj (Fin.ext he)) i
    · intro l hl
      apply emp_eq_of_no_read_path P _ _ (fun i j hj => hr j hj i)
      apply hs.noScalarPath k l ht le_rfl
      simpa [Program.edge] using hl

/-- An input at use j only reads innovations at uses strictly before j. -/
private lemma res_input_eq_of_prefix {k n t j : ℕ} (hjt : j ≤ t) (ht : t < k)
    (E E' : Fin n → Row k)
    (hE : ∀ (i : Fin n) (a : Fin k), a.val < t → E i a = E' i a) :
    GenX.xin P.input (P.resRows k n E) j = GenX.xin P.input (P.resRows k n E') j := by
  unfold Program.resRows
  induction k generalizing t j with
  | zero => omega
  | succ k ih =>
    have htk : t ≤ k := Nat.le_of_lt_succ ht
    rw [StableDeg.xin_resGen_succ P.mat P.tr (hjt.trans htk),
      StableDeg.xin_resGen_succ P.mat P.tr (hjt.trans htk)]
    by_cases h : t < k
    · exact ih hjt h (initCol E) (initCol E') (fun i a ha => hE i a.castSucc ha)
    · have he : initCol E = initCol E' := by
        funext i a
        apply hE i a.castSucc
        exact a.isLt.trans_le (by omega)
      rw [he]

lemma projection_data_omits {k t : ℕ} (ht : t < k)
    (hX : GenX.Meas P.input) (n : ℕ) :
    OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => P.resDir E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t) := by
  have hm : Measurable (P.resRows k n) := GenX.measurable_resGen P.mat P.tr P.input hX k
  have hN : Measurable (fun E : Fin n → Row k => P.resPivot E t) :=
    measurable_pivot_from_rows P hX t hm
  have hD : Measurable (fun E : Fin n → Row k => P.resDir E t) :=
    measurable_gsDir (cls P.mat P.tr) (fun j => GenX.measurable_xin_of hX hm j) t
  have hP : Measurable (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t) :=
    measurable_pi_iff.2 fun _ =>
      GenX.measurable_projOut_of P.mat P.tr P.input hX hm measurable_const _ t
  have hin (E E' : Fin n → Row k) (h : ∀ (i : Fin n) (j : Fin k), j.val ≠ t → E i j = E' i j) :
      ∀ j ≤ t, GenX.xin P.input (P.resRows k n E) j =
        GenX.xin P.input (P.resRows k n E') j :=
    fun _ hj => res_input_eq_of_prefix P hj ht E E' (fun i a ha => h i a ha.ne)
  refine ⟨⟨hN, ?_⟩, ⟨hD, ?_⟩, ⟨hP, ?_⟩⟩
  · intro E E' h
    exact (gs_congr (cls P.mat P.tr) _ t (hin E E' h)).2.2.1
  · intro E E' h
    exact (gs_congr (cls P.mat P.tr) _ t (hin E E' h)).1
  · intro E E' h
    have hq (j : Fin t) :
        GenX.qd (cls P.mat P.tr) P.input (P.resRows k n E) j =
          GenX.qd (cls P.mat P.tr) P.input (P.resRows k n E') j := by
      unfold GenX.qd
      rw [(gs_congr (cls P.mat P.tr) _ j (fun a ha => hin E E' h a (ha.trans j.isLt.le))).1]
    funext v
    unfold GenX.projOut
    simp only [hq]

end TensorEngine.Programs.RankFree
