import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.VarDim

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.ClassSeeds

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T)

open scoped Classical in
/-- Actual input slots read sampled vectors, and every subsequent instruction executes the original dense primitive. -/
def run (N : C → ℕ) (q : E.Sample N) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let G := run N q k
    Fin.snoc G (if hk : k < D then
      let s := E.slot.symm ⟨k, hk⟩
      eg (fun j => q.1 s.1 j s.2)
    else next E.body N (fun i => if h : ∀ s : Fin D, i.1 ≠ S.mat s then q.2 ⟨i, h⟩ else 0) G)

theorem run_cast (N : C → ℕ) (q : E.Sample N) {b k : ℕ} (hb : b ≤ k) (i : Fin b) :
    E.run N q k (Fin.castLE hb i) = E.run N q b i := by
  induction k, hb using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
    change E.run N q (k + 1) (Fin.castSucc (Fin.castLE hk i)) = _
    simpa only [run, Fin.snoc_castSucc] using ih

def moment (N : C → ℕ) (q : E.Sample N) (b : ℕ) : ℝ :=
  moments E.body N (E.run N q b) b

def average (N : C → ℕ) (q : E.Sample N) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : ℝ :=
  empiricalAverage S N (E.run N q T) c (f (fun b => E.moment N q b))

private theorem history_decode_of_suffix (N : C → ℕ) (W : WIdx S N → ℝ) {k : ℕ} (hd : D ≤ k)
    (hsuffix : ∀ i : Fin k, D ≤ i.val → E.run N (E.sample N W) k i = execute E.encoded N W k i)
    (c : C) (j : Fin (N c)) :
    history S c (E.run N (E.sample N W) k) j = E.decode c (history S c (execute E.encoded N W k) j) := by
  classical
  let H := execute E.encoded N W
  have hclass (s : Fin D) : S.outputClass s.val = (E.slot.symm s).1 := by
    rw [Spec.outputClass, E.forward s]
    exact E.target_eq s
  -- Every seed coordinate used by this affine row still has its value at the end of the seed block.
  have hraw (l : Fin (E.dim c)) :
      eg (history S c (H k) j) (E.slot ⟨c, l⟩) = E.rawRows N W c j l := by
    let t := E.slot ⟨c, l⟩
    have ht : t.val < k := t.isLt.trans_le hd
    have htc : S.outputClass t.val = c := by simpa only [t, Equiv.symm_apply_apply] using hclass t
    rw [eg, dif_pos ht]
    change (if S.outputClass t.val = c then H k ⟨t.val, ht⟩ j else 0) = H D t j
    rw [if_pos htc]
    exact congrFun ((execute_at E.encoded N W (⟨t.val, ht⟩ : Fin k)).trans
      (execute_at E.encoded N W t).symm) j
  funext i
  by_cases hi : i.val < D
  · let s : Fin D := ⟨i.val, hi⟩
    change (if S.outputClass i.val = c then E.run N (E.sample N W) k i j else 0) =
      E.decode c (history S c (H k) j) i
    rw [decode, dif_pos hi]
    by_cases hc : (E.slot.symm s).1 = c
    · subst c
      -- The native run inserted the sampled affine coordinate at instruction i.
      have hrun : E.run N (E.sample N W) k i =
          eg (fun u => (E.sample N W).1 (E.slot.symm s).1 u (E.slot.symm s).2) := by
        calc
          _ = E.run N (E.sample N W) (i.val + 1) (Fin.last i.val) :=
            E.run_cast N (E.sample N W) i.isLt (Fin.last i.val)
          _ = _ := by rw [run, Fin.snoc_last, dif_pos hi]
      rw [if_pos (hclass s), if_pos rfl, hrun]
      simp_rw [hraw]
      simp only [eg, dif_pos j.isLt, sample, Pi.add_apply, Matrix.mulVec, dotProduct]
    · have hother : S.outputClass i.val ≠ c := fun h => hc ((hclass s).symm.trans h)
      rw [if_neg hother, if_neg hc]
  · rw [decode, dif_neg hi]
    simp only [history, hsuffix i (Nat.le_of_not_gt hi)]

/-- Decoding commutes with every program prefix and every scalar, including its final read. -/
theorem execute_decode (N : C → ℕ) (W : WIdx S N → ℝ) :
    (∀ k, D ≤ k → k ≤ T → ∀ c (j : Fin (N c)),
      history S c (E.run N (E.sample N W) k) j =
        E.decode c (history S c (execute E.encoded N W k) j)) ∧
    ∀ b ≤ T, E.moment N (E.sample N W) b = outMoment E.encoded N W b := by
  classical
  let q := E.sample N W
  let G := E.run N q
  let H := execute E.encoded N W
  -- At the last stage there is still a scalar read, but no following multiplication.
  have stages (k : ℕ) (hk : k ≤ T) :
      (D ≤ k → ∀ c (j : Fin (N c)), history S c (G k) j = E.decode c (history S c (H k) j)) ∧
      E.moment N q k = outMoment E.encoded N W k ∧
      (D ≤ k → k < T → G (k + 1) (Fin.last k) = next E.encoded N W (H k)) := by
    revert hk
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro hk
      -- Read each earlier program output at the instruction that appended it.
      have hsuffix (i : Fin k) (hi : D ≤ i.val) : G k i = H k i := by
        calc
          _ = G (i.val + 1) (Fin.last i.val) := E.run_cast N q i.isLt (Fin.last i.val)
          _ = next E.encoded N W (H i.val) :=
            (ih i.val i.isLt (i.isLt.le.trans hk)).2.2 hi (i.isLt.trans_le hk)
          _ = H k i := (execute_at E.encoded N W i).symm
      have row (hd : D ≤ k) (c : C) (j : Fin (N c)) :
          history S c (G k) j = E.decode c (history S c (H k) j) :=
        history_decode_of_suffix E N W hd hsuffix c j
      -- Each register in the current history reads only its own prefix.
      have regs : (fun b : Fin k => moments E.body N (G k) b) =
          fun b : Fin k => outMoment E.encoded N W b := by
        funext b
        exact (moments_congr E.body N (G k) (G b.val) b.val b.isLt.le le_rfl
          (fun t => E.run_cast N q b.isLt.le t)).trans (ih b.val b.isLt (b.isLt.le.trans hk)).2.1
      refine ⟨row, ?_, ?_⟩
      · rw [moment, moments, dite_eq_left le_rfl, outMoment_eq]
        apply congrArg (fun x : ℝ => x / (N (S.momentClass k) : ℝ))
        apply Finset.sum_congr rfl
        intro j _
        change (if k < D then 0 else S.ψ k (fun b => moments E.body N (G k) b)
            (history S (S.momentClass k) (G k) j)) =
          (if k < D then 0 else S.ψ k (fun b => outMoment E.encoded N W b)
            (E.decode (S.momentClass k) (history S (S.momentClass k) (H k) j)))
        by_cases h : k < D
        · simp only [if_pos h]
        · simp only [if_neg h, regs, row (Nat.le_of_not_gt h) (S.momentClass k) j]
      · intro hd ht
        have hnot : ¬ k < D := not_lt.mpr hd
        have hin (j : Fin (N (S.inputClass k))) : input E.body N (G k) j = input E.encoded N (H k) j := by
          rw [input_execute E.encoded N W k j.val]
          change E.body.σ k * (if k < D then 1 else S.φ k (fun b => moments E.body N (G k) b)
              (history S (S.inputClass k) (G k) j)) =
            E.body.σ k * (if k < D then 1 else S.φ k (fun b => outMoment E.encoded N W b)
              (E.decode (S.inputClass k) (history S (S.inputClass k) (H k) j)))
          simp only [if_neg hnot, regs, row hd (S.inputClass k) j]
        let weights : WIdx S N → ℝ := fun i => if h : ∀ s : Fin D, i.1 ≠ S.mat s then q.2 ⟨i, h⟩ else 0
        -- Every entry of this matrix belongs to the complementary weight sample.
        have hmat : matrix E.body weights (E.body.mat k) = matrix E.encoded W (E.encoded.mat k) := by
          funext i j
          change (if h : ∀ s : Fin D, S.mat k ≠ S.mat s then W ⟨S.mat k, i, j⟩ else 0) = W ⟨S.mat k, i, j⟩
          exact dif_pos (E.reserved ⟨k, ht⟩ hd)
        calc
          _ = next E.body N weights (G k) := by simp only [G, run, Fin.snoc_last, dif_neg hnot, weights]
          _ = next E.encoded N W (H k) := by
            unfold next
            simp only [hmat]
            change (if S.tr k then _ else _) = (if S.tr k then _ else _)
            -- Both orientations read the agreed input vector in the matrix's input class.
            by_cases ho : S.tr k = true
            · simp only [if_pos ho]
              refine congrArg (fun v => eg (Ops.linearT (factor S N (S.mat k)) (matrix S W (S.mat k)) v)) ?_
              funext i
              exact hin ⟨i.val, by simpa only [Spec.inputClass, if_pos ho] using i.isLt⟩
            · simp only [if_neg ho]
              refine congrArg (fun v => eg (Ops.linear (factor S N (S.mat k)) (matrix S W (S.mat k)) v)) ?_
              funext i
              exact hin ⟨i.val, by simpa only [Spec.inputClass, if_neg ho] using i.isLt⟩
  exact ⟨fun k hd hk => (stages k hk).1 hd, fun b hb => (stages b hb).2.1⟩

/-- Freezing the seed block into each read preserves joint PL, including the terminal register. -/
theorem encoded_pl {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T) :
    (∃ L' p', FeedbackPLProgram E.encoded T L' p') ∧ E.encoded.MomentPL T := by
  sorry

/-- TP2 parity is tested on the actual input and weight sample, with all scalar reads recomputed. -/
def BPLike [Fintype C] (rd : Fin S.M → Bool) : Prop :=
  (∀ c i, rd (S.mat (E.slot ⟨c, i⟩)) = true → E.mean c i = 0) ∧
  (∀ c i j, rd (S.mat (E.slot ⟨c, i⟩)) ≠ rd (S.mat (E.slot ⟨c, j⟩)) → E.cov c i j = 0) ∧
  ∀ k < T, D ≤ k → (rd (S.mat k) = true → S.tr k = false) ∧
    ∀ N : C → ℕ, (∀ c, 0 < N c) → ∀ᵐ q ∂(E.sampleLaw N),
      let q' : E.Sample N :=
        (fun c j i => if rd (S.mat (E.slot ⟨c, i⟩)) then -(q.1 c j i) else q.1 c j i,
         fun z => if rd z.val.1 then -(q.2 z) else q.2 z)
      ∀ j : Fin (N (S.inputClass k)), input E.body N (E.run N q' k) j =
        pm (S.tr k) * input E.body N (E.run N q k) j

/-- The Gaussian readout reflection lifts semantic BP parity to the fresh-matrix execution. -/
theorem encoded_bplike [Fintype C] {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
    (rd : Fin S.M → Bool) (hBP : E.BPLike rd) : E.encoded.BPLikeFeedback rd T := by
  sorry

/-- The finite statistic under the product law is measurable even at profiles with empty CDCs. -/
theorem measurable_average {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
    (N : C → ℕ) (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ)
    (hf : Continuous (fun w : (Fin T → ℝ) × (Fin T → ℝ) => f w.1 w.2)) :
    Measurable (fun q => E.average N q c f) := by
  sorry

theorem average_sample (N : C → ℕ) (W : WIdx S N → ℝ) (c : C)
    (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) :
    E.average N (E.sample N W) c f =
      E.encoded.feedbackAverage N W T c (fun m u => f m (E.decode c u)) := by
  obtain ⟨hrow, hm⟩ := E.execute_decode N W
  -- Restrict the scalar identity to the registers available to the final test.
  have hregisters : (fun b : Fin T => E.moment N (E.sample N W) b.val) =
      (fun b : Fin T => outMoment E.encoded N W b.val) := by
    funext b
    exact hm b.val b.isLt.le
  unfold average Spec.feedbackAverage empiricalAverage
  rw [hregisters]
  -- The two averages have the same denominator and their rows agree after decoding.
  apply congrArg (fun z : ℝ => z / (N c : ℝ))
  apply Finset.sum_congr rfl
  intro j _
  exact congrArg (f (fun b : Fin T => outMoment E.encoded N W b.val)) (hrow T E.prefix_le le_rfl c j)

end TensorEngine.VardimReal.ClassSeeds
