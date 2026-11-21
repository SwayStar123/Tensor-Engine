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

/-- Decoding commutes with every program prefix and every scalar, including its final read. -/
theorem execute_decode (N : C → ℕ) (W : WIdx S N → ℝ) :
    (∀ k, D ≤ k → k ≤ T → ∀ c (j : Fin (N c)),
      history S c (E.run N (E.sample N W) k) j =
        E.decode c (history S c (execute E.encoded N W k) j)) ∧
    ∀ b ≤ T, E.moment N (E.sample N W) b = outMoment E.encoded N W b := by
  sorry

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
