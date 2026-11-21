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
  classical
  have hhist {k : ℕ} (G : E.Sample N → Fin k → ℕ → ℝ)
      (hG : ∀ t i, Measurable fun q => G q t i) (d : C) (i : ℕ) :
      Measurable (fun q => history E.body d (G q) i) := by
    refine measurable_pi_iff.2 fun t => ?_
    unfold history
    split_ifs
    · exact hG t i
    · exact measurable_const
  -- Each register reads only earlier registers and a restricted prefix of the history.
  have hscalar {k : ℕ} (G : E.Sample N → Fin k → ℕ → ℝ)
      (hG : ∀ t i, Measurable fun q => G q t i) :
      ∀ b, b ≤ k → b < T → Measurable (fun q => moments E.body N (G q) b) := by
    intro b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb hbT
      conv =>
        enter [1, q]
        rw [moments, dif_pos hb]
      refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
      have hprev : Measurable (fun q => fun a : Fin b => moments E.body N (G q) a) :=
        measurable_pi_iff.2 fun a => ih a a.isLt (a.isLt.le.trans hb) (a.isLt.trans hbT)
      exact (P.continuous_moment hbT).measurable.comp (hprev.prodMk
        (hhist (fun q t => G q (Fin.castLE hb t)) (fun t j => hG (Fin.castLE hb t) j)
          (E.body.momentClass b) i))
  have hpad {a : ℕ} (x : E.Sample N → Fin a → ℝ) (i : ℕ)
      (hx : ∀ j, Measurable fun q => x q j) : Measurable (fun q => eg (x q) i) :=
    (Programs.continuous_eg (k := a) i).measurable.comp (measurable_pi_iff.2 hx)
  -- Only entries outside the reserved seed labels are read from the weight sample.
  let W (q : E.Sample N) (z : WIdx S N) : ℝ :=
    if h : ∀ s : Fin D, z.1 ≠ S.mat s then q.2 ⟨z, h⟩ else 0
  have hW (z : WIdx S N) : Measurable (fun q => W q z) := by
    unfold W
    split_ifs with h
    · exact (measurable_pi_apply (⟨z, h⟩ : Weight (S := S) (D := D) N)).comp measurable_snd
    · exact measurable_const
  have hrun : ∀ k ≤ T, ∀ (t : Fin k) (i : ℕ), Measurable (fun q => E.run N q k t i) := by
    intro k
    induction k with
    | zero => exact fun _ t => t.elim0
    | succ k ih =>
      intro hk t i
      have hkT : k < T := Nat.lt_of_succ_le hk
      have hG := ih hkT.le
      refine Fin.lastCases ?_ (fun t => ?_) t
      · simp only [run, Fin.snoc_last]
        by_cases hseed : k < D
        · simp only [dif_pos hseed]
          apply hpad
          intro j
          let s := E.slot.symm ⟨k, hseed⟩
          exact (measurable_pi_apply s.2).comp ((measurable_pi_apply j).comp
            ((measurable_pi_apply s.1).comp measurable_fst))
        · simp only [dif_neg hseed]
          change Measurable (fun q => next E.body N (W q) (E.run N q k) i)
          have hI (j : ℕ) : Measurable (fun q => input E.body N (E.run N q k) j) :=
            (P.continuous_input hkT).measurable.comp
              ((measurable_pi_iff.2 fun b : Fin k =>
                hscalar (fun q => E.run N q k) hG b b.isLt.le (b.isLt.trans hkT)).prodMk
                (hhist (fun q => E.run N q k) hG (E.body.inputClass k) j))
          -- Both matrix orientations sum products of a weight entry and a measurable input.
          unfold next
          split_ifs
          all_goals
            apply hpad
            intro j
            simp only [Ops.linear_apply, Ops.linearT_apply, matrix]
            refine Measurable.mul (Finset.measurable_sum _ fun l _ => ?_) measurable_const
            first
            | exact (hI _).mul (hW _)
            | exact (hW _).mul (hI _)
      · simpa only [run, Fin.snoc_castSucc] using hG t i
  -- Each scalar in the final test is computed using its own execution prefix.
  have hregs : Measurable (fun q => fun b : Fin T => E.moment N q b) :=
    measurable_pi_iff.2 fun b => hscalar (fun q => E.run N q b) (hrun b b.isLt.le) b le_rfl b.isLt
  unfold average empiricalAverage
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  exact hf.measurable.comp (hregs.prodMk (hhist _ (hrun T le_rfl) c i))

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
