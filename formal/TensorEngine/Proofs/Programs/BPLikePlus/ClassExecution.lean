import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.VarDim
import TensorEngine.Proofs.Programs.Initial.BPLike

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

open GenX in
private theorem decoded_joint_pl {k : ℕ} (c : C) (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      f (fun b => v (Fin.castAdd k b)) (fun i => v (Fin.natAdd k i))) L p) :
    ∃ L' p', Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      f (fun b => v (Fin.castAdd k b)) (E.decode c (fun i => v (Fin.natAdd k i)))) L' p' := by
  -- The left half carries registers verbatim. Each decoded coordinate on the right is affine.
  have h := LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ (v : Fin (k + k) → ℝ) => Fin.append (fun b => v (Fin.castAdd k b))
      (E.decode c (fun i => v (Fin.natAdd k i))) r) fun r => by
      induction r using Fin.addCases with
      | left b =>
        simp only [Fin.append_left]
        exact plx_coord _
      | right i =>
        simp only [Fin.append_right, decode]
        by_cases hi : i.val < D
        · simp only [dif_pos hi]
          by_cases hc : (E.slot.symm ⟨i.val, hi⟩).1 = c
          · simp only [if_pos hc]
            exact (plx_const _).add (LocPL.finset_sum _ fun l _ =>
              (plx_const _).mul (plx_eg_right _))
          · simp only [if_neg hc]
            exact plx_const 0
        · simp only [dif_neg hi]
          exact plx_coord _
  simp only [Fin.append_left, Fin.append_right] at h
  exact Plx.pl h

private theorem encoded_feedback_pl {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) :
    ∃ L' p', FeedbackPLProgram E.encoded T L' p' := by
  classical
  -- Index the two kinds of reads together so that one bound covers the whole horizon.
  let read (i : Fin T × Bool) (m u : Fin i.1.val → ℝ) : ℝ :=
    if i.2 then E.encoded.σ i.1 * E.encoded.φ i.1 m u else E.encoded.ψ i.1 m u
  have hread (i : Fin T × Bool) : ∃ A q, Limits.PseudoLipschitz
      (fun v : Fin (i.1.val + i.1.val) → ℝ =>
        read i (fun b => v (Fin.castAdd i.1.val b)) (fun t => v (Fin.natAdd i.1.val t))) A q := by
    obtain ⟨k, b⟩ := i
    cases b with
    | false =>
      have h := E.decoded_joint_pl (S.momentClass k) (E.body.ψ k) (P.moment_pl k k.isLt)
      by_cases hk : k.val < D <;> simpa [read, encoded, body, hk] using h
    | true =>
      have h := E.decoded_joint_pl (S.inputClass k) (fun m u => E.body.σ k * E.body.φ k m u)
        (P.input_pl k k.isLt)
      by_cases hk : k.val < D <;> simpa [read, encoded, body, hk] using h
  choose A q hA using hread
  -- Summing absolute constants and degrees also covers an empty instruction set.
  let B := ∑ i, |A i|
  let r := ∑ i, q i
  have hu (i : Fin T × Bool) := (hA i).mono
    (show |A i| ≤ B from Finset.single_le_sum (fun j _ => abs_nonneg (A j)) (Finset.mem_univ i))
    (show q i ≤ r from Finset.single_le_sum (fun j _ => Nat.zero_le (q j)) (Finset.mem_univ i))
  exact ⟨B, r, Finset.sum_nonneg (fun i _ => abs_nonneg (A i)),
    fun k hk => hu (⟨k, hk⟩, true), fun k hk => hu (⟨k, hk⟩, false)⟩

/-- Freezing the seed block into each read preserves joint PL, including the terminal register. -/
theorem encoded_pl {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T) :
    (∃ L' p', FeedbackPLProgram E.encoded T L' p') ∧ E.encoded.MomentPL T := by
  refine ⟨E.encoded_feedback_pl P, ?_⟩
  -- The terminal moment uses its own regularity hypothesis, even when T is the first actual read.
  obtain ⟨A, q, hψ⟩ := hT
  have h := E.decoded_joint_pl (S.momentClass T) (E.body.ψ T) hψ
  simpa only [Spec.MomentPL, encoded, body, if_neg (Nat.not_lt_of_ge E.prefix_le)] using h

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

open scoped MatrixOrder in
private theorem sample_reflect [Fintype C] (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
    (N : C → ℕ) (W : WIdx S N → ℝ) :
    E.sample N (S.reflectReadouts rd W) =
      (fun c j i => if rd (S.mat (E.slot ⟨c, i⟩)) then -((E.sample N W).1 c j i)
        else (E.sample N W).1 c j i,
       fun z => if rd z.val.1 then -((E.sample N W).2 z) else (E.sample N W).2 z) := by
  classical
  -- A seed slot multiplies a vector of ones and pads the result beyond its class width.
  have hseed (s : Fin D) (a : ℕ) :
      execute E.encoded N (S.reflectReadouts rd W) D s a =
        pm (rd (S.mat s)) * execute E.encoded N W D s a := by
    have ht : E.encoded.tr s = false := E.forward s
    have hx (G : Fin s.val → ℕ → ℝ) (i : ℕ) : input E.encoded N G i = 1 := by
      simp [input, encoded, body, s.isLt]
    have row (U : WIdx S N → ℝ) : execute E.encoded N U D s a =
        eg (Ops.linear (factor S N (S.mat s)) (matrix S U (S.mat s)) (fun _ => 1)) a := by
      rw [execute_at E.encoded N U s]
      simp [next, ht, hx]
    rw [row (S.reflectReadouts rd W), row W]
    by_cases ha : a < N (S.target (S.mat s)) <;> cases hr : rd (S.mat s) <;>
      simp [eg, ha, Ops.linear_apply, matrix, Spec.reflectReadouts, hr, pm, Finset.sum_neg_distrib]
  apply Prod.ext
  · funext c j i
    let ro (l : Fin (E.dim c)) := rd (S.mat (E.slot ⟨c, l⟩))
    have hsqrt := IV.sqrt_block ro (hBP.2.1 c)
    have hraw (l : Fin (E.dim c)) : E.rawRows N (S.reflectReadouts rd W) c j l =
        pm (ro l) * E.rawRows N W c j l := hseed (E.slot ⟨c, l⟩) j
    have hsign (x : ℝ) : (if ro i then -x else x) = pm (ro i) * x := by
      cases ro i <;> simp [pm]
    change E.mean c i + (∑ l, CFC.sqrt (E.cov c) i l * E.rawRows N (S.reflectReadouts rd W) c j l) =
      if ro i then -(E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * E.rawRows N W c j l)
      else E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * E.rawRows N W c j l
    rw [hsign, mul_add, Finset.mul_sum]
    -- The mean is fixed, and each nonzero square-root coefficient joins equal signs.
    apply congrArg₂ (· + ·)
    · cases hi : ro i with
      | false => simp [pm]
      | true => simp [pm, hBP.1 c i hi]
    · apply Finset.sum_congr rfl
      intro l _
      rw [hraw]
      by_cases hil : ro i = ro l
      · rw [hil]
        ring
      · rw [hsqrt i l hil]
        ring
  · rfl

private theorem input_sample (N : C → ℕ) (W : WIdx S N → ℝ)
    {k : ℕ} (hD : D ≤ k) (hk : k ≤ T) (j : Fin (N (S.inputClass k))) :
    input E.body N (E.run N (E.sample N W) k) j = input E.encoded N (execute E.encoded N W k) j := by
  let q := E.sample N W
  obtain ⟨hrow, hm⟩ := E.execute_decode N W
  -- Earlier moments in the current history equal their reads at their own prefixes.
  have hreg : (fun b : Fin k => moments E.body N (E.run N q k) b) =
      fun b : Fin k => outMoment E.encoded N W b := by
    funext b
    calc
      _ = E.moment N q b := moments_congr E.body N _ (E.run N q b) b b.isLt.le le_rfl
          (fun t => E.run_cast N q b.isLt.le t)
      _ = _ := hm b (b.isLt.le.trans hk)
  rw [input_execute E.encoded N W, input, hreg]
  simpa only [body, encoded, if_neg (Nat.not_lt_of_ge hD)] using
    congrArg (fun u => S.σ k * S.φ k (fun b : Fin k => outMoment E.encoded N W b) u)
      (hrow k hD hk (S.inputClass k) j)

/-- The Gaussian readout reflection lifts semantic BP parity to the fresh-matrix execution. -/
theorem encoded_bplike [Fintype C] {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p)
    (rd : Fin S.M → Bool) (hBP : E.BPLike rd) : E.encoded.BPLikeFeedback rd T := by
  classical
  intro k hk
  by_cases hseed : k < D
  · have ht : S.tr k = false := E.forward ⟨k, hseed⟩
    refine ⟨fun _ => ht, ?_⟩
    intro N _ W j
    simp [input, encoded, body, hseed, ht, pm]
  · have hD : D ≤ k := Nat.le_of_not_gt hseed
    obtain ⟨horient, hpar⟩ := hBP.2.2 k hk hD
    refine ⟨horient, ?_⟩
    intro N hN W j
    let I (U : WIdx S N → ℝ) := input E.encoded N (execute E.encoded N U k) j
    -- Pull native parity back along the exact sampling law and identify both executed inputs.
    have hae : (fun U => I (S.reflectReadouts rd U)) =ᵐ[law S N] (fun U => pm (S.tr k) * I U) := by
      filter_upwards [(gaussian_class_inputs E N hN).quasiMeasurePreserving.ae (hpar N hN)] with U hU
      calc
        I (S.reflectReadouts rd U) = input E.body N (E.run N (E.sample N (S.reflectReadouts rd U)) k) j :=
          (E.input_sample N (S.reflectReadouts rd U) hD hk.le j).symm
        _ = pm (S.tr k) * input E.body N (E.run N (E.sample N U) k) j := by
          rw [E.sample_reflect rd hBP N U]
          exact hU j
        _ = pm (S.tr k) * I U := congrArg (pm (S.tr k) * ·) (E.input_sample N U hD hk.le j)
    -- Joint PL gives continuity in the raw weights through all preceding registers and row coordinates.
    obtain ⟨_, _, Q⟩ := E.encoded_feedback_pl P
    have hφ := fun b (hb : b < T) => Q.continuous_input hb
    have hψ := fun b (hb : b < T) => Q.continuous_moment hb
    have hI : Continuous I := by
      have hrow : Continuous (fun U : WIdx S N → ℝ =>
          history E.encoded (S.inputClass k) (execute E.encoded N U k) j) := by
        apply continuous_pi
        intro t
        unfold history
        split_ifs
        · exact continuous_execute_feedback E.encoded N hφ hψ k hk.le t j
        · exact continuous_const
      have hreg : Continuous (fun U : WIdx S N → ℝ => fun b : Fin k => outMoment E.encoded N U b) :=
        continuous_pi fun b => continuous_outMoment_of N hφ hψ (b.isLt.trans hk)
      exact ((hφ k hk).comp (hreg.prodMk hrow)).congr fun U => (input_execute E.encoded N U k j).symm
    have hreflect : Continuous (S.reflectReadouts (N := N) rd) := by
      apply continuous_pi
      intro i
      by_cases hi : rd i.1 = true
      · simp only [Spec.reflectReadouts, if_pos hi]
        exact (continuous_apply i).neg
      · simp only [Spec.reflectReadouts, if_neg hi]
        exact continuous_apply i
    -- Every nonempty open set of raw weights has positive Gaussian product measure.
    haveI : (law S N).IsOpenPosMeasure := by
      haveI : (gaussianReal 0 1).IsOpenPosMeasure :=
        ⟨fun U hU hne h0 =>
          (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
      unfold law
      infer_instance
    exact congrFun (Measure.eq_of_ae_eq hae (hI.comp hreflect) (continuous_const.mul hI)) W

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
