import TensorEngine.Proofs.Programs.BPLikePlus.Initial
import TensorEngine.Proofs.Programs.BPLikePlus.VarDim
import TensorEngine.Proofs.Programs.Initial.BPLike

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.ClassSeeds

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T)

open scoped Classical in
private def sampleWeight (N : C → ℕ) (q : E.Sample N) (i : WIdx S N) : ℝ :=
  if h : ∀ s : Fin D, i.1 ≠ S.mat s then q.2 ⟨i, h⟩ else 0

open scoped Classical in
/-- Actual input slots read sampled vectors, and every subsequent instruction executes the original dense primitive. -/
def run (N : C → ℕ) (q : E.Sample N) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let G := run N q k
    Fin.snoc G (if hk : k < D then
      let s := E.slot.symm ⟨k, hk⟩
      eg (fun j => q.1 s.1 j s.2)
    else next E.body N (E.sampleWeight N q) G)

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

open scoped Matrix MatrixOrder in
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
      rw [eg, dite_eq_left j.isLt]
      -- Apply the same affine coordinate to the sampled and executed seed rows.
      let a := E.slot.symm s
      let affine (v : Fin (E.dim a.1) → ℝ) : ℝ := (E.mean a.1 + CFC.sqrt (E.cov a.1) *ᵥ v) a.2
      change affine (E.rawRows N W a.1 j) =
        affine (fun l => eg (history S a.1 (H k) j) (E.slot ⟨a.1, l⟩))
      exact congrArg affine (funext fun l => (hraw l).symm)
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
      · -- Expand the encoded read with its own matrix index type.
        refine Eq.trans ?_ (outMoment_eq E.encoded N W k).symm
        rw [moment, moments, dite_eq_left le_rfl]
        -- Both reads average over the same moment class, including when its width is zero.
        let avg (u : Fin (N (S.momentClass k)) → ℝ) : ℝ := (∑ j, u j) / (N (S.momentClass k) : ℝ)
        change avg (fun j => if k < D then 0 else S.ψ k (fun b => moments E.body N (G k) b)
            (history S (S.momentClass k) (G k) j)) =
          avg (fun j => if k < D then 0 else S.ψ k (fun b => outMoment E.encoded N W b)
            (E.decode (S.momentClass k) (history S (S.momentClass k) (H k) j)))
        apply congrArg avg
        funext j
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
        -- Every entry of this matrix belongs to the complementary weight sample.
        have hmat : matrix E.body (E.sampleWeight N q) (E.body.mat k) =
            matrix E.encoded W (E.encoded.mat k) := by
          funext i j
          change E.sampleWeight N q ⟨S.mat k, i, j⟩ = W ⟨S.mat k, i, j⟩
          unfold sampleWeight
          exact dite_eq_left (E.reserved ⟨k, ht⟩ hd)
        calc
          _ = next E.body N (E.sampleWeight N q) (G k) := by
            simp only [G, run, Fin.snoc_last, dif_neg hnot]
          _ = next E.encoded N W (H k) := by
            unfold next
            simp only [hmat]
            change (if S.tr k then _ else _) = (if S.tr k then _ else _)
            -- Both orientations read the agreed input vector in the matrix's input class.
            by_cases ho : S.tr k = true
            · simp only [if_pos ho]
              refine congrArg (fun v => eg (Ops.linearT (factor S N (S.mat k)) (matrix S W (S.mat k)) v)) ?_
              funext i
              have hi : i.val < N (S.target (S.mat k)) := i.isLt
              exact hin ⟨i.val, by simpa only [Spec.inputClass, if_pos ho] using hi⟩
            · simp only [if_neg ho]
              refine congrArg (fun v => eg (Ops.linear (factor S N (S.mat k)) (matrix S W (S.mat k)) v)) ?_
              funext i
              have hi : i.val < N (S.source (S.mat k)) := i.isLt
              exact hin ⟨i.val, by simpa only [Spec.inputClass, if_neg ho] using hi⟩
  exact ⟨fun k hd hk => (stages k hk).1 hd, fun b hb => (stages b hb).2.1⟩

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

/-- Freezing the seed block into each input and moment read before the terminal one preserves joint PL. -/
theorem encoded_feedback_pl {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.body T L p) :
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

/-- Checking signs of the native reads suffices for parity under the joint sample law. -/
theorem bplike_of_signed [Fintype C] (rd : Fin S.M → Bool) (scalarOdd : ℕ → Bool)
    (hμ : ∀ c i, rd (S.mat (E.slot ⟨c, i⟩)) = true → E.mean c i = 0)
    (hcov : ∀ c i j, rd (S.mat (E.slot ⟨c, i⟩)) ≠ rd (S.mat (E.slot ⟨c, j⟩)) → E.cov c i j = 0)
    (hrd : ∀ k < T, D ≤ k → rd (S.mat k) = true → S.tr k = false)
    (hp : SignedMomentFeedback (width := id) E.body.φ E.body.ψ (oddG S.mat S.tr rd) scalarOdd S.tr T) :
    E.BPLike rd := by
  classical
  refine ⟨hμ, hcov, ?_⟩
  intro k hk hD
  refine ⟨hrd k hk hD, ?_⟩
  intro N _
  apply Filter.Eventually.of_forall
  intro q
  let q' : E.Sample N :=
    (fun c j i => if rd (S.mat (E.slot ⟨c, i⟩)) then -(q.1 c j i) else q.1 c j i,
     fun z => if rd z.val.1 then -(q.2 z) else q.2 z)
  -- At each instruction track the recomputed register, the matrix input and the appended output.
  have stage (a : ℕ) : a < T →
      E.moment N q' a = pm (scalarOdd a) * E.moment N q a ∧
      (∀ i : ℕ, input E.body N (E.run N q' a) i = pm (S.tr a) * input E.body N (E.run N q a) i) ∧
      ∀ i : ℕ, E.run N q' (a + 1) (Fin.last a) i =
        pm (oddG S.mat S.tr rd a) * E.run N q (a + 1) (Fin.last a) i := by
    induction a using Nat.strong_induction_on with
    | _ a ih =>
      intro ha
      let row (p : E.Sample N) (c : C) (i : ℕ) := history E.body c (E.run N p a) i
      let regs (p : E.Sample N) (b : Fin a) := moments E.body N (E.run N p a) b
      -- A class mask reads each matching coordinate at its original instruction and pads the rest by zero.
      have hrow (c : C) (i : ℕ) : row q' c i = flipB (oddG S.mat S.tr rd) (row q c i) := by
        funext t
        rw [flipB_apply]
        by_cases ht : E.body.outputClass t = c
        · have last (p : E.Sample N) : E.run N p a t = E.run N p (t.val + 1) (Fin.last t.val) :=
            E.run_cast N p t.isLt (Fin.last t.val)
          simpa only [row, history, if_pos ht, last q', last q] using (ih t t.isLt (t.isLt.trans ha)).2.2 i
        · simp only [row, history, if_neg ht, mul_zero]
      -- Each earlier register in this history agrees with its value at its own prefix.
      have hregs : regs q' = flipB scalarOdd (regs q) := by
        funext b
        have orig (p : E.Sample N) : regs p b = E.moment N p b :=
          moments_congr E.body N (E.run N p a) (E.run N p b) b b.isLt.le le_rfl
            (fun t => E.run_cast N p b.isLt.le t)
        rw [flipB_apply, orig q', orig q]
        exact (ih b b.isLt (b.isLt.trans ha)).1
      have hx (i : ℕ) : input E.body N (E.run N q' a) i =
          pm (S.tr a) * input E.body N (E.run N q a) i := by
        change E.body.σ a * E.body.φ a (regs q') (row q' (E.body.inputClass a) i) =
          pm (S.tr a) * (E.body.σ a * E.body.φ a (regs q) (row q (E.body.inputClass a) i))
        rw [hregs, hrow, hp.1 a ha]
        exact mul_left_comm _ _ _
      refine ⟨?_, hx, ?_⟩
      · -- The scalar sign is constant over all rows in the moment class.
        have read (p : E.Sample N) : E.moment N p a =
            (∑ j : Fin (N (E.body.momentClass a)), E.body.ψ a (regs p) (row p (E.body.momentClass a) j)) /
              (N (E.body.momentClass a) : ℝ) := by
          rw [moment, moments, dite_eq_left (le_refl a)]
          -- Restricting the history to its full prefix fixes every instruction index.
          simp only [Fin.castLE_refl, regs, row]
        rw [read q', read q]
        simp only [hregs, hrow, hp.2 a ha, ← Finset.mul_sum, mul_div_assoc]
      · intro i
        simp only [run, Fin.snoc_last]
        by_cases hs : a < D
        · -- A seed reads the sampled coordinate of its reserved forward label.
          let s := E.slot.symm ⟨a, hs⟩
          have hslot : (E.slot ⟨s.1, s.2⟩).val = a :=
            congrArg Fin.val (E.slot.apply_symm_apply ⟨a, hs⟩)
          have hf : S.tr a = false := E.forward ⟨a, hs⟩
          simp only [dif_pos hs]
          change eg (fun j : Fin (N s.1) =>
              if rd (S.mat (E.slot ⟨s.1, s.2⟩)) then -(q.1 s.1 j s.2) else q.1 s.1 j s.2) i =
            pm (oddG S.mat S.tr rd a) * eg (fun j => q.1 s.1 j s.2) i
          rw [hslot]
          by_cases hi : i < N s.1 <;> cases hr : rd (S.mat a) <;> simp [eg, hi, oddG, hf, hr, pm]
        · -- Actual matrix entries come from the complementary weight sample.
          simp only [dif_neg hs]
          have fresh : ∀ s : Fin D, S.mat a ≠ S.mat s := E.reserved ⟨a, ha⟩ (Nat.le_of_not_gt hs)
          have hw : matrix E.body (E.sampleWeight N q') (E.body.mat a) =
              fun r l => if rd (S.mat a) then -(matrix E.body (E.sampleWeight N q) (E.body.mat a) r l)
                else matrix E.body (E.sampleWeight N q) (E.body.mat a) r l := by
            funext r l
            have entry (p : E.Sample N) :
                matrix E.body (E.sampleWeight N p) (E.body.mat a) r l = p.2 ⟨⟨S.mat a, r, l⟩, fresh⟩ :=
              dite_eq_left fresh
            rw [entry q', entry q]
          -- Substitute the reflected matrix before either primitive expands into a sum.
          unfold next
          rw [hw]
          cases ht : S.tr a with
          | false =>
            -- A forward input is even, so only the weight can contribute a minus sign.
            have ht' : E.body.tr a = false := ht
            by_cases hi : i < N (E.body.target (E.body.mat a)) <;> cases hr : rd (S.mat a) <;>
              simp [ht', eg, hi, Ops.linear_apply, hx, oddG, ht, hr, pm, neg_mul,
                Finset.sum_neg_distrib]
          | true =>
            -- A transposed matrix is unmarked and carries the odd input sign through its sum.
            have ht' : E.body.tr a = true := ht
            have hr : rd (S.mat a) ≠ true := fun h =>
              Bool.noConfusion (ht.symm.trans (hrd a ha (Nat.le_of_not_gt hs) h))
            by_cases hi : i < N (E.body.source (E.body.mat a)) <;>
              simp [ht', eg, hi, Ops.linearT_apply, hx, oddG, ht, hr, pm, neg_mul,
                Finset.sum_neg_distrib]
  exact fun j => (stage k hk).2.1 j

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
      -- The encoding inherits the original matrix and its fan-in.
      change execute E.encoded N U D s a = eg (Ops.linear (factor E.encoded N (E.encoded.mat s))
        (matrix E.encoded U (E.encoded.mat s)) (fun _ => 1)) a
      rw [execute_at E.encoded N U s]
      simp only [next, ht, Bool.false_eq_true, if_false, hx]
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
  -- With the registers fixed, the encoded input applies the body's read to the decoded row.
  let read (u : Fin k → ℝ) : ℝ := E.body.σ k * E.body.φ k (fun b => outMoment E.encoded N W b) u
  change read (history S (S.inputClass k) (E.run N q k) j) =
    read (E.decode (S.inputClass k) (history S (S.inputClass k) (execute E.encoded N W k) j))
  exact congrArg read (hrow k hD hk (S.inputClass k) j)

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
  have hW (z : WIdx S N) : Measurable (fun q => E.sampleWeight N q z) := by
    unfold sampleWeight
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
