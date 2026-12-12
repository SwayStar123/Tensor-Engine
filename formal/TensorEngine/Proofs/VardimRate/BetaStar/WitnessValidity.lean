import TensorEngine.Proofs.VardimRate.BetaStar.WitnessScalar

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Class membership for the constant-input linear obstruction. -/
theorem linear_valid (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  have hj : D-1 < D := by omega
  have hid (d : ℕ) : Limits.PLn (id : ℝ → ℝ) 1 d := by
    intro x y
    have hpow : 1 ≤ (1+‖x‖+‖y‖)^d :=
      one_le_pow₀ (by linarith [norm_nonneg x,norm_nonneg y])
    simpa only [id_eq, one_mul, Real.norm_eq_abs] using
      (le_mul_of_one_le_left (norm_nonneg (x-y)) hpow)
  refine ⟨?_, by simp [Program.depth,linear,square], ?_⟩
  · exact square_valid c D p q id _ _ _ (D-1) hj id (out != q) id
      zero_le_one zero_le_one (by simp) (by
        intros
        rfl)
      (fun _ _ => constant_pl zero_le_one _) (fun _ => hid p)
      (fun _ => hid q) (fun _ => hid q)
  · unfold linear
    rw [square_outDegree _ _ _ _ _ _ _ _ _ _ _ hD]
    rcases hout with rfl | h
    · simp
    · by_cases he : max q p = q
      · simp [h, he]
      · simp [h,he]

/-- A clipped variance witness is a legal program with either readout mode. -/
theorem variance_program_valid (c : C) (D p q : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool) :
    (varianceWitness c D p T terminal).Valid p q := by
  let j := 2*(D/2)-1
  let base := chain c j p (fun x => reluPow p T x ^ 2) false id
  let κ := (Real.sqrt (base.center (fun _ => 1)))⁻¹
  let gate (t : ℕ) (u : Fin t → ℝ) :=
    let x := readAt u (t-1)
    if t = 0 then 1 else if t < j then (if t % 2 = 1 then reluPow p 0 x else x)
    else if t = j then κ * reluPow p T x else max (-1) (min 1 x)
  let reads (t : ℕ) : Finset ℕ := if t=0 then ∅ else {t-1}
  let Lκ : ℝ := |κ| *((p+1:ℝ)*(1+|T|)^p)
  let L : ℝ := (p:ℝ)+1+Lκ+1
  have hLκ : 0 ≤ Lκ := by
    unfold Lκ
    positivity
  have hL : 0 ≤ L := by
    unfold L
    positivity
  have hL1 : 1 ≤ L := by
    unfold L
    linarith [Nat.cast_nonneg (α := ℝ) p]
  have hLp : (p:ℝ)+1 ≤ L := by
    unfold L
    linarith
  have hLK : Lκ ≤ L := by
    unfold L
    linarith [Nat.cast_nonneg (α := ℝ) p]
  have hfLip (x y : ℝ) : |min |x| 1 - min |y| 1| ≤ |x-y| :=
    (min_const_lip 1 |x| |y|).trans (abs_abs_sub_abs_le_abs_sub _ _)
  unfold varianceWitness
  apply square_valid (L := L) (L' := 1) _ _ _ _ _ _ reads gate _ (by omega) _ _ _ hL zero_le_one
  · intro k hk s hs
    by_cases h0 : k = 0
    · simp [reads, h0] at hs
    · have he : s = k-1 := by simpa [reads,h0] using hs
      omega
  · intro k hk u v h
    by_cases h0 : k = 0
    · simp [gate,h0]
    · have he : readAt u (k-1) = readAt v (k-1) :=
        readAt_eq fun i hi => h i (by simp [reads,h0,hi])
      simp [gate,h0,he]
  · intro k hk
    by_cases h0 : k = 0
    · simpa only [gate,h0,ite_eq_left] using constant_pl (k := k) (p := p) hL 1
    · by_cases hl : k < j
      · by_cases ho : k % 2 = 1
        · have h := scalar_pl_mono (reluPow_pl p 0) (by positivity) (by simpa using hLp) le_rfl
          simpa only [gate,ite_eq_right h0,ite_eq_left hl,ite_eq_left ho] using
            (readAt_pl (j := k-1) hL h)
        · have hid := scalar_unit_pl id (fun _ _ => le_rfl) p
          simpa only [gate,ite_eq_right h0,ite_eq_left hl,ite_eq_right ho, id_eq] using
            (readAt_pl (j := k-1) hL (scalar_pl_mono hid zero_le_one hL1 le_rfl))
      · by_cases hkj : k = j
        · have h := scalar_pl_mono (scalar_pl_mul (reluPow_pl p T) κ) hLκ hLK le_rfl
          simpa only [gate,ite_eq_right h0,ite_eq_right hl,ite_eq_left hkj] using
            (readAt_pl (j := k-1) hL h)
        · have hclip := scalar_unit_pl (Limits.clip 1) (Limits.clip_lipschitz 1) p
          simpa only [gate,ite_eq_right h0,ite_eq_right hl,ite_eq_right hkj,Limits.clip] using
            (readAt_pl (j := k-1) hL (scalar_pl_mono hclip zero_le_one hL1 le_rfl))
  · intro ht
    exact scalar_pl_mono (scalar_unit_pl _ hfLip p) zero_le_one hL1 le_rfl
  · intro ht
    exact scalar_unit_pl _ hfLip q
  · intro ht
    exact scalar_unit_pl id (fun _ _ => le_rfl) q

/-- The threshold does not affect class membership of the variance witness. -/
theorem variance_valid (c : C) (D p q out : ℕ) (hD : 2 ≤ D) (hp : 1 ≤ p)
    (hout : OutputLabel p q out) (T : ℝ) :
    let P := varianceWitness c D p T (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  refine ⟨variance_program_valid c D p q hD T (out != q), by simp [Program.depth,varianceWitness,square], ?_⟩
  · unfold varianceWitness
    rw [square_outDegree _ _ _ _ _ _ _ _ _ _ _ (by omega)]
    rcases hout with rfl | h
    · simp
    · by_cases he : max q p = q <;> simp [h,he]

/-- Class membership for both direct and terminal-moment power readouts. -/
theorem power_valid (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) (T : ℝ) :
    let P := powerWitness c D p out T (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out := by
  let e (t : ℕ) := if t = D-1 ∧ D % 2 = 0 then t-1 else t
  let reads (t : ℕ) : Finset ℕ := if e t = 0 then ∅ else {e t-1}
  let gate (t : ℕ) (u : Fin t → ℝ) :=
    if e t = 0 then 1 else if e t % 2 = 1 then reluPow p 0 (readAt u (e t-1))
    else readAt u (e t-1)
  let base := chain c D p (reluPow out T) false id
  let κ := (base.center (fun _ => 1))⁻¹
  let Lκ : ℝ := |κ| *((out+1:ℝ)*(1+|T|)^out)
  let L := (p:ℝ)+1+Lκ+1
  let L' := Lκ+1
  have hLκ : 0 ≤ Lκ := by
    unfold Lκ
    positivity
  have hL : 0 ≤ L := by
    unfold L
    positivity
  have hL' : 0 ≤ L' := by
    unfold L'
    positivity
  have hL1 : 1 ≤ L := by
    unfold L
    linarith [Nat.cast_nonneg (α := ℝ) p]
  have hLp : (p:ℝ)+1 ≤ L := by
    unfold L
    linarith
  have hLK : Lκ ≤ L := by
    unfold L
    linarith [Nat.cast_nonneg (α := ℝ) p]
  have hLK' : Lκ ≤ L' := by
    unfold L'
    linarith
  have hL'1 : 1 ≤ L' := by
    unfold L'
    linarith
  have hele (t : ℕ) : e t ≤ t := by unfold e; split <;> omega
  have hread : Limits.PLn (fun x => κ * reluPow out T x) Lκ out :=
    scalar_pl_mul (reluPow_pl out T) κ
  refine ⟨?_, by simp [Program.depth,powerWitness,chain,square], ?_⟩
  · unfold powerWitness
    unfold chain
    apply square_valid (L := L) (L' := L') _ _ _ _ _ _ reads gate _ (by omega) _ _ _ hL hL'
    · intro k hk s hs
      by_cases h0 : e k = 0
      · simp [reads,h0] at hs
      · have he : s = e k-1 := by simpa [reads,h0] using hs
        have he' := hele k
        omega
    · intro k hk u v h
      by_cases h0 : e k = 0
      · simp [gate,h0]
      · have he : readAt u (e k-1) = readAt v (e k-1) :=
          readAt_eq fun i hi => h i (by simp [reads,h0,hi])
        simp [gate,h0,he]
    · intro k hk
      by_cases h0 : e k = 0
      · simpa only [gate,h0,ite_eq_left] using constant_pl (k := k) (p := p) hL 1
      · by_cases ho : e k % 2 = 1
        · have h := scalar_pl_mono (reluPow_pl p 0) (by positivity) (by simpa using hLp) le_rfl
          simpa only [gate,ite_eq_right h0,ite_eq_left ho] using
            (readAt_pl (j := e k-1) hL h)
        · have hid := scalar_unit_pl id (fun _ _ => le_rfl) p
          simpa only [gate,ite_eq_right h0,ite_eq_right ho,id_eq] using
            (readAt_pl (j := e k-1) hL (scalar_pl_mono hid zero_le_one hL1 le_rfl))
    · intro ht
      have hne : out ≠ q := by simpa using ht
      have he : out = p := by
        rcases hout with h | h
        · exact (hne h).elim
        · by_cases hle : p ≤ q
          · exact (hne (h.trans (max_eq_left hle))).elim
          · exact h.trans (max_eq_right (le_of_not_ge hle))
      exact scalar_pl_mono hread hLκ hLK he.le
    · intro ht
      have he : out = q := by simpa using ht
      exact scalar_pl_mono hread hLκ hLK' he.le
    · intro ht
      exact scalar_pl_mono (scalar_unit_pl (fun x => min x 2) (min_const_lip 2) q)
        zero_le_one hL'1 le_rfl
  · unfold powerWitness chain
    rw [square_outDegree _ _ _ _ _ _ _ _ _ _ _ hD]
    rcases hout with rfl | h
    · simp
    · by_cases he : max q p = q <;> simp [h,he]

end TensorEngine.VardimReal.BetaStar
