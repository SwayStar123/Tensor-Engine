import Mathlib.Data.List.GetD
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedBudget

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward

variable {C : Type} [DecidableEq C]

/-- Gate read masks, terminal mask at index D, and heterogeneous polynomial growth labels. -/
structure GraphLabels where
  reads : ℕ → Finset ℕ
  degree : ℕ → ℝ
  readout : ℝ

/-- Masked row maps need only obey their declared reads; extra unused reads are allowed. -/
def GraphLabels.Valid (P : Observable C) (L : GraphLabels) : Prop :=
  Forward.MeasProgram P.spec P.D ∧ Measurable P.test ∧ 0 ≤ L.readout ∧ Growth L.readout P.test ∧
    (∀ u v : Fin P.D → ℝ, (∀ i : Fin P.D, i.val ∈ L.reads P.D →
      P.spec.outputClass i = P.cls → u i = v i) →
      classTest P.spec P.cls P.test u = classTest P.spec P.cls P.test v) ∧
    ∀ k < P.D, 0 ≤ L.degree k ∧ Growth (L.degree k) (fun u : Fin k → ℝ => P.spec.rowInput u k) ∧
      ∀ u v : Fin k → ℝ, (∀ j : Fin k, j.val ∈ L.reads k →
        P.spec.outputClass j = P.spec.inputClass k → u j = v j) →
        P.spec.rowInput u k = P.spec.rowInput v k

private def GraphLabels.candidate (P : Observable C) (L : GraphLabels)
    (ds : List ℝ) (t j : ℕ) : ℝ :=
  if P.spec.mat j = P.spec.mat t then
    if P.spec.tr j = P.spec.tr t then ds.getD j 1
    else L.degree j * ((List.range j).map fun i =>
      if i ∈ L.reads j ∧ P.spec.outputClass i = P.spec.inputClass j then ds.getD i 1 else 0).foldl max 0
  else 0

private def GraphLabels.rows (P : Observable C) (L : GraphLabels) (n : ℕ) : List ℝ :=
  (List.range n).foldl (fun ds t =>
    ds ++ [((List.range t).map (L.candidate P ds t)).foldl max 1]) []

/-- Fold causal MatMul order, transferring row degrees on same uses and input degrees on opposite uses. -/
def GraphLabels.rowDegree (P : Observable C) (L : GraphLabels) (k : ℕ) : ℝ :=
  (L.rows P (k+1)).getD k 1

/-- Input envelope degree is zero for the empty read mask. -/
def GraphLabels.inputDegree (P : Observable C) (L : GraphLabels) (k : ℕ) : ℝ :=
  L.degree k * (List.ofFn fun i : Fin k =>
    if i.val ∈ L.reads k ∧ P.spec.outputClass i = P.spec.inputClass k then L.rowDegree P i else 0).foldl max 0

/-- Conservative budget over Gram squares, opposite cross seeds and the terminal test. -/
def GraphLabels.budget (P : Observable C) (L : GraphLabels) : ℝ :=
  let gram := (List.ofFn fun j : Fin P.D => 2 * L.inputDegree P j).foldl max 2
  let cross := (List.ofFn fun k : Fin P.D => (List.ofFn fun t : Fin k.val =>
    if P.spec.mat t = P.spec.mat k ∧ P.spec.tr t ≠ P.spec.tr k then
      (List.ofFn fun a : Fin (k.val + 1) =>
        if P.spec.mat a = P.spec.mat k ∧ P.spec.tr a = P.spec.tr k then
          L.rowDegree P t + L.inputDegree P a else 0).foldl max 0
    else 0).foldl max 0).foldl max gram
  max cross (L.readout *
    (List.ofFn fun i : Fin P.D => if i.val ∈ L.reads P.D ∧ P.spec.outputClass i = P.cls then L.rowDegree P i else 0).foldl max 0)

private lemma fold_bound (s : List ℝ) (b : ℝ) :
    b ≤ s.foldl max b ∧ ∀ x ∈ s, x ≤ s.foldl max b := by
  induction s generalizing b with
  | nil => simp
  | cons a s ih =>
    obtain ⟨hl,hm⟩ := ih (max b a)
    rw [List.foldl_cons]
    refine ⟨(le_max_left _ _).trans hl,fun x hx => ?_⟩
    rcases List.mem_cons.1 hx with rfl | h
    · exact (le_max_right _ _).trans hl
    exact hm _ h

private lemma ofFn_bound {n : ℕ} (f : Fin n → ℝ) (b : ℝ) (i : Fin n) :
    f i ≤ (List.ofFn f).foldl max b :=
  (fold_bound _ _).2 _ (List.mem_ofFn.2 ⟨i,rfl⟩)

namespace GraphLabels

variable (P : Observable C) (L : GraphLabels)

private lemma rows_succ (k : ℕ) :
    L.rows P (k+1) = L.rows P k ++
      [((List.range k).map (L.candidate P (L.rows P k) k)).foldl max 1] := by
  simp [rows,List.range_succ,List.foldl_append]

private lemma rows_length (k : ℕ) : (L.rows P k).length = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [rows_succ,ih]

private lemma rows_get {j k : ℕ} (h : j < k) : (L.rows P k).getD j 1 = L.rowDegree P j := by
  induction k with
  | zero => omega
  | succ k ih =>
    rcases (Nat.lt_succ_iff_lt_or_eq.1 h) with h' | rfl
    · rw [rows_succ,List.getD_append _ _ _ _ (by simpa only [rows_length] using h'),ih h']
    · rfl

private lemma row_eq (k : ℕ) : L.rowDegree P k =
    ((List.range k).map (L.candidate P (L.rows P k) k)).foldl max 1 := by
  rw [rowDegree, rows_succ, List.getD_append_right _ _ _ _ (by rw [rows_length]),rows_length]
  simp

private lemma candidate_le {j k : ℕ} (hj : j < k) :
    L.candidate P (L.rows P k) k j ≤ L.rowDegree P k := by
  rw [row_eq]
  exact (fold_bound _ 1).2 _ (List.mem_map.2 ⟨j,List.mem_range.2 hj,rfl⟩)

private lemma same_bound {j k : ℕ} (hj : j < k)
    (he : cls P.spec.mat P.spec.tr j = cls P.spec.mat P.spec.tr k) :
    L.rowDegree P j ≤ L.rowDegree P k := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff _ _).1 he
  simpa only [candidate,ite_eq_left hm,ite_eq_left ht,rows_get P L hj] using
    candidate_le P L hj

private lemma opp_bound {j k : ℕ} (hj : j < k)
    (he : cls P.spec.mat P.spec.tr j = oppClass P.spec.mat P.spec.tr k) :
    L.inputDegree P j ≤ L.rowDegree P k := by
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff _ _).1 he
  have hh := candidate_le P L hj
  rw [candidate,ite_eq_left hm,ite_eq_right ht] at hh
  refine le_trans (le_of_eq ?_) hh
  unfold inputDegree
  congr 2
  apply List.ext_getElem
  · simp
  · intro i hi _
    have hi' : i < j := by simpa using hi
    simp only [List.getElem_ofFn,List.getElem_map,List.getElem_range,rows_get P L (hi'.trans hj)]

lemma budget_two : 2 ≤ L.budget P :=
  le_trans ((fold_bound _ _).1.trans (fold_bound _ _).1) (le_max_left _ _)

private lemma gram_bound {j : ℕ} (hj : j < P.D) : 2 * L.inputDegree P j ≤ L.budget P :=
  le_trans ((ofFn_bound (fun i : Fin P.D => 2 * L.inputDegree P i) 2 ⟨j,hj⟩).trans
    (fold_bound _ _).1) (le_max_left _ _)

private lemma cross_bound {k j l : ℕ} (hk : k < P.D) (hj : j < k)
    (he : cls P.spec.mat P.spec.tr j = oppClass P.spec.mat P.spec.tr k)
    (hl : l ≤ k) (hl' : cls P.spec.mat P.spec.tr l = cls P.spec.mat P.spec.tr k) :
    L.rowDegree P j + L.inputDegree P l ≤ L.budget P := by
  unfold budget
  refine le_trans ?_ (le_max_left _ _)
  refine le_trans ?_ (ofFn_bound _ _ ⟨k,hk⟩)
  refine le_trans ?_ (ofFn_bound _ _ ⟨j,hj⟩)
  dsimp only
  rw [ite_eq_left ((cls_eq_opp_iff _ _).1 he)]
  refine le_trans ?_ (ofFn_bound _ _ ⟨l,Nat.lt_succ_of_le hl⟩)
  dsimp only
  rw [ite_eq_left ((cls_eq_iff _ _).1 hl')]

private lemma gate_test (hL : L.Valid P) {j : ℕ} (hj : j < P.D) :
    WeightedTest (L.rowDegree P) (L.inputDegree P j) j (rowGate P.spec P.D j) := by
  let mask : (Fin j → ℝ) → Fin j → ℝ := fun u i =>
    if i.val ∈ L.reads j ∧ P.spec.outputClass i = P.spec.inputClass j then u i else 0
  let p := fun i : Fin j =>
    if i.val ∈ L.reads j ∧ P.spec.outputClass i = P.spec.inputClass j then L.rowDegree P i else 0
  have h₀ := (fold_bound (List.ofFn p) 0).1
  obtain ⟨hdeg,hgrowth,hread⟩ := hL.2.2.2.2.2 j hj
  have he : rowGate P.spec P.D j = fun u => P.spec.rowInput (mask u) j := by
    funext u
    rw [rowGate, ite_eq_left hj]
    exact hread _ _ fun i hi ho => (ite_eq_left ⟨hi,ho⟩).symm
  rw [he]
  refine weighted_of_growth hgrowth hdeg h₀ mask ?_
  intro r hr u hu
  refine (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (zero_le_one.trans hr) _)).2 fun i => ?_
  rw [Real.norm_eq_abs]
  unfold mask
  split_ifs with h
  · have hle := ofFn_bound p 0 i
    rw [show p i = L.rowDegree P i from ite_eq_left h] at hle
    exact (hu i).trans (Real.rpow_le_rpow_of_exponent_le hr hle)
  · rw [abs_zero]
    exact Real.rpow_nonneg (zero_le_one.trans hr) _

lemma plan (hL : L.Valid P) :
    DegreePlan P.spec.mat P.spec.tr (rowGate P.spec P.D) P.D (L.rowDegree P)
      (fun j => max 0 (L.inputDegree P j)) (L.budget P) := by
  have hx {j : ℕ} (hj : j < P.D) : max 0 (L.inputDegree P j) = L.inputDegree P j :=
    max_eq_right (mul_nonneg (hL.2.2.2.2.2 j hj).1 (fold_bound _ _).1)
  refine ⟨fun j => ?_, fun _ => le_max_left _ _, fun _ _ _ hj => same_bound P L hj,
    ?_,?_,?_,?_⟩
  · rw [row_eq]
    exact (fold_bound _ _).1
  · intro k hk j hj he
    rw [hx (hj.trans hk)]
    exact opp_bound P L hj he
  · intro j _
    by_cases hj : j < P.D
    · exact (gate_test P L hL hj).mono (le_max_right _ _)
    · refine ⟨1,one_pos,fun r hr u _ => ?_⟩
      rw [rowGate,ite_eq_right hj,abs_zero,one_mul]
      exact Real.rpow_nonneg (zero_le_one.trans hr) _
  · intro j hj
    rw [hx hj]
    exact gram_bound P L hj
  · intro k hk j hj he l hl hl'
    rw [hx (hl.trans_lt hk)]
    exact cross_bound P L hk hj he hl hl'

lemma readout_test (hL : L.Valid P) :
    WeightedTest (L.rowDegree P) (L.budget P) P.D (classTest P.spec P.cls P.test) := by
  let p := fun i : Fin P.D => if i.val ∈ L.reads P.D ∧ P.spec.outputClass i = P.cls then L.rowDegree P i else 0
  have hp := (fold_bound (List.ofFn p) 0).1
  let mask := fun (u : Fin P.D → ℝ) (i : Fin P.D) =>
    if i.val ∈ L.reads P.D ∧ P.spec.outputClass i = P.cls then u i else 0
  have he : classTest P.spec P.cls P.test = fun u => P.test (mask u) := by
    funext u
    rw [hL.2.2.2.2.1 u (mask u) (fun i hi ho => (ite_eq_left ⟨hi,ho⟩).symm)]
    unfold classTest
    congr 1
    funext i
    unfold mask
    split_ifs <;> simp_all
  rw [he]
  refine WeightedTest.mono (weighted_of_growth hL.2.2.2.1 hL.2.2.1 hp
    mask ?_) (le_max_right _ _)
  intro r hr u hu
  refine (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (zero_le_one.trans hr) _)).2 fun i => ?_
  rw [Real.norm_eq_abs]
  unfold mask
  split_ifs with h
  · have hle := ofFn_bound p 0 i
    rw [show p i = L.rowDegree P i from ite_eq_left h] at hle
    exact (hu i).trans (Real.rpow_le_rpow_of_exponent_le hr hle)
  · rw [abs_zero]
    exact Real.rpow_nonneg (zero_le_one.trans hr) _

end GraphLabels

end TensorEngine.VardimReal.BorelTails
