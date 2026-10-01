/- Soundness of the model's concatenation rule (`Rules.concat`, used by `forward` and `delta` of `concat`):
   claims.CONCAT_FORWARD, ms(cat) = Σ_i n_i ms_i / Σ_i n_i (the size-weighted mean square, exact), read with the
   total size Σ_i n_i ≥ N^total (the largest part's size, which the rule takes as the total). -/
import TensorEngine.Proofs.RuleCheck.Present

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- One part's term: a + size_a/2 - total/2. -/
def concatTerm (x size total : Exp) : Exp := ((one.add x).add (size.smul (1 / 2))).add (total.smul (-(1 / 2)))

theorem concat_part_run (x size total : Exp) (s : Effects) :
    (CONCAT_FORWARD.present [("a", some x), ("size_a", some size), ("total", some total)]).run s
      = .ok ([concatTerm x size total], s) := by
  simp [Claim.present, Claim.exponent, Claim.termValue, CONCAT_FORWARD, concatTerm]
  norm_num
  rfl

theorem mapM_pure_run {α β : Type} (g : α → β) (s : Effects) :
    ∀ l : List α, (l.mapM fun p => (pure (g p) : RuleM β)).run s = .ok (l.map g, s) := by
  intro l
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.mapM_cons]
    simp only [StateT.run_bind, StateT.run_pure] at ih ⊢
    show (do let r ← (l.mapM fun p => (pure (g p) : RuleM β)).run s; pure (g a :: r.1, r.2)) = _
    rw [ih]; rfl

/-- The model's concatenation computes one `concatTerm` per present part. -/
theorem concat_run (op : OpInfo) (parts : List (Option Exp)) (tot : Exp) (htot : concatTotal op = pure tot)
    (s : Effects) : (concat op parts).run s
      = .ok ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => concatTerm p.1 p.2 tot), s) := by
  have hf : (fun p : Exp × Exp => CONCAT_FORWARD.present [("a", some p.1), ("size_a", some p.2), ("total", some tot)])
      = fun p => (pure [concatTerm p.1 p.2 tot] : RuleM (List Exp)) := by
    funext p; funext s'
    exact concat_part_run p.1 p.2 tot s'
  unfold concat
  by_cases he : ((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).isEmpty
  · simp only [he, if_true]
    rw [List.isEmpty_iff] at he
    rw [he]; rfl
  · simp only [he, Bool.false_eq_true, if_false, htot]
    simp only [StateT.run_bind, StateT.run_pure]
    show (do let r ← ((List.filterMap _ _).mapM fun p : Exp × Exp => CONCAT_FORWARD.present [("a", some p.1),
      ("size_a", some p.2), ("total", some tot)]).run s; pure (r.1.flatten, r.2)) = _
    rw [hf, mapM_pure_run]
    simp [List.flatten, List.map_map]
    induction ((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)) with
    | nil => rfl
    | cons a l ih => simp [ih]

/-- The per-part quantities: an optional scale for the part (absent: zero), its size n = N^size exactly. -/
def ConcatPart (A : Finset String) (r : String → ℝ) (ps : Option Exp × Exp) (qn : (ℝ → ℝ) × (ℝ → ℝ)) : Prop :=
  OptScale A r qn.1 ps.1 ∧ Nonneg qn.1 ∧ ∀ N : ℝ, 1 ≤ N → qn.2 N = N ^ val A r ps.2

theorem concat_parts_le :
    ∀ (pairs : List (Option Exp × Exp)) (qs : List ((ℝ → ℝ) × (ℝ → ℝ))), List.Forall₂ (ConcatPart A r) pairs qs →
      ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → (qs.map fun qn => qn.2 N * qn.1 N).sum ≤
        C * (((pairs.filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum) := by
  intro pairs qs hf
  induction hf with
  | nil => exact ⟨0, le_refl _, fun N _ => by simp⟩
  | @cons ps qn pairs qs hp _ ih =>
    obtain ⟨C, hC0, hC⟩ := ih
    obtain ⟨hopt, hnn, hn⟩ := hp
    obtain ⟨part, size⟩ := ps
    cases part with
    | none =>
      refine ⟨C, hC0, fun N hN => ?_⟩
      have h0 : qn.1 N = 0 := hopt N hN
      simpa [h0] using hC N hN
    | some x =>
      have hx : Upper A r qn.1 x := hopt
      obtain ⟨D, hD0, hD⟩ := upper_nonneg_const hx
      refine ⟨D + C, add_nonneg hD0 hC0, fun N hN => ?_⟩
      have hN0 : 0 < N := by linarith
      have hS : 0 ≤ (((pairs.filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum) := List.sum_nonneg fun y hy => by
        obtain ⟨u, _, rfl⟩ := List.mem_map.mp hy
        exact Real.rpow_nonneg hN0.le _
      have hP : 0 ≤ N ^ (2 * val A r x + val A r size) := Real.rpow_nonneg hN0.le _
      have hterm : qn.2 N * qn.1 N ≤ D * N ^ (2 * val A r x + val A r size) := by
        rw [hn N hN, Real.rpow_add hN0]
        calc N ^ val A r size * qn.1 N ≤ N ^ val A r size * (D * N ^ (2 * val A r x)) :=
              mul_le_mul_of_nonneg_left (hD N hN) (Real.rpow_nonneg hN0.le _)
          _ = _ := by ring
      simp only [List.map_cons, List.sum_cons, List.filterMap_cons, Option.map_some]
      nlinarith [hC N hN]

theorem concat_parts_nonneg :
    ∀ (pairs : List (Option Exp × Exp)) (qs : List ((ℝ → ℝ) × (ℝ → ℝ))), List.Forall₂ (ConcatPart A r) pairs qs →
      ∀ N : ℝ, 1 ≤ N → 0 ≤ (qs.map fun qn => qn.2 N * qn.1 N).sum := by
  intro pairs qs hf N hN
  induction hf with
  | nil => simp
  | @cons ps qn pairs qs hp _ ih =>
    simp only [List.map_cons, List.sum_cons]
    exact add_nonneg (mul_nonneg (by rw [hp.2.2 N hN]; exact Real.rpow_nonneg (by linarith) _) (hp.2.1 N hN)) ih

/-- `concat` (forward, or delta with absent parts): claims.CONCAT_FORWARD. `hid`: the concatenation's mean square
    times N^total is at most K Σ_i n_i ms_i (the identity ms · Σ n_i = Σ n_i ms_i with Σ n_i ≥ N^total). `htot`: the
    rule's total (the largest part's size, `concat_total`). -/
theorem concat_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (parts : List (Option Exp)) (tot : Exp)
    (htot : concatTotal op = pure tot) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (concat op parts).run s = .ok (ts, s')) (qy : ℝ → ℝ) (qs : List ((ℝ → ℝ) × (ℝ → ℝ)))
    (hparts : List.Forall₂ (ConcatPart A r) (parts.zip op.inputSizes) qs) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N * N ^ val A r tot ≤ K * (qs.map fun qn => qn.2 N * qn.1 N).sum) :
    UpperSum A r qy ts := by
  rw [concat_run op parts tot htot s] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
  obtain ⟨C, hC0, hC⟩ := concat_parts_le _ _ hparts
  refine ⟨max K 0 * C, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hT : 0 < N ^ val A r tot := Real.rpow_pos_of_pos hN0 _
  have hsum : ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
        fun p => concatTerm p.1 p.2 tot).map fun t => N ^ (2 * val A r t)).sum * N ^ val A r tot
      = (((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
          fun p => N ^ (2 * val A r p.1 + val A r p.2)).sum := by
    rw [List.map_map, ← List.sum_map_mul_right]
    congr 1
    apply List.map_congr_left
    intro p _
    simp only [Function.comp, concatTerm, val_add, val_one, val_smul]
    rw [← Real.rpow_add hN0]
    congr 1
    push_cast
    ring
  have hS0 := upperSum_nonneg_sum (A := A) (r := r) N hN
    ((((parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)).map
        fun p => concatTerm p.1 p.2 tot))
  have hq0 := concat_parts_nonneg _ _ hparts N hN
  have key : qy N * N ^ val A r tot ≤ (max K 0 * C * ((((parts.zip op.inputSizes).filterMap
      fun (part, size) => part.map fun x => (x, size)).map fun p => concatTerm p.1 p.2 tot).map
        fun t => N ^ (2 * val A r t)).sum) * N ^ val A r tot := by
    rw [mul_assoc, hsum]
    calc qy N * N ^ val A r tot ≤ K * (qs.map fun qn => qn.2 N * qn.1 N).sum := hid N hN
      _ ≤ max K 0 * (qs.map fun qn => qn.2 N * qn.1 N).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hq0
      _ ≤ max K 0 * (C * _) := mul_le_mul_of_nonneg_left (hC N hN) (le_max_right _ _)
      _ = _ := by ring
  exact le_of_mul_le_mul_right key hT

end TensorEngine.Rules
