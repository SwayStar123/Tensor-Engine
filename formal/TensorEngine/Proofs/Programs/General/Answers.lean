/- General NETSOR⊤: the executed program is `Fprog` of its answers (`gvarsT_eq_Fprog`), and the algebra of the
   unrevealed parts Π_Y W Π_X (`Umat`) under one more use. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.Transpose.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### Stage consistency -/

lemma realCol_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (W : Idx M n → ℝ) {s : ℕ} (hs : s ≤ k) :
    realCol mat tr σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) W s = realCol mat tr σ φ G W s := by
  unfold realCol
  rw [qd_snoc (cls mat tr) σ φ G z hs]

lemma projOut_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (c : Fin (2 * M)) {m : ℕ} (hm : m ≤ k + 1)
    (v : Fin n → ℝ) :
    projOut mat tr σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) c m v = projOut mat tr σ φ G c m v := by
  unfold projOut
  congr 1
  refine sum_congr rfl fun t _ => ?_
  rw [qd_snoc (cls mat tr) σ φ G z (by omega)]

lemma colOf_snoc_lt {k : ℕ} (A : Fin n → Fin k → ℝ) (v : Fin n → ℝ) {s : ℕ} (hs : s < k) :
    colOf (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (v i)) s = colOf A s := by
  funext i
  simp only [colOf, dif_pos hs, dif_pos (hs.trans (Nat.lt_succ_self k))]
  have : (⟨s, hs.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨s, hs⟩ := rfl
  rw [this, Fin.snoc_castSucc]

lemma colOf_snoc_last {k : ℕ} (A : Fin n → Fin k → ℝ) (v : Fin n → ℝ) :
    colOf (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (v i)) k = v := by
  funext i
  simp only [colOf, dif_pos (Nat.lt_succ_self k)]
  have : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
  rw [this, Fin.snoc_last]

/-- **The executed program is a deterministic function of its answers.** Also: the answers are the projected
    revealed columns (as seen from any later stage). -/
theorem gvarsT_eq_Fprog (W : Idx M n → ℝ) : ∀ k,
    gvarsT mat tr σ φ n k W = Fprog mat tr σ φ k (ansR mat tr σ φ k W) ∧
    ∀ s < k, colOf (ansR mat tr σ φ k W) s
      = projOut mat tr σ φ (gvarsT mat tr σ φ n k W) (oppClass mat tr s) s
          (realCol mat tr σ φ (gvarsT mat tr σ φ n k W) W s)
  | 0 => ⟨funext fun i => funext fun a => a.elim0, fun s hs => absurd hs (Nat.not_lt_zero s)⟩
  | k + 1 => by
      obtain ⟨ih1, ih2⟩ := gvarsT_eq_Fprog W k
      set G := gvarsT mat tr σ φ n k W with hGdef
      have hA : ansR mat tr σ φ (k + 1) W
          = fun i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr σ φ k W i)
              (ansStep mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W)) W i) := rfl
      have ha : ∀ s ≤ k, colOf (ansR mat tr σ φ (k + 1) W) s
          = projOut mat tr σ φ G (oppClass mat tr s) s (realCol mat tr σ φ G W s) := by
        intro s hs
        rcases lt_or_eq_of_le hs with h | rfl
        · rw [hA, colOf_snoc_lt _ _ h, ih2 s h]
        · rw [hA, colOf_snoc_last, ← ih1]
          rfl
      have hG' : gvarsT mat tr σ φ n (k + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (G i)
          ((if tr k then Ops.linearT (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (G j))
            else Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (G j))) i) := rfl
      have hinit : (fun i' => Fin.init (ansR mat tr σ φ (k + 1) W i')) = ansR mat tr σ φ k W := by
        funext i'
        rw [hA]
        exact Fin.init_snoc _ _
      refine ⟨?_, ?_⟩
      · funext i
        show _ = Fin.snoc (α := fun _ => ℝ) (Fprog mat tr σ φ k (fun i' => Fin.init (ansR mat tr σ φ (k + 1) W i')) i)
          (newCoord mat tr σ φ (Fprog mat tr σ φ k (fun i' => Fin.init (ansR mat tr σ φ (k + 1) W i')))
            (colOf (ansR mat tr σ φ (k + 1) W)) i)
        rw [hinit, ← ih1, hG']
        beta_reduce
        congr 1
        rw [linearOp_eq mat tr σ φ G W i, newCoord, Finset.sum_apply]
        refine sum_congr rfl fun s _ => ?_
        rw [Pi.smul_apply, smul_eq_mul, gam_eq_realCol mat tr σ φ G W _ ha s (Nat.lt_succ_iff.1 s.isLt)]
      · intro s hs
        rw [hG', projOut_snoc mat tr σ φ G _ _ (by omega), realCol_snoc mat tr σ φ G _ W (Nat.lt_succ_iff.1 hs)]
        exact ha s (Nat.lt_succ_iff.1 hs)

/-! ### Projections as matrices -/

lemma cls_fwd {k : ℕ} (h : tr k = false) : cls mat tr k = fClass (mat k) := by
  apply Fin.ext
  simp [cls, fClass, h]

lemma cls_bwd {k : ℕ} (h : tr k = true) : cls mat tr k = bClass (mat k) := by
  apply Fin.ext
  simp [cls, bClass, h]

lemma fClass_ne_bClass (w w' : Fin M) : fClass w ≠ bClass w' := by
  intro h
  have := congrArg Fin.val h
  simp [fClass, bClass] at this
  omega

lemma fClass_inj {w w' : Fin M} (h : fClass w = fClass w') : w = w' := by
  have := congrArg Fin.val h
  simp only [fClass] at this
  exact Fin.ext (by omega)

lemma bClass_inj {w w' : Fin M} (h : bClass w = bClass w') : w = w' := by
  have := congrArg Fin.val h
  simp only [bClass] at this
  exact Fin.ext (by omega)

lemma piPerp_symm {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (l j : Fin n) :
    piPerp (cls mat tr) σ φ G c l j = piPerp (cls mat tr) σ φ G c j l := by
  unfold piPerp
  congr 1
  · by_cases h : l = j
    · simp [h]
    · simp [h, Ne.symm h]
  · exact sum_congr rfl fun t _ => by split_ifs <;> ring

lemma projOut_eq_piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (v : Fin n → ℝ) (i : Fin n) :
    projOut mat tr σ φ G c k v i = ∑ l, piPerp (cls mat tr) σ φ G c i l * v l := by
  simp only [projOut, piPerp, Pi.sub_apply, Finset.sum_apply, sub_mul, sum_sub_distrib, ite_mul, one_mul,
    zero_mul, sum_ite_eq, mem_univ, if_true]
  congr 1
  simp_rw [sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun t _ => ?_
  split_ifs
  · simp only [Pi.smul_apply, smul_eq_mul, dot]
    rw [sum_mul]
    exact sum_congr rfl fun l _ => by ring
  · simp

/-- Π q_k = q_k for the class of instruction k (q_k is orthogonal to the earlier directions of its class). -/
lemma piPerp_qd_self {k : ℕ} (G : Fin n → Fin k → ℝ) (m : Fin n) :
    ∑ j, piPerp (cls mat tr) σ φ G (cls mat tr k) m j * qd (cls mat tr) σ φ G k j = qd (cls mat tr) σ φ G k m := by
  rw [← qd_piPerp (cls mat tr) σ φ G m]
  refine sum_congr rfl fun j _ => ?_
  rw [piPerp_symm, mul_comm]

lemma projOut_zero {k : ℕ} (G : Fin n → Fin k → ℝ) (c : Fin (2 * M)) (m : ℕ) :
    projOut mat tr σ φ G c m 0 = 0 := by
  simp [projOut, dot]

end TensorEngine.Programs
