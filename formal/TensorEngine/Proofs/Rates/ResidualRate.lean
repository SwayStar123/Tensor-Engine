import TensorEngine.Proofs.Rates.UsedOnceRate
import TensorEngine.Proofs.ResidualLimit.Init

/-! The residual MLP at init (`ResidualLimit.Init`) is a used-once program: instruction k ∈ [1, L] reads act of the
stream `strmL c`, one linear functional of the earlier G-vars with Lipschitz constant La. `residual_init_rate` is
`used_once_init_rate` at the readouts "G-var l + 1" (a block's `Ops.linear` output) and `cf c` (the stream), with the
reference values read off `qvarN_progVar`. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits Programs.ResNet

/-- The limit variance of block l + 1's output is σw² F(q_l). -/
theorem progVar_block (act : ℝ → ℝ) (s0 σw c : ℝ) (L : ℕ) {La : ℝ} (hLa : 0 ≤ La) (hact : PL1 act La 0) {l : ℕ}
    (hl : l < L) :
    (progVar (initσ s0 σw 0 L) (initφ act c L) (l + 2) (Fin.last (l + 1)) : ℝ)
      = σw ^ 2 * Fsq act (resQ act s0 σw c l) := by
  have hLq : 0 ≤ 2 * La * (|act 0| + La) := by
    have := abs_nonneg (act 0)
    positivity
  set P := progVar (initσ s0 σw 0 L) (initφ act c L) (l + 1)
  have hqeq : qvarN c P = (resQ act s0 σw c l).toNNReal :=
    NNReal.eq (by rw [qvarN_progVar act s0 σw 0 c L hLa hact l hl.le, Real.coe_toNNReal _ (resQ_nonneg act s0 σw c l)])
  have hphi : (fun u : Fin (l + 1) → ℝ => initφ act c L (l + 1) u ^ 2) = fun u => (fun x => act x ^ 2) (strmL c u) := by
    funext u
    simp [initφ, Nat.succ_le_of_lt hl]
  have hsig : initσ s0 σw 0 L (l + 1) = σw := by simp [initσ, Nat.succ_le_of_lt hl]
  have hit := gaussIter_strmL c l (fun x => act x ^ 2) _ _ hLq (hact.sq hLa) P
  have hnn : 0 ≤ σw ^ 2 * Fsq act (resQ act s0 σw c l) := mul_nonneg (sq_nonneg _) (Fsq_nonneg _ _)
  show ((Fin.snoc (α := fun _ => NNReal) P
    (initσ s0 σw 0 L (l + 1) ^ 2 * gaussIter (l + 1) P (fun u => initφ act c L (l + 1) u ^ 2)).toNNReal :
    Fin (l + 2) → NNReal) (Fin.last (l + 1)) : ℝ) = _
  rw [Fin.snoc_last, hphi, hsig, hit, hqeq]
  exact Real.coe_toNNReal _ hnn

/-- A one-hot readout of the last coordinate. -/
theorem sum_onehot (l : ℕ) (f : Fin (l + 2) → ℝ) :
    ∑ j : Fin (l + 2), (if (j : ℕ) = l + 1 then (1 : ℝ) else 0) * f j = f (Fin.last (l + 1)) := by
  rw [Finset.sum_eq_single (Fin.last (l + 1))]
  · simp
  · intro j _ hj
    have : (j : ℕ) ≠ l + 1 := fun h => hj (Fin.ext h)
    simp [this]
  · simp

/-- **`residual_init_rate`.** Residual MLP at init, any Lipschitz activation: the RMS of block l + 1's `Ops.linear`
    output and of the executed stream x_l concentrate at n^-½ in L² around their limits. -/
theorem residual_init_rate (act : ℝ → ℝ) (La s0 σw c : ℝ) (L : ℕ) (hlip : ∀ x y, |act x - act y| ≤ La * |x - y|)
    (n l : ℕ) (hn : 0 < n) :
    (l < L → ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n
            (Ops.linear (σw / Real.sqrt n) ω.2 (fun j => act (execX act s0 σw c l ω.1 j))))
          - Real.sqrt (σw ^ 2 * Fsq act (resQ act s0 σw c l))) ^ 2)
          ∂(progLaw n (l + 2))
        ≤ ENNReal.ofReal (uoRead (initσ s0 σw 0 L) (initφ act c L)
            (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => cf c j) (l + 2)
            (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2 / n)) ∧
      (l ≤ L → ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (execX act s0 σw c l ω))
          - Real.sqrt (resQ act s0 σw c l)) ^ 2) ∂(progLaw n (l + 1))
        ≤ ENNReal.ofReal (uoRead (initσ s0 σw 0 L) (initφ act c L)
            (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => cf c j) (l + 1)
            (fun j => cf c j) ^ 2 / n)) := by
  have hLa : 0 ≤ La := (abs_nonneg _).trans ((hlip 0 1).trans_eq (by simp [abs_of_nonneg]))
  have hact : PL1 act La 0 := fun x y => by simpa using hlip x y
  have hφ : ∀ k (u u' : Fin k → ℝ), |initφ act c L k u - initφ act c L k u'|
      ≤ (if 1 ≤ k ∧ k ≤ L then La else 0) * |∑ j, cf c j * (u j - u' j)| := by
    intro k u u'
    by_cases hk : 1 ≤ k ∧ k ≤ L
    · simp only [initφ, hk, and_self, ite_true, strmL]
      refine (hlip _ _).trans_eq ?_
      rw [← Finset.sum_sub_distrib]
      exact congrArg _ (congrArg _ (Finset.sum_congr rfl fun j _ => (mul_sub _ _ _).symm))
    · simp [initφ, hk]
  have key := fun k => used_once_init_rate (σ := initσ s0 σw 0 L) (φ := initφ act c L)
    (Lφ := fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (w := fun _ j => cf c j) hφ n k hn
  refine ⟨fun hl => ?_, fun hl => ?_⟩
  · have h := (key (l + 2)).2 (fun j => if (j : ℕ) = l + 1 then 1 else 0)
    have hl1 : l + 1 ≤ L := hl
    have hσ : initσ s0 σw 0 L (l + 1) = σw := by simp [initσ, hl1]
    have hv : ∑ j : Fin (l + 2), (if (j : ℕ) = l + 1 then (1 : ℝ) else 0) ^ 2
        * (progVar (initσ s0 σw 0 L) (initφ act c L) (l + 2) j : ℝ) = σw ^ 2 * Fsq act (resQ act s0 σw c l) := by
      rw [← progVar_block act s0 σw c L hLa hact hl, ← sum_onehot l
        (fun j => (progVar (initσ s0 σw 0 L) (initφ act c L) (l + 2) j : ℝ))]
      refine Finset.sum_congr rfl fun j _ => ?_
      split_ifs <;> simp
    refine le_of_eq_of_le (lintegral_congr fun ω => ?_) h
    rw [hv]
    congr 5
    funext i
    rw [sum_onehot (f := fun j => gvars (initσ s0 σw 0 L) (initφ act c L) n (l + 2) ω i j), gvars_succ']
    simp only [Fin.snoc_last, hσ]
    refine congrArg (fun v => Ops.linear (σw / Real.sqrt n) ω.2 v i) (funext fun j => ?_)
    rw [execX_eq act s0 σw 0 c L l (Nat.le_of_succ_le hl1) ω.1 j]
    simp [initφ, hl1]
  · have h := (key (l + 1)).2 (fun j => cf c j)
    have hq : ∑ j, cf c j ^ 2 * (progVar (initσ s0 σw 0 L) (initφ act c L) (l + 1) j : ℝ) = resQ act s0 σw c l := by
      rw [← qvarN_progVar act s0 σw 0 c L hLa hact l hl]
      rfl
    refine le_of_eq_of_le (lintegral_congr fun ω => ?_) h
    rw [hq]
    congr 5
    funext i
    rw [execX_eq act s0 σw 0 c L l hl ω i]
    rfl

end TensorEngine.Rates
