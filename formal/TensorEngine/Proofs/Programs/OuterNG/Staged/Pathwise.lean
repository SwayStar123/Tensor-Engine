/- Pathwise line steps between two runs of a primitive program: a register moves by at
   most Env·(‖Δc‖ + (1 + r)Δ), a G-var by its move across the draws plus |s|‖W'/√n‖_op times its register's move. -/
import TensorEngine.Proofs.Programs.OuterAS.Primitive
import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.Programs.Univ.OpNormMoments
import TensorEngine.Proofs.ResidualLimit.OneStep

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d n : ℕ}

lemma mean_le_sqrt_ms (u : Fin n → ℝ) : (∑ α, u α) / n ≤ Real.sqrt (Stab.ms u) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Stab.ms]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := u)
  rw [Finset.card_univ, Fintype.card_fin] at hcs
  refine (le_abs_self _).trans (Real.abs_le_sqrt ?_)
  rw [div_pow, Stab.ms, div_le_div_iff₀ (by positivity) hn']
  calc (∑ α, u α) ^ 2 * n ≤ (n * ∑ α, u α ^ 2) * n := mul_le_mul_of_nonneg_right hcs hn'.le
    _ = _ := by ring

/-- A vector bounded entrywise by A + B u has root mean square at most A + B·rms(u). -/
lemma sqrt_ms_le {v u : Fin n → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hu : ∀ α, 0 ≤ u α)
    (h : ∀ α, |v α| ≤ A + B * u α) : Real.sqrt (Stab.ms v) ≤ A + B * Real.sqrt (Stab.ms u) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Stab.ms, Finset.univ_eq_empty, Finset.sum_empty, CharP.cast_eq_zero, div_zero, Real.sqrt_zero,
      mul_zero, add_zero]
    exact hA
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hmean := mean_le_sqrt_ms u
  have hsq : Stab.ms u = Real.sqrt (Stab.ms u) ^ 2 := (Real.sq_sqrt (Stab.ms_nonneg u)).symm
  have hu' : 0 ≤ (∑ α, u α) / n := div_nonneg (Finset.sum_nonneg fun α _ => hu α) hn'.le
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  calc Stab.ms v ≤ (∑ α, (A ^ 2 + 2 * A * B * u α + B ^ 2 * u α ^ 2)) / n := by
        unfold Stab.ms
        gcongr with α
        have := abs_le.1 (h α)
        nlinarith
    _ = A ^ 2 + 2 * A * B * ((∑ α, u α) / n) + B ^ 2 * Stab.ms u := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, ← Finset.mul_sum, ← Finset.mul_sum,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Stab.ms]
        field_simp
    _ ≤ A ^ 2 + 2 * A * B * Real.sqrt (Stab.ms u) + B ^ 2 * Real.sqrt (Stab.ms u) ^ 2 := by
        rw [← hsq]
        gcongr
    _ = _ := by ring

/-- The root mean square is at most the sup norm. -/
lemma sqrt_ms_le_norm (v : Fin n → ℝ) : Real.sqrt (Stab.ms v) ≤ ‖v‖ := by
  have h := sqrt_ms_le (u := fun _ => 0) (norm_nonneg v) le_rfl (fun _ => le_rfl) fun α => by
    rw [mul_zero, add_zero, ← Real.norm_eq_abs]
    exact norm_le_pi_norm v α
  rwa [zero_mul, add_zero] at h

lemma sqrt_ms_norm_le {k : ℕ} (X X' : Fin n → Fin k → ℝ) :
    Real.sqrt (Stab.ms fun α => ‖X α - X' α‖) ≤ traceDistance X X' := by
  refine Real.sqrt_le_sqrt ?_
  have hrow (α : Fin n) : ‖X α - X' α‖ ^ 2 ≤ ∑ j, (X α j - X' α j) ^ 2 := by
    have h : ‖X α - X' α‖ ≤ Real.sqrt (∑ j, (X α j - X' α j) ^ 2) :=
      (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun j => by
        rw [Real.norm_eq_abs, Pi.sub_apply]
        exact Real.abs_le_sqrt (Finset.single_le_sum (f := fun j => (X α j - X' α j) ^ 2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ j))
    calc _ ≤ Real.sqrt (∑ j, (X α j - X' α j) ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h 2
      _ = _ := Real.sq_sqrt (by positivity)
  simp only [Stab.ms]
  rw [← Finset.sum_div, Finset.sum_comm]
  gcongr with α
  exact hrow α

/-- Every entry of X − X' is at most √n times the trace distance. -/
lemma norm_le_add_sqrt_mul {k : ℕ} (X X' : Fin n → Fin k → ℝ) :
    ‖X‖ ≤ ‖X'‖ + Real.sqrt n * traceDistance X X' := by
  refine (norm_le_insert' X X').trans (add_le_add le_rfl ?_)
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).2 fun α =>
    (pi_norm_le_iff_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).2 fun j => ?_
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos α
  have hcancel (S : ℝ) : (n : ℝ) * (S / n) = S := by field_simp
  rw [Real.norm_eq_abs, Pi.sub_apply, Pi.sub_apply, ← Real.sqrt_mul hn.le]
  refine Real.abs_le_sqrt ?_
  simp only [Stab.ms, Finset.mul_sum, hcancel]
  calc _ ≤ ∑ β, (X β j - X' β j) ^ 2 :=
        Finset.single_le_sum (f := fun β => (X β j - X' β j) ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ α)
    _ ≤ _ := Finset.single_le_sum (f := fun j => ∑ β, (X β j - X' β j) ^ 2) (fun _ _ => by positivity)
        (Finset.mem_univ j)

private lemma sqrt_add_le_three {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    Real.sqrt (a ^ 2 + b + c) ≤ a + Real.sqrt b + Real.sqrt c := by
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  nlinarith [Real.sq_sqrt hb, Real.sq_sqrt hc, Real.sqrt_nonneg b, Real.sqrt_nonneg c,
    mul_nonneg ha (Real.sqrt_nonneg b), mul_nonneg ha (Real.sqrt_nonneg c),
    mul_nonneg (Real.sqrt_nonneg b) (Real.sqrt_nonneg c)]

/-- One more line adds its G-var's and register's mean squares to the squared trace distance. -/
lemma traceDistance_next_le {k : ℕ} (ℓ : Line M V d k) (c c' : Fin d → ℝ) (x x' : PrimitiveDraw M V n)
    (X X' : Fin n → Fin (k + k) → ℝ) :
    traceDistance (ℓ.next c x X) (ℓ.next c' x' X') ≤ traceDistance X X' +
      Real.sqrt (Stab.ms fun α => stepValue ℓ.step x (ℓ.reg c X) α - stepValue ℓ.step x' (ℓ.reg c' X') α) +
      Real.sqrt (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c' X' α) := by
  have hsum : ∑ j, Stab.ms (fun i => ℓ.next c x X i j - ℓ.next c' x' X' i j) =
      traceDistance X X' ^ 2 +
        Stab.ms (fun α => stepValue ℓ.step x (ℓ.reg c X) α - stepValue ℓ.step x' (ℓ.reg c' X') α) +
        Stab.ms (fun α => ℓ.reg c X α - ℓ.reg c' X' α) := by
    rw [traceDistance, Real.sq_sqrt (Finset.sum_nonneg fun j _ => Stab.ms_nonneg _)]
    simp only [Fin.sum_univ_add, Fin.sum_univ_castSucc, Line.next, Fin.append_left, Fin.append_right,
      Fin.snoc_castSucc, Fin.snoc_last]
    ring
  rw [traceDistance, hsum]
  exact sqrt_add_le_three (Real.sqrt_nonneg _) (Stab.ms_nonneg _) (Stab.ms_nonneg _)

/-- The rows summed at one slot of a register average to the mean row. -/
private lemma sum_comp_eval_div {r : ℕ} (hn : 0 < n) (l : Fin r) (g : Fin n → ℝ) :
    (∑ β : Fin r → Fin n, g (β l)) / (n : ℝ) ^ r = (∑ γ, g γ) / n := by
  classical
  let e := Equiv.piSplitAt l fun _ : Fin r => Fin n
  have hsum : ∑ β : Fin r → Fin n, g (β l) = Fintype.card ({j // j ≠ l} → Fin n) * ∑ γ, g γ := by
    rw [← e.symm.sum_comp, Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun γ _ => ?_
    simp [e, Equiv.piSplitAt, mul_comm]
  have hcard : (n : ℝ) ^ r = n * Fintype.card ({j // j ≠ l} → Fin n) := by
    have h := Fintype.card_congr e
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin] at h
    exact_mod_cast h
  have hpos : (0 : ℝ) < Fintype.card ({j // j ≠ l} → Fin n) := by
    have : Nonempty ({j // j ≠ l} → Fin n) := ⟨fun _ => ⟨0, hn⟩⟩
    exact_mod_cast Fintype.card_pos
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [hsum, hcard]
  field_simp

/-- A register moves by at most Env·(‖Δc‖ + ‖ΔX_α‖ + r·mean_γ ‖ΔX_γ‖), Env polynomial in the scalars and rows. -/
lemma abs_reg_sub_le {k : ℕ} (ℓ : Line M V d k) : ∃ L : ℝ, 0 ≤ L ∧ ∃ p : ℕ,
    ∀ (c c' : Fin d → ℝ) {n : ℕ} (X X' : Fin n → Fin (k + k) → ℝ) (α : Fin n),
      |ℓ.reg c X α - ℓ.reg c' X' α| ≤ L * (1 + ‖c‖ + ‖c'‖ + ‖X‖ + ‖X'‖) ^ p *
        (‖c - c'‖ + ‖X α - X' α‖ + ℓ.order * ((∑ γ, ‖X γ - X' γ‖) / n)) := by
  obtain ⟨L, p, hpl⟩ := ℓ.regular
  refine ⟨|L|, abs_nonneg L, p, fun c c' n X X' α => ?_⟩
  have hn : 0 < n := Fin.pos α
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨E, hE⟩ : ∃ E : ℝ, E = |L| * (1 + ‖c‖ + ‖c'‖ + ‖X‖ + ‖X'‖) ^ p := ⟨_, rfl⟩
  have hE₀ : 0 ≤ E := by rw [hE]; positivity
  let g (γ : Fin n) : ℝ := ‖X γ - X' γ‖
  have hterm (β : Fin ℓ.order → Fin n) :
      |stepKernel ℓ.step (ℓ.kernel c) (X α) (fun l => X (β l)) -
          stepKernel ℓ.step (ℓ.kernel c') (X' α) (fun l => X' (β l))| ≤
        E * (‖c - c'‖ + ‖X α - X' α‖ + ∑ l, g (β l)) := by
    have hz (c : Fin d → ℝ) (X : Fin n → Fin (k + k) → ℝ) :
        ‖((c, (X α, fun l => X (β l))) : (Fin d → ℝ) × Slots k ℓ.order)‖ ≤ ‖c‖ + ‖X‖ :=
      norm_prod_le_iff.2 ⟨le_add_of_nonneg_right (norm_nonneg X), norm_prod_le_iff.2
        ⟨(norm_le_pi_norm X α).trans (le_add_of_nonneg_left (norm_nonneg c)),
          (pi_norm_le_iff_of_nonneg (by positivity)).2 fun l =>
            (norm_le_pi_norm X (β l)).trans (le_add_of_nonneg_left (norm_nonneg c))⟩⟩
    have hs := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => norm_nonneg (X (β l) - X' (β l))
    have hzz : ‖((c, (X α, fun l => X (β l))) : (Fin d → ℝ) × Slots k ℓ.order) - (c', (X' α, fun l => X' (β l)))‖ ≤
        ‖c - c'‖ + ‖X α - X' α‖ + ∑ l, g (β l) := by
      rw [Prod.mk_sub_mk, Prod.mk_sub_mk]
      refine norm_prod_le_iff.2 ⟨by linarith [norm_nonneg (X α - X' α)], norm_prod_le_iff.2
        ⟨by linarith [norm_nonneg (c - c')], (pi_norm_le_iff_of_nonneg (by positivity)).2 fun l => ?_⟩⟩
      have := Finset.single_le_sum (f := fun l => ‖X (β l) - X' (β l)‖) (fun _ _ => norm_nonneg _)
        (Finset.mem_univ l)
      simp only [Pi.sub_apply]
      linarith [norm_nonneg (c - c'), norm_nonneg (X α - X' α)]
    have hκ : |ℓ.kernel c (X α) (fun l => X (β l)) - ℓ.kernel c' (X' α) (fun l => X' (β l))| ≤
        E * (‖c - c'‖ + ‖X α - X' α‖ + ∑ l, g (β l)) := by
      refine (hpl.abs (c, (X α, fun l => X (β l))) (c', (X' α, fun l => X' (β l)))).trans ?_
      rw [hE]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [hz c X, hz c' X']) p) (abs_nonneg L)) hzz (norm_nonneg _) (by positivity)
    rcases ℓ.step with _ | _ | _ <;> simp only [stepKernel]
    · exact hκ
    · exact hκ
    · rw [sub_self, abs_zero]
      positivity
  have hnr : (n : ℝ) ^ ℓ.order ≠ 0 := pow_ne_zero _ hn'.ne'
  have hc : ∑ β : Fin ℓ.order → Fin n, ∑ l, g (β l) = ∑ l, ∑ β : Fin ℓ.order → Fin n, g (β l) :=
    Finset.sum_comm
  calc
    |ℓ.reg c X α - ℓ.reg c' X' α| = |∑ β : Fin ℓ.order → Fin n, (stepKernel ℓ.step (ℓ.kernel c) (X α)
        (fun l => X (β l)) - stepKernel ℓ.step (ℓ.kernel c') (X' α) (fun l => X' (β l)))| / (n : ℝ) ^ ℓ.order := by
      rw [Line.reg, Line.reg, ← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos (pow_pos hn' _)]
    _ ≤ (∑ β : Fin ℓ.order → Fin n, E * (‖c - c'‖ + ‖X α - X' α‖ + ∑ l, g (β l))) / (n : ℝ) ^ ℓ.order := by
      gcongr
      exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun β _ => hterm β)
    _ = E * (‖c - c'‖ + ‖X α - X' α‖) + E * ∑ l, (∑ β : Fin ℓ.order → Fin n, g (β l)) / (n : ℝ) ^ ℓ.order := by
      rw [← Finset.mul_sum, Finset.sum_add_distrib, hc, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
        Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, ← Finset.sum_div]
      field_simp
    _ = _ := by
      rw [Finset.sum_congr rfl fun l _ => sum_comp_eval_div hn l g]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hE, g]
      ring

/-- Root-mean-square register move: at most `Env · (‖Δc‖ + (1 + r) · Δ)`. -/
lemma sqrt_ms_reg_sub_le {k : ℕ} (ℓ : Line M V d k) : ∃ L : ℝ, 0 ≤ L ∧ ∃ p : ℕ,
    ∀ (c c' : Fin d → ℝ) {n : ℕ} (X X' : Fin n → Fin (k + k) → ℝ),
      Real.sqrt (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c' X' α) ≤
        L * (1 + ‖c‖ + ‖c'‖ + ‖X‖ + ‖X'‖) ^ p * (‖c - c'‖ + (1 + ℓ.order) * traceDistance X X') := by
  obtain ⟨L, hL, p, hreg⟩ := abs_reg_sub_le ℓ
  refine ⟨L, hL, p, fun c c' n X X' => ?_⟩
  let u : Fin n → ℝ := fun α => ‖X α - X' α‖
  have hu : Real.sqrt (Stab.ms u) ≤ traceDistance X X' := sqrt_ms_norm_le X X'
  have hmean : (∑ γ, u γ) / n ≤ traceDistance X X' := (mean_le_sqrt_ms u).trans hu
  have hmean₀ : 0 ≤ (∑ γ, u γ) / n := div_nonneg (Finset.sum_nonneg fun γ _ => norm_nonneg _) (Nat.cast_nonneg n)
  obtain ⟨Env, hEnv⟩ : ∃ Env : ℝ, Env = L * (1 + ‖c‖ + ‖c'‖ + ‖X‖ + ‖X'‖) ^ p := ⟨_, rfl⟩
  have hEnv₀ : 0 ≤ Env := by
    rw [hEnv]
    positivity
  have h := sqrt_ms_le (A := Env * (‖c - c'‖ + ℓ.order * ((∑ γ, u γ) / n))) (B := Env) (u := u)
    (by positivity) hEnv₀ (fun α => norm_nonneg _) fun α => (hreg c c' X X' α).trans_eq (by
      rw [hEnv]
      ring)
  calc Real.sqrt (Stab.ms fun α => ℓ.reg c X α - ℓ.reg c' X' α) ≤ _ := h
    _ ≤ Env * (‖c - c'‖ + ℓ.order * traceDistance X X') + Env * traceDistance X X' :=
      add_le_add (mul_le_mul_of_nonneg_left (add_le_add le_rfl (mul_le_mul_of_nonneg_left hmean
        (Nat.cast_nonneg _))) hEnv₀) (mul_le_mul_of_nonneg_left hu hEnv₀)
    _ = _ := by
      rw [hEnv]
      ring

/-- The G-var's operator-norm factor: |s|‖W/√n‖_op for a MatMul, 0 otherwise. -/
def opFactor (s : PrimitiveStep M V) (x : PrimitiveDraw M V n) : ℝ :=
  match s with
  | .matMul w _ σ => |σ| * Univ.opNorm fun i j => blk x.2 w i j / Real.sqrt n
  | _ => 0

lemma opFactor_nonneg (s : PrimitiveStep M V) (x : PrimitiveDraw M V n) : 0 ≤ opFactor s x := by
  cases s with
  | register => exact le_rfl
  | matMul w t σ => exact mul_nonneg (abs_nonneg σ) (Univ.opNorm_nonneg _)
  | input v => exact le_rfl

lemma measurable_opFactor (s : PrimitiveStep M V) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => opFactor s x := by
  cases s with
  | register => exact measurable_const
  | matMul w t σ =>
    exact measurable_const.mul (Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i =>
      measurable_pi_iff.2 fun j => ((measurable_pi_apply (w, i, j)).comp measurable_snd).div_const _))
  | input v => exact measurable_const

lemma sqrt_ms_mul_le (σ : ℝ) (B : Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    Real.sqrt (Stab.ms fun α => σ * ∑ j, B α j * v j) ≤ |σ| * Univ.opNorm B * Real.sqrt (Stab.ms v) := by
  have hle : Stab.ms (fun α => σ * ∑ j, B α j * v j) ≤ (|σ| * Univ.opNorm B) ^ 2 * Stab.ms v := by
    unfold Stab.ms
    calc (∑ α, (σ * ∑ j, B α j * v j) ^ 2) / n = σ ^ 2 * ((∑ α, (∑ j, B α j * v j) ^ 2) / n) := by
          rw [← mul_div_assoc, Finset.mul_sum]
          simp only [mul_pow]
      _ ≤ σ ^ 2 * ((Univ.opNorm B ^ 2 * ∑ j, v j ^ 2) / n) := by
          gcongr
          exact Univ.opNormLe_opNorm B v
      _ = _ := by
          rw [mul_pow, sq_abs]
          ring
  calc _ ≤ Real.sqrt ((|σ| * Univ.opNorm B) ^ 2 * Stab.ms v) := Real.sqrt_le_sqrt hle
    _ = _ := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg (abs_nonneg σ) (Univ.opNorm_nonneg B))]

/-- A G-var moves by at most the step's operator-norm factor times its register's move. -/
lemma sqrt_ms_stepValue_sub_le (s : PrimitiveStep M V) (x : PrimitiveDraw M V n) (h h' : Fin n → ℝ) :
    Real.sqrt (Stab.ms fun α => stepValue s x h α - stepValue s x h' α) ≤
      opFactor s x * Real.sqrt (Stab.ms fun α => h α - h' α) := by
  cases s with
  | register => simp [Stab.ms, opFactor]
  | input v => simp [Stab.ms, opFactor]
  | matMul w t σ =>
    let B : Fin n → Fin n → ℝ := fun i j => blk x.2 w i j / Real.sqrt n
    cases t
    · have he : (fun α => stepValue (.matMul w false σ) x h α - stepValue (.matMul w false σ) x h' α) =
          fun α => σ * ∑ j, B α j * (h j - h' j) := by
        funext α
        simp only [stepValue, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
        rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [B]
        ring
      rw [he]
      exact sqrt_ms_mul_le σ B fun j => h j - h' j
    · have he : (fun α => stepValue (.matMul w true σ) x h α - stepValue (.matMul w true σ) x h' α) =
          fun α => σ * ∑ j, B j α * (h j - h' j) := by
        funext α
        simp only [stepValue, ↓reduceIte, Ops.linearT_apply]
        rw [← sub_mul, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [B]
        ring
      rw [he]
      refine (sqrt_ms_mul_le σ (fun i j => B j i) fun j => h j - h' j).trans_eq ?_
      rw [Univ.opNorm_transpose]
      rfl

/-- On two draws, a G-var moves by its move across the draws at one register (W h − W'h) plus the second draw's
    operator-norm factor times its register's move (W'(h − h')). -/
lemma sqrt_ms_stepValue_sub_le_two (s : PrimitiveStep M V) (x x' : PrimitiveDraw M V n) (h h' : Fin n → ℝ) :
    Real.sqrt (Stab.ms fun α => stepValue s x h α - stepValue s x' h' α) ≤
      Real.sqrt (Stab.ms fun α => stepValue s x h α - stepValue s x' h α) +
        opFactor s x' * Real.sqrt (Stab.ms fun α => h α - h' α) := by
  have hsplit : (fun α => stepValue s x h α - stepValue s x' h' α) =
      fun α => (stepValue s x h α - stepValue s x' h α) + (stepValue s x' h α - stepValue s x' h' α) := by
    funext α
    ring
  rw [hsplit]
  exact (ResNet.nrm_add_le _ _).trans (add_le_add le_rfl (sqrt_ms_stepValue_sub_le s x' h h'))

/-- One line's pathwise step on draws x, x': Δ_(k+1) ≤ Δ_k + D + (1 + opFactor x')·Env·(‖Δc‖ + (1 + r)Δ_k), D the
    G-var's move across the draws at x's register, Env polynomial in ‖c'‖, ‖Δc‖, the rows at (c', x') and √nΔ_k. -/
lemma traceDistance_rows_succ_le (P : PrimitiveProgram M V d) (k : ℕ) : ∃ L : ℝ, 0 ≤ L ∧ ∃ p : ℕ,
    ∀ (c c' : Fin d → ℝ) {n : ℕ} (x x' : PrimitiveDraw M V n),
      traceDistance (P.rows (k + 1) c x) (P.rows (k + 1) c' x') ≤ traceDistance (P.rows k c x) (P.rows k c' x') +
        Real.sqrt (Stab.ms fun α => stepValue (P.step k) x ((P.line k).reg c (P.rows k c x)) α -
          stepValue (P.step k) x' ((P.line k).reg c (P.rows k c x)) α) +
        (1 + opFactor (P.step k) x') * (L * (1 + 2 * ‖c'‖ + ‖c - c'‖ + 2 * ‖P.rows k c' x'‖ +
          Real.sqrt n * traceDistance (P.rows k c x) (P.rows k c' x')) ^ (p + 1)) *
        (‖c - c'‖ + (1 + (P.line k).order) * traceDistance (P.rows k c x) (P.rows k c' x')) := by
  obtain ⟨L, hL, p, hreg⟩ := sqrt_ms_reg_sub_le (P.line k)
  refine ⟨L, hL, p, fun c c' n x x' => ?_⟩
  rw [rows_succ, rows_succ]
  set X := P.rows k c x
  set X' := P.rows k c' x'
  set D := Real.sqrt (Stab.ms fun α => stepValue (P.step k) x ((P.line k).reg c X) α -
    stepValue (P.step k) x' ((P.line k).reg c X) α)
  set T := traceDistance X X'
  have hT : 0 ≤ T := Real.sqrt_nonneg _
  obtain ⟨Env, hEnv⟩ : ∃ Env : ℝ, Env = L * (1 + ‖c‖ + ‖c'‖ + ‖X‖ + ‖X'‖) ^ p := ⟨_, rfl⟩
  set R := Real.sqrt (Stab.ms fun α => (P.line k).reg c X α - (P.line k).reg c' X' α)
  have hR : R ≤ Env * (‖c - c'‖ + (1 + (P.line k).order) * T) := by
    rw [hEnv]
    exact hreg c c' X X'
  have hG : Real.sqrt (Stab.ms fun α => stepValue (P.line k).step x ((P.line k).reg c X) α -
      stepValue (P.line k).step x' ((P.line k).reg c' X') α) ≤ D + opFactor (P.step k) x' * R :=
    sqrt_ms_stepValue_sub_le_two (P.step k) x x' _ _
  have hop := opFactor_nonneg (P.step k) x'
  have hcn : ‖c‖ ≤ ‖c'‖ + ‖c - c'‖ := norm_le_insert' c c'
  have hXn : ‖X‖ ≤ ‖X'‖ + Real.sqrt n * T := norm_le_add_sqrt_mul X X'
  have hsT : 0 ≤ Real.sqrt n * T := mul_nonneg (Real.sqrt_nonneg _) hT
  have hb : 1 ≤ 1 + 2 * ‖c'‖ + ‖c - c'‖ + 2 * ‖X'‖ + Real.sqrt n * T := by
    linarith [norm_nonneg c', norm_nonneg (c - c'), norm_nonneg X']
  have hEnvle : Env ≤ L * (1 + 2 * ‖c'‖ + ‖c - c'‖ + 2 * ‖X'‖ + Real.sqrt n * T) ^ (p + 1) := by
    rw [hEnv]
    refine mul_le_mul_of_nonneg_left ((pow_le_pow_left₀ (by positivity) ?_ p).trans
      (pow_le_pow_right₀ hb p.le_succ)) hL
    linarith
  have hF : 0 ≤ ‖c - c'‖ + (1 + (P.line k).order) * T := by positivity
  calc
    _ ≤ T + D + opFactor (P.step k) x' * R + R :=
      (traceDistance_next_le (P.line k) c c' x x' X X').trans (by linarith)
    _ = T + D + (1 + opFactor (P.step k) x') * R := by ring
    _ ≤ T + D + (1 + opFactor (P.step k) x') * (Env * (‖c - c'‖ + (1 + (P.line k).order) * T)) :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left hR (by linarith))
    _ ≤ _ := by
      rw [← mul_assoc]
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hEnvle (by linarith)) hF)

end TensorEngine.Programs.OuterNG
