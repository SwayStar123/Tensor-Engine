import TensorEngine.Proofs.VardimReal.Coupling
import TensorEngine.Proofs.ElementwiseBasic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.FinCases

/-! Pseudo-Lipschitz growth requires the source's §2 moments and is outside this Lipschitz setting. -/

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {n N : C → ℕ}

private def classError (n N : C → ℕ) (x y : ℕ → ℝ) (c : C) : ℝ :=
  ‖pad (WithLp.toLp 2 fun i : Fin (n c) => x i) -
    (WithLp.toLp 2 fun i : Fin (N c) => y i)‖ / Real.sqrt (N c)

/-- Euclidean error divided by the square root of the large dimension. -/
def error (n N : C → ℕ) {k : ℕ} (G H : Fin k → ℕ → ℝ) (j : Fin k) : ℝ :=
  classError n N (G j) (H j) (S.outputClass j)

/-- The large execution's discarded mass, in its own normalized norm. -/
def discarded {a A : ℕ} (h : a ≤ A) (x : Vec A) : ℝ :=
  ‖x - project h x‖ / Real.sqrt A

private theorem norm_mono {d : ℕ} (f g : Vec d) (h : ∀ i, |f i| ≤ |g i|) : ‖f‖ ≤ ‖g‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  simp only [EuclideanSpace.real_norm_sq_eq]
  exact Finset.sum_le_sum fun i _ => (sq_le_sq).2 (h i)

theorem norm_le_sum {d k : ℕ} (f : Vec d) (g : Fin k → Vec d) {L : ℝ} (hL : 0 ≤ L)
    (hf : ∀ i, |f i| ≤ L * ∑ j, |g j i|) : ‖f‖ ≤ L * ∑ j, ‖g j‖ := by
  let a : Fin k → Vec d := fun j => WithLp.toLp 2 fun i => |g j i|
  have ha : ∀ j, ‖a j‖ = ‖g j‖ := by
    intro j
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).1
    simp [EuclideanSpace.real_norm_sq_eq, a, sq_abs]
  calc
    ‖f‖ ≤ ‖L • ∑ j, a j‖ := norm_mono f _ (by
      intro i
      simpa [a, WithLp.ofLp_sum, abs_mul, abs_of_nonneg hL,
        abs_of_nonneg (Finset.sum_nonneg (fun j _ => abs_nonneg (g j i)))] using hf i)
    _ = L * ‖∑ j, a j‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hL]
    _ ≤ L * ∑ j, ‖g j‖ := mul_le_mul_of_nonneg_left
      (by simpa only [ha] using norm_sum_le Finset.univ a) hL

/-- Cauchy–Schwarz against the all-ones vector. -/
theorem sum_abs_le_sqrt_mul_norm {d : ℕ} (v : Vec d) : ∑ i, |v i| ≤ Real.sqrt d * ‖v‖ := by
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun _ => (1 : ℝ)) fun i => |v i|
  have hv : Real.sqrt (∑ i, |v i| ^ 2) = ‖v‖ := by
    simp only [EuclideanSpace.norm_eq, Real.norm_eq_abs]
  simpa only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
    hv] using hcs

theorem norm_const_vec {d : ℕ} (b : ℝ) : ‖(WithLp.toLp 2 fun _ : Fin d => b)‖ = |b| * Real.sqrt d := by
  apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).1
  simp [EuclideanSpace.real_norm_sq_eq, mul_pow, Real.sq_sqrt, sq_abs, mul_comm]

omit [DecidableEq C] in
/-- At equal widths the error is the plain normalised gap. -/
theorem error_self {k : ℕ} (G H : Fin k → ℕ → ℝ) (j : Fin k) : error S n n G H j =
    ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass j)) => G j i - H j i)‖ / Real.sqrt (n (S.outputClass j)) := by
  unfold error classError
  congr 2
  ext i
  simp [pad]

/-- Moment-free Lipschitz inputs propagate retained history errors and the large input's tail. -/
theorem input_error_bound (h : ∀ c, n c ≤ N c) (hN : ∀ c, 0 < N c)
    {k : ℕ} (G H : Fin k → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ u v, |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    ‖pad (inputE S n G) - inputE S N H‖ ≤
      L * Real.sqrt (N (S.inputClass k)) * ∑ j, error S n N G H j +
      ‖inputE S N H - project (h (S.inputClass k)) (inputE S N H)‖ := by
  let c := S.inputClass k
  let e := pad (inputE S n G) - inputE S N H
  let g : Fin k → Vec (N c) := fun j => WithLp.toLp 2 fun i =>
    if S.outputClass j = c then
      (if hi : i.val < n c then G j i else 0) - H j i else 0
  have hg : ∀ j, ‖g j‖ ≤ Real.sqrt (N c) * error S n N G H j := by
    intro j
    by_cases hc : S.outputClass j = c
    · have he : g j = pad (WithLp.toLp 2 fun i : Fin (n c) => G j i) -
          (WithLp.toLp 2 fun i : Fin (N c) => H j i) := by
        ext i
        simp [g, hc, pad]
      rw [he, error, hc]
      unfold classError
      have hsqrt : Real.sqrt (N c) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hN c)).ne'
      exact (mul_div_cancel₀ _ hsqrt).symm.le
    · have he : g j = 0 := by
        ext i
        simp [g, hc]
      rw [he, norm_zero]
      exact mul_nonneg (Real.sqrt_nonneg _)
        (show 0 ≤ error S n N G H j from div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
  have hp : ‖project (h c) e‖ ≤ L * ∑ j, ‖g j‖ := by
    apply norm_le_sum _ g hL
    intro i
    by_cases hi : i.val < n c
    · have he : project (h c) e i = input S n G i - input S N H i := by
        have hi' : i.val < n (S.inputClass k) := hi
        simp [project, restrict, pad, e, inputE, hi, hi']
      rw [he]
      unfold input
      have hzero : ∀ μ u, S.φ k μ u = S.φ k 0 u := fun μ u => hMF μ 0 u
      simp only [hzero]
      convert hLip (history S c G i) (history S c H i) using 1
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      simp [history, g, hi, c]
      split_ifs <;> simp_all
    · have he : project (h c) e i = 0 := by simp [project, restrict, pad, hi]
      rw [he, abs_zero]
      exact mul_nonneg hL (Finset.sum_nonneg fun j _ => abs_nonneg _)
  have he : e = project (h c) e -
      (inputE S N H - project (h c) (inputE S N H)) := by
    ext i
    simp [e, project, restrict, pad]
    split_ifs <;> simp_all
  calc
    ‖e‖ ≤ ‖project (h c) e‖ + ‖inputE S N H - project (h c) (inputE S N H)‖ := by
      conv_lhs => rw [he]
      exact norm_sub_le _ _
    _ ≤ L * ∑ j, ‖g j‖ + ‖inputE S N H - project (h c) (inputE S N H)‖ := by linarith
    _ ≤ L * Real.sqrt (N c) * ∑ j, error S n N G H j +
        ‖inputE S N H - project (h c) (inputE S N H)‖ := by
      have hh : ∑ j, ‖g j‖ ≤ Real.sqrt (N c) * ∑ j, error S n N G H j := by
        simpa only [Finset.mul_sum] using Finset.sum_le_sum (fun j _ => hg j)
      have hh' := mul_le_mul_of_nonneg_left hh hL
      simpa only [mul_assoc] using add_le_add hh' (le_refl ‖inputE S N H - project (h c) (inputE S N H)‖)

/-- The forcing term uses only a large instruction, its input, and their discarded masses. -/
def localForcing (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) {k : ℕ}
    (H : Fin k → ℕ → ℝ) (K R δ : ℝ) : ℝ :=
  δ * (‖nextE S N W H‖ / Real.sqrt (N (S.outputClass k))) +
    discarded (h (S.outputClass k)) (nextE S N W H) +
    Real.sqrt 2 * K * R * discarded (h (S.inputClass k)) (inputE S N H)

/-- The normalized deterministic instruction recursion, valid for adaptive matrix reuse. -/
theorem step_error_bound (h : ∀ c, n c ≤ N c) (hn : ∀ c, 0 < n c) (hN : ∀ c, 0 < N c)
    (W : WIdx S N → ℝ) {k : ℕ} (G H : Fin k → ℕ → ℝ)
    {K L R δ : ℝ} (hK0 : 0 ≤ K) (hL : 0 ≤ L)
    (hδ : ∀ c, 1 - (n c : ℝ) / N c ≤ δ) (hhalf : δ ≤ 1 / 2)
    (hR : Real.sqrt (N (S.inputClass k)) ≤ R * Real.sqrt (N (S.outputClass k)))
    (hMF : ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ u v, |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|)
    (hK : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖) :
    ‖pad (nextE S n (crop S h W) G) - nextE S N W H‖ /
        Real.sqrt (N (S.outputClass k)) ≤
      (Real.sqrt 2 * K * R * L) * ∑ j, error S n N G H j + localForcing S h W H K R δ := by
  let d := Real.sqrt (N (S.outputClass k))
  let b := Real.sqrt (N (S.inputClass k))
  let X := ‖pad (inputE S n G) - inputE S N H‖
  let Y := ‖nextE S N W H‖
  let tx := ‖inputE S N H - project (h (S.inputClass k)) (inputE S N H)‖
  let ty := ‖nextE S N W H - project (h (S.outputClass k)) (nextE S N W H)‖
  let u := ∑ j, error S n N G H j
  have hd : 0 < d := Real.sqrt_pos.2 (by exact_mod_cast hN (S.outputClass k))
  have hb : 0 < b := Real.sqrt_pos.2 (by exact_mod_cast hN (S.inputClass k))
  have hu : 0 ≤ u := Finset.sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have htx : 0 ≤ tx := norm_nonneg _
  have ht : tx = b * (tx / b) := (mul_div_cancel₀ _ hb.ne').symm
  have hI : X ≤ L * b * u + tx := input_error_bound S h hN G H hL hMF hLip
  have hs := scale_bounds (hn (S.source (S.mat k))) (h (S.source (S.mat k)))
    (hδ (S.source (S.mat k))) hhalf
  have hM := next_norm_bound S h hN W G H K hK0 hK
  have hfirst : scale (n (S.source (S.mat k))) (N (S.source (S.mat k))) * K * X ≤
      Real.sqrt 2 * K * (R * d) * (L * u + tx / b) := by
    calc
      _ ≤ Real.sqrt 2 * K * X := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right hs.1 hK0) (norm_nonneg _)
      _ ≤ Real.sqrt 2 * K * (L * b * u + tx) :=
        mul_le_mul_of_nonneg_left hI (mul_nonneg (Real.sqrt_nonneg _) hK0)
      _ = Real.sqrt 2 * K * b * (L * u + tx / b) := by
        conv_lhs => rw [ht]
        ring
      _ ≤ Real.sqrt 2 * K * (R * d) * (L * u + tx / b) :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hR (mul_nonneg (Real.sqrt_nonneg _) hK0))
          (add_nonneg (mul_nonneg hL hu) (div_nonneg htx hb.le))
  have hsecond : |scale (n (S.source (S.mat k))) (N (S.source (S.mat k))) - 1| * Y ≤ δ * Y :=
    mul_le_mul_of_nonneg_right hs.2 (norm_nonneg _)
  apply (div_le_iff₀ hd).2
  have hraw := hM.trans (add_le_add (add_le_add hfirst hsecond) (le_refl ty))
  convert hraw using 1
  change ((Real.sqrt 2 * K * R * L) * u +
    (δ * (Y / d) + ty / d + Real.sqrt 2 * K * R * (tx / b))) * d =
    Real.sqrt 2 * K * (R * d) * (L * u + tx / b) + δ * Y + ty
  field_simp [hd.ne', hb.ne']
  ring

/-- Size-independent moment-free Lipschitz assumptions shared by the finite-horizon proofs. -/
structure LipschitzProgram (T : ℕ) (L : ℝ) : Prop where
  L_nonneg : 0 ≤ L
  momentFree : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u
  lipschitz : ∀ k < T, ∀ u v,
    |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|

omit [DecidableEq C] in
variable {S} in
/-- A program over a horizon T has the same assumptions over every shorter horizon. -/
theorem LipschitzProgram.mono {T T' : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (h : T' ≤ T) :
    LipschitzProgram S T' L :=
  ⟨P.L_nonneg, fun k hk => P.momentFree k (hk.trans_le h), fun k hk => P.lipschitz k (hk.trans_le h)⟩

/-- The finite-horizon assumptions use one operator bound for each original matrix. -/
structure PropagationAssumptions (n N : C → ℕ) (W : WIdx S N → ℝ) (T : ℕ) (K L R δ : ℝ)
    extends LipschitzProgram S T L where
  le : ∀ c, n c ≤ N c
  large_pos : ∀ c, 0 < N c
  loss : ∀ c, 1 - (n c : ℝ) / N c ≤ δ
  half : δ ≤ 1 / 2
  /-- R converts normalized input errors to normalized output errors. -/
  aspect : ∀ k < T,
    Real.sqrt (N (S.inputClass k)) ≤ R * Real.sqrt (N (S.outputClass k))
  operator : ∀ w v, ‖linearE (factor S N w) (matrix S W w) v‖ ≤ K * ‖v‖

namespace PropagationAssumptions

variable {S} {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}

omit [DecidableEq C] in
theorem small_pos (P : PropagationAssumptions S n N W T K L R δ) (c : C) : 0 < n c := by
  by_contra hn
  have hz : n c = 0 := Nat.eq_zero_of_not_pos hn
  have hh := P.loss c
  simp only [hz, Nat.cast_zero, zero_div, sub_zero] at hh
  linarith [P.half]

omit [DecidableEq C] in
theorem loss_nonneg (P : PropagationAssumptions S n N W T K L R δ) : 0 ≤ δ := by
  let c := S.source (S.mat 0)
  have hd : (0 : ℝ) < N c := by exact_mod_cast P.large_pos c
  exact (sub_nonneg.2 ((div_le_one hd).2 (by exact_mod_cast P.le c))).trans (P.loss c)

omit [DecidableEq C] in
theorem K_nonneg (P : PropagationAssumptions S n N W T K L R δ) : 0 ≤ K := by
  let w := S.mat 0
  let v : Vec (N (S.source w)) := WithLp.toLp 2 fun _ => 1
  have hv : v ≠ 0 := by
    intro he
    have hi := congrArg (fun x : Vec (N (S.source w)) => x ⟨0, P.large_pos _⟩) he
    simp [v] at hi
  have hh := (norm_nonneg _).trans (P.operator w v)
  exact nonneg_of_mul_nonneg_left hh (norm_pos_iff.2 hv)

omit [DecidableEq C] in
theorem R_nonneg (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) : 0 ≤ R := by
  have hh := (Real.sqrt_nonneg _).trans (P.aspect k hk)
  exact nonneg_of_mul_nonneg_left hh (Real.sqrt_pos.2 (by exact_mod_cast P.large_pos _))

end PropagationAssumptions

/-- Error of the actual coupled executions at an instruction. -/
def pathError (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) (k : ℕ) : ℝ :=
  ‖pad (nextE S n (crop S h W) (execute S n (crop S h W) k)) -
    nextE S N W (execute S N W k)‖ / Real.sqrt (N (S.outputClass k))

/-- The forcing sequence is computed entirely from the large execution. -/
def forcing (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) (K R δ : ℝ) (k : ℕ) : ℝ :=
  localForcing S h W (execute S N W k) K R δ

private theorem execute_cast (n : C → ℕ) (W : WIdx S n → ℝ) {k t : ℕ} (ht : k ≤ t) (j : Fin k) :
    execute S n W t (Fin.castLE ht j) = execute S n W k j := by
  induction t, ht using Nat.le_induction with
  | base => rfl
  | succ t ht ih =>
    have he : Fin.castLE (ht.trans (Nat.le_succ t)) j = (Fin.castLE ht j).castSucc := Fin.ext rfl
    rw [he, execute, Fin.snoc_castSucc]
    exact ih

theorem execute_at (n : C → ℕ) (W : WIdx S n → ℝ) {k : ℕ} (j : Fin k) :
    execute S n W k j = next S n W (execute S n W j.val) := by
  have ht : j.val + 1 ≤ k := j.isLt
  have he := execute_cast S n W ht (Fin.last j.val)
  have hj : Fin.castLE ht (Fin.last j.val) = j := Fin.ext rfl
  simpa only [hj, execute, Fin.snoc_last] using he

private theorem execution_error_eq (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ)
    {t : ℕ} (j : Fin t) :
    error S n N (execute S n (crop S h W) t) (execute S N W t) j = pathError S h W j := by
  unfold error classError pathError nextE
  rw [execute_at, execute_at]

/-- The pathwise recursion for every instruction of the actual evaluator. -/
theorem execution_recursion {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}
    (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) :
    pathError S P.le W k ≤ (Real.sqrt 2 * K * R * L) *
      ∑ j : Fin k, pathError S P.le W j + forcing S P.le W K R δ k := by
  have he := step_error_bound S P.le P.small_pos P.large_pos W
    (execute S n (crop S P.le W) k) (execute S N W k)
    P.K_nonneg P.L_nonneg P.loss P.half
    (P.aspect k hk) (P.momentFree k hk)
    (P.lipschitz k hk) (P.operator (S.mat k))
  simpa only [execution_error_eq, pathError, forcing] using he

theorem sum_recursion_bound {e f : ℕ → ℝ} {A : ℝ} (hA : 0 ≤ A) {T : ℕ}
    (hf : ∀ k < T, 0 ≤ f k)
    (hr : ∀ k < T, e k ≤ A * ∑ j ∈ Finset.range k, e j + f k) :
    ∀ k ≤ T, ∑ j ∈ Finset.range k, e j ≤ (1 + A) ^ k * ∑ j ∈ Finset.range k, f j := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    intro hk
    have hkT : k < T := Nat.lt_of_succ_le hk
    have hi := ih (Nat.le_of_lt hkT)
    have hp : 1 ≤ (1 + A) ^ (k + 1) := one_le_pow₀ (by linarith)
    have hm := mul_le_mul_of_nonneg_left hi (show 0 ≤ 1 + A by linarith)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, pow_succ] at *
    have hh := mul_nonneg (sub_nonneg.2 hp) (hf k hkT)
    nlinarith [hr k hkT]

/-- A closed finite-horizon bound involving only large-execution norms and discarded mass. -/
theorem execution_error_bound {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}
    (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) :
    error S n N (execute S n (crop S P.le W) T) (execute S N W T) ⟨k, hk⟩ ≤
      (1 + Real.sqrt 2 * K * R * L) ^ (k + 1) *
      ∑ j ∈ Finset.range (k + 1), forcing S P.le W K R δ j := by
  rw [execution_error_eq]
  have hδ0 : 0 ≤ δ := P.loss_nonneg
  have hf : ∀ j < T, 0 ≤ forcing S P.le W K R δ j := by
    intro j _
    have hK0 := P.K_nonneg
    have hR0 := P.R_nonneg hk
    dsimp [forcing, localForcing, discarded]
    positivity
  have hA : 0 ≤ Real.sqrt 2 * K * R * L := by
    exact mul_nonneg (mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) P.K_nonneg) (P.R_nonneg hk)) P.L_nonneg
  have hb := sum_recursion_bound hA hf (fun j hj => by
    simpa only [← Fin.sum_univ_eq_sum_range] using execution_recursion S P hj)
    (k + 1) (Nat.succ_le_iff.2 hk)
  have he : pathError S P.le W k ≤ ∑ j ∈ Finset.range (k + 1), pathError S P.le W j := by
    apply Finset.single_le_sum (f := pathError S P.le W)
    · intro j _
      unfold pathError
      exact div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
    · exact Finset.mem_range.2 (Nat.lt_succ_self k)
  exact he.trans hb

theorem tanh_lipschitz (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| := by
  have hb : ∀ t : ℝ, ‖1 - Real.tanh t ^ 2‖ ≤ 1 := fun t => by
    rw [Real.norm_eq_abs, abs_of_nonneg (by nlinarith [Real.tanh_sq_lt_one t])]
    nlinarith [sq_nonneg (Real.tanh t)]
  simpa only [Real.norm_eq_abs, one_mul] using
    Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t (_ : t ∈ Set.univ) => (hasDerivAt_tanh' t).hasDerivWithinAt)
      (fun t (_ : t ∈ Set.univ) => hb t) (convex_univ : Convex ℝ (Set.univ : Set ℝ))
      (Set.mem_univ y) (Set.mem_univ x)

/-- Two dimension classes with forward use followed by transposed reuse. -/
def tanhSpec : Spec Bool where
  M := 1
  source := fun _ => false
  target := fun _ => true
  mat := fun _ => 0
  tr := fun k => decide (k ≠ 0)
  σ := fun _ => 1
  φ := fun _ _ u => Real.tanh (1 + ∑ j, u j)
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

def tanhSmall (c : Bool) : ℕ := if c then 3 else 2
def tanhLarge (c : Bool) : ℕ := if c then 4 else 3

/-- The fused matrix embeds three coordinates into four, with a zero last row. -/
def tanhWeights : WIdx tanhSpec tanhLarge → ℝ := fun x =>
  if x.2.1.val = x.2.2.val then Real.sqrt 3 else 0

private theorem selection_norm (v : Vec 3) :
    ‖linearE (1 / Real.sqrt 3)
      (fun i : Fin 4 => fun j : Fin 3 => if i.val = j.val then Real.sqrt 3 else 0) v‖ ≤ ‖v‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  have he : ∀ i : Fin 4,
      linearE (1 / Real.sqrt 3)
        (fun i : Fin 4 => fun j : Fin 3 => if i.val = j.val then Real.sqrt 3 else 0) v i =
          if hi : i.val < 3 then v ⟨i, hi⟩ else 0 := by
    intro i
    rw [linearE_apply]
    fin_cases i <;> simp [Fin.sum_univ_succ, mul_comm,
      Real.sqrt_ne_zero'.2 (by norm_num : (0 : ℝ) < 3)]
  simp_rw [he]
  norm_num [Fin.sum_univ_succ]

private theorem tanh_assumptions :
    PropagationAssumptions tanhSpec tanhSmall tanhLarge tanhWeights 2 1 1 2 (1 / 3) := by
  refine ⟨⟨by norm_num, ?_, ?_⟩, ?_, ?_, ?_, by norm_num, ?_, ?_⟩
  · intro k _ μ μ' u
    rfl
  · intro k _ u v
    simp only [tanhSpec, one_mul]
    calc
      |Real.tanh (1 + ∑ j, u j) - Real.tanh (1 + ∑ j, v j)| ≤
          |(1 + ∑ j, u j) - (1 + ∑ j, v j)| := tanh_lipschitz _ _
      _ = |∑ j, (u j - v j)| := by
        rw [Finset.sum_sub_distrib]
        congr 1
        ring
      _ ≤ ∑ j, |u j - v j| := Finset.abs_sum_le_sum_abs _ _
  · intro c
    cases c <;> norm_num [tanhSmall, tanhLarge]
  · intro c
    cases c <;> norm_num [tanhLarge]
  · intro c
    cases c <;> norm_num [tanhSmall, tanhLarge]
  · intro k _
    have h3 : 0 ≤ Real.sqrt 3 := Real.sqrt_nonneg _
    have hs : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    have h4 : Real.sqrt 4 = 2 := by
      have hh := Real.sqrt_sq_eq_abs (2 : ℝ)
      norm_num at hh
      exact hh
    by_cases hk : k = 0
    · simp [Spec.inputClass, Spec.outputClass, tanhSpec, tanhLarge, hk]
      rw [h4]
      nlinarith
    · simp [Spec.inputClass, Spec.outputClass, tanhSpec, tanhLarge, hk]
      rw [h4]
      nlinarith
  · intro w v
    rw [one_mul]
    exact selection_norm v

/-- The rectangular strict crop has positive forcing and distinct source/target scale factors. -/
theorem tanh_propagation_witness :
    tanhSpec.tr 0 = false ∧ tanhSpec.tr 1 = true ∧ tanhSpec.mat 0 = tanhSpec.mat 1 ∧
    (∀ c, 0 < tanhSmall c ∧ tanhSmall c < tanhLarge c) ∧
    (1 / 3 : ℝ) < 1 / 2 ∧ scale 2 3 ≠ scale 3 4 ∧
    ∃ P : PropagationAssumptions tanhSpec tanhSmall tanhLarge tanhWeights 2 1 1 2 (1 / 3),
      0 < forcing tanhSpec P.le tanhWeights 1 2 (1 / 3) 0 ∧
      ∀ k (hk : k < 2),
        error tanhSpec tanhSmall tanhLarge
          (execute tanhSpec tanhSmall (crop tanhSpec P.le tanhWeights) 2)
          (execute tanhSpec tanhLarge tanhWeights 2) ⟨k, hk⟩ ≤
        (1 + Real.sqrt 2 * 1 * 2 * 1) ^ (k + 1) *
          ∑ j ∈ Finset.range (k + 1), forcing tanhSpec P.le tanhWeights 1 2 (1 / 3) j := by
  refine ⟨rfl, rfl, rfl, ?_, by norm_num, ?_, tanh_assumptions, ?_, ?_⟩
  · intro c
    cases c <;> norm_num [tanhSmall, tanhLarge]
  · intro he
    have hsq := congrArg (fun x : ℝ => x ^ 2) he
    have h2 : scale 2 3 ^ 2 = (3 : ℝ) / 2 := Real.sq_sqrt (by norm_num)
    have h3 : scale 3 4 ^ 2 = (4 : ℝ) / 3 := Real.sq_sqrt (by norm_num)
    rw [h2, h3] at hsq
    norm_num at hsq
  · let x := inputE tanhSpec tanhLarge (execute tanhSpec tanhLarge tanhWeights 0)
    have hx : 0 < discarded (tanh_assumptions.le (tanhSpec.inputClass 0)) x := by
      have hn : x - project (tanh_assumptions.le (tanhSpec.inputClass 0)) x ≠ 0 := by
        intro he
        have hi := congrArg (fun v : Vec 3 => v 2) he
        have hp : project (tanh_assumptions.le (tanhSpec.inputClass 0)) x (2 : Fin 3) = 0 := by
          simp [project, pad, restrict, tanhSmall, Spec.inputClass, tanhSpec]
        have hv : x (2 : Fin 3) = Real.tanh 1 := by
          change (1 : ℝ) * Real.tanh (1 + ∑ j : Fin 0, _) = Real.tanh 1
          simp
        change x (2 : Fin 3) - project (tanh_assumptions.le (tanhSpec.inputClass 0)) x (2 : Fin 3) = 0 at hi
        rw [hp, hv, sub_zero] at hi
        have ht : Real.tanh 1 ≠ 0 := by
          simp [Real.tanh_eq_sinh_div_cosh, (Real.cosh_pos (1 : ℝ)).ne']
        exact ht hi
      exact div_pos (norm_pos_iff.2 hn) (Real.sqrt_pos.2 (by norm_num : (0 : ℝ) < 3))
    have hd : 0 ≤ discarded (tanh_assumptions.le (tanhSpec.outputClass 0))
        (nextE tanhSpec tanhLarge tanhWeights (execute tanhSpec tanhLarge tanhWeights 0)) := by
      unfold discarded
      positivity
    dsimp [forcing, localForcing]
    have hy : 0 ≤ (1 / 3 : ℝ) *
        (‖nextE tanhSpec tanhLarge tanhWeights (execute tanhSpec tanhLarge tanhWeights 0)‖ /
          Real.sqrt (tanhLarge (tanhSpec.outputClass 0))) := by positivity
    have hxx : 0 < Real.sqrt 2 * 1 * 2 * discarded
        (tanh_assumptions.le (tanhSpec.inputClass 0)) x := by positivity
    linarith
  · intro k hk
    exact execution_error_bound tanhSpec tanh_assumptions hk

#print axioms tanh_propagation_witness
#print axioms execution_error_bound

end TensorEngine.VardimReal
