/- A zero limit residual persists: along squared-loss SGD the executed residual obeys |f_{t+1} − y| ≤ resC y η t ·
   |f_t − y| at every width on `GoodInit` (global operator / readout bounds propagated step by step), so a zero
   limit residual at step t stays zero at step t + 1. -/
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Events
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Limit
import TensorEngine.Proofs.LearningRateTransfer.Expansion.Taylor

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep
open Instance (tanh_lipschitz)

variable {n : ℕ}

/-! ### Operator-norm bounds -/

lemma opNormLe_mono {A : Fin n → Fin n → ℝ} {K K' : ℝ} (h : OpNormLe A K) (hK : 0 ≤ K) (hKK : K ≤ K') :
    OpNormLe A K' := fun v =>
  (h v).trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hK hKK 2) (sum_nonneg fun _ _ => sq_nonneg _))

lemma opNormLe_of_ms {A : Fin n → Fin n → ℝ} {K : ℝ}
    (h : ∀ v, ms (fun i => ∑ j, A i j * v j) ≤ K ^ 2 * ms v) : OpNormLe A K := by
  intro v
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hv := h v
  simp only [ms] at hv
  rwa [mul_div_assoc', div_le_div_iff_of_pos_right (Nat.cast_pos.mpr hn)] at hv

/-- A rank-one update −c p hᵀ/n raises the operator bound by at most |c| ‖p‖ ‖h‖. -/
lemma opNormLe_rank_one {A : Fin n → Fin n → ℝ} {α P H : ℝ} (hA : OpNormLe A α) (hα : 0 ≤ α)
    (hP : 0 ≤ P) (hH : 0 ≤ H) (c : ℝ) {p h : Fin n → ℝ} (hp : ms p ≤ P ^ 2) (hh : ms h ≤ H ^ 2) :
    OpNormLe (fun i j => A i j - c * (p i * h j / n)) (α + |c| * P * H) := by
  refine opNormLe_of_ms fun v => ?_
  set V := Real.sqrt (ms v)
  have hV : V ^ 2 = ms v := Real.sq_sqrt (ms_nonneg v)
  have h1 : ms (fun i => ∑ j, A i j * v j) ≤ (α * V) ^ 2 := by
    rw [mul_pow, hV]
    exact ms_matvec_op hA v
  have h2 : ms (fun i => -c * ip h v * p i) ≤ (|c| * P * H * V) ^ 2 := by
    rw [ms_mul_const]
    have hi := ip_le hH (Real.sqrt_nonneg _) hh hV.ge
    have hc : (-c * ip h v) ^ 2 ≤ (|c| * (H * V)) ^ 2 := by
      rw [← sq_abs, abs_mul, abs_neg]
      exact pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left hi (abs_nonneg c)) 2
    calc (-c * ip h v) ^ 2 * ms p ≤ (|c| * (H * V)) ^ 2 * P ^ 2 :=
          mul_le_mul hc hp (ms_nonneg p) (sq_nonneg _)
      _ = _ := by ring
  have he : (fun i => ∑ j, (A i j - c * (p i * h j / n)) * v j) =
      fun i => (∑ j, A i j * v j) + -c * ip h v * p i := funext fun i => by
    simp only [ip, sub_mul, sum_sub_distrib, sum_div, mul_sum, sum_mul]
    rw [sub_eq_add_neg, ← sum_neg_distrib]
    congr 1
    exact sum_congr rfl fun j _ => by ring
  rw [he]
  calc _ ≤ (α * V + |c| * P * H * V) ^ 2 := ms_add_sq (by positivity) (by positivity) h1 h2
    _ = _ := by
      rw [← hV]
      ring

/-! ### One SGD step under a global state bound -/

/-- Global state bound: ‖A‖_op ≤ α and ‖a‖ ≤ R. -/
def Bnd (α R : ℝ) (θ : St n) : Prop := OpNormLe θ.2.1 α ∧ ms θ.2.2 ≤ R ^ 2

lemma f_diff (θ θ' : St n) :
    fOf θ' - fOf θ = ip (fun i => θ'.2.2 i - θ.2.2 i) (zOf θ') + ip θ.2.2 (fun i => zOf θ' i - zOf θ i) := by
  simp only [fOf, ip]
  rw [← add_div, ← sub_div, ← sum_add_distrib, ← sum_sub_distrib]
  congr 1
  exact sum_congr rfl fun i _ => by ring

section Step

variable {y η α R : ℝ} {θ : St n} (hb : Bnd α R θ) (hα : 0 ≤ α) (hR : 0 ≤ R)

include hb hR in
lemma abs_f_bnd : |fOf θ| ≤ R :=
  (ip_le hR zero_le_one hb.2 (by simpa using ms_z θ)).trans_eq (mul_one R)

include hb hR in
lemma abs_delta_le : |η * (fOf θ - y)| ≤ |η| * (R + |y|) := by
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (by linarith [abs_f_bnd hb hR])) (abs_nonneg η)

include hb hα hR in
/-- One step moves f by at most |η (f − y)| (1 + R² (1 + α²)). -/
lemma abs_df : |fOf (stepOf y η θ) - fOf θ| ≤ |η * (fOf θ - y)| * (1 + R ^ 2 * (1 + α ^ 2)) := by
  set δ := η * (fOf θ - y)
  have hp : ms (pOf θ) ≤ R ^ 2 := (ms_p θ).trans hb.2
  have hc : ms (cOf θ) ≤ (α * R) ^ 2 := (ms_c θ).trans ((ms_matvecT_op hb.1 _).trans (by
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left hp (sq_nonneg α)))
  have du : ms (fun j => (stepOf y η θ).1 j - θ.1 j) ≤ (|δ| * (α * R)) ^ 2 := by
    have e : (fun j => (stepOf y η θ).1 j - θ.1 j) = fun j => -δ * cOf θ j := funext fun j => by
      simp only [stepOf, δ]
      ring
    rw [e, ms_mul_const, neg_sq, mul_pow |δ|, sq_abs]
    exact mul_le_mul_of_nonneg_left hc (sq_nonneg δ)
  have dh : ms (fun j => hOf (stepOf y η θ) j - hOf θ j) ≤ (|δ| * (α * R)) ^ 2 :=
    (ms_mono fun _ => sq_le_sq.mpr (tanh_lipschitz _ _)).trans du
  have w1 : ms (fun i => ∑ j, -δ * (pOf θ i * hOf θ j / n) * hOf (stepOf y η θ) j) ≤ (|δ| * R) ^ 2 := by
    refine (ms_matvec_frob (fun i j => -δ * (pOf θ i * hOf θ j / n)) _).trans ?_
    rw [frob_outer, neg_sq, mul_pow |δ|, sq_abs]
    have h1 := mul_le_mul (mul_le_mul hp (ms_h θ) (ms_nonneg _) (sq_nonneg R)) (ms_h (stepOf y η θ))
      (ms_nonneg _) (by positivity)
    rw [mul_one, mul_one] at h1
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left h1 (sq_nonneg δ)
  have w2 : ms (fun i => ∑ j, θ.2.1 i j * (hOf (stepOf y η θ) j - hOf θ j)) ≤ (α * (|δ| * (α * R))) ^ 2 :=
    (ms_matvec_op hb.1 _).trans (by
      rw [mul_pow α]
      exact mul_le_mul_of_nonneg_left dh (sq_nonneg α))
  have ew : (fun i => wOf (stepOf y η θ) i - wOf θ i) = fun i =>
      (∑ j, -δ * (pOf θ i * hOf θ j / n) * hOf (stepOf y η θ) j) +
        ∑ j, θ.2.1 i j * (hOf (stepOf y η θ) j - hOf θ j) := funext fun i => by
    rw [dw_eq]
    congr 1
    exact sum_congr rfl fun j _ => by
      simp only [stepOf, δ]
      ring
  have dw : ms (fun i => wOf (stepOf y η θ) i - wOf θ i) ≤ (|δ| * R + α * (|δ| * (α * R))) ^ 2 := by
    rw [ew]
    exact ms_add_sq (by positivity) (by positivity) w1 w2
  have dz : ms (fun i => zOf (stepOf y η θ) i - zOf θ i) ≤ (|δ| * R + α * (|δ| * (α * R))) ^ 2 :=
    (ms_mono fun _ => sq_le_sq.mpr (tanh_lipschitz _ _)).trans dw
  have da : ms (fun i => (stepOf y η θ).2.2 i - θ.2.2 i) ≤ |δ| ^ 2 := by
    have e : (fun i => (stepOf y η θ).2.2 i - θ.2.2 i) = fun i => -δ * zOf θ i := funext fun i => by
      simp only [stepOf, δ]
      ring
    rw [e, ms_mul_const, neg_sq, sq_abs]
    exact mul_le_of_le_one_right (sq_nonneg δ) (ms_z θ)
  have t1 := ip_le (abs_nonneg δ) zero_le_one da (by simpa using ms_z (stepOf y η θ))
  have t2 := ip_le hR (by positivity) hb.2 dz
  rw [f_diff, show |δ| * (1 + R ^ 2 * (1 + α ^ 2)) = |δ| * 1 + R * (|δ| * R + α * (|δ| * (α * R))) by ring]
  exact (abs_add_le _ _).trans (add_le_add t1 t2)

include hb hα hR in
/-- The residual grows by at most the factor 1 + |η| (1 + R² (1 + α²)) in one step. -/
lemma abs_res_step :
    |fOf (stepOf y η θ) - y| ≤ (1 + |η| * (1 + R ^ 2 * (1 + α ^ 2))) * |fOf θ - y| := by
  have h := abs_df (y := y) (η := η) hb hα hR
  rw [abs_mul] at h
  have e : fOf (stepOf y η θ) - y = (fOf θ - y) + (fOf (stepOf y η θ) - fOf θ) := by ring
  rw [e, show (1 + |η| * (1 + R ^ 2 * (1 + α ^ 2))) * |fOf θ - y| =
    |fOf θ - y| + |η| * |fOf θ - y| * (1 + R ^ 2 * (1 + α ^ 2)) by ring]
  exact (abs_add_le _ _).trans (add_le_add le_rfl h)

include hb hα hR in
lemma bnd_step : Bnd (α + |η| * (R + |y|) * R) (R + |η| * (R + |y|)) (stepOf y η θ) := by
  have hd := abs_delta_le (y := y) (η := η) hb hR
  refine ⟨?_, ?_⟩
  · refine opNormLe_mono (opNormLe_rank_one hb.1 hα hR zero_le_one (η * (fOf θ - y)) ((ms_p θ).trans hb.2)
      (by simpa using ms_h θ)) (by positivity) ?_
    rw [mul_one]
    linarith [mul_le_mul_of_nonneg_right hd hR]
  · have hz : ms (fun i => -(η * (fOf θ - y)) * zOf θ i) ≤ |η * (fOf θ - y)| ^ 2 := by
      rw [ms_mul_const, neg_sq, sq_abs]
      exact mul_le_of_le_one_right (sq_nonneg _) (ms_z θ)
    have h := ms_add_sq hR (abs_nonneg _) hb.2 hz
    have e : (fun i => θ.2.2 i + -(η * (fOf θ - y)) * zOf θ i) = (stepOf y η θ).2.2 := funext fun i => by
      simp only [stepOf]
      ring
    rw [e] at h
    exact h.trans (pow_le_pow_left₀ (by positivity) (by linarith) 2)

end Step

/-! ### The bounds along the run -/

/-- The (operator, readout) bounds after k steps, from (8, 2) on `Good`. -/
def bnd (y η : ℝ) : ℕ → ℝ × ℝ
  | 0 => (8, 2)
  | k + 1 => ((bnd y η k).1 + |η| * ((bnd y η k).2 + |y|) * (bnd y η k).2,
      (bnd y η k).2 + |η| * ((bnd y η k).2 + |y|))

lemma bnd_nonneg (y η : ℝ) (k : ℕ) : 0 ≤ (bnd y η k).1 ∧ 0 ≤ (bnd y η k).2 := by
  induction k with
  | zero => norm_num [bnd]
  | succ k ih =>
      have := ih.1
      have := ih.2
      constructor <;> simp only [bnd] <;> positivity

lemma run_bnd {M y η : ℝ} {θ0 : St n} (hg : Good M θ0) (k : ℕ) :
    Bnd (bnd y η k).1 (bnd y η k).2 (runOf y η θ0 k) := by
  induction k with
  | zero => exact ⟨hg.1, ms_a0 hg⟩
  | succ k ih => exact bnd_step ih (bnd_nonneg y η k).1 (bnd_nonneg y η k).2

/-- The one-step residual growth factor at step t. -/
def resC (y η : ℝ) (t : ℕ) : ℝ := 1 + |η| * (1 + (bnd y η t).2 ^ 2 * (1 + (bnd y η t).1 ^ 2))

lemma one_le_resC (y η : ℝ) (t : ℕ) : 1 ≤ resC y η t := by
  unfold resC
  have : 0 ≤ |η| * (1 + (bnd y η t).2 ^ 2 * (1 + (bnd y η t).1 ^ 2)) := by positivity
  linarith

/-- On `GoodInit`, at every width, |f_{t+1} − y| ≤ resC y η t · |f_t − y|. -/
theorem sgd_residual_step (y η : ℝ) (t : ℕ) {M : ℝ} (θ : Params n) (hθ : GoodInit M θ) :
    |sgdOut y η (t + 1) θ - y| ≤ resC y η t * |sgdOut y η t θ - y| := by
  rw [sgdOut_eq, sgdOut_eq]
  have hb := run_bnd (y := y) (η := η) (good_red hθ) t
  exact abs_res_step hb (bnd_nonneg y η t).1 (bnd_nonneg y η t).2

/-! ### The limit -/

/-- A zero limit residual at step t persists to step t + 1 (every horizon, every target, every lr). -/
theorem limitingOutput_persists (y η : ℝ) {T t : ℕ} (ht : t < T)
    (h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η = y) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T (t + 1) η = y := by
  have hC := one_le_resC y η t
  have hX := sgd_limit_netLaw_tanh y η (Nat.succ_le_of_lt ht)
  have hY := sgd_limit_netLaw_tanh y η ht.le
  rw [h] at hY
  have key (ε : ℝ) (hε : 0 < ε) :
      |limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T (t + 1) η - y| ≤
        resC y η t * ε := by
    have hG : ∃ c : ENNReal, 0 < c ∧ ∃ᶠ n in atTop,
        c ≤ netLawD 2 n {θ | GoodInit 36 θ ∧ |sgdOut y η t θ - y| ≤ ε} := by
      refine ⟨1 / 2 / 2, by norm_num, (goodInit_half.and ((hY ε hε).eventually
        (ge_mem_nhds (by norm_num : (0 : ENNReal) < 1 / 2 / 2)))).frequently.mono fun n ⟨h1, h2⟩ => ?_⟩
      have hsub : {θ : Params n | GoodInit 36 θ} ⊆
          {θ | GoodInit 36 θ ∧ |sgdOut y η t θ - y| ≤ ε} ∪ {θ | ε ≤ |sgdOut y η t θ - y|} :=
        fun θ hθ => (le_total (|sgdOut y η t θ - y|) ε).imp (fun hl => ⟨hθ, hl⟩) id
      have hle := h1.trans ((measure_mono hsub).trans (measure_union_le _ _))
      refine ENNReal.le_of_add_le_add_right
        (ENNReal.div_ne_top (by norm_num : (1 / 2 : ENNReal) ≠ ⊤) two_ne_zero) ?_
      rw [ENNReal.add_halves]
      exact hle.trans (add_le_add le_rfl h2)
    have hb := limit_le_of_frequently_good hX (CvP.const y) (CvP.const y) _ hG 0 (resC y η t * ε)
      fun n θ ⟨hg, hr⟩ => by
        simp only [sub_self, mul_zero, sub_zero]
        exact (sgd_residual_step y η t θ hg).trans (mul_le_mul_of_nonneg_left hr (by linarith))
    rwa [sub_self, mul_zero, sub_zero] at hb
  refine eq_of_abs_sub_nonpos (le_of_forall_pos_le_add fun ε hε => ?_)
  have e : resC y η t * (ε / resC y η t) = ε := mul_div_cancel₀ ε (by linarith)
  have := key (ε / resC y η t) (div_pos hε (by linarith))
  linarith

/-- A one-step zero-loss root stays a root at every later step of every horizon. -/
theorem limitingOutput_root_every_step (y η : ℝ)
    (h : limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η = y) {T t : ℕ}
    (h1 : 1 ≤ t) (ht : t ≤ T) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η = y := by
  induction t, h1 using Nat.le_induction with
  | base => rwa [← CvP.unique (sgd_limit_netLaw_tanh y η (T := 1) le_rfl) (sgd_limit_netLaw_tanh y η ht)]
  | succ t _ ih => exact limitingOutput_persists y η ht (ih (Nat.le_of_succ_le ht))

end TensorEngine.LearningRateTransfer.Expansion

#print axioms TensorEngine.LearningRateTransfer.Expansion.limitingOutput_persists
#print axioms TensorEngine.LearningRateTransfer.Expansion.limitingOutput_root_every_step
