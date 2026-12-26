import TensorEngine.OpsReal
import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.ChainBound
import TensorEngine.Proofs.HyperDepth.NearIdentity
import TensorEngine.Proofs.HyperFeedback.Executed
import TensorEngine.Proofs.HyperFeedback.Rms
import TensorEngine.Proofs.TrainedDeep.Basic
import TensorEngine.Proofs.TrainedStack.AttnOps

/- State-dependent near-identity mixers (`Ops.hyperUpdate` with mixing I + D(X)): a mixer perturbation with entry
   bound u and stream sensitivity v (|D(X) - D(Y)| min(R X, R Y) ≤ v R(X - Y), R the stream's RMS) moves the block's
   increment by at most n (u + v) R(X - Y) (`mixer_secant`); an RMS-normalised affine producer W rmsnorm(X) + b has
   (u, v) = (K + B, K), cost n (B + 2 K) (`projected_cost`). Over the executed stack, with each mixer re-evaluated on
   its own path, RMS(X_T - Y_T) ≤ e^C (RMS(X_0 - Y_0) + the comparison's largest prefix defect)
   (`hyper_stack_dynamic`); a learned step L^a (H L^r) U with n (u' + v') ≤ K L^s adds H K to C and H K R_* to the
   defect whenever r ≤ -1 - a - s (`hyper_stack_dynamic_lr`). -/

noncomputable section

namespace TensorEngine.HyperDepth.Dynamic

open Finset HyperFeedback Rules.TrainedDeep

abbrev State (n d : ℕ) := Fin n → Fin d → ℝ
abbrev Mix (n : ℕ) := Fin n → Fin n → ℝ
abbrev Producer (n d : ℕ) := State n d → Mix n

variable {n d m : ℕ}

private theorem nn (X : State n d) : 0 ≤ stateRMS X := Real.sqrt_nonneg _

private theorem tri (X Y : State n d) :
    stateRMS (X + Y) ≤ stateRMS X + stateRMS Y := by
  rw [stateRMS_eq, stateRMS_eq, stateRMS_eq, map_add, ← add_div]
  exact div_le_div_of_nonneg_right (norm_add_le _ _) (Real.sqrt_nonneg _)

private theorem swapR (X Y : State n d) : stateRMS (X - Y) = stateRMS (Y - X) := by
  rw [stateRMS_eq, stateRMS_eq, map_sub, map_sub, norm_sub_rev]

structure Cost (D : Producer n d) (X Y : State n d) (u v : ℝ) : Prop where
  hu : 0 ≤ u
  hv : 0 ≤ v
  left : ∀ j k, |D X j k| ≤ u
  right : ∀ j k, |D Y j k| ≤ u
  sec : ∀ j k, |D X j k - D Y j k| * min (stateRMS X) (stateRMS Y) ≤ v * stateRMS (X - Y)

def flatten (X : State n d) : Fin (n * d) → ℝ :=
  fun i => X (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

def rms (x : Fin m → ℝ) := Real.sqrt (ms m x)

private theorem rms_nn (x : Fin m → ℝ) : 0 ≤ rms x := Real.sqrt_nonneg _

private theorem rms_sq (x : Fin m → ℝ) : rms x ^ 2 = ms m x :=
  Real.sq_sqrt (ms_nonneg _ _)

theorem rms_flatten (X : State n d) : rms (flatten X) = stateRMS X := by
  simp only [rms, ms, Ops.meanSquare_eq, Nat.cast_mul, stateRMS, flatten]
  rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type]
  simp

def normalized (ε : ℝ) (X : State n d) := Ops.rmsnorm ε (flatten X)

theorem normalized_secant {ε : ℝ} (hd_eps : 0 ≤ ε) (X Y : State n d) :
    rms (normalized ε X - normalized ε Y) * min (stateRMS X) (stateRMS Y) ≤ stateRMS (X - Y) := by
  let p := min (stateRMS X) (stateRMS Y)
  have hp : 0 ≤ p := le_min (nn _) (nn _)
  rcases hp.eq_or_lt with h | h
  · change _ * p ≤ _
    rw [← h, mul_zero]
    exact nn _
  have hq (Z : State n d) (hz : p ≤ stateRMS Z) : p ^ 2 ≤ ms (n * d) (flatten Z) + ε := by
    rw [← rms_flatten] at hz
    have ht := pow_le_pow_left₀ hp hz 2
    rw [rms_sq] at ht
    exact ht.trans (le_add_of_nonneg_right hd_eps)
  have hms : ms (n * d) (normalized ε X - normalized ε Y) ≤
      ms (n * d) (flatten (X - Y)) / p ^ 2 :=
    ms_rmsnorm_sub_le _ ε _ hd_eps (by positivity) (flatten X) (flatten Y)
      (hq X (min_le_left _ _)) (hq Y (min_le_right _ _))
  rw [← rms_flatten (X - Y)]
  change rms _ * p ≤ rms _
  apply (sq_le_sq₀ (mul_nonneg (rms_nn _) hp) (rms_nn _)).1
  rw [mul_pow, rms_sq, rms_sq]
  exact (le_div_iff₀ (by positivity : 0 < p ^ 2)).mp hms

theorem normalized_cost {ε u v : ℝ} (hd_eps : 0 ≤ ε) (hd_u : 0 ≤ u) (hd_v : 0 ≤ v)
    (P : (Fin (n * d) → ℝ) → Mix n)
    (hp_size : ∀ z, rms z ≤ 1 → ∀ j k, |P z j k| ≤ u)
    (hp_lip : ∀ z w, rms z ≤ 1 → rms w ≤ 1 → ∀ j k,
      |P z j k - P w j k| ≤ v * rms (z - w))
    (X Y : State n d) : Cost (fun Z => P (normalized ε Z)) X Y u v := by
  have hb (Z : State n d) : rms (normalized ε Z) ≤ 1 :=
    Real.sqrt_le_one.mpr (ms_rmsnorm_le _ ε hd_eps (flatten Z))
  refine ⟨hd_u, hd_v, hp_size _ (hb X), hp_size _ (hb Y), ?_⟩
  intro j k
  refine (mul_le_mul_of_nonneg_right (hp_lip _ _ (hb X) (hb Y) j k)
    (le_min (nn X) (nn Y))).trans ?_
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (normalized_secant hd_eps X Y) hd_v

private theorem row_le (w z : Fin m → ℝ) {K : ℝ} (hm : 0 < m) (hK : 0 ≤ K)
    (hw : (m : ℝ) * ∑ i, w i ^ 2 ≤ K ^ 2) : |∑ i, w i * z i| ≤ K * rms z := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hK (rms_nn _))).1
  rw [sq_abs, mul_pow, rms_sq]
  refine (sum_mul_sq_le_sq_mul_sq univ w z).trans ?_
  calc
    _ = ((m : ℝ) * ∑ i, w i ^ 2) * ms m z := by
      rw [ms, Ops.meanSquare_eq]
      rw [mul_comm (m : ℝ), mul_assoc, mul_div_cancel₀ _ hm'.ne']
    _ ≤ _ := mul_le_mul_of_nonneg_right hw (ms_nonneg _ _)

def projected (ε : ℝ) (W : Fin n → Fin n → Fin (n * d) → ℝ) (b : Mix n) :
    Producer n d := fun X j k => Ops.linear 1 (W j) (normalized ε X) k + b j k

theorem projected_cost {ε K B : ℝ} (hd_eps : 0 ≤ ε) (hd_m : 0 < n * d)
    (hd_K : 0 ≤ K) (hd_B : 0 ≤ B) (W : Fin n → Fin n → Fin (n * d) → ℝ) (b : Mix n)
    (hp_W : ∀ j k, ((n * d : ℕ) : ℝ) * ∑ i, W j k i ^ 2 ≤ K ^ 2)
    (hp_b : ∀ j k, |b j k| ≤ B) (X Y : State n d) :
    Cost (projected ε W b) X Y (K + B) K := by
  refine normalized_cost hd_eps (add_nonneg hd_K hd_B) hd_K
    (fun z j k => Ops.linear 1 (W j) z k + b j k) ?_ ?_ X Y
  · intro z hz j k
    rw [Ops.linear_apply, mul_one]
    refine (abs_add_le _ _).trans (add_le_add ?_ (hp_b j k))
    exact (row_le (W j k) z hd_m hd_K (hp_W j k)).trans (mul_le_of_le_one_right hd_K hz)
  · intro z w _ _ j k
    rw [add_sub_add_right_eq_sub, Ops.linear_apply, Ops.linear_apply, mul_one, mul_one]
    simpa only [Pi.sub_apply, mul_sub, sum_sub_distrib] using
      row_le (W j k) (z - w) hd_m hd_K (hp_W j k)

theorem row_of_entries (w : Fin m → ℝ) {E : ℝ} (hp_entry : ∀ i, |w i| ≤ E) :
    (m : ℝ) * ∑ i, w i ^ 2 ≤ ((m : ℝ) * E) ^ 2 := by
  have h : ∑ i, w i ^ 2 ≤ ∑ _i : Fin m, E ^ 2 := by
    refine sum_le_sum fun i _ => ?_
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (hp_entry i) 2
  refine (mul_le_mul_of_nonneg_left h (Nat.cast_nonneg m)).trans_eq ?_
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

def addScaled (P U : Producer n d) (a : ℝ) : Producer n d :=
  fun Z j k => P Z j k + a * U Z j k

variable {P U : Producer n d} {X Y : State n d} {u v u' v' : ℝ}

theorem Cost.addScaled_cost (hP : Cost P X Y u v) (hU : Cost U X Y u' v') (a : ℝ) :
    Cost (addScaled P U a) X Y (u + |a| * u') (v + |a| * v') := by
  have size (z w : ℝ) (hz : |z| ≤ u) (hw : |w| ≤ u') : |z + a * w| ≤ u + |a| * u' := by
    refine (abs_add_le _ _).trans (add_le_add hz ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hw (abs_nonneg _)
  refine ⟨add_nonneg hP.hu (mul_nonneg (abs_nonneg _) hU.hu),
    add_nonneg hP.hv (mul_nonneg (abs_nonneg _) hU.hv),
    fun j k => size _ _ (hP.left j k) (hU.left j k),
    fun j k => size _ _ (hP.right j k) (hU.right j k), ?_⟩
  intro j k
  have e : addScaled P U a X j k - addScaled P U a Y j k =
      (P X j k - P Y j k) + a * (U X j k - U Y j k) := by
    unfold addScaled
    ring
  rw [e]
  refine (mul_le_mul_of_nonneg_right (abs_add_le _ _) (le_min (nn X) (nn Y))).trans ?_
  rw [abs_mul, add_mul, add_mul, mul_assoc |a|, mul_assoc |a|]
  exact add_le_add (hP.sec j k) (mul_le_mul_of_nonneg_left (hU.sec j k) (abs_nonneg _))

private theorem weighted (M : Mix n) (Z : State n d) {w : ℝ} (hw : 0 ≤ w)
    (h : ∀ j k, |M j k| * stateRMS Z ≤ w) : stateRMS (feedbackPart M Z) ≤ n * w := by
  rcases (nn Z).eq_or_lt with hz | hz
  · have hm (j k : Fin n) : |M j k| ≤ ‖M‖ :=
      (Real.norm_eq_abs _).symm.le.trans ((norm_le_pi_norm (M j) k).trans (norm_le_pi_norm M j))
    refine (feedback_rms_of_entries (norm_nonneg M) hm Z).trans ?_
    rw [← hz, mul_zero]
    exact mul_nonneg (Nat.cast_nonneg _) hw
  · refine (feedback_rms_of_entries (div_nonneg hw hz.le)
      (fun j k => (le_div_iff₀ hz).2 (h j k)) Z).trans_eq ?_
    rw [mul_assoc, div_mul_cancel₀ _ hz.ne']

private theorem ordered (h : Cost P X Y u v) (hy : stateRMS Y ≤ stateRMS X) :
    stateRMS (feedbackPart (P X) X - feedbackPart (P Y) Y) ≤
      n * (u + v) * stateRMS (X - Y) := by
  have e : feedbackPart (P X) X - feedbackPart (P Y) Y =
      feedbackPart (P X) (X - Y) + feedbackPart (P X - P Y) Y := by
    funext k i
    simp only [feedbackPart, Pi.sub_apply, Pi.add_apply, mul_sub, sub_mul, sum_sub_distrib]
    ring
  have hsec (j k : Fin n) :
      |(P X - P Y) j k| * stateRMS Y ≤ v * stateRMS (X - Y) := by
    simpa only [Pi.sub_apply, min_eq_right hy] using h.sec j k
  rw [e]
  refine (tri _ _).trans ((add_le_add (feedback_rms_of_entries h.hu h.left (X - Y))
    (weighted _ Y (mul_nonneg h.hv (nn _)) hsec)).trans_eq ?_)
  ring

theorem mixer_secant (hp_cost : Cost P X Y u v) :
    stateRMS (feedbackPart (P X) X - feedbackPart (P Y) Y) ≤
      n * (u + v) * stateRMS (X - Y) := by
  rcases le_total (stateRMS Y) (stateRMS X) with h | h
  · exact ordered hp_cost h
  have h' : Cost P Y X u v := by
    refine ⟨hp_cost.hu, hp_cost.hv, hp_cost.right, hp_cost.left, ?_⟩
    intro j k
    rw [abs_sub_comm, min_comm, swapR Y X]
    exact hp_cost.sec j k
  rw [swapR, swapR X Y]
  exact ordered h' h

def write (σ : ℝ) (w : State n d → Fin n → ℝ) (b : State n d → Fin d → ℝ)
    (Z : State n d) : State n d := fun k i => σ * (w Z k * b Z i)

private theorem outer_rms (σ : ℝ) (c : Fin n → ℝ) (b : Fin d → ℝ) :
    stateRMS (fun k i => σ * (c k * b i)) = |σ| * (rms c * rms b) := by
  have h : (∑ k, ∑ i, (σ * (c k * b i)) ^ 2) / ((n : ℝ) * d) =
      σ ^ 2 * (ms n c * ms d b) := by
    simp only [ms, Ops.meanSquare_eq, mul_pow, ← mul_sum]
    rw [← sum_mul, div_mul_div_comm]
    ring
  simp only [stateRMS, h, Real.sqrt_mul (sq_nonneg σ), Real.sqrt_sq_eq_abs,
    Real.sqrt_mul (ms_nonneg n c), rms]

theorem write_secant (σ : ℝ) (w : State n d → Fin n → ℝ) (b : State n d → Fin d → ℝ)
    (X Y : State n d) :
    stateRMS (write σ w b X - write σ w b Y) ≤ |σ| *
      (rms (w X - w Y) * rms (b X) + rms (w Y) * rms (b X - b Y)) := by
  have h : write σ w b X - write σ w b Y =
      (fun k i => σ * ((w X - w Y) k * b X i)) +
      (fun k i => σ * (w Y k * (b X - b Y) i)) := by
    funext k i
    simp only [write, Pi.sub_apply, Pi.add_apply]
    ring
  rw [h, mul_add]
  refine (tri _ _).trans_eq ?_
  rw [outer_rms, outer_rms]

def block (σ : ℝ) (D : Producer n d) (w : State n d → Fin n → ℝ)
    (b : State n d → Fin d → ℝ) (Z : State n d) : State n d :=
  Ops.hyperUpdate σ Z (fun j k => (if j = k then 1 else 0) + D Z j k) (w Z) (b Z)

theorem increment_secant (σ : ℝ) (w : State n d → Fin n → ℝ) (b : State n d → Fin d → ℝ)
    {g : ℝ} (hp_cost : Cost P X Y u v)
    (hp_write : stateRMS (write σ w b X - write σ w b Y) ≤ g * stateRMS (X - Y)) :
    stateRMS ((block σ P w b X - X) - (block σ P w b Y - Y)) ≤
      (n * (u + v) + g) * stateRMS (X - Y) := by
  have e (Z : State n d) : block σ P w b Z - Z = feedbackPart (P Z) Z + write σ w b Z := by
    funext k i
    simp only [Pi.sub_apply, Pi.add_apply, block, Ops.hyperUpdate_apply, feedbackPart, write,
      add_mul, ite_mul, one_mul, zero_mul, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]
    ring
  rw [e, e, add_sub_add_comm, add_mul]
  exact (tri _ _).trans (add_le_add (mixer_secant hp_cost) hp_write)

def defect (F : ℕ → State n d → State n d) (Y : ℕ → State n d) (t : ℕ) : State n d :=
  ∑ l ∈ range t, (F l (Y l) - Y (l + 1))

private theorem prefix_bound (F : ℕ → State n d → State n d) (X Y : ℕ → State n d)
    (q : ℕ → ℝ) {T : ℕ} {C A : ℝ} (hq : ∀ l < T, 0 ≤ q l)
    (hc : ∑ l ∈ range T, q l ≤ C) (hs : ∀ t ≤ T, stateRMS (defect F Y t) ≤ A)
    (hrun : ∀ l < T, X (l + 1) = F l (X l))
    (hinc : ∀ l < T, stateRMS ((F l (X l) - X l) - (F l (Y l) - Y l)) ≤
      q l * stateRMS (X l - Y l)) :
    stateRMS (X T - Y T) ≤ Real.exp C * (stateRMS (X 0 - Y 0) + A) := by
  let Z := fun l => X l - Y l - defect F Y l
  let e := fun l => if l ≤ T then stateRMS (Z l) + A else 0
  let p := fun l => if l < T then q l else 0
  let a := fun l : ℕ => if l = 0 then stateRMS (X 0 - Y 0) + A else 0
  have hA := (nn _).trans (hs 0 (Nat.zero_le _))
  have ha (t : ℕ) : 0 ≤ a t := by
    dsimp only [a]
    split
    · exact add_nonneg (nn _) hA
    · exact le_rfl
  have hp (t : ℕ) : 0 ≤ p t := by
    dsimp only [p]
    split
    · exact hq t ‹t < T›
    · exact le_rfl
  have hpc : ∑ l ∈ range T, p l ≤ C := by
    refine le_trans (le_of_eq (sum_congr rfl ?_)) hc
    intro l hl
    simp [p, mem_range.mp hl]
  have herr (l : ℕ) (hl : l ≤ T) : stateRMS (X l - Y l) ≤ e l := by
    have h := (tri (Z l) (defect F Y l)).trans (add_le_add le_rfl (hs l hl))
    simpa only [Z, sub_add_cancel, e, hl, ite_true] using h
  have he (t : ℕ) : 0 ≤ e t := by
    dsimp only [e]
    split
    · exact add_nonneg (nn _) hA
    · exact le_rfl
  have hstep (l : ℕ) : e (l + 1) ≤ (1 + p l) * e l + a (l + 1) := by
    by_cases hl : l < T
    · have hZ : Z (l + 1) = Z l + ((F l (X l) - X l) - (F l (Y l) - Y l)) := by
        dsimp only [Z, defect]
        rw [sum_range_succ, hrun l hl]
        abel
      have hz := (tri (Z l) _).trans (add_le_add le_rfl
        ((hinc l hl).trans (mul_le_mul_of_nonneg_left (herr l hl.le) (hq l hl))))
      rw [← hZ] at hz
      have es : e (l + 1) = stateRMS (Z (l + 1)) + A := by simp [e, Nat.succ_le_of_lt hl]
      have el : e l = stateRMS (Z l) + A := by simp [e, hl.le]
      have pl : p l = q l := by simp [p, hl]
      rw [es, pl]
      linarith only [hz, el, ha (l + 1)]
    · have es : e (l + 1) = 0 := by simp [e, hl]
      rw [es]
      exact add_nonneg (mul_nonneg (add_nonneg zero_le_one (hp _)) (he _)) (ha _)
  have h0 : e 0 ≤ a 0 := by simp [e, a, Z, defect]
  have hr (l : ℕ) : 0 ≤ 1 + p l := add_nonneg zero_le_one (hp l)
  have hb := Chain.chain_bound (ρ := fun l => 1 + p l) (e := e) (a := a) hr h0 hstep T
  refine (herr T le_rfl).trans (hb.trans
    ((Chain.near_identity_budget hp (fun l => ⟨hr l, le_rfl⟩) hpc ha).trans_eq ?_))
  simp [a]

variable (σ : ℕ → ℝ) (w : ℕ → State n d → Fin n → ℝ) (b : ℕ → State n d → Fin d → ℝ)

theorem hyper_stack_dynamic (D : ℕ → Producer n d) (X Y : ℕ → State n d)
    (u v g : ℕ → ℝ) {T : ℕ} {C A : ℝ}
    (hd_run : ∀ l < T, X (l + 1) = block (σ l) (D l) (w l) (b l) (X l))
    (hp_mix : ∀ l < T, Cost (D l) (X l) (Y l) (u l) (v l))
    (hd_g : ∀ l < T, 0 ≤ g l)
    (hp_write : ∀ l < T, stateRMS (write (σ l) (w l) (b l) (X l) -
      write (σ l) (w l) (b l) (Y l)) ≤ g l * stateRMS (X l - Y l))
    (hp_budget : ∑ l ∈ range T, (n * (u l + v l) + g l) ≤ C)
    (hp_prefix : ∀ t ≤ T, stateRMS (defect (fun l => block (σ l) (D l) (w l) (b l)) Y t) ≤ A) :
    stateRMS (X T - Y T) ≤ Real.exp C * (stateRMS (X 0 - Y 0) + A) := by
  refine prefix_bound (fun l => block (σ l) (D l) (w l) (b l)) X Y
    (fun l => n * (u l + v l) + g l) ?_ hp_budget hp_prefix hd_run ?_
  · intro l hl
    exact add_nonneg (mul_nonneg (Nat.cast_nonneg n)
      (add_nonneg (hp_mix l hl).hu (hp_mix l hl).hv)) (hd_g l hl)
  · intro l hl
    exact increment_secant (σ l) (w l) (b l) (hp_mix l hl) (hp_write l hl)

theorem step_defect (P U : ℕ → Producer n d) (Y : ℕ → State n d) (z : ℝ)
    {T : ℕ} {A R J : ℝ} (hd_J : 0 ≤ J) (hd_R : 0 ≤ R)
    (hp_Y : ∀ l < T, stateRMS (Y l) ≤ R)
    (hp_step : ∀ l < T, ∀ j k, (n : ℝ) * |z * U l (Y l) j k| ≤ J)
    (hp_prefix : ∀ t ≤ T, stateRMS (defect (fun l => block (σ l) (P l) (w l) (b l)) Y t) ≤ A) :
    ∀ t ≤ T, stateRMS (defect (fun l => block (σ l) (addScaled (P l) (U l) z)
      (w l) (b l)) Y t) ≤ A + (t : ℝ) * J * R := by
  let M := fun l j k => z * U l (Y l) j k
  let V := fun l => feedbackPart (M l) (Y l)
  have hv (l : ℕ) (hl : l < T) : stateRMS (V l) ≤ J * R := by
    by_cases hn : n = 0
    · subst n
      simp [V, stateRMS, mul_nonneg hd_J hd_R]
    have hn' : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
    have hM (j k : Fin n) : |M l j k| ≤ J / n := (le_div_iff₀' hn').2 (hp_step l hl j k)
    refine (feedback_rms_of_entries (div_nonneg hd_J hn'.le) hM (Y l)).trans ?_
    rw [mul_div_cancel₀ _ hn'.ne']
    exact mul_le_mul_of_nonneg_left (hp_Y l hl) hd_J
  have hsum (t : ℕ) (ht : t ≤ T) : stateRMS (∑ l ∈ range t, V l) ≤ (t : ℝ) * J * R := by
    induction t with
    | zero => simp [stateRMS]
    | succ t ih =>
      rw [sum_range_succ, Nat.cast_succ]
      refine (tri _ _).trans ((add_le_add (ih (by omega)) (hv t ht)).trans_eq ?_)
      ring
  intro t ht
  have e : defect (fun l => block (σ l) (addScaled (P l) (U l) z) (w l) (b l)) Y t =
      defect (fun l => block (σ l) (P l) (w l) (b l)) Y t + ∑ l ∈ range t, V l := by
    unfold defect
    rw [← sum_add_distrib]
    refine sum_congr rfl fun l _ => ?_
    funext k i
    simp only [Pi.sub_apply, Pi.add_apply, block, Ops.hyperUpdate_apply, V, M, feedbackPart,
      addScaled, add_mul, sum_add_distrib]
    ring
  rw [e]
  exact (tri _ _).trans (add_le_add (hp_prefix t ht) (hsum t ht))

theorem hyper_stack_dynamic_lr (P U : ℕ → Producer n d) (X Y : ℕ → State n d)
    (u v u' v' g : ℕ → ℝ) {L T : ℕ} {a r s H K C A R : ℝ}
    (hd_L : 1 ≤ L) (hd_T : T ≤ L) (hd_H : 0 ≤ H) (hd_K : 0 ≤ K)
    (hr_lr : r ≤ -1 - a - s)
    (hd_run : ∀ l < T, X (l + 1) = block (σ l)
      (addScaled (P l) (U l) ((L : ℝ) ^ a * (H * (L : ℝ) ^ r))) (w l) (b l) (X l))
    (hp_base : ∀ l < T, Cost (P l) (X l) (Y l) (u l) (v l))
    (hp_unit : ∀ l < T, Cost (U l) (X l) (Y l) (u' l) (v' l))
    (hp_step : ∀ l < T, n * (u' l + v' l) ≤ K * (L : ℝ) ^ s)
    (hd_g : ∀ l < T, 0 ≤ g l)
    (hp_write : ∀ l < T, stateRMS (write (σ l) (w l) (b l) (X l) -
      write (σ l) (w l) (b l) (Y l)) ≤ g l * stateRMS (X l - Y l))
    (hp_budget : ∑ l ∈ range T, (n * (u l + v l) + g l) ≤ C)
    (hd_R : 0 ≤ R) (hp_Y : ∀ l < T, stateRMS (Y l) ≤ R)
    (hp_prefix : ∀ t ≤ T, stateRMS (defect (fun l => block (σ l) (P l) (w l) (b l)) Y t) ≤ A) :
    stateRMS (X T - Y T) ≤ Real.exp (C + H * K) * (stateRMS (X 0 - Y 0) + (A + H * K * R)) := by
  have h1 : (1 : ℝ) ≤ L := by exact_mod_cast hd_L
  have h0 : (0 : ℝ) < L := by linarith
  let z := (L : ℝ) ^ a * (H * (L : ℝ) ^ r)
  have step (l : ℕ) (hl : l < T) : |z| * (n * (u' l + v' l)) ≤ H * K / L := by
    have hz : 0 ≤ z := by
      unfold z
      positivity
    rw [abs_of_nonneg hz]
    calc
      _ ≤ z * (K * (L : ℝ) ^ s) := mul_le_mul_of_nonneg_left (hp_step l hl) hz
      _ = H * K * (L : ℝ) ^ (a + r + s) := by
        unfold z
        rw [Real.rpow_add h0, Real.rpow_add h0]
        ring
      _ ≤ H * K * (L : ℝ) ^ (-1 : ℝ) :=
        mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le h1 (by linarith)) (by positivity)
      _ = H * K / L := by rw [Real.rpow_neg_one, div_eq_mul_inv]
  have total (t : ℕ) (ht : t ≤ T) : (t : ℝ) * (H * K / L) ≤ H * K := by
    rw [← mul_div_assoc, div_le_iff₀ h0]
    exact (mul_le_mul_of_nonneg_right (by exact_mod_cast ht.trans hd_T : (t : ℝ) ≤ L)
      (mul_nonneg hd_H hd_K)).trans_eq (mul_comm _ _)
  have hentry (l : ℕ) (hl : l < T) (j k : Fin n) :
      (n : ℝ) * |z * U l (Y l) j k| ≤ H * K / L := by
    rw [abs_mul, mul_left_comm]
    refine le_trans ?_ (step l hl)
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (((hp_unit l hl).right j k).trans (le_add_of_nonneg_right (hp_unit l hl).hv))
      (Nat.cast_nonneg n)) (abs_nonneg _)
  refine hyper_stack_dynamic σ w b (fun l => addScaled (P l) (U l) z) X Y
    (fun l => u l + |z| * u' l) (fun l => v l + |z| * v' l) g hd_run
    (fun l hl => (hp_base l hl).addScaled_cost (hp_unit l hl) z)
    hd_g hp_write ?_ ?_
  · calc
      _ ≤ ∑ l ∈ range T, ((n * (u l + v l) + g l) + H * K / L) := by
        refine sum_le_sum fun l hl => ?_
        linarith only [step l (mem_range.mp hl)]
      _ ≤ C + H * K := by
        rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
        exact add_le_add hp_budget (total T le_rfl)
  · intro t ht
    refine (step_defect σ w b P U Y z (by positivity : 0 ≤ H * K / L) hd_R
      hp_Y hentry hp_prefix t ht).trans ?_
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (total t ht) hd_R)


end TensorEngine.HyperDepth.Dynamic
end
