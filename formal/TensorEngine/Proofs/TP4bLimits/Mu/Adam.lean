import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.NetLaw.Defs

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PseudoLipschitz)

variable {M V S H d B D T : ℕ}

def sharedRoutine (η : ℝ) (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ) (q : HistoryMap) :
    Routine M V S B := ⟨η, ε, fun _ => q, fun _ => q, fun _ => q⟩

/-- The stationary, memoryless specialization reads the last coordinate [TP4b:503-513]. -/
def stationary (Q : ℝ → ℝ) : HistoryMap := fun t g => Q (g (Fin.last t))

theorem stationary_regular {Q : ℝ → ℝ} {L : ℝ} {p : ℕ} (h : Limits.PLn Q L p) :
    RegularQ (stationary Q) := by
  intro t
  refine ⟨|L|, p, ?_⟩
  intro x y
  apply (h.abs (x (Fin.last t)) (y (Fin.last t))).trans
  have hx := norm_le_pi_norm x (Fin.last t)
  have hy := norm_le_pi_norm y (Fin.last t)
  have hd := norm_le_pi_norm (x-y) (Fin.last t)
  change ‖x (Fin.last t) - y (Fin.last t)‖ ≤ ‖x-y‖ at hd
  gcongr

theorem sharedRoutine_regular (η : ℝ) (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => ε t z b) L p) (q : HistoryMap) (hq : RegularQ q) :
    (sharedRoutine (M := M) (V := V) (S := S) η ε q).Regular :=
  ⟨hε, fun _ => hq, fun _ => hq, fun _ => hq⟩

/-- Adam with any β₁, 0 ≤ β₂ < 1 and positive outside-root damping, at every depth and horizon [TP4b:1324-1358]. -/
theorem shipped_adam_mu_limit.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (c : AdamMlp.Cfg) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (he : 0 < c.ε)
    (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ) (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => ε t z b) L p)
    (q : Selection H (d+1) 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    MuLimit.{w} (sharedRoutine c.η ε (fun _ g => AdamMlp.adS c g)) (fun b => mlpOutput H φ (ξ b)) q :=
  mlp_mu_limit φ hφ ξ _ (sharedRoutine_regular _ _ hε _ (shipped_adam_regular c h₂ h₂' he)) q hq

def adamWeights {n : ℕ} (w : AdamMlp.Net n) : Weights 1 3 0 n :=
  ⟨fun _ i j => w.W i j / Real.sqrt n, fun v i => Fin.snoc (α := fun _ => ℝ) (w.U i) (w.v i) v, Fin.elim0⟩

def adamRoutine (c : AdamMlp.Cfg) : Routine 1 3 0 1 :=
  sharedRoutine c.η (fun _ z _ => c.dl (z 0)) (fun _ g => AdamMlp.adS c g)

def adamOutputs (c : AdamMlp.Cfg) : Outputs 1 3 0 1 := fun _ => mlpOutput 1 c.act AdamMlp.x0

/-- Physical μP coordinates recover the finite network output at every test input [eqn:MLP]. -/
theorem adam_output_matches {n : ℕ} (c : AdamMlp.Cfg) (w : AdamMlp.Net n) (ξ : Fin 2 → ℝ) :
    logits (B := 1) (fun _ => mlpOutput 1 c.act ξ) (adamWeights w) 0 =
      GenX.netOut c.act w.W w.U w.v ξ := by
  have evalPoint {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → Row 1 3 0) (i : Fin n) :
      (Row.point f es).eval (adamWeights w) i = f (fun j => (es j).eval (adamWeights w) i) := by
    simp only [Row.point, Row.eval, Fintype.sum_unique, Fin.cases_zero, pow_zero, div_one]
  have h₁ (labels : Fin 0 → Fin 1) (i : Fin n) :
      (preactivation c.act ξ 0 labels).eval (adamWeights w) i = GenX.netH1 w.U ξ i := by
    rw [preactivation, evalPoint, GenX.netH1_apply]
    simp only [Row.eval, adamWeights, Fin.snoc_castSucc]
  have h₂ (i : Fin n) :
      (preactivation c.act ξ 1 id).eval (adamWeights w) i = GenX.netH2 c.act w.W w.U ξ i := by
    change Ops.linear 1 (fun k l => w.W k l / Real.sqrt n)
      (fun j => (Row.point (k := 1) (fun z => c.act (z 0))
        (fun _ => preactivation c.act ξ 0 (fun l => id l.castSucc))).eval (adamWeights w) j) i = _
    simp only [evalPoint, h₁, Ops.linear_apply, one_mul, mul_one, GenX.netH2_apply, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  change (∑ i, (mlpOutput 1 c.act ξ).eval (adamWeights w) i) / (n : ℝ) = _
  rw [GenX.netOut_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [mlpOutput, Row.times, evalPoint]
  change (adamWeights w).vector (Fin.last 2) i *
    (Row.point (k := 1) (fun z => c.act (z 0)) (fun _ => preactivation c.act ξ 1 id)).eval
      (adamWeights w) i = _
  rw [evalPoint]
  simp only [h₂]
  simp only [adamWeights, Fin.snoc_last]

/-- The engine gauge scales a raw matrix gradient by n√n before applying Q [stmt:SGDsymmetry]. -/
theorem adam_gradients_match {n : ℕ} (hn : 0 < n) (c : AdamMlp.Cfg)
    (hd : ∀ a, HasDerivAt c.act (c.dact a) a) (w : AdamMlp.Net n) :
    let χ := (adamRoutine c).error 0 (logits (adamOutputs c) (adamWeights w))
    let g := gradient (adamOutputs c) (adamWeights w) χ
    (∀ i j, g.matrix 0 i j = (n * Real.sqrt n) *
      GenX.netGradW c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j) ∧
    (∀ (i : Fin n) (j : Fin 2),
      g.vector j.castSucc i = n * GenX.netGradU c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j) ∧
    (∀ i, g.vector (Fin.last 2) i = n * GenX.netGradV c.act c.dl w.W w.U w.v AdamMlp.x0 i) := by
  have hroot : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  let χ := c.dl (GenX.netOut c.act w.W w.U w.v AdamMlp.x0)
  let F (u : Weights 1 3 0 n) := χ * logits (adamOutputs c) u 0
  have loss (u : Weights 1 3 0 n) :
      (∑ b, (adamRoutine c).error 0 (logits (adamOutputs c) (adamWeights w)) b *
        logits (adamOutputs c) u b) = F u := by
    rw [Fin.sum_univ_one]
    change c.dl (logits (fun _ : Fin 1 => mlpOutput 1 c.act AdamMlp.x0) (adamWeights w) 0) *
      logits (adamOutputs c) u 0 = _
    exact congrArg (fun out => c.dl out * logits (adamOutputs c) u 0)
      (adam_output_matches c w AdamMlp.x0)
  have eval (u : AdamMlp.Net n) :
      F (adamWeights u) = χ * GenX.netOut c.act u.W u.U u.v AdamMlp.x0 :=
    congrArg (fun y => χ * y) (adam_output_matches c u AdamMlp.x0)
  have hlinear (x : ℝ) : HasDerivAt (fun y : ℝ => χ * y) χ x := by
    simpa only [mul_one, id_eq] using (hasDerivAt_id x).const_mul χ
  dsimp only
  simp_rw [gradient, loss]
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    let bump (a : ℝ) : AdamMlp.Net n :=
      {w with W := fun l k => w.W l k + if l = i ∧ k = j then Real.sqrt n * a else 0}
    have hbump (a : ℝ) :
        {adamWeights w with matrix := fun m l k => (adamWeights w).matrix m l k +
          (if (m, l, k) = (0, i, j) then a else 0)} = adamWeights (bump a) := by
      simp only [adamWeights, bump]
      congr 1
      funext m l k
      have hm : m = (0 : Fin 1) := Subsingleton.elim _ _
      subst m
      change w.W l k / Real.sqrt n + (if ((0 : Fin 1), l, k) = (0, i, j) then a else 0) =
        (w.W l k + (if l = i ∧ k = j then Real.sqrt n * a else 0)) / Real.sqrt n
      simp only [Prod.mk.injEq, eq_self, true_and]
      by_cases h : l = i ∧ k = j
      · rw [if_pos h, if_pos h, add_div, mul_comm (Real.sqrt n) a, mul_div_cancel_right₀ _ hroot.ne']
      · simp only [if_neg h, add_zero]
    have hscale : HasDerivAt (fun a : ℝ => Real.sqrt n * a) (Real.sqrt n) 0 := by
      simpa only [mul_one, id_eq] using (hasDerivAt_id (0 : ℝ)).const_mul (Real.sqrt n)
    have hderiv : HasDerivAt (fun a => F (adamWeights (bump a)))
        (GenX.netGradW c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j * Real.sqrt n) 0 := by
      simp_rw [eval]
      exact (GenX.netGradW_hasDerivAt hd hlinear w.W w.U w.v AdamMlp.x0 i j).comp_of_eq
        0 hscale (by simp)
    simp only [coordinateGradient, hbump, hderiv.deriv]
    ring
  · intro i j
    let bump (a : ℝ) : AdamMlp.Net n :=
      {w with U := fun k l => w.U k l + if k = i ∧ l = j then a else 0}
    have hbump (a : ℝ) :
        {adamWeights w with vector := fun v k => (adamWeights w).vector v k +
          (if (v, k) = (j.castSucc, i) then a else 0)} = adamWeights (bump a) := by
      simp only [adamWeights, bump]
      congr 1
      funext v k
      refine Fin.lastCases ?_ (fun l => ?_) v
      · simp only [adamWeights, bump, Fin.snoc_last, Prod.mk.injEq,
          Ne.symm (Fin.castSucc_ne_last j), false_and, if_false, add_zero]
      · simp only [adamWeights, bump, Fin.snoc_castSucc, Prod.mk.injEq, Fin.castSucc_inj, and_comm]
    have hderiv : HasDerivAt (fun a => F (adamWeights (bump a)))
        (GenX.netGradU c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j) 0 := by
      simp_rw [eval]
      exact GenX.netGradU_hasDerivAt hd hlinear w.W w.U w.v AdamMlp.x0 i j
    simp only [coordinateGradient, hbump, hderiv.deriv]
  · intro i
    let bump (a : ℝ) : AdamMlp.Net n :=
      {w with v := fun k => w.v k + if k = i then a else 0}
    have hbump (a : ℝ) :
        {adamWeights w with vector := fun v k => (adamWeights w).vector v k +
          (if (v, k) = (Fin.last 2, i) then a else 0)} = adamWeights (bump a) := by
      simp only [adamWeights, bump]
      congr 1
      funext v k
      refine Fin.lastCases ?_ (fun l => ?_) v
      · simp only [adamWeights, bump, Fin.snoc_last, Prod.mk.injEq, eq_self, true_and]
      · simp only [adamWeights, bump, Fin.snoc_castSucc, Prod.mk.injEq,
          Fin.castSucc_ne_last, false_and, if_false, add_zero]
    have hderiv : HasDerivAt (fun a => F (adamWeights (bump a)))
        (GenX.netGradV c.act c.dl w.W w.U w.v AdamMlp.x0 i) 0 := by
      simp_rw [eval]
      exact GenX.netGradV_hasDerivAt hlinear w.W w.U w.v AdamMlp.x0 i
    simp only [coordinateGradient, hbump, hderiv.deriv]

/-- Starting at zero, raw moments give the Adam direction of the rescaled history. -/
private theorem adam_history_direction (c : AdamMlp.Cfg) {C : ℝ} (hC : 0 < C) (t : ℕ)
    (g m v : ℕ → ℝ) (hm₀ : m 0 = 0) (hv₀ : v 0 = 0)
    (hm : ∀ s, m (s+1) = c.β₁ * m s + (1 - c.β₁) * g s)
    (hv : ∀ s, v (s+1) = c.β₂ * v s + (1 - c.β₂) * (g s * g s)) :
    Training.adamUpd c.β₁ c.β₂ (c.ε / C) (t+1) (m (t+1)) (v (t+1)) =
      AdamMlp.adS c (fun s : Fin (t+1) => C * g s.val) := by
  have moment (β K : ℝ) (hK : K ≠ 0) (f r : ℕ → ℝ) (h₀ : r 0 = 0)
      (h : ∀ s, r (s+1) = β * r s + (1 - β) * f s) (k : ℕ) :
      r k = AdamMlp.ema β (fun s : Fin k => K * f s.val) / K := by
    induction k with
    | zero => simp [h₀, AdamMlp.ema]
    | succ k ih =>
      rw [h, ih, AdamMlp.ema_succ]
      simp only [Fin.coe_castSucc, Fin.val_last]
      field_simp [hK] <;> ring
  have square :
      (fun s : Fin (t+1) => C ^ 2 * (g s.val * g s.val)) =
        (fun s : Fin (t+1) => (C * g s.val) * (C * g s.val)) := by
    funext s
    ring
  rw [moment c.β₁ C hC.ne' g m hm₀ hm (t+1),
    moment c.β₂ (C ^ 2) (pow_ne_zero 2 hC.ne') (fun s => g s * g s) v hv₀ hv (t+1),
    square, AdamMlp.adamUpd_scale' _ _ _ _ hC, AdamMlp.adS]

/-- Exact finite training bridge to AdamMlp.run, including the hidden-matrix lr and ε [eqn:abcdupdate]. -/
theorem adam_run_matches {n : ℕ} (hn : 0 < n) (c : AdamMlp.Cfg)
    (hd : ∀ a, HasDerivAt c.act (c.dact a) a)
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (t : ℕ) :
    (run (adamRoutine c) (adamOutputs c) (adamWeights (AdamMlp.networkState θ)) t).1 =
      adamWeights (AdamMlp.run c (AdamMlp.networkState θ) t) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hroot : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  let state := AdamMlp.run c (AdamMlp.networkState θ)
  let g (s : ℕ) := gradient (adamOutputs c) (adamWeights (state s))
    ((adamRoutine c).error s (logits (adamOutputs c) (adamWeights (state s))))
  let gW (s : ℕ) :=
    GenX.netGradW c.act c.dact c.dl (state s).W (state s).U (state s).v AdamMlp.x0
  let gU (s : ℕ) :=
    GenX.netGradU c.act c.dact c.dl (state s).W (state s).U (state s).v AdamMlp.x0
  let gv (s : ℕ) :=
    GenX.netGradV c.act c.dl (state s).W (state s).U (state s).v AdamMlp.x0
  have grads (s : ℕ) :
      (∀ i j, (g s).matrix 0 i j = (n * Real.sqrt n) * gW s i j) ∧
      (∀ i j, (g s).vector j.castSucc i = n * gU s i j) ∧
      (∀ i, (g s).vector (Fin.last 2) i = n * gv s i) :=
    adam_gradients_match hn c hd (state s)
  have sameWeights {a b : Weights 1 3 0 n}
      (hm : a.matrix = b.matrix) (hv : a.vector = b.vector) : a = b := by
    have hs : a.scalar = b.scalar := funext fun s => Fin.elim0 s
    cases a
    cases b
    cases hm
    cases hv
    cases hs
    rfl
  have invariant (t : ℕ) :
      run (adamRoutine c) (adamOutputs c) (adamWeights (AdamMlp.networkState θ)) t =
        (adamWeights (state t), fun s : Fin t => g s.val) := by
    induction t with
    | zero =>
      refine Prod.ext rfl ?_
      exact funext fun s => Fin.elim0 s
    | succ t ih =>
      have hist :
          Fin.snoc (α := fun _ => Weights 1 3 0 n) (fun s : Fin t => g s.val) (g t) =
            (fun s : Fin (t+1) => g s.val) := by
        funext s
        refine Fin.lastCases ?_ (fun r => ?_) s
        · simp only [Fin.snoc_last, Fin.val_last]
        · simp only [Fin.snoc_castSucc, Fin.coe_castSucc]
      rw [run, ih]
      change (step (adamRoutine c) t (adamWeights (state t))
        (Fin.snoc (α := fun _ => Weights 1 3 0 n) (fun s : Fin t => g s.val) (g t)),
        Fin.snoc (α := fun _ => Weights 1 3 0 n) (fun s : Fin t => g s.val) (g t)) = _
      rw [hist]
      refine Prod.ext ?_ rfl
      apply sameWeights
      · funext m i j
        have hm : m = (0 : Fin 1) := Subsingleton.elim _ _
        subst m
        have direction := adam_history_direction c (mul_pos hn' hroot) t (fun s => gW s i j)
          (fun s => (state s).mW i j) (fun s => (state s).wW i j) rfl rfl
          (fun _ => rfl) (fun _ => rfl)
        change (state t).W i j / Real.sqrt n - (c.η / (n : ℝ)) *
          AdamMlp.adS c (fun s : Fin (t+1) => (g s.val).matrix 0 i j) =
          ((state t).W i j - (c.η / Real.sqrt n) *
            Training.adamUpd c.β₁ c.β₂ (c.ε / (n * Real.sqrt n)) (t+1)
              ((state (t+1)).mW i j) ((state (t+1)).wW i j)) / Real.sqrt n
        simp_rw [fun s => (grads s).1 i j]
        rw [direction, sub_div]
        have hη : c.η / Real.sqrt n / Real.sqrt n = c.η / (n : ℝ) := by
          rw [div_div, Real.mul_self_sqrt (Nat.cast_nonneg n)]
        rw [← hη]
        ring
      · funext v i
        refine Fin.lastCases ?_ (fun j => ?_) v
        · have direction := adam_history_direction c hn' t (fun s => gv s i)
            (fun s => (state s).mv i) (fun s => (state s).wv i) rfl rfl
            (fun _ => rfl) (fun _ => rfl)
          simp only [step, adamRoutine, sharedRoutine, adamWeights, Fin.snoc_last]
          change _ = (state t).v i - c.η *
            Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t+1) ((state (t+1)).mv i) ((state (t+1)).wv i)
          simp_rw [fun s => (grads s).2.2 i]
          rw [direction]
        · have direction := adam_history_direction c hn' t (fun s => gU s i j)
            (fun s => (state s).mU i j) (fun s => (state s).wU i j) rfl rfl
            (fun _ => rfl) (fun _ => rfl)
          simp only [step, adamRoutine, sharedRoutine, adamWeights, Fin.snoc_castSucc]
          change _ = (state t).U i j - c.η *
            Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t+1) ((state (t+1)).mU i j) ((state (t+1)).wU i j)
          simp_rw [fun s => (grads s).2.1 i j]
          rw [direction]
  exact congrArg Prod.fst (invariant t)

end TensorEngine.Programs.Mu
