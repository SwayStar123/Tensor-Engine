/- The infinite-width limit of T executed μP Adam steps of the relu MLP on a batch of B inputs: the no-atom hypothesis
   `NullTop` (the relu form of `KinkFree`: h1*_(r,b), r < T, and h2*_(t,b), t ≤ T have no atom at 0) and its discharge
   under disjoint input supports.

   * `adam_batch_relu_limit` (B1): act = relu, act' = relu' = step(var 0), ℓ'_b Lipschitz, 0 < β₂ < 1, ε > 0 and
     `NullTop`: the executed output and the trained averages converge to the limit rows (the act-generic
     `adam_pw_out_limit` / `adam_pw_net_avg_limit` with e = step(var 0), `kinkFree_step_iff`). `NullTop` is a
     SUFFICIENT device (the limit is expected to hold at an atom too: a zero input puts the atom under a zero
     coefficient);
   * `adam_batch_relu_nullTop` (B2): `NullTop` holds when the inputs are nonzero with pairwise disjoint supports,
     ℓ'_b never 0, η ≠ 0, 0 ≤ β₁ < 1 (`ReluDisj`; the disjointness is a PROOF DEVICE of unknown necessity and, with
     the inputs nonzero, forces B ≤ d): the forward and transposed pivots are nonzero (`relu_piv_all`), so h2*_(t,b) is
     affine in a Gaussian coordinate and h1*_(r,b) is a weighted Adam trajectory with null level sets (`ReluNull`);
   * `adam_batch_relu_limit_disjoint` (C): B1 after B2;
   * `reluBatchCfg`: a one-hot witness (d = B = 2, x_b = e_b, relu, ℓ'_b = ylogistic(±1), η = 1, β₁ = 0.9,
     β₂ = 0.999, ε = 10⁻⁸) of the hypotheses of C. -/
import TensorEngine.Proofs.AdamBatch.ReluNull
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.Programs.General.X.YLogistic

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open Stab GenX GenX.NonSmooth Limits InProb

variable {d : ℕ}

/-- The conclusion of the batch Adam limit: the executed output on every training input after t ≤ T steps, and every
    degree-1 pseudo-Lipschitz average of the network's trained quantities, converge in probability to their limits over
    the limit rows. -/
def LimitConcl (c : Cfg d) (T : ℕ) : Prop :=
  (∀ t ≤ T, ∀ b < c.B, ToConst (M := K c.B d T + 1)
      (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W (run c (init c T Ws) t).U
        (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T)))) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ), (∀ e, (sel e).2.1 ≤ T) → (∀ e, (sel e).2.2 < c.B) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 →
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))))

/-- **The no-atom hypothesis, relu form** (a sufficient device): no atom at 0 of h1*_(r,b), r < T, and h2*_(t,b),
    t ≤ T. -/
def NullTop (c : Cfg d) (T : ℕ) : Prop := ∀ b < c.B,
  (∀ r < T, stdPi (K c.B d T)
      {ξ | h1 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) r b = 0} = 0) ∧
  ∀ t ≤ T, stdPi (K c.B d T)
      {ξ | h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b = 0} = 0

variable {c : Cfg d} {T : ℕ}

/-- `KinkFree` for relu' = step(var 0) is `NullTop`. -/
lemma kinkFree_step_iff : KinkFree c T (.step (.var 0)) (Fstar c T) (Gstar c T) ↔ NullTop c T :=
  ⟨fun h b hb => ⟨fun r hr => (AdamMlp.noKink_step_var.1 ((h b hb).1 r hr)),
      fun t ht => (AdamMlp.noKink_step_var.1 ((h b hb).2 t ht))⟩,
    fun h b hb => ⟨fun r hr => AdamMlp.noKink_step_var.2 ((h b hb).1 r hr),
      fun t ht => AdamMlp.noKink_step_var.2 ((h b hb).2 t ht)⟩⟩

/-- **The relu batch Adam limit under the no-atom hypothesis** (B1). -/
theorem adam_batch_relu_limit (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hdl : ∀ b < c.B, Lip (c.dl b))
    (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) (hN : NullTop c T) : LimitConcl c T := by
  have hc : RegA c := ⟨hact ▸ lip_relu, hdl, hβ₂, hβ₂', hε⟩
  have hdb : ∃ B, ∀ x, |c.dact x| ≤ B := ⟨1, fun x => hdact ▸ abs_heav_le x⟩
  have hde : ∀ x, (PExpr.step (.var 0) : PExpr 1).eval ![x] = c.dact x := fun x => by
    rw [hdact]
    rfl
  have hk := kinkFree_step_iff.2 hN
  exact ⟨fun t ht b hb => adam_pw_out_limit (e := .step (.var 0)) hc hdb trivial hde hk ht hb,
    fun sel hsel hselB f L hf => adam_pw_net_avg_limit (e := .step (.var 0)) hc hdb trivial hde hk sel hsel hselB hf⟩

/-- **`NullTop` from disjoint supports** (B2). -/
theorem adam_batch_relu_nullTop (R : ReluDisj c) : NullTop c T := by
  have hO := outerPL_star (e := .step (.var 0)) R.regA trivial R.hde T
  have H := R.pair hO.1 hO.2
  exact fun b hb => ⟨fun r hr => null_h1 R H hb hr,
    fun t ht => null_h2 H ht hb (relu_piv_all R H t ht b hb).1⟩

/-- **The relu batch Adam limit under disjoint input supports** (C). -/
theorem adam_batch_relu_limit_disjoint (R : ReluDisj c) : LimitConcl c T :=
  adam_batch_relu_limit R.act R.dact R.dl R.β₂pos R.β₂lt R.εpos (adam_batch_relu_nullTop R)

/-! ### A witness of the hypotheses (one-hot inputs) -/

/-- d = B = 2, x_b = e_b (one-hot), relu, ℓ'_b = ylogistic(y_b) with y = (1, −1), η = 1, β₁ = 9/10, β₂ = 999/1000,
    ε = 10⁻⁸. -/
def reluBatchCfg : Cfg 2 :=
  ⟨2, two_pos, Ops.relu, heav, fun b => ylogistic (if b = 0 then 1 else -1), fun b j => if (j : ℕ) = b then 1 else 0,
    1, 9 / 10, 999 / 1000, 1 / 10 ^ 8⟩

lemma reluDisj_reluBatchCfg : ReluDisj reluBatchCfg where
  act := rfl
  dact := rfl
  dl := fun b _ => lip_ylogistic _
  ne := fun b _ f => ylogistic_ne_zero (by split_ifs <;> norm_num) f
  η := one_ne_zero
  β₁0 := by norm_num [reluBatchCfg]
  β₁lt := by norm_num [reluBatchCfg]
  β₂pos := by norm_num [reluBatchCfg]
  β₂lt := by norm_num [reluBatchCfg]
  εpos := by norm_num [reluBatchCfg]
  x := fun b hb h => by
    have := congrFun h ⟨b, hb⟩
    simp [reluBatchCfg] at this
  disj := fun b hb b' hb' hne j => by
    simp only [reluBatchCfg]
    by_cases h : (j : ℕ) = b
    · simp [h, hne]
    · simp [h]

/-- The witness satisfies the hypotheses of `adam_batch_relu_limit_disjoint`, for every horizon. -/
theorem reluBatchCfg_limit (T : ℕ) : LimitConcl reluBatchCfg T :=
  adam_batch_relu_limit_disjoint reluDisj_reluBatchCfg

end TensorEngine.Programs.AdamBatch
