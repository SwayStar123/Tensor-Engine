import TensorEngine.Proofs.VardimPL.Defs

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} {k T p : ℕ} {L r : ℝ}

/-- The projection acts only on the scalar reads, coordinatewise about their limiting values. -/
def projectMoment (a r x : ℝ) : ℝ := a + Limits.clip r (x - a)

theorem projectMoment_of_mem {a x : ℝ} (hx : |x - a| ≤ r) : projectMoment a r x = x := by
  rw [projectMoment, Limits.clip_of_abs_le hx]
  ring

/-- The closed scalar box restricts the PL estimate uniformly over every history row. -/
structure JointPLOnMomentBox (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (α : ℕ → ℝ)
    (r L : ℝ) (p : ℕ) : Prop where
  measurable : Measurable (Function.uncurry f)
  bound : ∀ μ μ' u u', (∀ b : Fin k, |μ b - α b| ≤ r) → (∀ b : Fin k, |μ' b - α b| ≤ r) →
    |f μ u - f μ' u'| ≤ L * (1 + ‖Fin.append μ u‖ + ‖Fin.append μ' u'‖) ^ p *
      ‖Fin.append μ u - Fin.append μ' u'‖

/-- Local feedback uses a common positive radius over the finite instruction horizon. -/
structure LocalFeedbackPLProgram (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r L : ℝ) (p : ℕ) : Prop where
  radius_pos : 0 < r
  L_nonneg : 0 ≤ L
  input : ∀ k < T, JointPLOnMomentBox (fun μ u => S.σ k * S.φ k μ u) α r L p
  moment : ∀ b < T, JointPLOnMomentBox (S.ψ b) α r L p

/-- Both kinds of instruction see the same projected scalar prefix on the original weights. -/
def Spec.projectMoments (S : Spec C) (α : ℕ → ℝ) (r : ℝ) : Spec C :=
  { S with
    φ := fun k μ => S.φ k (fun b => projectMoment (α b) r (μ b))
    ψ := fun k μ => S.ψ k (fun b => projectMoment (α b) r (μ b)) }

/-- The extended joint PL constant, bounded using the finite prefix of the box centre. -/
def projectedPLConst (α : ℕ → ℝ) (T : ℕ) (r L : ℝ) (p : ℕ) : ℝ :=
  L * (1 + 2 * (‖fun b : Fin T => α b‖ + r)) ^ p

theorem JointPLOnMomentBox.project {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {α : ℕ → ℝ}
    (hf : JointPLOnMomentBox f α r L p) (hr : 0 ≤ r) (hL : 0 ≤ L) (hk : k ≤ T) :
    Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      f (fun b => projectMoment (α b) r (v (Fin.castAdd k b))) (fun j => v (Fin.natAdd k j)))
      (projectedPLConst α T r L p) p := by
  intro v v'
  let μ (w : Fin (k + k) → ℝ) (b : Fin k) := projectMoment (α b) r (w (Fin.castAdd k b))
  let u (w : Fin (k + k) → ℝ) (j : Fin k) := w (Fin.natAdd k j)
  let packed (w : Fin (k + k) → ℝ) := Fin.append (μ w) (u w)
  let A := ‖fun j : Fin T => α j‖ + r
  have hA : 0 ≤ A := add_nonneg (norm_nonneg _) hr
  -- Translation back from the centred clip puts every scalar read in the box.
  have hbox (w : Fin (k + k) → ℝ) (b : Fin k) : |μ w b - α b| ≤ r := by
    simpa only [μ, projectMoment, add_sub_cancel_left] using
      Limits.abs_clip_le hr (w (Fin.castAdd k b) - α b)
  -- Every projected scalar is bounded by A, including on prefixes shorter than T.
  have hnorm (w : Fin (k + k) → ℝ) : ‖packed w‖ ≤ A + ‖w‖ := by
    have hμ : ‖μ w‖ ≤ A := by
      refine (pi_norm_le_iff_of_nonneg hA).2 fun b => ?_
      have hα : |α b| ≤ ‖fun j : Fin T => α j‖ :=
        norm_le_pi_norm (fun j : Fin T => α j) (Fin.castLE hk b)
      change |α b + Limits.clip r (w (Fin.castAdd k b) - α b)| ≤ A
      exact (abs_add_le _ _).trans (add_le_add hα (Limits.abs_clip_le hr _))
    exact (Programs.norm_append_le (μ w) (u w)).trans
      (add_le_add hμ (pi_norm_comp_le w (Fin.natAdd k : Fin k → Fin (k + k))))
  -- Clipping contracts each scalar difference and preserves every history coordinate.
  have hgap : ‖packed v - packed v'‖ ≤ ‖v - v'‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
    refine Fin.addCases (fun b => ?_) (fun j => ?_) i
    · simp only [Pi.sub_apply, packed, Fin.append_left, μ, projectMoment, Real.norm_eq_abs,
        add_sub_add_left_eq_sub]
      have hc := Limits.clip_lipschitz r (v (Fin.castAdd k b) - α b) (v' (Fin.castAdd k b) - α b)
      rw [sub_sub_sub_cancel_right] at hc
      exact hc.trans (norm_le_pi_norm (v - v') (Fin.castAdd k b))
    · simpa only [Pi.sub_apply, packed, Fin.append_right, u] using
        norm_le_pi_norm (v - v') (Fin.natAdd k j)
  -- Factor the cost of both projected prefixes out of the polynomial weight.
  have hw : 1 + ‖packed v‖ + ‖packed v'‖ ≤ (1 + 2 * A) * (1 + ‖v‖ + ‖v'‖) := by
    nlinarith only [hnorm v, hnorm v', mul_nonneg hA (add_nonneg (norm_nonneg v) (norm_nonneg v'))]
  calc
    |f (μ v) (u v) - f (μ v') (u v')| ≤
        L * (1 + ‖packed v‖ + ‖packed v'‖) ^ p * ‖packed v - packed v'‖ :=
      hf.bound (μ v) (μ v') (u v) (u v') (hbox v) (hbox v')
    _ ≤ L * ((1 + 2 * A) * (1 + ‖v‖ + ‖v'‖)) ^ p * ‖v - v'‖ :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) hL)
        hgap (norm_nonneg _) (by positivity)
    _ = projectedPLConst α T r L p * (1 + ‖v‖ + ‖v'‖) ^ p * ‖v - v'‖ := by
      simp only [projectedPLConst, A, mul_pow, mul_assoc]

theorem LocalFeedbackPLProgram.project {S : Spec C} {α : ℕ → ℝ} (P : LocalFeedbackPLProgram S T α r L p) :
    FeedbackPLProgram (S.projectMoments α r) T (projectedPLConst α T r L p) p := by
  refine ⟨?_, fun k hk => (P.input k hk).project P.radius_pos.le P.L_nonneg hk.le,
    fun b hb => (P.moment b hb).project P.radius_pos.le P.L_nonneg hb.le⟩
  unfold projectedPLConst
  have hr := P.radius_pos
  have hL := P.L_nonneg
  positivity

end TensorEngine.VardimReal
