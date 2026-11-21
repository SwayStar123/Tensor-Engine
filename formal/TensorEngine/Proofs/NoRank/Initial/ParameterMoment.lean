import TensorEngine.Proofs.NoRank.Initial.Encoding

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

variable {M d r k K : ℕ}

/-- Discard the extra external scalar while retaining the original moment indices. -/
def ignoreExtra {u : ℕ} (f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ) :
    (Fin ((r + 1) + k) → ℝ) → (Fin u → ℝ) → ℝ := fun a =>
  f (Fin.append (fun i : Fin r => a (Fin.castAdd k i.castSucc))
    fun j : Fin k => a (Fin.natAdd (r + 1) j))

/-- Replace moment b by a read of a fresh external scalar. -/
def Program.freeMoment (P : Program M d r) (b : ℕ) : Program M d (r + 1) where
  mat := P.mat
  tr := P.tr
  σ := P.σ
  φ := fun j => ignoreExtra (r := r) (k := j) (P.φ j)
  ψ := fun j => if j = b then fun a _ => a (Fin.castAdd j (Fin.last r))
    else ignoreExtra (r := r) (k := j) (P.ψ j)

def Readout.ignoreExtra : Readout r d K → Readout (r + 1) d K
  | .test h => .test (Initial.ignoreExtra (r := r) (k := K + 1) h)
  | .moment i => .moment i

/-- Only moments strictly before j may use TP4 A3(1). -/
def SmoothThrough (P : Program M d r) (K j : ℕ) : Prop :=
  (∀ a < K, Joint (P.input a)) ∧
    ∀ b ≤ K, Joint (P.ψ b) ∨ (b < j ∧ ParameterOnly (P.ψ b))

variable (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

/-- Passing a scalar as a new parameter preserves all joint bounds and continuous scalar-only reads. -/
theorem freeMoment_smooth {b : ℕ} (hP : SmoothThrough P K (b + 1)) :
    SmoothThrough (P.freeMoment b) K b ∧
      ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular := by
  sorry

/-- Earlier scalars ignore the new input, and substituting the realized scalar recovers the entire execution. -/
theorem freeMoment_eval {b : ℕ} (hb : b ≤ K) (h : ParameterOnly (P.ψ b)) {n : ℕ} (hn : 0 < n)
    (q : Draw M d n) (c : Fin r → ℝ) :
    (∀ s : ℝ, ∀ j < b, (P.freeMoment b).momentAt K (Fin.snoc c s) q j = P.momentAt K c q j) ∧
    ∀ o : Readout r d K, (P.freeMoment b).eval o.ignoreExtra (Fin.snoc c (P.momentAt K c q b)) q =
      P.eval o c q := by
  sorry

/-- Substituting the scalar computed by ZMoment preserves the population readouts. -/
theorem freeMoment_limit {b : ℕ} (hb : b ≤ K)
    {F : (Fin (r + b) → ℝ) → ℝ} (hF : ∀ a u, P.ψ b a u = F a) (c : Fin r → ℝ) :
    P.starMoment μ S K c b = F (Fin.append c fun j : Fin b => P.starMoment μ S K c j) ∧
    ∀ o : Readout r d K, (P.freeMoment b).limit μ S o.ignoreExtra
      (Fin.snoc c (P.starMoment μ S K c b)) = P.limit μ S o c := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Q : ∀ n, Ω → Draw M d n)

private theorem momentAt_parameterOnly {b n : ℕ} (hb : b ≤ K) (hn : 0 < n)
    {F : (Fin (r + b) → ℝ) → ℝ} (hF : ∀ a u, P.ψ b a u = F a)
    (c : Fin r → ℝ) (q : Draw M d n) :
    P.momentAt K c q b = F (Fin.append c fun j : Fin b => P.momentAt K c q j) := by
  -- Every row contributes the same scalar, so the positive width cancels.
  change IV.momV (fixed P.ψ c) q.1 (P.rows K c q) b = _
  rw [IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows K c q) b, dif_pos hb]
  simp only [fixed, hF, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')

/-- P67 R2(a) substitutes the continuous scalar after establishing convergence of its predecessors. -/
theorem pathLimits_substitute {b : ℕ} (hb : b ≤ K) (h : ParameterOnly (P.ψ b)) (c₀ : Fin r → ℝ)
    (ho : ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular)
    (hfree : PathLimits (P.freeMoment b) μ S ν Q K (Fin.snoc c₀ (P.starMoment μ S K c₀ b))) :
    PathLimits P μ S ν Q K c₀ := by
  intro o hreg
  obtain ⟨F, hcont, hF⟩ := h
  have hpop := freeMoment_limit P μ S hb hF c₀
  let m₀ := P.starMoment μ S K c₀
  let prior (j : Fin b) : Readout r d K := .moment ⟨j, Nat.lt_succ_of_le (j.isLt.le.trans hb)⟩
  -- Choose one event for all predecessor moments and the requested readout.
  have hprior := fun j : Fin b => hfree (prior j).ignoreExtra (ho (prior j) trivial)
  filter_upwards [ae_all_iff.2 hprior, hfree o.ignoreExtra (ho o hreg)] with ω hprev hout
  intro c hc
  let m (n : ℕ) := P.momentAt K (c n) (Q n ω)
  have heval (n : ℕ) (hn : 0 < n) := freeMoment_eval P hb ⟨F, hcont, hF⟩ hn (Q n ω) (c n)
  -- Predecessors ignore the extra parameter, so it can be fixed at its population value.
  have hm : Tendsto (fun n (j : Fin b) => m n j) atTop (𝓝 (fun j : Fin b => m₀ j)) := by
    apply tendsto_pi_nhds.2
    intro j
    have hj := hprev j (fun n => Fin.snoc (c n) (m₀ b))
      (hc.finSnoc (A := fun _ => ℝ) tendsto_const_nhds)
    rw [hpop.2 (prior j)] at hj
    apply hj.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (heval n hn).1 (m₀ b) j j.isLt
  -- Continuity of F transfers convergence of the entire scalar prefix to moment b.
  have hargs : Tendsto (fun n => Fin.append (c n) (fun j : Fin b => m n j)) atTop
      (𝓝 (Fin.append c₀ (fun j : Fin b => m₀ j))) :=
    (Fin.continuous_append r b).continuousAt.tendsto.comp (hc.prodMk_nhds hm)
  have hbLim : Tendsto (fun n => m n b) atTop (𝓝 (P.starMoment μ S K c₀ b)) := by
    rw [hpop.1]
    apply (hcont.continuousAt.tendsto.comp hargs).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (momentAt_parameterOnly P hb hn hF (c n) (Q n ω)).symm
  -- Substitute the realized scalar on the same readout event.
  have hread := hout (fun n => Fin.snoc (c n) (m n b)) (hc.finSnoc (A := fun _ => ℝ) hbLim)
  rw [hpop.2 o] at hread
  apply hread.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact (heval n hn).2 o

/-- Release the continuous parameter-only moments in instruction order, retaining the same horizon. -/
theorem pathLimits_of_smoothThrough (hQ : GaussianDraws ν μ S Q) (j : ℕ) :
    ∀ {s : ℕ} (A : Program M d s) (c₀ : Fin s → ℝ), SmoothThrough A K j →
      PathLimits A μ S ν Q K c₀ := by
  induction j with
  | zero =>
    intro s A c₀ hA
    apply pathLimits_joint A μ S ν Q hQ c₀ hA.1
    intro b hb
    exact (hA.2 b hb).resolve_right fun h => (Nat.not_lt_zero b) h.1
  | succ j ih =>
    intro s A c₀ hA
    by_cases he : j ≤ K ∧ ParameterOnly (A.ψ j)
    · obtain ⟨hB, ho⟩ := freeMoment_smooth A hA
      exact pathLimits_substitute A μ S ν Q he.1 he.2 c₀ ho
        (ih (A.freeMoment j) (Fin.snoc c₀ (A.starMoment μ S K c₀ j)) hB)
    · apply ih A c₀
      refine ⟨hA.1, fun b hb => ?_⟩
      rcases hA.2 b hb with h | ⟨hlt, h⟩
      · exact Or.inl h
      · have hne : b ≠ j := by
          intro e
          subst b
          exact he ⟨hb, h⟩
        exact Or.inr ⟨by omega, h⟩

end TensorEngine.Programs.NoRank.Initial
