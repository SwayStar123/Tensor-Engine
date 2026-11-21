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

private theorem ignoreExtra_reindex {u : ℕ} (f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ) :
    ∃ e : Fin (r + k) → Fin ((r + 1) + k), ∀ a, ignoreExtra (r := r) (k := k) f a = f (a ∘ e) := by
  -- The old parameters precede the fresh scalar, and the moments follow it.
  refine ⟨Fin.append (fun i : Fin r => Fin.castAdd k i.castSucc) (Fin.natAdd (r + 1)), ?_⟩
  intro a
  unfold ignoreExtra
  apply congrArg f
  funext i
  induction i using Fin.addCases with
  | left i => simp only [Function.comp_apply, Fin.append_left]
  | right j => simp only [Function.comp_apply, Fin.append_right]

private theorem joint_ignoreExtra {u : ℕ} {f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ}
    (hf : Joint f) : Joint (ignoreExtra (r := r) (k := k) f) := by
  obtain ⟨L, p, hpl⟩ := hf
  obtain ⟨e, he⟩ := ignoreExtra_reindex (r := r) (k := k) f
  -- Extend the scalar index map to the stacked argument by copying every row coordinate.
  let idx : Fin ((r + k) + u) → Fin (((r + 1) + k) + u) :=
    Fin.append (fun i => Fin.castAdd u (e i)) (Fin.natAdd ((r + 1) + k))
  have hc : GenX.Plx (fun x => stacked f (fun i => x (idx i))) :=
    LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0) (F := fun i _ x => x (idx i)) fun i => GenX.plx_coord (idx i)
  simpa only [Joint, stacked, he, Function.comp_def, idx, Fin.append_left, Fin.append_right] using hc.pl

/-- Passing a scalar as a new parameter preserves all joint bounds and continuous scalar-only reads. -/
theorem freeMoment_smooth {b : ℕ} (hP : SmoothThrough P K (b + 1)) :
    SmoothThrough (P.freeMoment b) K b ∧
      ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro j hj
    -- A matrix-free slot uses the constant zero kernel on both sides.
    have h := joint_ignoreExtra (r := r) (k := j) (hP.1 j hj)
    cases hm : P.mat j <;> simpa only [Program.input, Program.freeMoment, hm, ignoreExtra] using h
  · intro j hj
    by_cases heq : j = b
    · subst j
      left
      -- At the freed slot the kernel reads the last external scalar of the stacked argument.
      simp only [Program.freeMoment, if_pos (rfl : b = b)]
      exact ⟨1, 0, pseudoLipschitz_coord (Fin.castAdd (d + b) (Fin.castAdd b (Fin.last r)))⟩
    · simp only [Program.freeMoment, if_neg heq]
      rcases hP.2 j hj with h | ⟨hlt, F, hF, hψ⟩
      · exact Or.inl (joint_ignoreExtra (r := r) (k := j) h)
      · obtain ⟨e, he⟩ := ignoreExtra_reindex (r := r) (k := j) (P.ψ j)
        -- A scalar-only moment factors through the continuous scalar projection.
        refine Or.inr ⟨by omega, fun a => F (a ∘ e), hF.comp (Pi.continuous_precomp e), ?_⟩
        intro a v
        rw [he a]
        exact hψ (a ∘ e) v
  · intro o ho
    cases o with
    | test f => exact joint_ignoreExtra (r := r) (k := K + 1) ho
    | moment i => exact ho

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

/-- P67 R2(a) substitutes the continuous scalar after establishing convergence of its predecessors. -/
theorem pathLimits_substitute {b : ℕ} (hb : b ≤ K) (h : ParameterOnly (P.ψ b)) (c₀ : Fin r → ℝ)
    (ho : ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular)
    (hfree : PathLimits (P.freeMoment b) μ S ν Q K (Fin.snoc c₀ (P.starMoment μ S K c₀ b))) :
    PathLimits P μ S ν Q K c₀ := by
  sorry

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
