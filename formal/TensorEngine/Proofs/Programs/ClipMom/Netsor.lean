/- Square NETSOR⊤+ moment bounds via the interleaved Outer program and its odd columns. -/
import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.Programs.Outer.MomBdd

open Filter Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

private lemma jointPL_of_coordinate_reads {E : Type*} [SeminormedAddCommGroup E]
    {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : GenX.JointPL f) (a : ℕ)
    (m v : Fin a → E →+ ℝ) (hm : ∀ x c, ‖m c x‖ ≤ ‖x‖) (hv : ∀ x c, ‖v c x‖ ≤ ‖x‖) :
    ∃ (L : ℝ) (p : ℕ), Limits.PLn (fun x : E => f a (fun c => m c x) (fun c => v c x)) L p := by
  -- Stack the scalar and vector reads in the coordinate order used by JointPL.
  let A : E →+ (Fin (a + a) → ℝ) := AddMonoidHom.pi (Fin.append m v)
  have hleft (x : E) (c : Fin a) : A x (Fin.castAdd a c) = m c x :=
    congrArg (fun g : E →+ ℝ => g x) (Fin.append_left m v c)
  have hright (x : E) (c : Fin a) : A x (Fin.natAdd a c) = v c x :=
    congrArg (fun g : E →+ ℝ => g x) (Fin.append_right m v c)
  -- Coordinate bounds give the same bound for the sup norm, including the empty prefix.
  have hA (x : E) : ‖A x‖ ≤ ‖x‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => ?_
    refine Fin.addCases (fun c => ?_) (fun c => ?_) i
    · rw [hleft]
      exact hm x c
    · rw [hright]
      exact hv x c
  obtain ⟨L, p, h⟩ := hf a
  change Limits.PLn (fun z : Fin (a + a) → ℝ =>
    f a (fun c => z (Fin.castAdd a c)) (fun c => z (Fin.natAdd a c))) L p at h
  exact ⟨|L|, p, by simpa only [hleft, hright] using h.comp_hom A hA⟩

/-- The moment and input kernels of the interleaved program read projections of the joint arguments. -/
theorem Outer.kernPL_kernM (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) :
    Outer.KernPL Outer.ordM (Outer.kernM φ ψ) := by
  intro b
  let Row := Fin (b + b) → ℝ
  let Q := Row × (Fin (Outer.ordM b) → Row)
  -- Register 2*c is in the second half of the row, and G-var 2*c+1 is in the first.
  let regIdx (c : Fin (b / 2)) : Fin (b + b) := ⟨b + 2 * (c : ℕ), by omega⟩
  let vecIdx (c : Fin (b / 2)) : Fin (b + b) := ⟨2 * (c : ℕ) + 1, by omega⟩
  have hreg (u : Row) (c : Fin (b / 2)) : Outer.rd u (b + 2 * c) = u (regIdx c) :=
    Outer.rd_of_lt u (regIdx c).isLt
  have hvec (u : Row) (c : Fin (b / 2)) : Outer.rd u (2 * c + 1) = u (vecIdx c) :=
    Outer.rd_of_lt u (vecIdx c).isLt
  let coord (i : Fin (b + b)) := Pi.evalAddMonoidHom (fun _ : Fin (b + b) => ℝ) i
  let outer (i : Fin (b + b)) : Q →+ ℝ := (coord i).comp (AddMonoidHom.fst Row _)
  -- Evaluating the composite reads coordinate i of the outer row.
  have houter_apply (q : Q) (i : Fin (b + b)) : outer i q = q.1 i := rfl
  have houter (q : Q) (i : Fin (b + b)) : ‖outer i q‖ ≤ ‖q‖ :=
    (norm_le_pi_norm q.1 i).trans (norm_fst_le q)
  by_cases h : 0 < Outer.ordM b
  · -- A moment reads its vector coordinates from summed row zero.
    let first : Fin (Outer.ordM b) := ⟨0, h⟩
    let summed : Q →+ Row :=
      (Pi.evalAddMonoidHom (fun _ : Fin (Outer.ordM b) => Row) first).comp (AddMonoidHom.snd Row _)
    -- The summed-row composite first selects row zero and then its coordinate i.
    have hsummed_apply (q : Q) (i : Fin (b + b)) :
        ((coord i).comp summed) q = q.2 first i := rfl
    have hsummed (q : Q) (c : Fin (b / 2)) : ‖((coord (vecIdx c)).comp summed) q‖ ≤ ‖q‖ :=
      (norm_le_pi_norm (q.2 first) (vecIdx c)).trans ((norm_le_pi_norm q.2 first).trans (norm_snd_le q))
    simpa only [Outer.kernM, dite_eq_left h, hreg, hvec, houter_apply, hsummed_apply, first] using
      jointPL_of_coordinate_reads hψ (b / 2) (fun c => outer (regIdx c))
        (fun c => (coord (vecIdx c)).comp summed) (fun q c => houter q (regIdx c)) hsummed
  · -- An input reads both halves from the outer row.
    simpa only [Outer.kernM, dite_eq_right h, hreg, hvec, houter_apply] using
      jointPL_of_coordinate_reads hφ (b / 2) (fun c => outer (regIdx c)) (fun c => outer (vecIdx c))
        (fun q c => houter q (regIdx c)) (fun q c => houter q (vecIdx c))

/-- The clipped moment tables (`profile_moment_tables`) supply `MomBdd` without a rank hypothesis for TP3 [A:215-227]. -/
theorem NoRank.netsor_moment_mom_bdd_jointPL (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    NoRank.MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have hB := Outer.momBdd_xO (mat := Outer.matM mat) (tr := Outer.trM tr) (σ := Outer.sigM σ)
    (Outer.kernPL_kernM φ ψ hφ hψ).unif (2 * K)
  intro q
  refine Tight.mono (Eventually.of_forall fun n Ws => div_le_div_of_nonneg_right
    (sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) ?_ q) (Nat.cast_nonneg n)) (hB q)
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
  intro b
  let odd : Fin (2 * K) := ⟨2 * (b : ℕ) + 1, by omega⟩
  let row : Fin (2 * K) → ℝ := GenX.gvarsT (Outer.matM mat) (Outer.trM tr)
    (Outer.xO Outer.ordM (Outer.kernM φ ψ) (Outer.sigM σ)) n (2 * K) Ws i
  -- Both programs use the same draw, so column b is exactly the odd entry of the embedded row.
  have hcol : row odd = GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i b :=
    Outer.gvarsT_embed mat tr σ φ ψ Ws (b : ℕ) odd.isLt b.isLt i
  calc
    _ = ‖row odd‖ := congrArg (fun x : ℝ => ‖x‖) hcol.symm
    _ ≤ ‖row‖ := norm_le_pi_norm row odd

#print axioms NoRank.netsor_moment_mom_bdd_jointPL

end TensorEngine.Programs
