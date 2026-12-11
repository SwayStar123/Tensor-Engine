-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.Programs.General.X.MDefs

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Embed GenX's one-moment-per-prefix schedule, absorbing each gate's weight scale. -/
def Program.ofGenX {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → Row k → Row k → ℝ) : Program M K (K + 1) where
  mat := mat
  tr := tr
  stage := id
  ordered := monotone_id
  terminal := fun _ h => Nat.le_of_lt_succ h
  φ := fun k (u, θ) => σ k * φ k (read θ k) u
  scalar := fun l => .inl fun (u, θ) => ψ l θ u

lemma count_genX {K k : ℕ} (hk : k ≤ K) : count (K + 1) id k = k + 1 := by
  unfold count
  have he : ((Finset.range (K + 1)).filter fun l => id l ≤ k) = Finset.range (k + 1) := by
    ext l
    simp only [Finset.mem_filter, Finset.mem_range, id_eq]
    omega
  rw [he, Finset.card_range]

lemma ofGenX_emp {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k ≤ K) (G : Fin n → Row k) (l : ℕ) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).emp G l = GenX.momF ψ G l := by
  let P := Program.ofGenX (K := K) mat tr σ φ ψ
  change P.emp G l = _
  have hc : count (K + 1) P.stage k = k + 1 := count_genX hk
  induction l using Nat.strong_induction_on with
  | h l ih =>
    rw [Program.emp, Program.scalars, GenX.momF, hc]
    by_cases hl : l ≤ k
    · rw [ite_eq_left (Nat.lt_succ_of_le hl), dite_eq_left hl]
      change avg (fun i => ψ l (fun a : Fin l => P.emp G a) (read (G i) l)) =
        avg (fun i => ψ l (fun a : Fin l => GenX.momF ψ G a) (fun a => G i (Fin.castLE hl a)))
      have ha : (fun a : Fin l => P.emp G a) = (fun a : Fin l => GenX.momF ψ G a) :=
        funext fun a => ih a a.isLt
      have hr (i : Fin n) : read (G i) l = fun a => G i (Fin.castLE hl a) := by
        funext a
        simp only [read, eg, dite_eq_left (a.isLt.trans_le hl)]
        rfl
      simp only [ha, hr]
    · rw [ite_eq_right (fun h => hl (Nat.le_of_lt_succ h)), dite_eq_right hl]

lemma ofGenX_input {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k < K) (G : Fin n → Row k) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).input k G = GenX.xM σ φ ψ k G := by
  let P := Program.ofGenX (K := K) mat tr σ φ ψ
  change P.input k G = GenX.xM σ φ ψ k G
  funext i
  rw [Program.input, ite_eq_left hk, GenX.xM]
  change σ k * φ k (read (fun l : Fin (count (K + 1) P.stage k) => P.emp G l) k) (G i) = _
  have hc : count (K + 1) P.stage k = k + 1 := count_genX hk.le
  have ha : read (fun l : Fin (count (K + 1) P.stage k) => P.emp G l) k =
      fun l : Fin k => GenX.momF ψ G l := by
    funext l
    have hl : (l : ℕ) < count (K + 1) P.stage k := by omega
    simpa only [read, eg, dite_eq_left hl] using ofGenX_emp mat tr σ φ ψ hk.le G l
  rw [ha]

/-- The interleaved model executes the same finite GenX program on the very same draw. -/
lemma ofGenX_rows {M K n k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → Row k → Row k → ℝ) (hk : k ≤ K) (W : Draw M n) :
    (Program.ofGenX (K := K) mat tr σ φ ψ).rows k n W =
      GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k W := by
  let P := Program.ofGenX (K := K) mat tr σ φ ψ
  change P.rows k n W = _
  induction k with
  | zero => rfl
  | succ k ih =>
    have ht : k < K := hk
    have hrow := ih ht.le
    let G := GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k W
    have hinput : GenX.xin P.input G k = GenX.xin (GenX.xM σ φ ψ) G k := by
      simp only [GenX.xin, dite_eq_left le_rfl]
      exact ofGenX_input mat tr σ φ ψ ht _
    change GenX.gvarsT mat tr P.input n (k + 1) W = _
    change GenX.gvarsT mat tr P.input n k W = _ at hrow
    dsimp only [G] at hinput
    simp only [GenX.gvarsT, hrow, hinput]

end TensorEngine.Programs.RankFree
