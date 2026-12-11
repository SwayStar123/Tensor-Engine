import TensorEngine.Proofs.RankFree.LocalPL

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Operator-norm event for the common normalized matrix draw. -/
def opEvent (M n : ℕ) : Set (Draw M n) :=
  {W | ∀ m : Fin M, Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 3}

/-- Euclidean norm of the finite array, as distinct from the row sup norm. -/
def euclid {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ := √(∑ i, (v i) ^ 2)

/-- All gates are jointly Lipschitz on a common parameter cube. -/
def Program.lipCube (ρ C : ℝ) : Prop :=
  ∀ k < K, ∀ u v (a b : Row (count L P.stage k)), ‖a - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ → ‖b - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
    |P.φ k (u, a) - P.φ k (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖)

/-- A moment-free execution with externally supplied deterministic scalars. -/
abbrev Program.fixedRows (a : Row L) (k n : ℕ) (W : Draw M n) :=
  GenX.gvarsT P.mat P.tr (P.atParams a) n k W

lemma lip_common_cube (h : P.gatePL 0) : ∃ ρ > 0, ∃ C > 0, P.lipCube ρ C := by
  sorry

lemma lip_hcont (hφ : P.gatePL 0) (hψ : ∃ p, P.scalarCont p)
    (hcont : ∀ {k l : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l},
      Measurable.PolyMoments ν → LocalPL 0 f θ → HCont 1 f ν θ) :
    P.gateCont (fun _ => 1) := by
  sorry

lemma fixed_lipschitz_on_op {ρ C : ℝ} (hρ : 0 < ρ) (hC : 0 < C) (h : P.lipCube ρ C) :
    ∃ B > 0, ∀ n > 0, ∀ k ≤ K, ∀ a b : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ → ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n, ∀ t < k,
        euclid (GenX.colOf (P.fixedRows a k n W) t) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows a k n V) t) ≤
          B * euclid (W - V) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows b k n W) t) ≤
          B * √(n : ℝ) * ‖a - b‖ := by
  sorry

lemma fixed_concentration {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (h : ∀ n > 0, ∀ k < K, ∀ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n,
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
          GenX.colOf (P.fixedRows a (k + 1) n V) k) ≤ B * euclid (W - V)) :
    ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))) := by
  sorry

lemma uniform_cube_moments {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (hsingle : ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))))
    (hδ : ∀ n > 0, ∀ k < K, ∀ a b : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ → ∀ W ∈ opEvent M n,
      euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
        GenX.colOf (P.fixedRows b (k + 1) n W) k) ≤ B * √(n : ℝ) * ‖a - b‖) :
    ∀ k < K, ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} := by
  sorry

lemma substitute_empirical_scalars {ρ : ℝ} (hρ : 0 < ρ) {k : ℕ} (hk : k < K)
    (hs : P.scalarCv Rate.FastRate k)
    (huni : ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)}) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k) := by
  sorry

/-- P449 T2.5, with scalar maps continuous at the population tuple and no PL hypothesis on moments. -/
theorem local_joint_lip_rate (hφ : P.gatePL 0) (hψ : ∃ p, P.scalarCont p) :
    P.momBdd .fast Set.univ K ∧ P.zdotSumMom .fast ∧ P.allDegree Rate.FastRate := by
  have hc := lip_hcont P hφ hψ (fun hν h => local_pl_hcont hν h)
  have hm := all_degree_program_mixed P ⟨_, hc⟩ hψ (fun hq h => all_degree_admissible hq h)
  obtain ⟨ρ, hρ, C, hC, hLip⟩ := lip_common_cube P hφ
  obtain ⟨B, hB, hdet⟩ := fixed_lipschitz_on_op P hρ hC hLip
  have hsingle := fixed_concentration P hρ hB (fun n hn k hk a ha W hW V hV =>
    let h := hdet n hn (k + 1) hk a a ha ha W hW V hV k (Nat.lt_succ_self k)
    ⟨h.1, h.2.1⟩)
  have hunif := uniform_cube_moments P hρ hB hsingle (fun n hn k hk a b ha hb W hW =>
    (hdet n hn (k + 1) hk a b ha hb W hW W hW k (Nat.lt_succ_self k)).2.2)
  have hb := (transfer_prefix P .fast Set.univ hm fun k hk hp _ _ =>
    add_col_moments P .fast Set.univ k hp.2.2 fun _ =>
      substitute_empirical_scalars P hρ hk hp.2.1 (hunif k hk)).2.2
  have hred := all_degree_reduction P .fast ⟨_, hc⟩ hψ
  exact ⟨hb, hred.2.mp hb, hred.1.mpr hb⟩

end TensorEngine.Programs.RankFree
