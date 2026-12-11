import TensorEngine.Proofs.RankFree.Reduction
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.ClipMom.Netsor

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- Joint pseudo-Lipschitz bound with the scalar arguments restricted to a cube. -/
def LocalPL {k l : ℕ} (p : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  Measurable f ∧ ∃ ρ > 0, ∃ C ≥ 0, ∀ u v a b, ‖a - θ‖ ≤ ρ → ‖b - θ‖ ≤ ρ →
    |f (u, a) - f (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ ^ p + ‖v‖ ^ p)

variable {M K L : ℕ} (P : Program M K L)

/-- Local PL matrix gates of degree at most p. -/
def Program.gatePL (p : ℕ) : Prop :=
  ∀ k < K, LocalPL p (P.φ k) (fun l => P.star k l)

/-- Local PL moments and locally Lipschitz scalar maps. -/
def Program.scalarPL (p : ℕ) : Prop :=
  ∀ l < L, match P.scalar l with
  | .inl f => LocalPL p f (fun a => P.star (P.stage l) a)
  | .inr f => LocalPL 0 (fun w : Row 0 × Row l => f w.2) (fun a => P.star (P.stage l) a)

/-- G9's uniform exponent; D counts matrix multiplications only. -/
def beta (D p out : ℕ) : ℝ :=
  min 1 (min (1 / ((p : ℝ) + 1) ^ (D / 2 : ℕ))
    (2 / (((out : ℝ) + 1) * ((p : ℝ) + 1) ^ ((D - 1) / 2 : ℕ))))

/-- A stretched-exponential upper tail at a specified exponent. -/
def Stretched (β : ℝ) (a : ℕ → ℝ≥0∞) : Prop :=
  ∃ C > 0, ∃ c > 0, ∀ n ≥ 1, a n ≤ ENNReal.ofReal (C * Real.exp (-c * (n : ℝ) ^ β))

/-- Coordinatewise projection onto the scalar cube. -/
def clamp {l : ℕ} (θ : Row l) (ρ : ℝ) (a : Row l) : Row l :=
  fun j => max (θ j - ρ) (min (θ j + ρ) (a j))

/-- The globally regular program obtained by clamping each scalar read. -/
def Program.clamped (ρ : ℝ) : Program M K L :=
  { P with
    φ := fun k w => P.φ k (w.1, clamp (fun l => P.star k l) ρ w.2)
    scalar := fun l => match P.scalar l with
      | .inl f => .inl fun w => f (w.1, clamp (fun a => P.star (P.stage l) a) ρ w.2)
      | .inr f => .inr fun a => f (clamp (fun j => P.star (P.stage l) j) ρ a) }

/-- Globally joint PL for inputs and moments, with scalar maps treated as row-constant moments. -/
def Program.globalPL (p : ℕ) : Prop :=
  (∀ k < K, ∃ C, Limits.PLn (P.φ k) C p) ∧
    ∀ l < L, match P.scalar l with
    | .inl f => ∃ C, Limits.PLn f C p
    | .inr f => ∃ C, Limits.PLn f C p

lemma local_pl_hcont {k l p : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hν : Measurable.PolyMoments ν) (hf : LocalPL p f θ) : HCont (p + 1) f ν θ := by
  sorry

lemma pl_program_hcont (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p)
    (hcont : ∀ {k l : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l},
      Measurable.PolyMoments ν → LocalPL p f θ → HCont (p + 1) f ν θ) :
    P.gateCont (fun _ => p + 1) ∧ P.scalarCont (fun _ => p + 1) := by
  sorry

lemma clamp_global (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p) :
    ∃ ρ > 0, (P.clamped ρ).globalPL p := by
  sorry

lemma clamp_population (ρ : ℝ) (hρ : 0 < ρ) :
    (∀ k ≤ K, (P.clamped ρ).law k = P.law k) ∧
      ∀ k ≤ K, ∀ l, (P.clamped ρ).star k l = P.star k l := by
  sorry

/-- Interface to Yang's scalar/row recursion for arbitrary scalar scheduling. -/
structure YangOutput (K L : ℕ) where
  row : Row K → Row K
  scalar : Row L
  gate : (a : ℕ) → Row a → ℝ

/-- The Yang population algorithm is built by causal scalar integration with the existing frozen zG. -/
def Program.yangStage : (k : ℕ) → YangOutput k L
  | 0 => ⟨fun _ => Fin.elim0, fun l => P.scalars 0 (fun b f => f (read (Fin.elim0 : Row 0) (P.stage b))) l, fun _ _ => 0⟩
  | k + 1 =>
    let gate := fun a (u : Row a) =>
      if a = k then P.φ a (u, read (yangStage k).scalar (count L P.stage a))
      else (yangStage k).gate a u
    let row := Programs.zG P.mat P.tr 1 gate (k + 1)
      (Programs.thetaStarG P.mat P.tr 1 gate (k + 1) (k + 1))
    ⟨row, fun l => P.scalars (k + 1)
      (fun b f => ∫ z, f (read (row z) (P.stage b)) ∂stdPi (k + 1)) l, gate⟩

/-- The referee's limit identification, using the existing frozen PL law identification. -/
lemma yang_regression_limit (p : ℕ) (hg : P.globalPL p) :
    ∀ k ≤ K, (stdPi k).map (P.yangStage k).row = P.law k ∧
      ∀ l : Fin L, (P.yangStage k).scalar l = P.star k l := by
  sorry

/-- Missing square G9 interface: globally PL, arbitrary transposes, scalar and coordinate readouts. -/
lemma global_pl_g9 (p : ℕ) (hg : P.globalPL p) :
    (∀ l : Fin L, ∀ ε > 0, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ε ≤ |P.emp (P.rows K n W) l - (P.yangStage K).scalar l|}) ∧
    ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) + 1 <
        mom (2 * r) (GenX.colOf (P.rows K n W) k)} := by
  sorry

lemma clamped_exec_agrees {ρ : ℝ} (hρ : 0 < ρ) {n : ℕ} (hn : 0 < n) (W : Draw M n)
    (hs : ∀ l < L, |(P.clamped ρ).emp ((P.clamped ρ).rows K n W) l - P.star K l| ≤ ρ) :
    (P.clamped ρ).rows K n W = P.rows K n W := by
  sorry

lemma unclamp_tails (p : ℕ) {ρ : ℝ} (hρ : 0 < ρ) (Q : Program M K L) (hQ : Q = P.clamped ρ)
    (hagree : ∀ n > 0, ∀ W : Draw M n,
      (∀ l < L, |Q.emp (Q.rows K n W) l - P.star K l| ≤ ρ) → Q.rows K n W = P.rows K n W)
    (hscalar : ∀ l : Fin L, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ρ ≤ |Q.emp (Q.rows K n W) l - P.star K l|})
    (hmom : ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (Q.rows K n W) k)}) :
    ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)} := by
  sorry

lemma moment_yang_to_law (p : ℕ) (hp : P.globalPL p)
    (hy : (stdPi K).map (P.yangStage K).row = P.law K) (k r : ℕ) :
    (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) =
      ∫ u, |eg u k| ^ (2 * r) ∂P.law K := by
  sorry

lemma stretched_moments_fast (p : ℕ)
    (h : ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
       matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)}) :
    P.momBdd .fast Set.univ K := by
  sorry

/-- P449 T2.4, with a common upper PL degree p and the exact G9 stretched exponent at that degree. -/
theorem local_joint_pl_rate (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p) :
    (∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)}) ∧
    P.momBdd .fast Set.univ K ∧ P.zdotSumMom .fast ∧ P.allDegree Rate.FastRate := by
  obtain ⟨ρ, hρ, hg⟩ := clamp_global P p hφ hψ
  let Q := P.clamped ρ
  obtain ⟨hy, hys⟩ := yang_regression_limit Q p hg K le_rfl
  obtain ⟨hμ, hθ⟩ := clamp_population P ρ hρ
  obtain ⟨hs, hm⟩ := global_pl_g9 Q p hg
  have ht := unclamp_tails P p hρ Q rfl
    (fun _ hn W => clamped_exec_agrees P hρ hn W)
    (fun l => by rw [← hθ K le_rfl l, ← hys l]; exact hs l ρ hρ)
    (fun k hk r hr => by
      rw [← hμ K le_rfl, ← moment_yang_to_law Q p hg hy k r]
      exact hm k hk r hr)
  have hb := stretched_moments_fast P p ht
  obtain ⟨hcφ, hcψ⟩ := pl_program_hcont P p hφ hψ (fun hn h => local_pl_hcont hn h)
  have hred := all_degree_reduction P .fast ⟨_, hcφ⟩ ⟨_, hcψ⟩
  exact ⟨ht, hb, hred.2.mp hb, hred.1.mpr hb⟩

end TensorEngine.Programs.RankFree
