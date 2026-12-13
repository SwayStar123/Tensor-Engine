/- Countable tests with summable inverse costs. A four-adic chain pays 2^j at mesh 4⁻ʲ. -/
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Finiteness

open Filter Finset Real
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.DyckTracking

structure Tariff (I : Type) (w : I → ℕ) : Prop where
  pos : ∀ i, 0 < w i
  finite : (∑' i, ((w i : ℝ≥0∞)⁻¹)^6) ≠ ⊤

lemma Tariff.prod {I J : Type} {v : I → ℕ} {w : J → ℕ} (h : Tariff I v) (g : Tariff J w) :
    Tariff (I × J) (fun z => v z.1 * w z.2) := by
  refine ⟨fun z => Nat.mul_pos (h.pos _) (g.pos _), ?_⟩
  have he (a b : ℕ) : ((a * b : ℕ) : ℝ≥0∞)⁻¹ = (a : ℝ≥0∞)⁻¹ * (b : ℝ≥0∞)⁻¹ := by
    rw [Nat.cast_mul, ENNReal.mul_inv (by simp) (by simp)]
  simp only [he, mul_pow]
  rw [ENNReal.tsum_prod (f := fun i j => ((v i : ℝ≥0∞)⁻¹)^6 * ((w j : ℝ≥0∞)⁻¹)^6)]
  simp_rw [ENNReal.tsum_mul_left, ENNReal.tsum_mul_right]
  exact ENNReal.mul_ne_top h.finite g.finite

abbrev Point := ℝ × ℝ
abbrev Digit := Fin 4 × Fin 4
abbrev Node (j : ℕ) := Fin j → Digit
abbrev Edge := Σ j : ℕ, Node (j+1)

def cost (e : Edge) : ℕ := 2^e.1
def mesh (j : ℕ) : ℝ := (1/4 : ℝ)^j
def digit (i : Fin 4) : ℝ := 2 * i.val - 3

def grid : (j : ℕ) → Node j → Point
  | 0, _ => 0
  | j+1, x =>
    let a := grid j (Fin.init x)
    let b := x (Fin.last j)
    (a.1 + digit b.1 * mesh (j+1), a.2 + digit b.2 * mesh (j+1))

def lower (e : Edge) := grid e.1 (Fin.init e.2)
def upper (e : Edge) := grid (e.1+1) e.2

def InBox (x : Point) : Prop := |x.1| ≤ 1 ∧ |x.2| ≤ 1
def Near (x y : Point) (r : ℝ) : Prop := |x.1-y.1| ≤ r ∧ |x.2-y.2| ≤ r

lemma edge_tariff : Tariff Edge cost := by
  refine ⟨fun e => pow_pos (by decide) _, ?_⟩
  unfold cost
  rw [ENNReal.tsum_sigma (fun j (_ : Node (j+1)) => (((2^j : ℕ) : ℝ≥0∞)⁻¹)^6)]
  have he (j : ℕ) :
      ∑' _ : Node (j+1), (((2^j : ℕ) : ℝ≥0∞)⁻¹)^6 = 16 * (16 * ((2 : ℝ≥0∞)⁻¹)^6)^j := by
    rw [tsum_fintype, sum_const, card_univ, nsmul_eq_mul, Fintype.card_fun, Fintype.card_fin,
      show Fintype.card Digit = 16 by decide, Nat.cast_pow, Nat.cast_pow, ENNReal.inv_pow]
    push_cast
    rw [pow_right_comm, mul_pow, pow_succ]
    simp only [mul_assoc, mul_comm]
  simp_rw [he, ENNReal.tsum_mul_left, ENNReal.tsum_geometric]
  refine ENNReal.mul_ne_top (by norm_num) (ENNReal.inv_ne_top.mpr (ne_of_gt (tsub_pos_of_lt ?_)))
  rw [← ENNReal.toReal_lt_toReal (by finiteness) (by finiteness)]
  norm_num

lemma mesh_pos (j : ℕ) : 0 < mesh j := pow_pos (by norm_num) _
lemma mesh_step (j : ℕ) : mesh j = 4 * mesh (j+1) := by
  unfold mesh
  rw [pow_succ]
  ring

private lemma scaled_digit (j : ℕ) (i : Fin 4) : |digit i * mesh (j+1)| ≤ 3 * mesh (j+1) := by
  rw [abs_mul, abs_of_pos (mesh_pos _)]
  exact mul_le_mul_of_nonneg_right (by fin_cases i <;> norm_num [digit]) (mesh_pos _).le

lemma grid_inside (j : ℕ) (x : Node j) : InBox (grid j x) := by
  suffices H : |(grid j x).1| ≤ 1 - mesh j ∧ |(grid j x).2| ≤ 1 - mesh j from
    ⟨H.1.trans (sub_le_self _ (mesh_pos _).le), H.2.trans (sub_le_self _ (mesh_pos _).le)⟩
  induction j with
  | zero => simp [grid, mesh]
  | succ j ih =>
    obtain ⟨h₁,h₂⟩ := ih (Fin.init x)
    rw [grid]
    constructor
    · exact (abs_add_le _ _).trans ((add_le_add h₁ (scaled_digit j _)).trans (by linarith [mesh_step j]))
    · exact (abs_add_le _ _).trans ((add_le_add h₂ (scaled_digit j _)).trans (by linarith [mesh_step j]))

lemma edge_near (e : Edge) : Near (upper e) (lower e) (mesh e.1) := by
  have H (i : Fin 4) := (scaled_digit e.1 i).trans (show 3 * mesh (e.1+1) ≤ mesh e.1 by
    linarith [mesh_step e.1,mesh_pos (e.1+1)])
  simp only [Near, upper, grid, lower, add_sub_cancel_left]
  exact ⟨H _,H _⟩

private lemma choose_digit (j : ℕ) (x : ℝ) (hx : |x| ≤ mesh j) :
    ∃ i : Fin 4, |x - digit i * mesh (j+1)| ≤ mesh (j+1) := by
  rw [mesh_step, abs_le] at hx
  by_cases h : x ≤ -2 * mesh (j+1)
  · refine ⟨0, ?_⟩
    norm_num [digit,abs_le]
    constructor <;> linarith
  by_cases h' : x ≤ 0
  · refine ⟨1, ?_⟩
    norm_num [digit,abs_le]
    constructor <;> linarith
  by_cases h'' : x ≤ 2 * mesh (j+1)
  · refine ⟨2, ?_⟩
    norm_num [digit,abs_le]
    constructor <;> linarith
  · refine ⟨3, ?_⟩
    norm_num [digit,abs_le]
    constructor <;> linarith

lemma grid_cover {x : Point} (hx : InBox x) (j : ℕ) : ∃ v, Near x (grid j v) (mesh j) := by
  induction j with
  | zero => exact ⟨Fin.elim0,by simpa [InBox,Near,grid,mesh] using hx⟩
  | succ j ih =>
    obtain ⟨v,hv⟩ := ih
    obtain ⟨a,ha⟩ := choose_digit j _ hv.1
    obtain ⟨b,hb⟩ := choose_digit j _ hv.2
    refine ⟨Fin.snoc (α := fun _ => Digit) v (a,b), ?_⟩
    simp only [Near,grid,Fin.init_snoc,Fin.snoc_last,← sub_sub]
    exact ⟨ha,hb⟩

lemma chain_bound {F : Point → ℝ} {B : ℝ} (hb : 0 ≤ B)
    (hc : ∀ e : Edge, |F (upper e) - F (lower e)| ≤ B * mesh e.1 * (cost e : ℝ))
    (hl : ∃ L : ℝ, ∀ x y, InBox x → InBox y → ∀ r, Near x y r → |F x - F y| ≤ L*r)
    {x} (hx : InBox x) : |F x - F 0| ≤ 2*B := by
  have H (j : ℕ) (u : Node j) :
      |F (grid j u) - F 0| ≤ 2 * B * (1 - (1/2 : ℝ)^j) := by
    induction j with
    | zero => simp [grid]
    | succ j ih =>
      refine (abs_sub_le _ (F (grid j (Fin.init u))) _).trans
        ((add_le_add (hc ⟨j,u⟩) (ih (Fin.init u))).trans_eq ?_)
      simp only [mesh, cost, Nat.cast_pow, Nat.cast_ofNat]
      rw [mul_assoc B, ← mul_pow, show (1/4:ℝ)*2 = 1/2 by norm_num, pow_succ]
      ring
  obtain ⟨L,hL⟩ := hl
  have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1/4) (by norm_num)).const_mul L
  have he := ht.add (tendsto_const_nhds (x := 2*B))
  rw [mul_zero,zero_add] at he
  refine le_of_tendsto_of_tendsto tendsto_const_nhds he (Eventually.of_forall fun j => ?_)
  obtain ⟨u,hu⟩ := grid_cover hx j
  exact (abs_sub_le _ _ _).trans (add_le_add (hL _ _ hx (grid_inside j u) _ hu)
    ((H j u).trans (mul_le_of_le_one_right (by positivity) (sub_le_self _ (by positivity)))))

end TensorEngine.DyckTracking
