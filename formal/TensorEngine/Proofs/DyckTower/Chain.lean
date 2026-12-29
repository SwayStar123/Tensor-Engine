import TensorEngine.Proofs.DyckRegion.PathSum
import TensorEngine.Proofs.DyckTower.Innovation
import TensorEngine.Proofs.DyckTower.Path

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate

/-- Interior Dyck forest. A node adds one matched pair around inner, after earlier. -/
inductive Forest (C : Type)
  | leaf
  | node (a : C) (inner earlier : Forest C)

variable {C : Type} {M k r : ℕ}

def forest {U : Usage C M 0} {k r : ℕ} : Derivation U k r → Forest C
  | .leaf _ => .leaf
  | .node (s := s) _ _ l p => .node (U.skeleton.inputClass s) (forest l) (forest p)

variable {U : Usage C M 0} (n : PosProfile C)

lemma swapClass {i j : ℕ} (ho : U.Opp i j) : U.skeleton.inputClass i = U.skeleton.outputClass j := by
  obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ho.2
  cases h₁ : U.skeleton.tr i <;> cases h₂ : U.skeleton.tr j <;> simp_all [inputClass_eq,outputClass_eq]

/-- Pivot (innovation variance, not an uncentred second moment): the matched return's squared transport plus the
inner pivot, times the rest's. -/
def power {k r : ℕ} : Derivation U k r → ℝ
  | .leaf _ => 1
  | .node (s := s) _ _ l p => ((U.edgeRatio s n * l.weight U n)^2 + power l) * power p

/-- Only proper closed subtrees are bounded, not individual aspect ratios. -/
def bounded (R : ℝ) {k r : ℕ} : Derivation U k r → Prop
  | .leaf _ => True
  | .node (s := s) _ _ l p => U.edgeRatio s n * l.weight U n ≤ R ∧ bounded R l ∧ bounded R p

lemma weightPos (D : Derivation U k r) : 0 < D.weight U n := by
  apply List.prod_pos
  intro x hx
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp hx
  exact sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (n.2 _)) (Nat.cast_pos.mpr (n.2 _)))

lemma onePower (D : Derivation U k r) : 1 ≤ power n D := by
  induction D with
  | leaf => exact le_rfl
  | node _ _ _ _ hl hp =>
    rw [power]
    exact one_le_mul_of_one_le_of_one_le (hl.trans (le_add_of_nonneg_left (sq_nonneg _))) hp

namespace Forest

/-- Each use has one innovation. Openings start a new normalized block, returns project along its input. -/
def draws : Forest C → C → Trial
  | .leaf, o => draw false (n.1 o)
  | .node a l p, o => (draws p o).pair ((draws l a).pair (draw false (n.1 o)))

/-- Scale-free return: opening x gives √⟨x,x⟩ f, interior ends at √⟨x,x⟩ y. -/
def close {m N : ℕ} (x : Row N) (f y : Row m) (w : Row N) : Row N :=
  (√((m:ℝ)/N) * ip f y) • x + √(ip x x * ip y y) • perp x w

/-- Scale-free execution of the linear chain: opening and final rows, per unit input RMS. -/
def run : (F : Forest C) → (o : C) → (F.draws n o).Ω → Row (n.1 o) × Row (n.1 o)
  | .leaf, _, e => (e,e)
  | .node a l p, o, e =>
    let x := run p o e.1
    let y := run l a e.2.1
    (x.1, close x.2 y.1 y.2 e.2.2)

lemma runMeas (F : Forest C) (o : C) : Measurable (F.run n o) := by
  induction F generalizing o with
  | leaf =>
    change Measurable (fun x : Row (n.1 o) => (x,x))
    exact measurable_id.prodMk measurable_id
  | node a l p hl hp =>
    rw [show run n (node a l p) o = fun e =>
      ((run n p o e.1).1, close (run n p o e.1).2 (run n l a e.2.1).1 (run n l a e.2.1).2 e.2.2) by
        funext e
        rw [run]]
    let W := (p.draws n o).Ω × (l.draws n a).Ω × Row (n.1 o)
    have hx : Measurable (fun e : W => run n p o e.1) := (hp o).comp measurable_fst
    have hy : Measurable (fun e : W => run n l a e.2.1) := (hl a).comp (measurable_fst.comp measurable_snd)
    exact hx.fst.prodMk (((measurable_ip hy.fst hy.snd).const_mul _).smul hx.snd |>.add
      ((((measurable_ip hx.snd hx.snd).mul (measurable_ip hy.snd hy.snd)).sqrt).smul
        ((measurable_snd.comp measurable_snd).sub
          (((measurable_ip hx.snd (measurable_snd.comp measurable_snd)).div
            (measurable_ip hx.snd hx.snd)).smul hx.snd))))

end Forest

end TensorEngine.BorelFeedback.VarDim.Tower
