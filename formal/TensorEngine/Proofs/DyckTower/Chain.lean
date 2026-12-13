import TensorEngine.Proofs.BorelFeedback.VarDim.Refocusing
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

def forest {U : Usage C M} {k r : ℕ} : Derivation U k r → Forest C
  | .leaf _ => .leaf
  | .node (s := s) _ _ l p => .node (U.skeleton.inputClass s) (forest l) (forest p)

/-- Ratio at a closing pair. -/
def ratioN (m n : ℕ) := √((m:ℝ)/n)

namespace Forest

variable (n : PosProfile C)

/-- Population coefficient from the opening Gaussian to the last row of the interior. -/
def gain : Forest C → C → ℝ
  | .leaf, _ => 1
  | .node a l p, o => ratioN (n.1 a) (n.1 o) * gain l a * gain p o

/-- Population second moment: at each return the innovation and the transported input are orthogonal. -/
def power : Forest C → C → ℝ
  | .leaf, _ => 1
  | .node a l p, o => ((ratioN (n.1 a) (n.1 o) * gain n l a)^2 + power l a) * power p o

/-- The bound is on proper closed subtrees, not on individual aspect ratios. -/
def bounded (R : ℝ) : Forest C → C → Prop
  | .leaf, _ => True
  | .node a l p, o => ratioN (n.1 a) (n.1 o) * gain n l a ≤ R ∧ bounded R l a ∧ bounded R p o

lemma gainPos (F : Forest C) (o : C) : 0 < F.gain n o := by
  induction F generalizing o with
  | leaf => exact one_pos
  | node a l p hl hp =>
    exact mul_pos (mul_pos (sqrt_pos.mpr (div_pos (Nat.cast_pos.mpr (n.2 _))
      (Nat.cast_pos.mpr (n.2 _)))) (hl a)) (hp o)

lemma onePower (F : Forest C) (o : C) : 1 ≤ F.power n o := by
  induction F generalizing o with
  | leaf => exact le_rfl
  | node a l p hl hp =>
    rw [power]
    exact one_le_mul_of_one_le_of_one_le ((hl a).trans (le_add_of_nonneg_left (sq_nonneg _))) (hp o)

/-- Each use has one innovation. Openings start a new normalized block, returns project along its input. -/
def draws : Forest C → C → Trial
  | .leaf, o => draw false (n.1 o)
  | .node a l p, o => (draws p o).pair ((draws l a).pair (draw false (n.1 o)))

/-- Scale-free return: opening x gives √⟨x,x⟩ f, interior ends at √⟨x,x⟩ y. -/
def close {m N : ℕ} (x : Row N) (f y : Row m) (w : Row N) : Row N :=
  (ratioN m N * ip f y) • x + √(ip x x * ip y y) • perp x w

/-- Lemma 0 execution of the linear chain: opening and final rows, per unit input RMS. -/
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

variable {U : Usage C M}

/-- The population shift computed by the block recursion is precisely the refocusing monomial. -/
lemma rootGain (T : Refocusing U k r) (n : PosProfile C) :
    ratioN (n.1 (U.skeleton.inputClass k)) (n.1 (U.skeleton.outputClass k)) *
      (forest T.derive).gain n (U.skeleton.inputClass k) = Refocusing.monomial U T n := by
  let w (i : ℕ) := ratioN (n.1 (U.skeleton.inputClass i)) (n.1 (U.skeleton.outputClass i))
  have aux {i j : ℕ} (D : Derivation U i j) :
      (forest D).gain n (U.skeleton.inputClass i) = (D.right.map w).prod := by
    induction D with
    | leaf => rfl
    | @node i j s t hs ht l p hl hp =>
      have he := (U.causal _ _ hs).2
      have he' : U.skeleton.inputClass t = U.skeleton.outputClass s := by
        obtain ⟨hm,htr⟩ := (cls_eq_opp_iff ..).mp ht.2
        cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr s <;>
          simp_all [inputClass_eq, outputClass_eq]
      rw [he', he] at hp
      rw [forest, Forest.gain, hl, hp, Derivation.right]
      simp only [List.map_append, List.prod_append, List.map_singleton, List.prod_singleton]
      change _ = _ * w s
      unfold w
      rw [he]
      ring
  rw [aux]
  change w k * _ = ((T.derive.right ++ [k]).map w).prod
  simp [mul_comm]

end TensorEngine.BorelFeedback.VarDim.Tower
