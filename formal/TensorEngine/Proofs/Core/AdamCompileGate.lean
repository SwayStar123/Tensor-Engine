/- A backward use of mul. Compose the actual valued-term VJP and the
   executed graph with the two rule-language readings. No credit decision. -/
import TensorEngine.Proofs.Core.AdamCompileExec
import TensorEngine.Proofs.AdamNet.GaugeLimit
import TensorEngine.Proofs.AdamNet.ProductRule
import TensorEngine.Proofs.Core.AdamCompileProduct

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs Programs.AdamNet TensorEngine.Rules

namespace Plan.Gate

variable {p : Plan} {c : Cert.Cert} {i : p.Key} {n : ℕ}
    {ordered : Bool} (g : p.Gate c i ordered) (lib : p.Library) (S : p.Weights n)

/-- Flatten a channel panel back to the vt label order. -/
def panel (src : p.Pos → p.Col → p.Tag) (x k : ℕ) : ℝ :=
  if hx : x < p.run.ids.size then
    if ha : k % p.width i < p.cap then
      if hj : k / p.width i < n then
        (pass lib S (src ⟨x,hx⟩ ⟨k % p.width i,ha⟩)).1 ⟨k / p.width i,hj⟩
      else 0
    else 0
  else 0

def env : Term.Env ℝ where
  ext := fun l => if l == g.body.batch then p.run.ids.size / p.run.seq else
    if l == g.body.pos then p.run.seq else n * p.width i
  input := fun b xs => panel (i := i) lib S
    (fun x a => (p.up (i := i) (if b == 0 then g.left else g.right), x, a, .value))
    (xs.getD 1 0 + p.run.seq * xs.getD 0 0) (xs.getD 2 0)
  leaf := fun _ _ => 0
  draw := fun _ _ => 0

def dy (k : Term.Coord) : ℝ :=
  panel (i := i) lib S (fun x a => (i,x,a,.cot))
    (k g.body.pos + p.run.seq * k g.body.batch) (k g.body.feature)

variable (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool) (j : Fin n)
include ha

private lemma panel_at (src : p.Pos → p.Col → p.Tag) :
    panel (i := i) lib S src x.val (p.width i * j.val + a.val) = (pass lib S (src x a)).1 j := by
  have hw : 0 < p.width i := Nat.zero_lt_of_lt ha
  simp [panel, Nat.mul_add_div hw, Nat.div_eq_of_lt ha, Nat.mod_eq_of_lt ha]

/-- At every width, the named edge is the product of precisely the selected
    rows. This is *before* adding contributions from other consumers. -/
theorem edge_eq :
    let pr := g.pair x a ha b
    (pass lib S (i,x,a,.edge b)).1 j =
      Ops.mulElem ((pass lib S pr.1).1 j) ((pass lib S pr.2).1 j) := by
  have hh : p.edge i x a b = .row (.mul (p.incoming i x a)
      (p.input (r := p.back i+2) i (by unfold back; omega) (!b) x a)) := by
    unfold edge
    dsimp only
    split <;> first | rfl | rename_i he; simp [g.site] at he
  rw [pass, code, hh]
  cases b <;> simp only [input, Bool.not_false, Bool.not_true, g.in0, g.in1,
    Line.exec, E.value, incoming, pair, Bool.false_eq_true, ↓reduceIte]

/-- The op's actual `Valued.vjpInput`, not a product inferred from its name.
    Batch-major token x, physical channel (j,a), on the two executed inputs. -/
theorem vjp :
    g.vt.vjpInput (g.env lib S) (g.dy lib S) b.toNat
      [x.val / p.run.seq,x.val % p.run.seq,p.width i * j.val + a.val] = (pass lib S (i,x,a,.edge b)).1 j := by
  rw [g.body.vjp, edge_eq g lib S x a ha b j]
  have hh (src : p.Pos → p.Col → p.Tag) :
      panel (i := i) lib S src (x.val % p.run.seq + p.run.seq * (x.val / p.run.seq))
        (p.width i * j.val + a.val) = (pass lib S (src x a)).1 j := by
    rw [Nat.mod_add_div]
    exact panel_at lib S x a ha j src
  have hc := g.body.coordinates (x.val / p.run.seq) (x.val % p.run.seq) (p.width i * j.val + a.val)
  cases b <;> simp only [dy, hc.1, hc.2.1, hc.2.2, env, pair, Bool.not_false, Bool.not_true, Bool.toNat,
    Bool.false_eq_true, ↓reduceIte] <;> exact congrArg₂ Ops.mulElem (hh _) (hh _)

/-- Both generated readings and the limits of their normalized energies
    on the stored AdamW trajectory. Positivity iff joint support, no GIA. -/
theorem readings (A : Finset String) (ray : String → ℝ) {t : ℕ} (ht : t ≤ p.run.steps)
    (d u v : Exp) (par : Option ParamScales) (factor : Option Exp) (assumptions : Assumptions)
    (s : Effects) :
    let left := g.pair x a ha false
    let right := g.pair x a ha true
    ∃ ml mr, (backward g.op [u,v] d par factor assumptions).run s = .ok ([some ml,some mr],s) ∧
      (net lib).RawEnergy p.schedule p.gauge A ray p.run.steps t (.row left.1) (.row left.2) d v ml ∧
      (net lib).RawEnergy p.schedule p.gauge A ray p.run.steps t (.row right.1) (.row right.2) d u mr :=
  Net.raw_mul_backward_rule p.schedule (poly lib) (wf lib) p.gauge_fits A ray ht
    (dy := .row (i,x,a,.cot)) (u := .row (g.pair x a ha true).2) (v := .row (g.pair x a ha false).2)
    trivial trivial trivial g.op g.kind d u v par factor assumptions s

/-- Directly on the executed n-scaled VJP, including training updates on
    transposed matrices. Both the single-entry and empirical modes. -/
theorem edge_limit {t : ℕ} (ht : t ≤ p.run.steps) :
    let N := net lib
    let T := p.run.steps
    let pr := g.pair x a ha b
    let F := fun (m : ℕ) (z : Idx (N.nMat T) m → ℝ) (j : Fin m) =>
      (pass lib (train lib (N.W0 T z) (N.g0 T z) t) (i,x,a,.edge b)).1 j ^ 2
    ∃ C : ℝ, RowStats (M := N.nMat T) F C ∧
      (0 < C ↔ ∃ ξ, N.limitW p.schedule T t (.row pr.1) ξ ≠ 0 ∧
        N.limitW p.schedule T t (.row pr.2) ξ ≠ 0) := by
  intro N T pr F
  obtain ⟨_, hs, hp⟩ := Net.mul_backward_limitW p.schedule (poly lib) (wf lib) ht
    (dy := .row pr.1) (gate := .row pr.2) trivial trivial
  refine ⟨_, ?_, hp⟩
  have he (m : ℕ) (z : Idx (N.nMat T) m → ℝ) (j : Fin m) :
      F m z j = Ops.mulElem (N.trainedW p.schedule T z t (.row pr.1) j)
        (N.trainedW p.schedule T z t (.row pr.2) j) ^ 2 := by
    unfold F
    rw [edge_eq g lib _ x a ha b j]
    simp only [N, pr, trained_eq]
  rw [show F = _ from funext fun m => funext fun z => funext fun j => he m z j]
  exact hs

open MeasureTheory Filter

/-- Uniform entry bounds for either edge on the stored trajectory. The
    two signal units can be arbitrary, in particular powers of any ray
    parameter, not necessarily the replication n. -/
theorem edge_bounds {t : ℕ} (ht : t ≤ p.run.steps) :
    let N := net lib
    let T := p.run.steps
    let pr := g.pair x a ha b
    let energy (m : ℕ) (j : Fin m) (u v : ℝ) :=
      ∫ z, (let R := N.rawRow p.gauge p.schedule (N.W0 T z) (N.g0 T z) t
            Ops.mulElem (R (.row pr.1) u j) (R (.row pr.2) v j) ^ 2) ∂matsLaw (N.nMat T) m
    (∃ B : ℝ, ∀ m j u v, energy m j u v ≤ B * (u * v)^2) ∧
    ((∃ l > (0 : ℝ), ∀ᶠ m in atTop, ∀ j u v, l * (u * v)^2 ≤ energy m j u v) ↔
      ∃ ξ, N.limitW p.schedule T t (.row pr.1) ξ ≠ 0 ∧ N.limitW p.schedule T t (.row pr.2) ξ ≠ 0) := by
  intro N T pr energy
  let V := fun (m : ℕ) (z : Idx (N.nMat T) m → ℝ) (j : Fin m) =>
    (pass lib (train lib (N.W0 T z) (N.g0 T z) t) (i,x,a,.edge b)).1 j ^ 2
  obtain ⟨C, hs, hpos⟩ := g.edge_limit lib x a ha b ht
  have he (m : ℕ) (j : Fin m) (u v : ℝ) :
      energy m j u v = (∫ z, V m z j ∂matsLaw (N.nMat T) m) * (u * v)^2 := by
    rw [← integral_mul_const]
    apply integral_congr_ae
    refine ae_of_all _ fun z => ?_
    dsimp only [V]
    rw [Net.gauge_row _ _ _ _ _ (Fin.pos j) p.gauge_fits, Net.gauge_row _ _ _ _ _ (Fin.pos j) p.gauge_fits,
      g.edge_eq lib _ x a ha b j]
    simp only [N, T, pr, train_eq, pass_eq, observed, Ops.mulElem]
    ring
  obtain ⟨⟨B,hB⟩,hlower⟩ := hs.entry_bounds
  refine ⟨⟨B, fun m j u v => by rw [he]; exact mul_le_mul_of_nonneg_right (hB m j) (sq_nonneg _)⟩, ?_⟩
  rw [← hpos, ← hlower]
  constructor
  · rintro ⟨l,hl,h⟩
    refine ⟨l,hl,h.mono fun m hm j => ?_⟩
    simpa only [he, one_mul, one_pow, mul_one] using hm j 1 1
  · rintro ⟨l,hl,h⟩
    refine ⟨l,hl,h.mono fun m hm j u v => ?_⟩
    rw [he]
    exact mul_le_mul_of_nonneg_right (hm j) (sq_nonneg _)

end Plan.Gate

/-- The two generated exponents are shared by *every* assignment of
    positive runtime floors. The limit constants need not be shared. -/
theorem Closed.floor_readings (b : Closed) {c : Cert.Cert} {i : b.plan.Key}
    (g : b.plan.Gate c i) (x : b.plan.Pos) (a : b.plan.Col) (ha : a.val < b.plan.width i)
    (A : Finset String) (ray : String → ℝ) {t : ℕ} (ht : t ≤ b.plan.run.steps)
    (d u v : Exp) (par : Option ParamScales) (factor : Option Exp) (assumptions : Assumptions)
    (s : Effects) :
    let p := b.plan
    let left := g.pair x a ha false
    let right := g.pair x a ha true
    ∃ ml mr, (backward g.op [u,v] d par factor assumptions).run s = .ok ([some ml,some mr],s) ∧
      ∀ δ : b.plan.Floors,
        (b.net δ).RawEnergy p.schedule p.gauge A ray p.run.steps t (.row left.1) (.row left.2) d v ml ∧
        (b.net δ).RawEnergy p.schedule p.gauge A ray p.run.steps t (.row right.1) (.row right.2) d u mr := by
  let ml := (Exp.one.add d).add v
  let mr := (Exp.one.add d).add u
  have h : (backward g.op [u,v] d par factor assumptions).run s = .ok ([some ml,some mr],s) := by
    simp [backward, g.kind, Claims.MUL_BACKWARD, ml, mr]
    rfl
  refine ⟨ml,mr,h,fun δ => ?_⟩
  obtain ⟨l,r,he,hs⟩ := g.readings (b.library δ) x a ha A ray ht d u v par factor assumptions s
  rw [h] at he
  cases he
  exact hs

end TensorEngine.Core.AdamCompile
