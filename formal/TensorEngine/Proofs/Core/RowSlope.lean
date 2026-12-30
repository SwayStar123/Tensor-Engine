/- Normalising exponentials forgets row constants in both the value and the
   tangent. This compares the original and proposed TermEval DAGs, stops included. -/
import TensorEngine.Core.RowSlope
import TensorEngine.Proofs.Core.Canonical

namespace TensorEngine.Core.Term.RowSlope
open Canonical TensorEngine.Ops Finset
noncomputable section

variable {k : Nat} {e : Env ℝ}

def Along (k : Nat) (x y : Jet) (q : ℚ) : Prop :=
  ∀ c : Coord, ∀ i,
    y.1 (c.set k i) - y.1 c = q * (x.1 (c.set k i) - x.1 c) ∧
    y.2 (c.set k i) - y.2 c = q * (x.2 (c.set k i) - x.2 c)

def totalJet (e : Env ℝ) (k : Nat) (y : Jet) : Jet := reduce e [k] y .sum

def norm (e : Env ℝ) (k : Nat) (y : Jet) : Jet := double .div y (totalJet e k y)

def scaled (x : Jet) (q : ℚ) : Jet := (fun c => q * x.1 c, fun c => q * x.2 c)

lemma pos (hk : 0 < e.ext k) (x : Jet) (c : Coord) :
    0 < ∑ i ∈ range (e.ext k), Real.exp (x.1 (c.set k i)) :=
  sum_pos (fun _ _ => Real.exp_pos _) ⟨0, mem_range.mpr hk⟩

lemma shift {x y : Jet} {q : ℚ} (hk : 0 < e.ext k) (h : Along k x y q) :
    norm e k (single .exp y) = norm e k (single .exp (scaled x q)) := by
  let z := scaled x q
  change _ = norm e k (single .exp z)
  have both (c : Coord) :
      (norm e k (single .exp y)).1 c = (norm e k (single .exp z)).1 c ∧
      (norm e k (single .exp y)).2 c = (norm e k (single .exp z)).2 c := by
    let r := y.1 c - z.1 c
    let s := y.2 c - z.2 c
    have hv (i) : y.1 (c.set k i) = z.1 (c.set k i) + r := by
      dsimp [z, scaled, r]
      linarith [(h c i).1]
    have hd (i) : y.2 (c.set k i) = z.2 (c.set k i) + s := by
      dsimp [z, scaled, s]
      linarith [(h c i).2]
    have hy : Real.exp (y.1 c) = Real.exp (z.1 c) * Real.exp r := by
      rw [← Real.exp_add, show z.1 c + r = y.1 c by dsimp [r]; ring]
    have ht : y.2 c = z.2 c + s := by dsimp [s]; ring
    have factor (a b : ℝ) : a * Real.exp r * (b + s) = a * b * Real.exp r + a * (s * Real.exp r) := by
      ring
    simp only [norm, totalJet, reduce, single, double, Fn.apply, Fn.partial, exp_real,
      ite_true, Nat.one_ne_zero, ite_false,
      boxSum_cons, boxSum_nil, hv, hd, Real.exp_add, hy, ht, factor, sum_add_distrib, ← sum_mul]
    have hp := (pos hk z c).ne'
    have hr := (Real.exp_pos r).ne'
    constructor <;> field_simp
    ring
  exact Prod.ext (funext fun c => (both c).1) (funext fun c => (both c).2)

lemma simplex (hk : 0 < e.ext k) (x : Jet) :
    totalJet e k (norm e k (single .exp x)) = literal 1 := by
  apply Prod.ext <;> funext c
  all_goals
    simp only [norm, totalJet, reduce, single, double, Fn.apply, Fn.partial, exp_real,
      ite_true, Nat.one_ne_zero, ite_false,
      boxSum_cons, boxSum_nil, Coord.set_set, literal, Rat.cast_one, sum_add_distrib,
      ← sum_div, sum_neg_distrib, ← sum_mul, ← mul_sum]
    have hp := (pos hk x c).ne'
    field_simp
    <;> ring

def Good (e : Env ℝ) (k : Nat) (x : Jet) (J : Nat → Jet) (y : Jet) : Fact → Prop
  | .fixed q => y = literal q
  | .affine q => Along k x y q
  | .exponential q => norm e k y = norm e k (single .exp (scaled x q))
  | .total a => y = totalJet e k (J a)
  | .probability q => y = norm e k (single .exp (scaled x q))

variable {x y z : Jet} {J : Nat → Jet}

lemma linear_ok {f : Fact} {q : ℚ} (h : Good e k x J y f) (hl : linear f = some q) :
    Along k x y q := by
  cases f <;> simp [linear, Good] at h hl <;> subst q
  · subst y
    simp [Along, literal]
  · exact h
  · subst y
    simp [Along, totalJet, reduce, boxSum_cons]

lemma binary_ok {a : Nat} {f g r : Fact} {op : Fn}
    (hy : Good e k x J (J a) f) (hz : Good e k x J z g) (h : binary a op f g = some r) :
    Good e k x J (double op (J a) z) r := by
  unfold binary at h
  split at h
  · simp [Option.bind_eq_some_iff] at h
    obtain ⟨p, hp, q, hq, rfl⟩ := h
    intro c i
    have H := linear_ok hy hp c i
    have G := linear_ok hz hq c i
    simp [double, Fn.apply, Fn.partial]
    constructor <;> linarith
  · cases h
    simp only [Good] at hy hz ⊢
    simp [hy, hz, literal, double, Fn.apply, Fn.partial]
  · cases h
    simp only [Good] at hy hz ⊢
    intro c i
    simp [hz, literal, double, Fn.apply, Fn.partial, ← sub_mul, ← mul_sub, (hy c i).1, (hy c i).2]
    constructor <;> ring
  · cases h
    simp only [Good] at hy hz ⊢
    intro c i
    simp [hy, literal, double, Fn.apply, Fn.partial, ← mul_sub, (hz c i).1, (hz c i).2]
    constructor <;> ring
  · split at h <;> cases h
    simp only [Good] at hy hz ⊢
    intro c i
    simp [hz, literal, double, Fn.apply, Fn.partial, ← sub_div, ← mul_sub, (hy c i).1, (hy c i).2]
    constructor <;> ring
  · split at h <;> cases h
    rename_i hab
    cases hab
    simp only [Good] at hy hz ⊢
    rw [hz]
    exact hy
  · contradiction

variable (t : Valued) (ht : t.evaluable) (env : Env ℝ) (d : Dir)

def jet (n : Nat) : Jet := (t.v env n, t.tangent env d n)

def port (ls : List Nat) : Jet :=
  (fun c => env.input 0 (ls.map c), fun c => d.input 0 (ls.map c))

def atNode (k : Nat) (n : Nat) : Option Fact := (facts k t).getD n none

include ht

lemma step_ok {n : Nat} (hn : n < t.term.nodes.size) {r : Fact} (hr : atNode t k n = some r) :
    step k t (atNode t k) n = some r := by
  have he : atNode t k n = bounded (step k t (atNode t k) n) := by
    refine build_eq none (fun f n => bounded (step k t f n)) _ (fun m hm f g h => ?_) hn
    have hops := (t.evaluable_node ht hm).2.1
    unfold step
    split <;> simp_all [Node.operands]
  rw [he] at hr
  generalize step k t (atNode t k) n = s at hr ⊢
  unfold bounded at hr
  split at hr <;> try exact hr
  all_goals
    split_ifs at hr
    simp_all

lemma uniform {n : Nat} (hn : n < t.term.nodes.size) (hk : k ∉ t.labelsOf n) :
    Along k x (jet t env d n) 0 := by
  intro c i
  have he (l) (hl : l ∈ t.labelsOf n) : c.set k i l = c l :=
    Coord.set_ne _ _ (by rintro rfl; contradiction)
  simp [jet, t.v_reads ht env hn _ _ he, t.tangent_reads ht env d hn _ _ he]

lemma atNode_ok (hk : 0 < env.ext k) {n : Nat} (hn : n < t.term.nodes.size) {r : Fact}
    (hr : atNode t k n = some r) :
    Good env k (port env d (portLabels k (t.labelsOf t.term.root))) (jet t env d) (jet t env d n) r := by
  induction n using Nat.strong_induction_on generalizing r with
  | h n ih =>
    have hs := step_ok t ht hn hr
    have hops := (t.evaluable_node ht hn).2.1
    have recs (a) (ha : a ∈ (t.nd n).operands) {v} (h : atNode t k a = some v) :=
      ih a (hops a ha) (lt_trans (hops a ha) hn) h
    have hj : jet t env d n = (t.step env (t.v env) n, t.tstep env d (t.tangent env d) n) :=
      Prod.ext (t.v_fix ht env hn) (t.tangent_fix ht env d hn)
    unfold step at hs
    split at hs <;> try contradiction
    all_goals
      rename_i he
      rw [he] at recs
    · split at hs <;> cases hs
      simp [Good, Along, Valued.step, Valued.tstep, port, *]
    · split at hs <;> rename_i hv <;> cases hs
      simp [Good, hj, Valued.step, Valued.tstep, he, hv, literal, literal_real]
    · split at hs <;> cases hs
      exact uniform t ht env d hn (by simp [Valued.labelsOf, Node.labels, *])
    · simp [guard, Option.bind_eq_some_iff] at hs
      obtain ⟨hf, f, ha, q, hq, rfl⟩ := hs
      have ha' := linear_ok (recs _ (by simp [Node.operands]) ha) hq
      rw [hj]
      simpa [Good, Valued.step, Valued.tstep, he, hf, single, List.zipIdx, jet]
        using shift hk ha'
    · simp [guard, Option.bind_eq_some_iff] at hs
      obtain ⟨op, hop, _, f, ha, g, hb, h⟩ := hs
      have H := binary_ok (recs _ (by simp [Node.operands]) ha) (recs _ (by simp [Node.operands]) hb) h
      rw [hj]
      simpa [Valued.step, Valued.tstep, he, hop, double, List.zipIdx, jet] using H
    · split at hs <;> rename_i hv <;> simp [guard, Option.bind_eq_some_iff] at hs
      obtain ⟨⟨rfl, hls⟩, f, ha, rfl⟩ := hs
      have H := recs _ (by simp [Node.operands]) ha
      have hu := uniform (x := port env d (portLabels k (t.labelsOf t.term.root))) t ht env d hn
        (k := k) (by simp [Valued.labelsOf, Node.labels, he, hls])
      rename_i how
      cases how <;> cases f <;> try exact hu
      · rw [hj]
        simp [Good, reduction, Valued.step, Valued.tstep, he, hv, totalJet, reduce, jet]
      · simp only [Good] at H
        rw [hj]
        simpa [Good, reduction, Valued.step, Valued.tstep, he, hv, totalJet, reduce, jet]
          using (congrArg (totalJet env k) H).trans (simplex hk _)

lemma result_ok (hk : 0 < env.ext k) {r : Fact} (hr : result k t = some r) :
    Good env k (port env d (portLabels k (t.labelsOf t.term.root))) (jet t env d)
      (jet t env d t.term.root) r := by
  apply atNode_ok t ht env d hk (t.evaluable_root ht)
  cases he : (facts k t).getD t.term.root none <;>
    simp [result, he, guard, Option.bind_eq_some_iff] at hr
  obtain ⟨_, _, rfl⟩ := hr
  exact he

theorem fixed_sound {q : ℚ} (hr : result k t = some (.fixed q)) (hk : 0 < env.ext k) :
    t.eval env = (fun _ => (q : ℝ)) ∧ ∀ dy, Reads dy (· ∈ t.labelsOf t.term.root) →
      t.vjp env dy = (fun _ => 0) := by
  have H (δ : Dir) := Prod.mk.inj
    (show jet t env δ t.term.root = literal q from result_ok t ht env δ hk hr)
  refine ⟨(H (Dir.single 0 [])).1, fun dy hd => ?_⟩
  funext δ
  rw [t.vjp_eq ht env hd, (H δ).2, pair_zero_right]

omit ht

theorem same_sound {a b : Valued} (ha : a.evaluable) (hb : b.evaluable)
    (hl : a.labelsOf a.term.root = b.labelsOf b.term.root) {q : ℚ}
    (sa : result k a = some (.probability q)) (sb : result k b = some (.probability q))
    (hk : 0 < env.ext k) :
    a.eval env = b.eval env ∧ ∀ dy, Reads dy (· ∈ a.labelsOf a.term.root) →
      a.vjp env dy = b.vjp env dy := by
  have ok (u : Valued) (hu : u.evaluable) (s : result k u = some (.probability q)) (δ : Dir) :
      jet u env δ u.term.root =
        norm env k (single .exp (scaled (port env δ (portLabels k (u.labelsOf u.term.root))) q)) :=
    result_ok u hu env δ hk s
  have H (δ : Dir) := Prod.mk.inj (show jet a env δ a.term.root = jet b env δ b.term.root by
    rw [ok a ha sa, ok b hb sb, hl])
  refine ⟨(H (Dir.single 0 [])).1, fun dy hd => ?_⟩
  funext δ
  rw [a.vjp_eq ha env hd, b.vjp_eq hb env (hl ▸ hd), hl, (H δ).2]

end
end TensorEngine.Core.Term.RowSlope
