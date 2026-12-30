/- Both reverse edges of the actual typed product, then the named wire
   occurrences, the executed graph and the generated pair of readings. -/
import TensorEngine.Proofs.Core.AdamSupportGated
import TensorEngine.Proofs.Core.AdamSupportScheduled
import TensorEngine.Proofs.Core.AdamCompileGate

open MeasureTheory Filter
open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (A : p.Library) {s : ℕ} {i j : p.Key}

variable {f : Fork p i} (x : p.Pos) (a : p.Col)

private lemma live (hk : (net A).Retained p.schedule s) (hs : s ≤ p.run.steps) (path : Carry p i) :
    ∃ ξ, val (fixed A) s i x p.zero ξ ≠ 0 := by
  let S := path.streams (fixed A)
  let R := Net.rayW p.schedule (poly A) (wf A) (T := p.run.steps) (fun _ => 1) 0 0
  obtain ⟨r, hr⟩ := ((S.S x).slopeW R (poly A) hs (fun _ => rfl)).eventually_ne (mul_ne_zero (hk.2 _) one_ne_zero) |>.exists
  exact ⟨R.pt r, by rw [S.eq]; exact mul_ne_zero S.pos.ne' hr⟩

private lemma joint (hk : (net A).Retained p.schedule s) (hs : s ≤ p.run.steps) (ha : a.val < p.width i) (path : Route f)
    (e : p.Row) (he : e ∈ [((f.linChan (fixed A) a).row x).expr,
      RE.lip Ops.silu ((f.actChan (fixed A) a).row x).expr]) :
    ∃ ξ, ((f.dy (fixed A) a).row x).outW p.schedule p.run.steps s ξ ≠ 0 ∧ P (fixed A) s e ξ ≠ 0 := by
  have sides : (∃ ξ, val (fixed A) s f.m x p.zero ξ ≠ 0) ∧
      ((f.dy (fixed A) a).row x).HitsW p.schedule p.run.steps s := by
    cases path with
    | gated r => exact r.live x a ha A hk hs
    | direct path C =>
      refine ⟨live A x hk hs path,?_⟩
      obtain ⟨v, hv⟩ := C.direct (fixed A) hk (by rw [f.down]; decide) hs x
      refine Net.Mix.hitsW _ ((f.dy (fixed A) a).pick x) (hk.1 _) ⟨v, ?_⟩
      exact ne_of_eq_of_ne (bwd_in (fixed A) f.down x a f.wd (coef_pos f.sv) v)
        (mul_ne_zero (coef_pos f.sd).ne' hv)
  obtain ⟨⟨u, hu⟩, hd⟩ := sides
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · have h := Net.Mix.hitsW _ ((f.linChan (fixed A) a).pick x) (hk.1 _)
      (T := p.run.steps) (t := s) ⟨u,ne_of_eq_of_ne (fwd_in (fixed A) f.right x a f.fv f.second u)
        (mul_ne_zero (coef_pos f.sv).ne' hu)⟩
    obtain ⟨ξ, hy, hz⟩ := Net.joint_projectionsW (poly A) (wf A) hs h hd
    exact ⟨ξ,hz,hy⟩
  · have h := Net.Mix.hitsW _ ((f.actChan (fixed A) a).pick x) (hk.1 _)
      (T := p.run.steps) (t := s) ⟨u,ne_of_eq_of_ne (fwd_in (fixed A) f.left x a f.fu f.first u)
        (mul_ne_zero (coef_pos f.su).ne' hu)⟩
    obtain ⟨ξ, hy, hz⟩ := Net.joint_projectionsW (poly A) (wf A) hs h hd
    refine ⟨ξ,hz,?_⟩
    change Ops.silu (((f.actChan (fixed A) a).row x).outW p.schedule p.run.steps s ξ) ≠ 0
    rw [Ops.silu_real]
    exact mul_ne_zero hy (Real.sigmoid_pos _).ne'

/-- The selected sibling and the *entire* incoming cotangent share a
    nonzero point. No wire metadata or execution hypothesis needed. -/
theorem supports_sound (hk : (net A).Retained p.schedule s) (ok : p.supports i) (hs : s ≤ p.run.steps)
    (ha : a.val < p.width i) (b : Bool) (hj : p.src i b = some j) :
    ∃ ξ, cotan (fixed A) s i x a ξ ≠ 0 ∧ val (fixed A) s j x a ξ ≠ 0 := by
  obtain ⟨⟨f,path⟩,_⟩ := Option.isSome_iff_exists.mp (Bool.and_eq_true_iff.mp ok).2
  have hd (ξ : Noise (fixed A)) (h : ((f.dy (fixed A) a).row x).outW p.schedule p.run.steps s ξ ≠ 0) :
      cotan (fixed A) s i x a ξ ≠ 0 := by
    rw [f.dy_eq] at h
    exact right_ne_zero_of_mul h
  by_cases e : b = f.b
  · have eq : j = f.v := Option.some.inj (hj.symm.trans (e.symm ▸ f.linear))
    obtain ⟨ξ,h,h'⟩ := joint A x a hk hs ha path ((f.linChan (fixed A) a).row x).expr (by simp)
    exact ⟨ξ,hd ξ h,by rw [eq, ← f.linear_eq]; exact h'⟩
  · have e' : b = !f.b := by cases b <;> cases hb : f.b <;> simp [hb] at *
    have eq : j = f.act := Option.some.inj (hj.symm.trans (e'.symm ▸ f.active))
    obtain ⟨ξ,h,h'⟩ := joint A x a hk hs ha path
      (RE.lip Ops.silu ((f.actChan (fixed A) a).row x).expr) (by simp)
    refine ⟨ξ,hd ξ h,?_⟩
    rw [eq, act_eq (fixed A) ξ f.silu f.arg, ← f.active_eq]
    exact h'

end TensorEngine.Core.AdamCompile.Plan.Support

namespace TensorEngine.Core.AdamCompile.Plan.Gate

open Programs Programs.AdamNet TensorEngine.Rules Exp

variable {p : Plan} {i : p.Key} {c : Cert.Cert} (g : p.Gate c i) (L : p.Library)
  (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) {s : ℕ}

theorem supported (hk : p.checkRetention) (ok : p.supports i) (hs : s ≤ p.run.steps) (b : Bool) :
    let pr := g.pair x a ha b
    ∃ ξ, (net L).limitW p.schedule p.run.steps s (.row pr.1) ξ ≠ 0 ∧
      (net L).limitW p.schedule p.run.steps s (.row pr.2) ξ ≠ 0 := by
  exact Support.supports_sound L x a (retained L hk hs) ok hs ha (!b)
    (j := (g.pair x a ha b).2.1) (by cases b <;> simp [pair, src, g.in0, g.in1])

include g ha in
/-- One successful scan covers every checked wire site, every actual
    channel, token, trained step and reverse slot. -/
theorem edge_positive (hk : p.checkRetention) (ok : p.supportsAll) (hs : s ≤ p.run.steps) (b : Bool) :
    let N := net L
    let T := p.run.steps
    ∃ C > (0 : ℝ), RowStats (M := N.nMat T) (fun _ z j =>
      (pass L (train L (N.W0 T z) (N.g0 T z) s) (i,x,a,.edge b)).1 j ^ 2) C := by
  have hi : p.supports i := by
    simpa [g.site, supports] using List.all_eq_true.mp ok i (by simp)
  obtain ⟨C,h,hc⟩ := g.edge_limit L x a ha b hs
  exact ⟨C,hc.mpr (g.supported L x a ha hk hi hs b),h⟩

/-- Normalized with the emitted exponent, on stored (not plain-run) rows. -/
def PositiveEnergy (A : Finset String) (ray : String → ℝ) (s : ℕ) (b : Bool) (d y m : Exp) :=
  let N := net L
  let T := p.run.steps
  let pr := g.pair x a ha b
  ∃ C > (0 : ℝ), RowStats (M := N.nMat T) (fun n z j =>
    let R := N.rawRow p.gauge p.schedule (N.W0 T z) (N.g0 T z) s
    (Ops.mulElem (R (.row pr.1) ((n : ℝ) ^ val A ray d) j)
      (R (.row pr.2) ((n : ℝ) ^ val A ray y) j) / (n : ℝ) ^ val A ray m) ^ 2) C

private lemma positive (hk : p.checkRetention) (ok : p.supports i) (hs : s ≤ p.run.steps)
    (A : Finset String) (ray : String → ℝ) (b : Bool) {d y m : Exp}
    (h : (net L).RawEnergy p.schedule p.gauge A ray p.run.steps s (.row (g.pair x a ha b).1)
      (.row (g.pair x a ha b).2) d y m) : g.PositiveEnergy L x a ha A ray s b d y m :=
  ⟨_,h.2.mpr (g.supported L x a ha hk ok hs b),h.1⟩

/-- Attainment for the generated readings on these gauge rows. This
    rescales observations of a run; it does not change the trajectory. -/
theorem attained (hk : p.checkRetention) (ok : p.supports i) (hs : s ≤ p.run.steps) (A : Finset String)
    (ray : String → ℝ) (d u v : Exp) (par : Option ParamScales) (factor : Option Exp)
    (assumptions : Assumptions) (e : Effects) :
    ∃ ml mr, (backward g.op [u,v] d par factor assumptions).run e = .ok ([some ml,some mr],e) ∧
      g.PositiveEnergy L x a ha A ray s false d v ml ∧ g.PositiveEnergy L x a ha A ray s true d u mr := by
  obtain ⟨ml,mr,h,h₁,h₂⟩ := g.readings L x a ha A ray hs d u v par factor assumptions e
  exact ⟨ml,mr,h,g.positive L x a ha hk ok hs A ray false h₁,g.positive L x a ha hk ok hs A ray true h₂⟩

end TensorEngine.Core.AdamCompile.Plan.Gate

namespace TensorEngine.Core.AdamCompile.Plan

open Programs Programs.AdamNet

private lemma gated_supports {p : Plan} {i : p.Key} (h : p.supportsGated i) : p.supports i := by
  obtain ⟨n,h⟩ := Bool.and_eq_true_iff.mp h
  refine Bool.and_eq_true_iff.mpr ⟨n,?_⟩
  split at h
  · next _ _ e => rw [e]; rfl
  · contradiction

lemma exact_at {ordered : Bool} {p : Plan} {c : Cert.Cert} {src : p.Origin c ordered} (ok : p.checkSupport src)
    {i : p.Key} (op : (p.layer i).op = .mul) : p.supportsGated i := by
  have h := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).2
  simpa [op, supportsGated] using List.all_eq_true.mp h i (by simp)

theorem checkSupport_edges {p : Plan} {c : Cert.Cert} {src : p.Origin c}
    (ok : p.checkSupport src) : p.checkEdges src := by
  refine Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
    ⟨(Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).1, List.all_eq_true.mpr ?_⟩,
    (Bool.and_eq_true_iff.mp ok).2⟩
  intro i _
  by_cases op : (p.layer i).op = .mul
  · exact Bool.or_eq_true_iff.mpr (.inr (gated_supports (exact_at ok op)))
  · simp [op]

lemma pair_tag {ordered : Bool} {p : Plan} {c : Cert.Cert} {i : p.Key} (g : p.Gate c i ordered)
    (f : Support.Fork p i) (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool) :
    g.pair x a ha b = ((i,x,a,.cot), ((if b = f.b then f.act else f.v),x,a,.value)) := by
  have e : p.src i (!b) = some (if b = f.b then f.act else f.v) := by
    split
    · next h => rw [h]; exact f.active
    · next h =>
      have h' : (!b) = f.b := by cases b <;> cases hb : f.b <;> simp [hb] at *
      rw [h']
      exact f.linear
  cases b <;> simp only [src, Bool.not_false, Bool.not_true, g.in0, g.in1,
    Option.map_some, Option.some.injEq] at e <;> simp [Gate.pair, e]

/-- Every checked product is bound to the same compiled wire. A single
    GatedW identifies both reverse slots at each real panel coordinate. -/
theorem checkSupport_sound {p : Plan} {c : Cert.Cert} (L : p.Library) {src : p.Origin c}
    (ok : p.checkSupport src) {i : p.Key} (op : (p.layer i).op = .mul) :
    ∃ g, p.gate c i src = some g ∧ p.supports i ∧
      ∃ f : Support.Fork p i, ∀ (x : p.Pos) (a : p.Col) (ha : a.val < p.width i),
        ∃ B : (net L).GatedW p.schedule p.run.steps, ∀ b : Bool,
          let pr := g.pair x a ha b
          pr = ((i,x,a,.cot), ((if b = f.b then f.act else f.v),x,a,.value)) ∧
          ∀ s ≤ p.run.steps, ∀ ξ,
            ((B.panel s).dy.row (B.panel s).i).outW p.schedule p.run.steps s ξ =
              Support.coef p f.v * Support.P (Support.fixed L) s (.row pr.1) ξ ∧
            Support.P (Support.fixed L) s (.row pr.2) ξ =
              if b = f.b then Ops.silu (((B.panel s).act.row (B.panel s).i).outW p.schedule p.run.steps s ξ)
              else (B.panel s).lin.outW p.schedule p.run.steps s ξ := by
  have hg := exact_at ok op
  have h := (Bool.and_eq_true_iff.mp ok).2
  have he : (p.gate c i src).isSome := by simpa [op] using List.all_eq_true.mp h i (by simp)
  obtain ⟨g,eg⟩ := Option.isSome_iff_exists.mp he
  obtain ⟨f,hf⟩ := Support.gated_sound L hg
  refine ⟨g,eg,gated_supports hg,f,?_⟩
  intro x a ha
  obtain ⟨B,hB⟩ := hf x a ha
  refine ⟨B,fun b => ⟨pair_tag g f x a ha b,?_⟩⟩
  intro s hs ξ
  obtain ⟨hu,hv,hd⟩ := hB s hs ξ
  rw [pair_tag g f x a ha b]
  refine ⟨hd,?_⟩
  split
  · exact hu.symm
  · exact hv.symm

/-- The support premise of Gate.edge_limit, discharged at both slots
    of the compiler-selected gate for this very certificate. -/
theorem checked_joint {p : Plan} {c : Cert.Cert} (L : p.Library) {src : p.Origin c}
    (ok : p.checkSupport src) {i : p.Key} (op : (p.layer i).op = .mul) :
    ∃ g, p.gate c i src = some g ∧
      ∀ (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (t : ℕ), t ≤ p.run.steps →
        ∀ b : Bool, let pr := g.pair x a ha b
        ∃ ξ, (net L).limitW p.schedule p.run.steps t (.row pr.1) ξ ≠ 0 ∧
             (net L).limitW p.schedule p.run.steps t (.row pr.2) ξ ≠ 0 := by
  obtain ⟨g,hg,_,f,hf⟩ := checkSupport_sound L ok op
  have hk := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).1
  refine ⟨g,hg,?_⟩
  intro x a ha t ht b
  obtain ⟨B,hB⟩ := hf x a ha
  have h := B.support (poly L) (wf L) ht (B.keeps (retained L hk ht))
  let e := if b = f.b then RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr else (B.panel t).lin.expr
  obtain ⟨ξ,hd,he⟩ := h e (by unfold e; split <;> simp)
  have heq := (hB b).2 t ht ξ
  refine ⟨ξ, right_ne_zero_of_mul (ne_of_eq_of_ne heq.1.symm hd), ne_of_eq_of_ne heq.2 ?_⟩
  unfold e at he
  split <;> rename_i hb <;> simp only [hb, ↓reduceIte] at he <;> exact he

/-- At each typed product the successful bound check supplies its gate
    *and* a positive limit on each of its executed valued-term VJPs. -/
theorem checkEdges_sound {p : Plan} {c : Cert.Cert} (L : p.Library) {src : p.Origin c} (ok : p.checkEdges src)
    {i : p.Key} (op : (p.layer i).op = .mul) :
    ∃ g, p.gate c i src = some g ∧ ∀ (x : p.Pos) (a : p.Col), a.val < p.width i →
      ∀ (s : ℕ), s ≤ p.run.steps → ∀ b : Bool,
      let N := net L
      let T := p.run.steps
      ∃ C > (0 : ℝ), RowStats (M := N.nMat T) (fun _ z j =>
        let S := train L (N.W0 T z) (N.g0 T z) s
        (g.vt.vjpInput (g.env L S) (g.dy L S) b.toNat
          [x.val / p.run.seq,x.val % p.run.seq,p.width i * j.val + a.val]) ^ 2) C := by
  obtain ⟨hall,h⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨hk,hall⟩ := Bool.and_eq_true_iff.mp hall
  have he : (p.gate c i src).isSome := by simpa [op] using List.all_eq_true.mp h i (by simp)
  obtain ⟨g,hg⟩ := Option.isSome_iff_exists.mp he
  refine ⟨g,hg,?_⟩
  intro x a ha s hs b N T
  obtain ⟨C,hC,hS⟩ := g.edge_positive L x a ha hk hall hs b
  refine ⟨C,hC,?_⟩
  simp only [g.vjp L _ x a ha b]
  exact hS

#print axioms checked_joint

end TensorEngine.Core.AdamCompile.Plan
