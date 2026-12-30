/- Build the trained-support certificate. The scale of V is in its
   transpose input, hence in dy's coefficients. The U scale
   is in the norm sites, hence inverted on the whole reverse bank. -/
import TensorEngine.Proofs.Core.AdamSupportTail
import TensorEngine.Proofs.TrainedSupport.Scheduled

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : p.Library) {s : ℕ} {i j : p.Key}

variable {f : Fork p i} (r : Residual f) (x : p.Pos) (a : p.Col) (ha : a.val < p.width i)

namespace Residual

def bank (f : Fork p i) (x : p.Pos) :=
  join L (reverseMix L f.right x p.zero (coef p f.u)⁻¹)
    (reverseMix L f.left x p.zero (coef p f.u)⁻¹)

include ha in
lemma bank_pos : 0 < (bank L f x).coeff (finSumFinEquiv (Sum.inl a)) := by
  have hw := ha.trans_le f.actual.2.2.2.1
  simp only [bank, join, Function.comp_apply, reverseMix]
  erw [Equiv.symm_apply_apply]
  simpa only [Sum.elim_inl, ite_eq_left hw] using inv_pos.mpr (coef_pos f.su)

def branch (r : Residual f) (a : p.Col) (ha : a.val < p.width i) :
    (net L).Channel p.run.ids.size true where
  row := bank L f
  pick := fun y => ⟨finSumFinEquiv (Sum.inl a), (bank_pos L y a ha).ne', by
    intro k hk
    obtain ⟨j,rfl⟩ := (finSumFinEquiv (m := p.cap) (n := p.cap)).surjective k
    simp only [bank, join, Function.comp_apply, reverseMix] at hk
    erw [Equiv.symm_apply_apply, Equiv.symm_apply_apply] at hk
    cases j with
    | inl l =>
      have he : l = a := (Prod.mk.inj (Prod.mk.inj hk).2).1
      subst l
      rfl
    | inr l => exact (r.distinct (Prod.mk.inj hk).1.symm).elim⟩
  key := (f.v,a,p.zero)
  shared := fun _ => by
    simp only [bank, join, Function.comp_apply, reverseMix]
    erw [Equiv.symm_apply_apply]
    rfl
  pos := fun y => bank_pos L y a ha

lemma gradient : (r.mid.sites L (coef p f.u)).GradientW p.schedule
    (fun s y => ((r.branch L a ha).row y).outW p.schedule p.run.steps s) := by
  apply r.mid.gradient L
  intro t _ y ξ
  rw [pair L ξ (by rw [r.mid.op]; decide) r.both]
  change _ = _ * (bank L f y).outW p.schedule p.run.steps t ξ
  rw [bank, join_out, reverse_out L _ _ _ _ ξ false, reverse_out L _ _ _ _ ξ false]
  have := (coef_pos f.su).ne'
  field_simp

lemma vjp (ξ : Noise L) :
    P L 0 ((r.branch L a ha).src x) ξ =
      ((f.dy L a).row x).outW p.schedule p.run.steps 0 ξ *
        Ops.silu (((f.actChan L a).row x).outW p.schedule p.run.steps 0 ξ) := by
  have he : (r.branch L a ha).src x = (scale (p.layer f.v).group.scale
      (p.incoming f.v x a)).lower L.floors := by
    simp only [Net.Channel.src, branch, bank, join, Function.comp_apply, reverseMix]
    erw [Equiv.symm_apply_apply]
    rfl
  rw [he, f.dy_eq, f.active_eq]
  change ev L 0 (scale _ _) ξ = _
  rw [scaled]
  change coef p f.v * cotan L 0 f.v x a ξ = _
  rw [single L ξ (by rw [f.right]; decide) r.rev, gate_back L ξ f.mul f.active,
    act_eq L ξ f.silu f.arg, mul_assoc]

def endPull := r.path.pull L (by rw [f.down]; decide)

private def assemble (M : (net L).Channel p.run.ids.size false)
    (src : ∀ t ≤ p.run.steps, P L t (M.src x) = (r.mid.sites L (coef p f.u)).normW p.schedule t x) :
    (net L).GatedW p.schedule p.run.steps where
  mid := r.mid.sites L (coef p f.u)
  i := x
  act := f.actChan L a
  lin := M.row x
  dy := f.dy L a
  pl := M.pick x
  ms := fun t _ => r.mid.positive L (coef_pos f.su) t
  xa := by
    intro t ht y
    funext ξ
    exact (fwd_in L f.left y a f.fu f.first ξ).trans (r.mid.norm_eq L ht _ y ξ)
  xl := src
  branchBack := r.branch L a ha
  mg := r.gradient L a ha
  vjp := fun y => r.vjp L y a ha
  last := (r.endPull L).N.sites L 1
  head := (r.endPull L).C.head L (r.endPull L).N
  fg := (r.endPull L).C.gradient L (r.endPull L).N
  p := id
  v := (r.endPull L).v
  sign := 1
  first := fun y => mul_pos ((r.endPull L).sign 0 y) one_pos
  fs := (r.endPull L).N.positive L one_pos 0
  score := fun t _ => ((r.endPull L).sign t x).ne'
  α := fun t y => coef p f.d * rms L t (r.endPull L).last y
  main := fun t _ y => mul_pos (coef_pos f.sd) (rms_pos L t _ y)
  rest := fun t y ξ => coef p f.d * (r.endPull L).rest t y ξ
  skip := fun t ht y => .mul _ ((r.endPull L).skip t ht y)
  xd := by
    intro t ht y
    funext ξ
    refine (bwd_in L f.down y a f.wd (coef_pos f.sv) ξ).trans ?_
    erw [(r.endPull L).eq _ ht, mul_add, ← mul_assoc]
    rfl

/-- Every hypothesis of Gated with the actual V pick. -/
def gated (shared : (p.layer f.u).group.scale = (p.layer f.v).group.scale) :
    (net L).GatedW p.schedule p.run.steps :=
  r.assemble L x a ha (f.linChan L a) (by
    intro t ht
    funext ξ
    refine (fwd_in L f.right x a f.fv f.second ξ).trans ?_
    have he : coef p f.v = coef p f.u := by rw [coef, coef, shared]
    rw [he]
    exact r.mid.norm_eq L ht _ x ξ)

/- norm_live and dy_hits do not use the lin field. Instantiate them
    with U itself as the second projection. This is *not* support for
    V: we prove that separately with V's own input, key and multiplier. -/
include r ha in
lemma live (hk : (net L).Retained p.schedule s) (hs : s ≤ p.run.steps) :
    (∃ ξ, val L s f.m x p.zero ξ ≠ 0) ∧ ((f.dy L a).row x).HitsW p.schedule p.run.steps s := by
  let B := r.assemble L x a ha (f.actChan L a) (by
    intro t ht
    funext ξ
    exact (fwd_in L f.left x a f.fu f.first ξ).trans (r.mid.norm_eq L ht _ x ξ))
  obtain ⟨ξ,hu⟩ := B.norm_live (poly L) (wf L) hs (hk.2 _) (hk.2 _)
  have hn : coef p f.u * val L s f.m x p.zero ξ ≠ 0 :=
    ne_of_eq_of_ne (r.mid.norm_eq L hs _ x ξ) hu
  exact ⟨⟨ξ,right_ne_zero_of_mul hn⟩,B.dy_hits (poly L) (wf L) hs (hk.1 _) (hk.2 _) (hk.2 _)⟩

include r ha in
/-- Exact obstruction to xa and xl for these picks, not a failure of support. -/
theorem sources_iff (hk : (net L).Retained p.schedule s) (hs : s ≤ p.run.steps) :
    P L s ((f.actChan L a).src x) = P L s ((f.linChan L a).src x) ↔
      (p.layer f.u).group.scale = (p.layer f.v).group.scale := by
  have eq (ξ : Noise L) := fwd_in L f.left x a f.fu f.first (s := s) ξ
  have eq' (ξ : Noise L) := fwd_in L f.right x a f.fv f.second (s := s) ξ
  change P L s ((fwd L f.left a f.fu).src x) = P L s ((fwd L f.right a f.fv).src x) ↔ _
  constructor
  · intro h
    obtain ⟨ξ,hξ⟩ := (r.live L x a ha hk hs).1
    have hc : coef p f.u = coef p f.v :=
      mul_right_cancel₀ hξ ((eq ξ).symm.trans ((congrFun h ξ).trans (eq' ξ)))
    unfold coef at hc
    exact_mod_cast hc
  · intro h
    funext ξ
    rw [eq, eq', coef, coef, h]

end Residual

/-- Not just some Gated subgraph. At every trained step the two
    factors are the wire siblings and dy is a fixed positive multiple
    of this site's full cotangent. The same fork works across the batch. -/
theorem gated_sound (ok : p.supportsGated i) :
    ∃ f : Fork p i, ∀ (x : p.Pos) (a : p.Col), a.val < p.width i →
      ∃ B : (net L).GatedW p.schedule p.run.steps, ∀ s ≤ p.run.steps, ∀ ξ,
        Ops.silu ((B.act.row B.i).outW p.schedule p.run.steps s ξ) = val L s f.act x a ξ ∧
        B.lin.outW p.schedule p.run.steps s ξ = val L s f.v x a ξ ∧
        (B.dy.row B.i).outW p.schedule p.run.steps s ξ = coef p f.v * cotan L s i x a ξ := by
  unfold supportsGated gatedAt at ok
  have h := (Bool.and_eq_true_iff.mp ok).2
  split at h
  · next g R _ =>
    refine ⟨g,fun y z hz => ⟨R.gated L y z hz (eq_of_beq h),fun t _ ξ => ⟨?_,g.linear_eq L y z ξ,g.dy_eq L y z ξ⟩⟩⟩
    rw [act_eq L ξ g.silu g.arg]
    exact congrArg Ops.silu (g.active_eq L y z ξ)
  · contradiction

end TensorEngine.Core.AdamCompile.Plan.Support
