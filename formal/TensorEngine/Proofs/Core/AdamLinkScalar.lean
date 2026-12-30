/- Scalar instructions: each pair below is exactly Fn.apply and its
   partials applied to the two incoming columns. -/
import TensorEngine.Proofs.Core.AdamLinkAlgebra
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link

open Term
variable {W : Type} [Scope W] {x y z : W → Jet} {ε : ℝ} {a b c : Grade}

def Uses (f : Floor) (ε : ℝ) : Prop :=
  0 < ε ∧ match f with | .runtime => True | .fixed q _ => ε = (q : ℝ)

theorem literal {f : Floor} (hf : Uses f ε) (q : ℚ) :
    Good ε (fun _ : W => ⟨ofRat q,0,true⟩) (litType f q) := by
  rw [Netsor.ofRat_real]
  cases f <;> simp only [litType,beq_iff_eq] <;> split_ifs <;>
    simp_all [Good,Static,Uses]
  all_goals exact ⟨q, by simp_all⟩

theorem literal_floor {f : Floor} (hf : Uses f ε) (q : ℚ) (ok : litType f q = .floor) :
    (ofRat q : ℝ) = ε := by
  rw [Netsor.ofRat_real]
  cases f <;> simp only [litType,beq_iff_eq] at ok <;> split_ifs at ok
  all_goals simp_all [Uses]

theorem buffer {f : Floor} (_ok : bufferOK f) :
    Good ε (fun _ : W => ⟨ε,0,true⟩) .floor := fun _ => rfl

theorem Good.keep (hx : Good ε x a) (ha : a.reg) : Good ε x (Link.keep a) := by
  unfold Link.keep
  split
  · exact hx.fixed ‹_›
  · exact hx.reg ha

theorem plus (hx : Good ε x a) (hy : Good ε y b) (ha : a.reg) (hb : b.reg) :
    Good ε (fun w => ⟨(x w).x+(y w).x,1*(x w).d + (1*(y w).d+0),true⟩) (plusType a b) := by
  simp only [one_mul,add_zero]
  have X := hx.reg ha
  have Y := hy.reg hb
  have h : Reg (fun w => ⟨(x w).x+(y w).x,(x w).d+(y w).d,true⟩) :=
    ⟨X.val.add Y.val,X.der.add Y.der,fun _ => rfl⟩
  unfold plusType
  split
  · rename_i he
    refine ⟨h,fun w => ?_⟩
    simp at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · simp [show y w = _ from (show Static y ε from hy) w, (show _ ∧ ∀ w, 0 ≤ (x w).x from hx).2 w]
    · simp [show x w = _ from (show Static x ε from hx) w, (show _ ∧ ∀ w, 0 ≤ (y w).x from hy).2 w]
  split
  · rename_i he
    obtain ⟨e,he⟩ := Bool.and_eq_true_iff.mp he
    obtain ⟨u,hu⟩ := hx.fixed e
    obtain ⟨v,hv⟩ := hy.fixed he
    exact ⟨u+v,fun w => by simp [hu w,hv w]⟩
  · exact h

theorem times (hx : Good ε x a) (hy : Good ε y b) (ha : a.reg) (hb : b.reg)
    {same : Bool} (hs : same → x = y) :
    Good ε (fun w => ⟨(x w).x*(y w).x,(y w).x*(x w).d + ((x w).x*(y w).d+0),true⟩)
      (timesType a b same) := by
  simp only [add_zero]
  have X := hx.reg ha
  have Y := hy.reg hb
  have h : Reg (fun w => ⟨(x w).x*(y w).x,(y w).x*(x w).d+(x w).x*(y w).d,true⟩) :=
    ⟨X.val.mul Y.val,(Y.val.mulD X.der).add (X.val.mulD Y.der),fun _ => rfl⟩
  unfold timesType
  split
  · rename_i he
    obtain ⟨e,he⟩ := Bool.and_eq_true_iff.mp he
    obtain ⟨u,hu⟩ := hx.fixed e
    obtain ⟨v,hv⟩ := hy.fixed he
    exact ⟨u*v,fun w => by simp [hu w,hv w]⟩
  split
  · exact ⟨h,fun w => by rw [hs ‹_›]; exact mul_self_nonneg _⟩
  · exact h

theorem minus (hx : Good ε x a) (hy : Reg y) (ha : a.visible) :
    Good ε (fun w => ⟨(x w).x-(y w).x,1*(x w).d + (-1*(y w).d+0),(x w).live⟩)
      (if a == .masked then .masked else .plain) := by
  have X := hx.visible ha
  simp only [one_mul,neg_mul,add_zero]
  split
  · exact ⟨X.val.sub hy.val,X.der.add hy.der.neg,X.on⟩
  · exact ⟨X.val.sub hy.val,X.der.add hy.der.neg,(hx.reg (by simp_all [Grade.visible])).live⟩

theorem negative (hx : Good ε x a) (ha : a.reg) :
    Good ε (fun w => ⟨-(x w).x,-1*(x w).d+0,true⟩) (keep a) := by
  simp only [neg_mul,one_mul,add_zero,keep]
  split
  · obtain ⟨v,hv⟩ := hx.fixed ‹_›
    exact ⟨-v,fun w => by simp [hv w]⟩
  · exact ⟨(hx.reg ha).val.neg,(hx.reg ha).der.neg,fun _ => rfl⟩

theorem square (h : Reg x) :
    Good ε (fun w => ⟨(x w).x*(x w).x, (↑(2:ℕ) : ℝ)*(x w).x*(x w).d+0,true⟩) .nn := by
  simp only [add_zero]
  exact ⟨⟨h.val.mul h.val,((R.lit _).mul h.val).mulD h.der,fun _ => rfl⟩,fun _ => mul_self_nonneg _⟩

theorem root (he : 0 < ε) (h : Good ε x .raised) :
    Good ε (fun w => ⟨Real.sqrt (x w).x,1 / ((↑(2:ℕ) : ℝ)*Real.sqrt (x w).x)*(x w).d+0,true⟩) .raisedRoot := by
  unfold Good at h
  have u := h.1.val.invRoot he h.2
  simp only [add_zero]
  refine ⟨⟨?_,R.mulD ?_ h.1.der,fun _ => rfl⟩,u⟩
  · convert h.1.val.mul u using 1
    funext w
    have hz := he.trans_le (h.2 w)
    have hq := Real.sq_sqrt hz.le
    field_simp
    exact hq
  · convert u.div 2 using 1
    funext w
    push_cast
    ring

theorem inverseRoot (he : 0 < ε) (h : Good ε x .raised) :
    Reg (fun w => ⟨1 / Real.sqrt (x w).x,
      (-(1 / Real.sqrt (x w).x) / ((↑(2:ℕ) : ℝ)*(x w).x))*(x w).d+0,true⟩) := by
  unfold Good at h
  have u := h.1.val.invRoot he h.2
  simp only [add_zero]
  refine ⟨u,R.mulD ?_ h.1.der,fun _ => rfl⟩
  convert ((u.mul u).mul u).neg.div 2 using 1
  funext w
  have hz := he.trans_le (h.2 w)
  have hq := Real.sq_sqrt hz.le
  push_cast
  field_simp
  nlinarith

def quotient (x y : Jet) : Jet :=
  ⟨x.x / y.x,1/y.x*x.d + (-(x.x/y.x)/y.x*y.d+0),true⟩

theorem quotient_reg (h : Reg x) (g : Reg y) (hi : R fun w => 1 / (y w).x) :
    Reg (fun w => quotient (x w) (y w)) := by
  have u : R (fun w => (x w).x / (y w).x) := by simpa [div_eq_mul_inv] using h.val.mul hi
  have v : R (fun w => -((x w).x / (y w).x) / (y w).x) := by simpa [div_eq_mul_inv] using u.neg.mul hi
  refine ⟨u,?_,fun _ => rfl⟩
  simp only [quotient,add_zero]
  exact (hi.mulD h.der).add (v.mulD g.der)

theorem divide (hx : Good ε x a) (ha : a.reg) (hy : Good ε y b) (hb : b.fixed) :
    Good ε (fun w => quotient (x w) (y w)) (keep a) := by
  obtain ⟨v,hv⟩ := hy.fixed hb
  unfold keep
  split
  · obtain ⟨u,hu⟩ := hx.fixed ‹_›
    exact ⟨u/v,fun w => by simp [quotient,hu w,hv w]⟩
  · exact quotient_reg (hx.reg ha) hv.reg ⟨Programs.AdamNet.LocalHead.const (1/v),fun w => by dsimp only; rw [hv w]; rfl⟩

def select (x y z : Jet) : Jet :=
  ⟨if nonzero x.x then y.x else z.x, 0*x.d +
    ((if nonzero x.x then 1 else 0)*y.d + ((if nonzero x.x then 0 else 1)*z.d+0)),
    if nonzero x.x then y.live else z.live⟩

lemma select_eq (u v r : Jet) : select u v r = if nonzero u.x then v else r := by
  unfold select
  split <;> simp

theorem branching (hx : Good ε x a) (hy : Good ε y b) (hz : Good ε z c)
    (ha : a.fixed) (hb : b.reg) (hc : c.reg) :
    Good ε (fun w => select (x w) (y w) (z w))
      (if b.fixed && c.fixed then .constant else .plain) := by
  obtain ⟨u,hu⟩ := hx.fixed ha
  simp only [select_eq,hu _]
  by_cases h : nonzero u
  · simp only [h,↓reduceIte]
    split
    · rename_i e; exact hy.fixed (Bool.and_eq_true_iff.mp e).1
    · exact hy.reg hb
  · simp only [ite_eq_right h]
    split
    · rename_i e; exact hz.fixed (Bool.and_eq_true_iff.mp e).2
    · exact hz.reg hc

theorem hide (hx : Good ε x a) (hy : Reg y) (hz : Good ε z .hole) (ha : a.fixed) :
    Visible (fun w => select (x w) (y w) (z w)) := by
  obtain ⟨u,hu⟩ := hx.fixed ha
  simp only [select_eq,hu _]
  by_cases h : nonzero u
  · simp only [h,↓reduceIte]
    exact ⟨hy.val,hy.der,true,hy.live⟩
  · have hh : ∀ w, z w = ⟨0,0,false⟩ := hz
    simp only [ite_eq_right h,hh]
    exact ⟨R.lit _,D.zero,false,fun _ => rfl⟩

end TensorEngine.Core.AdamCompile.Link
