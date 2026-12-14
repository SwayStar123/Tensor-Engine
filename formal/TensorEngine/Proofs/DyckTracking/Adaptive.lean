/- Simultaneous control of the signed empirical response over the rectangle of admissible shifts and scales. -/
import TensorEngine.Proofs.DyckTracking.Budget
import TensorEngine.Proofs.DyckTracking.Opening
import TensorEngine.Proofs.DyckTracking.Probe

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

variable (H : Step U K R k t) (b : Band U K R k t) {j : ℕ}
    (hj : j < k) (ha : U.skeleton.outputClass j = U.skeleton.outputClass k) (h0 : U.partners j = ∅)

include H hj ha h0 in
private lemma signed_size (p : ℕ) {A : ℝ} (hA : 0 ≤ A) :
    ∃ B : ℝ, 0 < B ∧ ∀ {I : Type} [Countable I] (v : I → ℕ), Tariff I v →
      ∀ (F : Region U K R → I → Row k → ℝ) (w : Region U K R → I → ℕ → ℝ),
      (∀ i l, Reads U outC (F i l)) → (∀ i l, Osc A p (w i l) (F i l)) →
      (∃ W : ℝ, ∀ i l r, w i l r ≤ W) →
      ∀ᶠ x in high U K R k, ∀ l,
        |emp x outC (tag j (F x.i l))| ≤ B * v l * gain x.i k j outC (w x.i l) := by
  obtain ⟨B,hB,hb⟩ := H.old.cancel p
  refine ⟨1+B*A,by positivity,?_⟩
  intro I _ v hv F w hr hf hw
  filter_upwards [H.prev.signed outC j hj ha h0 v hv A hA p F w hr hf hw 1 one_pos] with x hx l
  have hh : |pop x.i (tag j (F x.i l))| ≤ B*A * budget U x.i.val k j (w x.i l) :=
    hb x.i j hj h0 _ _ _ (hf x.i l)
  have he := budget_nonneg U x.i.val k j (hf x.i l).weights
  have hu : B*A ≤ B*A * (v l : ℝ) := le_mul_of_one_le_right (by positivity) (hv.one l)
  have h1 := hh.trans (mul_le_mul hu (le_add_of_nonneg_right (floor_pos x.i outC).le) he (by positivity))
  refine le_trans (le_of_eq (congrArg abs (sub_add_cancel _ (pop x.i (tag j (F x.i l)))).symm)) ?_
  exact (abs_add_le _ _).trans ((add_le_add (hx l) h1).trans_eq (by
    unfold gain
    ring))

variable {I : Type} [Countable I] {v : I → ℕ} (hv : Tariff I v)
  {p : ℕ} {A W : ℝ} (hA : 0 ≤ A)
  {F : Region U K R → I → Row (k+1) → ℝ} {w : Region U K R → I → ℕ → ℝ}
  (hr : ∀ i l, Reads U (U.skeleton.outputClass k) (F i l)) (hf : ∀ i l, Osc A p (w i l) (F i l))
  (hw : ∀ i l r, w i l r ≤ W) (hW : 0 ≤ W)

private lemma chain_link {x : Sample U K R k} {δ : ℝ} (hd : 0 < δ)
    {f : Row (k+1) → ℝ} (e : GridEdge) :
    emp x outC (tag j (probe x.i t δ f (upper e))) - emp x outC (tag j (probe x.i t δ f (lower e))) =
      δ * mesh e.1 * emp x outC (tag j (edgeTest x.i t δ f e)) := by
  rw [← emp_sub,← emp_mul]
  have he := mesh_pos e.1
  apply congrArg (emp x outC)
  funext u
  unfold tag edgeTest
  field_simp

include H b hj ha h0 hv hA hr hf hw hW

/-- Gain-weighted error for a data-dependent choice of the two kernel parameters. -/
theorem signed_movement :
    Accurate v (fun i l => gain i (k+1) j outC (w i l))
      (fun x : Sample U K R k => fun l =>
        emp x outC (tag j (smoothed U t (slopeHat x t) (scaleHat x) (F x.i l))) -
          emp x outC (tag j (Q x.i (F x.i l)))) := by
  intro ε he
  obtain ⟨B,hB,hb⟩ := signed_size H hj ha h0 (moveDegree b p) (moveCost_nonneg b hA p)
  obtain ⟨D,hD,hg⟩ := move_gain H b hj hW
  obtain ⟨δ,hd,hs,hc⟩ := choose_tol (lt_min (by norm_num : (0:ℝ) < 1/2) b.low) he (2*B*D)
  let G := fun i (z : I × GridEdge) => edgeTest i t δ (F i z.1) z.2
  let W' := fun i (z : I × GridEdge) => movedTwice i k t (w i z.1)
  have hT := hb _ (hv.prod edge_tariff) G W'
    (fun i z => edge_reads H (hr i z.1) i δ z.2)
    (fun i z => edge_osc b i hd hs (hf i z.1) z.2)
    ⟨_,fun i z => move_bounded b (hf i z.1).weights (hw i z.1) i⟩
  filter_upwards [hT,H.ready hd] with x hx h l
  let g := gain x.i (k+1) j outC (w x.i l)
  have hpos : 0 ≤ g := (floor_pos x.i outC).le.trans (gain_floor _ _ _ _ (hf x.i l).weights)
  have hle := hg x.i _ (hf x.i l).weights (hw x.i l)
  let L := B * D * δ * v l * g
  let Y := fun z => emp x outC (tag j (probe x.i t δ (F x.i l) z))
  have hz (e : GridEdge) : |Y (upper e) - Y (lower e)| ≤ L * mesh e.1 * cost e := by
    unfold Y
    rw [chain_link hd,abs_mul,abs_of_pos (mul_pos hd (mesh_pos _))]
    have h' := (hx (l,e)).trans (mul_le_mul_of_nonneg_left hle (by positivity))
    refine (mul_le_mul_of_nonneg_left h' (mul_pos hd (mesh_pos e.1)).le).trans_eq ?_
    dsimp only [L,g]
    push_cast
    ring
  obtain ⟨z,hz',h₁,h₂⟩ := ready_point h hd
  have ht := chain_bound (B := L) (by
    unfold L
    positivity) hz
    (probe_lip b H ha hd hs ⟨hr x.i l,(hf x.i l).meas,(hf x.i l).growth⟩ hA x) hz'
  unfold Y at ht
  rw [probe_zero H,probe,h₁,h₂] at ht
  exact ht.trans ((le_of_eq (by
    unfold L
    ring)).trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right hc (Nat.cast_nonneg (v l))) hpos))

omit hW in
private lemma fixed_kernel :
    Accurate v (fun i l => gain i (k+1) j outC (w i l))
      (fun x : Sample U K R k => fun l => follows x outC (tag j (Q x.i (F x.i l)))) := by
  obtain ⟨V,d,l,S,ht⟩ := H.next.steps k (Nat.lt_succ_self _)
  let W' := fun i r m => w i r m + transfer U i.val k m * w i r k
  have hb (i r m) : W' i r m ≤ W + b.B*W := by
    have hc : transfer U i.val k m ≤ b.B := by
      rw [H.link.transfer H.adm H.bound]
      exact (mul_le_of_le_one_right (refocus_nonneg _ _ _ _) (touched_le _ _ _)).trans
        ((le_add_of_nonneg_right (floor_pos i outC).le).trans (b.mass i))
    exact add_le_add (hw _ _ _) (mul_le_mul hc (hw _ _ _) ((hf i r).weights _) (zero_le_one.trans b.big))
  have hg (i r) : Osc (A * |stepCost V S l p|) (d*(p+1)) (W' i r) (Q i (F i r)) := by
    have h := ht.channel i
    rw [abs_of_nonneg (stepCost_nonneg h.nonneg (h.scale.trans h.high) h.low p)]
    exact kernel_osc h (hf i r)
  intro ε he
  filter_upwards [H.prev.signed outC j hj ha h0 v hv _ (by positivity) _ _
    W' (fun i r => H.Q_reads i (hr i r)) hg ⟨_,hb⟩ ε he] with x hx r
  simpa only [gain,W',budget_step U x.i.val hj] using hx r

omit hv hA hr hf hw hW in
theorem live_signed : Signed U K R (k+1) outC j := by
  intro I _ v hv A hA p F w hr hf hw
  obtain ⟨W,hw⟩ := hw
  have hb (i l r) : w i l r ≤ |W| := (hw i l r).trans (le_abs_self _)
  have hg (i l) : Test U outC A (p+1) (tag j (F i l)) :=
    (show Test U outC A p (F i l) from ⟨hr i l,(hf i l).meas,(hf i l).growth⟩).tagged ha
  refine H.advance b hv hA hg (fun i l => gain_floor i _ _ _ (hf i l).weights) ?_
  have htag (f : Row (k+1) → ℝ) (m : Row k → ℝ) (s) :
      kernel m s (tag j f) = tag j (kernel m s f) := by
    funext u
    have he (y) : eg (append u y) j = eg u j :=
      (GenX.NonSmooth.eg_snoc_lt u y ⟨j,hj⟩).trans (eg_of_lt u ⟨j,hj⟩).symm
    simp only [kernel,tag,he,integral_const_mul]
  intro ε he
  filter_upwards [fixed_kernel H b hj ha h0 hv hA hr hf hw _ (half_pos he),
    signed_movement H b hj ha h0 hv hA hr hf hb (abs_nonneg W) _ (half_pos he)] with x hx hy l
  rw [common,smoothed,htag,H.pop_kernel _ (hg x.i l).meas ⟨_,_,(hg x.i l).growth⟩,htag]
  refine (abs_sub_le _ (emp x outC (tag j (Q x.i (F x.i l)))) _).trans ?_
  exact (add_le_add (hy l) (hx l)).trans_eq (by ring)

end TensorEngine.DyckTracking
