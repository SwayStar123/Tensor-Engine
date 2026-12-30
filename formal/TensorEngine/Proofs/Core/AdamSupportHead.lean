/- The compiler takes a masked softmax in the padded address space.
   For a fixed batch the sign test need only find one *unused* real
   column, even when repetitions make sites ≥ classes. -/
import TensorEngine.Proofs.Core.AdamSupportStream
import TensorEngine.Proofs.TrainedSupport.ScheduledHead

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : Frame p) {s : ℕ} {i j : p.Key}

namespace CE

variable (C : CE p i)

def last : p.Col :=
  ⟨min (p.width C.r - 1) (p.cap - 1), by have := p.zero.isLt; omega⟩

def col (v : p.Col) : p.Tile := (C.r,v,p.zero)

lemma free (v : p.Col) : L.N.vinit (L.key (C.col v)) = none := by
  rw [L.init]
  simp [vstart, col, C.op]

def error (s : ℕ) (x : p.Pos) (v : p.Col) :=
  (((1 / (p.run.ids.size : ℚ) : ℚ) : ℝ)) *
    (Ops.causalSoftmaxRow C.last (fun j => moment L s (C.r,x,j,.aux p.zero)) v -
      if v.val = L.data.run.targets.getD x.val 0 then 1 else 0)

def score (s : ℕ) (x : p.Pos) (v : p.Col) :=
  if v.val < p.width C.r then coef p C.r * C.error L s x v else 0

lemma score_oriented (s : ℕ) (x : p.Pos) {v : p.Col} (hv : v.val < p.width C.r)
    (hy : v.val ≠ L.data.run.targets.getD x.val 0) : 0 < C.score L s x v * coef p C.r := by
  rw [score, ite_eq_left hv, error, ite_eq_right hy, sub_zero, causalSoftmaxRow_expW _ _ 0]
  have h : v ≤ C.last := Fin.le_def.mpr (by unfold last; dsimp; omega)
  have hn : 0 < p.run.ids.size := Nat.zero_lt_of_lt x.isLt
  rw [mul_right_comm]
  refine mul_pos (mul_self_pos.mpr (coef_ne C.ne)) (mul_pos (by positivity) (div_pos ?_ (expW_sum_pos _ _ _ _)))
  rw [expW, ite_eq_left h]
  exact Real.exp_pos _

/-- At later panels the selected class can be the target. Its score
    then has the opposite sign, but cannot vanish. -/
lemma score_ne (s : ℕ) (x : p.Pos) {v : p.Col} (hv : v.val < p.width C.r) :
    C.score L s x v ≠ 0 := by
  by_cases hy : v.val = L.data.run.targets.getD x.val 0
  · rw [score, ite_eq_left hv, error, ite_eq_left hy, causalSoftmaxRow_expW _ _ 0]
    have hn : 0 < p.run.ids.size := Nat.zero_lt_of_lt x.isLt
    refine mul_ne_zero (coef_ne C.ne) (mul_ne_zero (by positivity)
      (sub_ne_zero.mpr ((div_lt_one (expW_sum_pos _ _ _ _)).mpr ?_).ne))
    have hc := C.classes
    have hf := C.fits
    let j : p.Col := ⟨if v.val = 0 then 1 else 0, by split <;> omega⟩
    have hj : j ≠ v := by rw [Ne, Fin.ext_iff]; unfold j; dsimp; split <;> omega
    have hw : j ≤ C.last := Fin.le_def.mpr (by unfold j last; dsimp; split <;> omega)
    rw [← add_sum_erase _ _ (mem_univ v), lt_add_iff_pos_right]
    apply lt_of_lt_of_le _ (single_le_sum (fun k _ => expW_nonneg _ _ _ k _) (mem_erase.mpr ⟨hj,mem_univ j⟩))
    rw [expW, ite_eq_left hw]
    exact Real.exp_pos _
  exact left_ne_zero_of_mul (C.score_oriented L s x hv hy).ne'

lemma cot_eq (hs : s ≤ p.run.steps) (x : p.Pos) (v : p.Col) (ξ : Noise L) :
    cotan L s C.r x v ξ = C.error L s x v := by
  unfold cotan
  erw [row L ξ (a := (C.r,x,v,.cot)) (e := L.data.cot C.r x v) rfl]
  erw [cot, ite_eq_left (by simp [data_layer,C.op]), scaled]
  change _ * ((Ops.causalSoftmaxRow C.last
    (fun j => L.N.momR (L.N.limitTape L.σ p.run.steps ξ).2 s (L.tag (C.r,x,j,.aux p.zero))) v -
    (if v.val = L.data.run.targets.getD x.val 0 then 1 else 0)) * 1) = _
  simp only [Net.mom_constW L.σ hs _ ξ 0, mul_one]
  rfl

def pull (s : ℕ) (x : p.Pos) (ξ : Noise L) :=
  ∑ v, C.score L s x v * weight L s (C.col v) ξ

lemma pull_eq (h : (p.layer i).op ≠ .readout) (hs : s ≤ p.run.steps) (x : p.Pos) (ξ : Noise L) :
    cotan L s i x p.zero ξ = C.pull L s x ξ := by
  rw [single L ξ h C.only]
  have he : L.data.code (C.r,x,p.zero,.edge false) = .row (scale (p.layer C.r).group.scale
      (total (p.width C.r) fun v => .mul (.vec (C.col v)) (L.data.incoming C.r x v))) := by
    have := C.op
    simp only [code, edge, data_layer]
    split <;> first | rfl | grind
  unfold edgeAt pull
  dsimp only
  erw [row L ξ he, scaled, total_eq, mul_sum]
  refine sum_congr rfl fun v _ => ?_
  rw [score]
  split
  · erw [mul, vec, show ev L s (L.data.incoming C.r x v) ξ = cotan L s C.r x v ξ from rfl, C.cot_eq L hs]
    unfold coef
    ring
  · simp

lemma fresh (A : Streams L j) (x : p.Pos) (v : p.Col) : (A.S x).emb ≠ L.key (C.col v) := by
  intro h
  have he := A.lookup x _ h
  rw [col, C.op] at he
  contradiction

def head (N : Norm p i) : (N.sites L 1).Head where
  k := p.cap
  col := fun v => L.key (C.col v)
  free := C.free L
  inj := fun _ _ h => (Prod.mk.inj (Prod.mk.inj (L.inj h)).2).1
  fresh := C.fresh L (N.path.streams L)
  coeff := C.score L

lemma gradient (N : Norm p i) :
    ∀ t < p.run.steps, L.active t → (N.sites L 1).GradientAt L.σ t ((C.head L N).pullW L.σ t) := by
  apply N.gradient L
  intro t ht x ξ
  rw [one_mul]
  exact C.pull_eq L (by rw [N.op]; decide) ht.le x ξ

include C in
/-- Without a final gain, each token can choose its own non-target
    column. No unused class across the *whole batch* is needed. -/
lemma direct (hk : L.N.Retained L.σ s) (h : (p.layer i).op ≠ .readout) (hs : s ≤ p.run.steps) (x : p.Pos) :
    ∃ ξ, cotan L s i x p.zero ξ ≠ 0 := by
  have hw := C.classes
  have hc := C.fits
  let v : p.Col := ⟨if L.data.run.targets.getD x.val 0 = 0 then 1 else 0, by split <;> omega⟩
  have hv := C.score_ne L s x (v := v) (by unfold v; dsimp; split <;> omega)
  classical
  let w : L.Vec → ℝ := fun k => if k = L.key (C.col v) then 1 else 0
  let R := Net.rayW L.σ L.poly L.wf (T := p.run.steps) w 0 0
  have H := Net.Slope.sum (F := fun u r => C.score L s x u * weight L s (C.col u) (R.pt r))
    (fun u => (R.vec L.poly s (C.free L u)).mul _)
  have hn : (∑ u, C.score L s x u * (L.N.retainV L.σ s (L.key (C.col u)) * w (L.key (C.col u)))) ≠ 0 := by
    simpa [w, L.inj.eq_iff, col] using mul_ne_zero hv (hk.2 (L.key (C.col v)))
  obtain ⟨r, hr⟩ := (H.eventually_ne hn).exists
  exact ⟨R.pt r, by rw [C.pull_eq L h hs]; exact hr⟩

end CE

end TensorEngine.Core.AdamCompile.Plan.Support
