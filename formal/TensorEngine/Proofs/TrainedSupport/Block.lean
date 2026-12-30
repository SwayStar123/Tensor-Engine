/- Trained SwiGLU inside a residual stack. The interface consists of row
   identities, shared matrix tiles, a common-sign initial readout column and scalar
   side conditions. No Gram, support or gradient-independence hypothesis. -/
import TensorEngine.Proofs.TrainedSupport.First

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

namespace Mix

variable {b : Bool} (m : net.Mix b)

/-- Sum of the tile outputs, in the executed expression language. -/
def expr : RE Tag Vec := RE.sum fun i => RE.smul (m.coeff i) (.row (m.tag i))

omit [Fintype Vec] [Fintype Mat] in
lemma poly : m.expr.Poly := by
  intro i
  refine ⟨⟨|m.coeff i|, abs_nonneg _, fun x y => ?_⟩, trivial⟩
  rw [← mul_sub, abs_mul]

lemma expr_eq (T t : ℕ) (ξ : net.Noise T) : net.productRow T t m.expr ξ = m.out T t ξ := rfl

end Mix

/-- One isolated nonzero tile per site, tied across the batch. -/
structure Channel (net : Net Tag Mat Vec) (n : ℕ) (b : Bool) where
  row : Fin n → net.Mix b
  pick : ∀ i, (row i).Pick
  key : Mat
  shared : ∀ i, (row i).key (pick i).i = key
  pos : ∀ i, 0 < (row i).coeff (pick i).i

namespace Channel

variable {b : Bool} {n : ℕ} (C : net.Channel n b)

def src (i : Fin n) := (C.row i).input (C.pick i).i

def select (k : Mat) : ℝ := by
  classical
  exact if k = C.key then 1 else 0

lemma lead (i : Fin n) (ξ : net.Noise T) :
    (C.row i).lead 0 C.select (fun _ => ξ) =
      (C.row i).coeff (C.pick i).i * net.productRow T 0 (C.src i) ξ :=
  Mix.at_key (C.pick i) (C.shared i) (by simp [select]) (fun l h => by simp [select, h]) _

end Channel

/-- Site equations needed for one hidden tile and one residual-stream tile.
    Only these selected connections need positive coefficients; every other
    tile and every learned shift is retained. -/
structure Gated (net : Net Tag Mat Vec) (T : ℕ) where
  mid : net.Sites T
  i : Fin mid.n
  act : net.Channel mid.n false
  lin : net.Mix false
  dy : net.Channel mid.n true
  pl : lin.Pick
  ms : ∀ s ≤ T, ∀ j, 0 < mid.scale s j
  xa : ∀ s ≤ T, ∀ j, net.productRow T s (act.src j) = mid.norm s j
  xl : ∀ s ≤ T, net.productRow T s (lin.input pl.i) = mid.norm s i
  branchBack : net.Channel mid.n true
  mg : mid.Gradient fun s j => (branchBack.row j).out T s
  vjp : ∀ j ξ, net.productRow T 0 (branchBack.src j) ξ =
    (dy.row j).out T 0 ξ * Ops.silu ((act.row j).out T 0 ξ)
  last : net.Sites T
  head : last.Head
  fg : last.Gradient head.pull
  p : Fin mid.n → Fin last.n
  v : Fin head.k
  sign : ℝ
  first : ∀ j, 0 < head.coeff 0 j v * sign
  fs : ∀ j, 0 < last.scale 0 j
  score : ∀ s ≤ T, head.coeff s (p i) v ≠ 0
  α : ℕ → Fin mid.n → ℝ
  main : ∀ s ≤ T, ∀ j, 0 < α s j
  rest : ℕ → Fin mid.n → net.Noise T → ℝ
  skip : ∀ s ≤ T, ∀ j, net.Skip T s (head.col v) (rest s j)
  xd : ∀ s ≤ T, ∀ j, net.productRow T s (dy.src j) = head.cot (p j) s (α s j) (rest s j)

namespace Gated

variable (B : net.Gated T) (hp : net.Poly) (hw : net.WF)
include hp hw

lemma dy_hits (ht : t ≤ T) : (B.dy.row B.i).Hits T t := by
  have h0 : (∑ j, B.last.scale 0 j * B.head.coeff 0 j B.v) ≠ 0 := by
    intro h
    have H : 0 < (∑ j, B.last.scale 0 j * B.head.coeff 0 j B.v) * B.sign := by
      rw [sum_mul]
      exact sum_pos (fun j _ => by rw [mul_assoc]; exact mul_pos (B.fs j) (B.first j))
        ⟨B.p B.i, mem_univ _⟩
    simp [h] at H
  refine (B.dy.row B.i).hits (B.dy.pick B.i) ?_
  change ∃ ξ, net.productRow T t (B.dy.src B.i) ξ ≠ 0
  rw [B.xd t ht B.i]
  exact B.head.live hp hw ht B.fg _ B.v h0 (B.score _ ht) (B.main _ ht _).ne' (B.skip _ ht _)

/-- Start the gain-gradient history: a single raw probe makes all the
    selected activated projections and reverse projections positive. -/
theorem first_point : ∃ ξ, ∀ j, 0 < net.productRow T 0 (B.branchBack.src j) ξ := by
  classical
  let w := fun k => if k = B.head.col B.v then B.sign * B.last.base else 0
  obtain ⟨x, hx⟩ := probe hp hw (fun _ => B.mid.base) (T := T) 0 0
  obtain ⟨y, hy⟩ := probe hp hw w (T := T) 0 0
  obtain ⟨ξ, hξ⟩ := probe hp hw 0
    (fun k b => if b then B.dy.select k else B.act.select k) (fun _ b => if b then y else x)
  refine ⟨ξ, fun j => ?_⟩
  have h0 := Nat.zero_le T
  have ha : 0 < (B.act.row j).out T 0 ξ := by
    rw [Mix.initial _ hξ]
    change 0 < (B.act.row j).lead 0 B.act.select (fun _ => x)
    rw [B.act.lead, B.xa _ h0, Sites.norm_first _ hx]
    exact mul_pos (B.act.pos j) (mul_pos (B.ms _ h0 j) (mul_self_pos.mpr B.mid.ne))
  have hd : 0 < (B.dy.row j).out T 0 ξ := by
    rw [Mix.initial _ hξ]
    change 0 < (B.dy.row j).lead 0 B.dy.select (fun _ => y)
    rw [B.dy.lead, B.xd _ h0,
      B.head.cot_first _ B.v (B.skip _ h0 j) hy (fun k e => by simp [w, e])]
    simp only [w, ite_true]
    refine mul_pos (B.dy.pos j) (mul_pos (B.main _ h0 j) ?_)
    convert mul_pos (B.first (B.p j)) (mul_self_pos.mpr B.last.ne) using 1
    ring
  rw [B.vjp, Ops.silu_real]
  exact mul_pos hd (mul_pos ha (Real.sigmoid_pos _))

/-- The nonzero leading gain gradient is derived at step zero. Later
    cotangents are allowed to change arbitrarily. No unique-token premise. -/
theorem norm_live (ht : t ≤ T) : ∃ ξ, B.mid.norm t B.i ξ ≠ 0 := by
  obtain ⟨ξ, hx⟩ := B.first_point hp hw
  refine Sites.branch hp hw ht B.i (B.ms _ ht _).ne' B.branchBack.row B.mg
    (w := fun _ => 1) one_ne_zero (a := B.branchBack.select) (x := fun _ => ξ) (ne_of_gt ?_)
  refine sum_pos (fun j _ => ?_) ⟨B.i, mem_univ _⟩
  simp only [B.branchBack.lead, mul_one]
  exact mul_pos (B.ms _ (Nat.zero_le T) j) (mul_pos (B.branchBack.pos j) (hx j))

/-- Both trained VJP edges. At every fixed step, an actual common
    innovation exists for the two factors of each edge. -/
theorem support (ht : t ≤ T) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    ∃ ξ, net.productRow T t (B.dy.row B.i).expr ξ ≠ 0 ∧ net.productRow T t e ξ ≠ 0 := by
  have hd := B.dy_hits hp hw ht
  have hx := B.norm_live hp hw ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · rw [← B.xl _ ht] at hx
    obtain ⟨ξ, hu, hd⟩ := joint_projections hp hw ht (B.lin.hits B.pl hx) hd
    exact ⟨ξ, hd, hu⟩
  · rw [← B.xa _ ht B.i] at hx
    obtain ⟨ξ, hu, hd⟩ := joint_projections hp hw ht ((B.act.row B.i).hits (B.act.pick B.i) hx) hd
    refine ⟨ξ, hd, ?_⟩
    change Ops.silu ((B.act.row B.i).out T t ξ) ≠ 0
    rw [Ops.silu_real]
    exact mul_ne_zero hu (Real.sigmoid_pos _).ne'

omit hp hw in
lemma factor_poly {e : RE Tag Vec} (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    e.Poly := by
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · exact B.lin.poly
  · exact ⟨⟨3 / 2, by norm_num, silu_lipschitz⟩, (B.act.row B.i).poly⟩

/-- Positive mass, not just two nonzero marginals. -/
theorem mass (ht : t ≤ T) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    0 < stdPi (2 * net.K T) {ξ | net.productRow T t (B.dy.row B.i).expr ξ ≠ 0 ∧
      net.productRow T t e ξ ≠ 0} := by
  have := isOpenPosMeasure_stdPi (2 * net.K T)
  obtain ⟨_, _, hd⟩ := (hp.productRow T t (B.dy.row B.i).poly).pl
  obtain ⟨_, _, hb⟩ := (hp.productRow T t (B.factor_poly he)).pl
  have ho := (isOpen_ne_fun hd.continuous (continuous_const : Continuous fun _ => (0 : ℝ))).inter
    (isOpen_ne_fun hb.continuous (continuous_const : Continuous fun _ => (0 : ℝ)))
  exact lt_of_le_of_ne bot_le (Ne.symm (ho.measure_ne_zero _ (B.support hp hw ht e he)))

/-- The expected energy at any entry and empirical energy of the executed
    AdamNet product VJP converge to the same *positive* mixed moment. -/
theorem trained (ht : t ≤ T) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    let c := ∫ ξ, Ops.mulElem (net.productRow T t (B.dy.row B.i).expr ξ)
      (net.productRow T t e ξ) ^ 2 ∂stdPi (2 * net.K T)
    0 < c ∧ RowStats (M := net.nMat T) (fun _ W i =>
      Ops.mulElem (net.trained T t (B.dy.row B.i).expr W i) (net.trained T t e W i) ^ 2) c := by
  obtain ⟨_, hs, hc⟩ := mul_backward_limit hp hw ht (B.dy.row B.i).poly (B.factor_poly he)
  exact ⟨hc.mpr (B.support hp hw ht e he), hs⟩

end Gated

end TensorEngine.Programs.AdamNet.Net
