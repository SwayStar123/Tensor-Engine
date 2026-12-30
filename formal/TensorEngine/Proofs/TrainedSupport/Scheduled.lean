/- The scheduled analogue of Gated. These are row identities on limitW;
   the plain-run identities by themselves would not imply them. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledHead

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {σ : Schedule Mat Vec}

/-- Site equations needed for one hidden tile and one residual-stream tile.
    Only these selected connections need positive coefficients; every other
    tile and every learned shift is retained. -/
structure GatedW (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T : ℕ) where
  mid : net.Sites T
  i : Fin mid.n
  act : net.Channel mid.n false
  lin : net.Mix false
  dy : net.Channel mid.n true
  pl : lin.Pick
  ms : ∀ s ≤ T, ∀ j, 0 < mid.scale s j
  xa : ∀ s ≤ T, ∀ j, net.limitW σ T s (act.src j) = mid.normW σ s j
  xl : ∀ s ≤ T, net.limitW σ T s (lin.input pl.i) = mid.normW σ s i
  branchBack : net.Channel mid.n true
  mg : mid.GradientW σ fun s j => (branchBack.row j).outW σ T s
  vjp : ∀ j ξ, net.limitW σ T 0 (branchBack.src j) ξ =
    (dy.row j).outW σ T 0 ξ * Ops.silu ((act.row j).outW σ T 0 ξ)
  last : net.Sites T
  head : last.Head
  fg : last.GradientW σ (head.pullW σ)
  p : Fin mid.n → Fin last.n
  v : Fin head.k
  sign : ℝ
  first : ∀ j, 0 < head.coeff 0 j v * sign
  fs : ∀ j, 0 < last.scale 0 j
  score : ∀ s ≤ T, head.coeff s (p i) v ≠ 0
  α : ℕ → Fin mid.n → ℝ
  main : ∀ s ≤ T, ∀ j, 0 < α s j
  rest : ℕ → Fin mid.n → net.Noise T → ℝ
  skip : ∀ s ≤ T, ∀ j, net.SkipW σ T s (head.col v) (rest s j)
  xd : ∀ s ≤ T, ∀ j, net.limitW σ T s (dy.src j) = head.cotW σ (p j) s (α s j) (rest s j)

namespace GatedW

variable (B : net.GatedW σ T) (hp : net.Poly) (hw : net.WF)
include hp hw

lemma dy_hits (ht : t ≤ T) (hk : net.retainM σ t B.dy.key ≠ 0)
    (hg : net.retainV σ t B.last.gain ≠ 0) (hr : net.retainV σ t (B.head.col B.v) ≠ 0) :
    (B.dy.row B.i).HitsW σ T t := by
  have h0 : (∑ j, B.last.scale 0 j * B.head.coeff 0 j B.v) ≠ 0 := by
    intro h
    have H : 0 < (∑ j, B.last.scale 0 j * B.head.coeff 0 j B.v) * B.sign := by
      rw [sum_mul]
      exact sum_pos (fun j _ => by rw [mul_assoc]; exact mul_pos (B.fs j) (B.first j))
        ⟨B.p B.i, mem_univ _⟩
    simp [h] at H
  refine (B.dy.row B.i).hitsW (B.dy.pick B.i) (by rw [B.dy.shared]; exact hk) ?_
  change ∃ ξ, net.limitW σ T t (B.dy.src B.i) ξ ≠ 0
  rw [B.xd t ht B.i]
  exact B.head.liveW hp hw ht B.fg _ B.v h0 hg hr (B.score _ ht) (B.main _ ht _).ne' (B.skip _ ht _)

/-- Start the gain-gradient history: a single raw probe makes all the
    selected activated projections and reverse projections positive. -/
theorem first_point : ∃ ξ, ∀ j, 0 < net.limitW σ T 0 (B.branchBack.src j) ξ := by
  classical
  let w := fun k => if k = B.head.col B.v then B.sign * B.last.base else 0
  obtain ⟨x, hx⟩ := probeW σ hp hw (fun _ => B.mid.base) (T := T) 0 0
  obtain ⟨y, hy⟩ := probeW σ hp hw w (T := T) 0 0
  obtain ⟨ξ, hξ⟩ := probeW σ hp hw 0
    (fun k b => if b then B.dy.select k else B.act.select k) (fun _ b => if b then y else x)
  refine ⟨ξ, fun j => ?_⟩
  have h0 := Nat.zero_le T
  have ha : 0 < (B.act.row j).outW σ T 0 ξ := by
    rw [Mix.initialW _ hξ]
    change 0 < (B.act.row j).leadW σ 0 B.act.select (fun _ => x)
    rw [B.act.leadW, B.xa _ h0, Sites.norm_firstW _ hx]
    exact mul_pos (B.act.pos j) (mul_pos (B.ms _ h0 j) (mul_self_pos.mpr B.mid.ne))
  have hd : 0 < (B.dy.row j).outW σ T 0 ξ := by
    rw [Mix.initialW _ hξ]
    change 0 < (B.dy.row j).leadW σ 0 B.dy.select (fun _ => y)
    rw [B.dy.leadW, B.xd _ h0,
      B.head.cot_firstW _ B.v (B.skip _ h0 j) hy (fun k e => by simp [w, e])]
    simp only [w, ite_true]
    refine mul_pos (B.dy.pos j) (mul_pos (B.main _ h0 j) ?_)
    convert mul_pos (B.first (B.p j)) (mul_self_pos.mpr B.last.ne) using 1
    ring
  rw [B.vjp, Ops.silu_real]
  exact mul_pos hd (mul_pos ha (Real.sigmoid_pos _))

/-- Every prefix starts with a non-cancelling gain gradient at infinity.
    Later gradient slopes are allowed to vanish or to change sign. -/
theorem norm_live (ht : t ≤ T) (hg : net.retainV σ t B.mid.gain ≠ 0)
    (he : net.retainV σ t (B.mid.S B.i).emb ≠ 0) :
    ∃ ξ, B.mid.normW σ t B.i ξ ≠ 0 := by
  obtain ⟨ξ, hx⟩ := B.first_point hp hw
  let R := rayW σ hp hw (fun _ => 1)
    (fun k b => if b then B.branchBack.select k else 0) (fun _ _ => ξ)
  let Q := rayW σ hp hw (fun _ => 1)
    (fun k b => if b then -B.branchBack.select k else 0) (fun _ _ => ξ)
  let u := fun s j => (B.branchBack.row j).leadW σ s B.branchBack.select (fun _ => ξ)
  have hu : 0 < ∑ j, B.mid.scale 0 j * u 0 j := by
    refine sum_pos (fun j _ => ?_) ⟨B.i, mem_univ _⟩
    rw [show u 0 j = _ from B.branchBack.leadW (σ := σ) j ξ]
    exact mul_pos (B.ms _ (Nat.zero_le T) j) (mul_pos (B.branchBack.pos j) (hx j))
  have hS (s : ℕ) (h : s ≤ T) (j : Fin B.mid.n) :
      Slope (fun r => (B.mid.S j).valW σ T s (R.pt r)) (net.retainV σ s (B.mid.S j).emb) := by
    simpa only [mul_one] using (B.mid.S j).slopeW R hp h (fun _ => rfl)
  have hQ (s : ℕ) (h : s ≤ T) (j : Fin B.mid.n) :
      Slope (fun r => (B.mid.S j).valW σ T s (Q.pt r)) (net.retainV σ s (B.mid.S j).emb) := by
    simpa only [mul_one] using (B.mid.S j).slopeW Q hp h (fun _ => rfl)
  obtain ⟨b, c, e, hb, hc⟩ := Sites.pairedW hp ht B.mg (p := R.pt) (q := Q.pt) (u := u) hu.ne'
    (fun s h => hS s (h.le.trans ht)) (fun s h => hQ s (h.le.trans ht))
    (fun s h j => (B.branchBack.row j).slopeW R hp (h.le.trans ht)) (fun s h j => by
      simpa only [Mix.leadW, Q, u, ite_true, neg_mul, mul_neg, sum_neg_distrib] using
        (B.branchBack.row j).slopeW Q hp (h.le.trans ht))
  have live {p : ℝ → net.Noise T} {d : ℝ}
      (h : Slope (fun r => (B.mid.S B.i).valW σ T t (p r)) (net.retainV σ t (B.mid.S B.i).emb))
      (hd : Tendsto (fun r => net.limitW σ T t (.vpar B.mid.gain) (p r)) atTop (𝓝 d))
      (hne : d ≠ 0) : ∃ ξ, B.mid.normW σ t B.i ξ ≠ 0 := by
    obtain ⟨r, hr, h'⟩ := ((h.eventually_ne he).and (hd.eventually_ne hne)).exists
    exact ⟨p r, mul_ne_zero (B.ms t ht B.i).ne' (mul_ne_zero h' hr)⟩
  by_cases h : b = 0
  · have hne := mul_ne_zero two_ne_zero (mul_ne_zero hg B.mid.ne)
    exact live (hQ t ht B.i) hc (by simpa [h] using ne_of_eq_of_ne e hne)
  · exact live (hS t ht B.i) hb h

/-- Only three matrix and four vector draws are needed at observation
    time. In particular no retention test on any other dense write. -/
structure Keeps (B : net.GatedW σ T) (t : ℕ) : Prop where
  act : net.retainM σ t B.act.key ≠ 0
  lin : net.retainM σ t (B.lin.key B.pl.i) ≠ 0
  dy : net.retainM σ t B.dy.key ≠ 0
  emb : net.retainV σ t (B.mid.S B.i).emb ≠ 0
  mid : net.retainV σ t B.mid.gain ≠ 0
  last : net.retainV σ t B.last.gain ≠ 0
  head : net.retainV σ t (B.head.col B.v) ≠ 0

omit hp hw in
lemma keeps (h : net.Retained σ t) : B.Keeps t :=
  ⟨h.1 _,h.1 _,h.1 _,h.2 _,h.2 _,h.2 _,h.2 _⟩

/-- Both trained VJP edges. At every fixed step, an actual common
    innovation exists for the two factors of each edge. -/
theorem support (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    ∃ ξ, net.limitW σ T t (B.dy.row B.i).expr ξ ≠ 0 ∧ net.limitW σ T t e ξ ≠ 0 := by
  have hd := B.dy_hits hp hw ht hk.dy hk.last hk.head
  have hx := B.norm_live hp hw ht hk.mid hk.emb
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · rw [← B.xl _ ht] at hx
    obtain ⟨ξ, hu, hd⟩ := joint_projectionsW hp hw ht (B.lin.hitsW B.pl hk.lin hx) hd
    exact ⟨ξ, hd, hu⟩
  · rw [← B.xa _ ht B.i] at hx
    obtain ⟨ξ, hu, hd⟩ := joint_projectionsW hp hw ht ((B.act.row B.i).hitsW (B.act.pick B.i) (by rw [B.act.shared]; exact hk.act) hx) hd
    refine ⟨ξ, hd, ?_⟩
    change Ops.silu ((B.act.row B.i).outW σ T t ξ) ≠ 0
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
theorem mass (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    0 < stdPi (2 * net.K T) {ξ | net.limitW σ T t (B.dy.row B.i).expr ξ ≠ 0 ∧
      net.limitW σ T t e ξ ≠ 0} := by
  have := isOpenPosMeasure_stdPi (2 * net.K T)
  obtain ⟨_, _, hd⟩ := (hp.limitW σ T t (B.dy.row B.i).poly).pl
  obtain ⟨_, _, hb⟩ := (hp.limitW σ T t (B.factor_poly he)).pl
  have ho := (isOpen_ne_fun hd.continuous (continuous_const : Continuous fun _ => (0 : ℝ))).inter
    (isOpen_ne_fun hb.continuous (continuous_const : Continuous fun _ => (0 : ℝ)))
  exact lt_of_le_of_ne bot_le (Ne.symm (ho.measure_ne_zero _ (B.support hp hw ht hk e he)))

/-- The expected energy at any entry and empirical energy of the executed
    AdamNet product VJP converge to the same *positive* mixed moment. -/
theorem trained (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr]) :
    let c := ∫ ξ, Ops.mulElem (net.limitW σ T t (B.dy.row B.i).expr ξ)
      (net.limitW σ T t e ξ) ^ 2 ∂stdPi (2 * net.K T)
    0 < c ∧ RowStats (M := net.nMat T) (fun _ W i =>
      Ops.mulElem (net.trainedW σ T W t (B.dy.row B.i).expr i) (net.trainedW σ T W t e i) ^ 2) c := by
  obtain ⟨_, hs, hc⟩ := mul_backward_limitW σ hp hw ht (B.dy.row B.i).poly (B.factor_poly he)
  exact ⟨hc.mpr (B.support hp hw ht hk e he), hs⟩

#print axioms probeW
#print axioms joint_projectionsW
#print axioms gain_pairW
#print axioms Sites.Head.liveW
#print axioms first_point
#print axioms norm_live
#print axioms support
#print axioms mass
#print axioms trained

end GatedW

end TensorEngine.Programs.AdamNet.Net
