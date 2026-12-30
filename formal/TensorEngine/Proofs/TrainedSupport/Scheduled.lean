/- The scheduled analogue of Gated. These are row identities on limitW;
   the plain-run identities by themselves would not imply them. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledHead

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {σ : Schedule Mat Vec}

/-- Site equations needed for one hidden tile and one residual-stream tile.
    The coefficients may be signed. Orient probes, not weights: a single
    direction per stream suffices even with repeated tokens. -/
structure GatedPanel (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T : ℕ) where
  mid : net.Sites T
  i : Fin mid.n
  act : net.Channel mid.n false
  lin : net.Mix false
  dy : net.Channel mid.n true
  pl : lin.Pick
  midDir : ℝ
  ms : ∀ s ≤ T, ∀ j, 0 < mid.scale s j * midDir
  u : ℝ
  vScale : ℝ
  su : u ≠ 0
  sv : vScale ≠ 0
  xa : ∀ s ≤ T, ∀ j ξ, net.limitW σ T s (act.src j) ξ = u * mid.normW σ s j ξ
  xl : ∀ s ≤ T, ∀ ξ, net.limitW σ T s (lin.input pl.i) ξ = vScale * mid.normW σ s i ξ
  branchBack : net.Channel mid.n true
  vjp : ∀ j ξ, net.limitW σ T 0 (branchBack.src j) ξ =
    vScale * (dy.row j).outW σ T 0 ξ * Ops.silu ((act.row j).outW σ T 0 ξ)
  last : net.Sites T
  head : last.Head
  p : Fin mid.n → Fin last.n
  v : Fin head.k
  sign : ℝ
  lastDir : ℝ
  fs : ∀ j, 0 < last.scale 0 j * lastDir
  α : ℕ → Fin mid.n → ℝ
  downDir : ℝ
  main : ∀ s ≤ T, ∀ j, 0 < α s j * downDir
  rest : ℕ → Fin mid.n → net.Noise T → ℝ
  skip : ∀ s ≤ T, ∀ j, net.SkipW σ T s (head.col v) (rest s j)
  xd : ∀ s ≤ T, ∀ j, net.limitW σ T s (dy.src j) = head.cotW σ (p j) s (α s j) (rest s j)

/-- The selected coordinates can change with the examples. Only the two
    gain keys and one readout column have to agree between panels. -/
structure GatedW (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T : ℕ) where
  panel : ℕ → net.GatedPanel σ T
  midKey : ∀ s t, (panel s).mid.gain = (panel t).mid.gain
  lastKey : ∀ s t, (panel s).last.gain = (panel t).last.gain
  seed : ∀ s t z, (panel s).head.seed (panel s).v z = (panel t).head.seed (panel t).v z
  mg : ∀ s < T, (panel s).mid.GradientAt σ s fun j => ((panel s).branchBack.row j).outW σ T s
  fg : ∀ s < T, (panel s).last.GradientAt σ s ((panel s).head.pullW σ s)
  first : ∀ j, 0 < (panel 0).head.coeff 0 j (panel 0).v * (panel 0).sign
  score : ∀ s ≤ T, (panel s).head.coeff s ((panel s).p (panel s).i) (panel s).v ≠ 0

namespace GatedW

variable (B : net.GatedW σ T) (hp : net.Poly) (hw : net.WF)
include hp hw

lemma dy_hits (ht : t ≤ T) (hk : net.retainM σ t (B.panel t).dy.key ≠ 0)
    (hg : net.retainV σ t (B.panel t).last.gain ≠ 0) (hr : net.retainV σ t ((B.panel t).head.col (B.panel t).v) ≠ 0) :
    ((B.panel t).dy.row (B.panel t).i).HitsW σ T t := by
  have h0 : (∑ j, (B.panel 0).last.scale 0 j * (B.panel 0).head.coeff 0 j (B.panel 0).v) ≠ 0 := by
    intro h
    have H : 0 < (∑ j, (B.panel 0).last.scale 0 j * (B.panel 0).head.coeff 0 j (B.panel 0).v) *
        ((B.panel 0).lastDir * (B.panel 0).sign) := by
      rw [sum_mul]
      exact sum_pos (fun j _ => by rw [mul_mul_mul_comm]; exact mul_pos ((B.panel 0).fs j) (B.first j))
        ⟨(B.panel 0).p (B.panel 0).i, mem_univ _⟩
    simp [h] at H
  refine ((B.panel t).dy.row (B.panel t).i).hitsW ((B.panel t).dy.pick (B.panel t).i) (by rw [(B.panel t).dy.shared]; exact hk) ?_
  change ∃ ξ, net.limitW σ T t ((B.panel t).dy.src (B.panel t).i) ξ ≠ 0
  rw [(B.panel t).xd t ht (B.panel t).i]
  exact Sites.Head.liveW (F := fun s => (B.panel s).last) (fun s => (B.panel s).head)
    hp hw ht (fun s => B.lastKey s t) B.fg _ (fun s => (B.panel s).v) (fun s => B.seed s t)
    h0 hg hr (B.score _ ht) (left_ne_zero_of_mul ((B.panel t).main _ ht _).ne') ((B.panel t).skip _ ht _)

/-- Start the gain-gradient history: a single raw probe makes all the
    selected activated projections and reverse projections positive. -/
theorem first_point : ∃ ξ, ∀ j, 0 < net.limitW σ T 0 ((B.panel 0).branchBack.src j) ξ := by
  classical
  let w := fun k => if k = (B.panel 0).head.col (B.panel 0).v then
    (B.panel 0).sign * (B.panel 0).last.base * (B.panel 0).downDir * (B.panel 0).vScale else 0
  obtain ⟨x, hx⟩ := probeW σ hp hw (fun _ => (B.panel 0).mid.base * (B.panel 0).midDir * (B.panel 0).u) (T := T) 0 0
  obtain ⟨y, hy⟩ := probeW σ hp hw w (T := T) 0 0
  obtain ⟨ξ, hξ⟩ := probeW σ hp hw 0
    (fun k b => if b then (B.panel 0).dy.select k else (B.panel 0).act.select k) (fun _ b => if b then y else x)
  refine ⟨ξ, fun j => ?_⟩
  have h0 := Nat.zero_le T
  have ha : 0 < ((B.panel 0).act.row j).outW σ T 0 ξ := by
    rw [Mix.initialW _ hξ]
    change 0 < ((B.panel 0).act.row j).leadW σ 0 (B.panel 0).act.select (fun _ => x)
    rw [(B.panel 0).act.leadW, (B.panel 0).xa _ h0, Sites.norm_firstW _ hx]
    refine mul_pos ((B.panel 0).act.pos j) ?_
    convert mul_pos ((B.panel 0).ms _ h0 j)
      (mul_pos (mul_self_pos.mpr (B.panel 0).mid.ne) (mul_self_pos.mpr (B.panel 0).su)) using 1
    ring
  have hd : 0 < (B.panel 0).vScale * ((B.panel 0).dy.row j).outW σ T 0 ξ := by
    rw [Mix.initialW _ hξ]
    change 0 < (B.panel 0).vScale * ((B.panel 0).dy.row j).leadW σ 0 (B.panel 0).dy.select (fun _ => y)
    rw [(B.panel 0).dy.leadW, (B.panel 0).xd _ h0,
      (B.panel 0).head.cot_firstW _ (B.panel 0).v ((B.panel 0).skip _ h0 j) hy (fun k e => by simp [w, e])]
    simp only [w, ite_true]
    convert mul_pos ((B.panel 0).dy.pos j) (mul_pos ((B.panel 0).main _ h0 j)
      (mul_pos (B.first ((B.panel 0).p j))
        (mul_pos (mul_self_pos.mpr (B.panel 0).last.ne) (mul_self_pos.mpr (B.panel 0).sv)))) using 1
    ring
  rw [(B.panel 0).vjp, Ops.silu_real]
  exact mul_pos hd (mul_pos ha (Real.sigmoid_pos _))

/-- Every prefix starts with a non-cancelling gain gradient at infinity.
    Later gradient slopes are allowed to vanish or to change sign. -/
theorem norm_live (ht : t ≤ T) (hg : net.retainV σ t (B.panel t).mid.gain ≠ 0)
    (he : net.retainV σ t ((B.panel t).mid.S (B.panel t).i).emb ≠ 0) :
    ∃ ξ, (B.panel t).mid.normW σ t (B.panel t).i ξ ≠ 0 := by
  obtain ⟨ξ, hx⟩ := B.first_point hp hw
  let R := rayW σ hp hw (fun _ => 1)
    (fun k b => if b then (B.panel 0).branchBack.select k else 0) (fun _ _ => ξ)
  let Q := rayW σ hp hw (fun _ => 1)
    (fun k b => if b then -(B.panel 0).branchBack.select k else 0) (fun _ _ => ξ)
  let u := fun s j => ((B.panel s).branchBack.row j).leadW σ s (B.panel 0).branchBack.select (fun _ => ξ)
  have hu : (∑ j, (B.panel 0).mid.scale 0 j * u 0 j) ≠ 0 := by
    suffices 0 < (∑ j, (B.panel 0).mid.scale 0 j * u 0 j) * (B.panel 0).midDir from
      left_ne_zero_of_mul this.ne'
    rw [sum_mul]
    refine sum_pos (fun j _ => ?_) ⟨(B.panel 0).i, mem_univ _⟩
    rw [show u 0 j = _ from (B.panel 0).branchBack.leadW (σ := σ) j ξ]
    rw [mul_right_comm]
    exact mul_pos ((B.panel 0).ms _ (Nat.zero_le T) j) (mul_pos ((B.panel 0).branchBack.pos j) (hx j))
  have hS (s : ℕ) (h : s ≤ T) (j : Fin (B.panel s).mid.n) :
      Slope (fun r => ((B.panel s).mid.S j).valW σ T s (R.pt r)) (net.retainV σ s ((B.panel s).mid.S j).emb) := by
    simpa only [mul_one] using ((B.panel s).mid.S j).slopeW R hp h (fun _ => rfl)
  have hQ (s : ℕ) (h : s ≤ T) (j : Fin (B.panel s).mid.n) :
      Slope (fun r => ((B.panel s).mid.S j).valW σ T s (Q.pt r)) (net.retainV σ s ((B.panel s).mid.S j).emb) := by
    simpa only [mul_one] using ((B.panel s).mid.S j).slopeW Q hp h (fun _ => rfl)
  obtain ⟨b, c, e, hb, hc⟩ := Sites.pairedW (F := fun s => (B.panel s).mid) hp ht
    (fun s => B.midKey s t) B.mg (p := R.pt) (q := Q.pt) (u := u) hu
    (fun s h => hS s (h.le.trans ht)) (fun s h => hQ s (h.le.trans ht))
    (fun s h j => ((B.panel s).branchBack.row j).slopeW R hp (h.le.trans ht)) (fun s h j => by
      simpa only [Mix.leadW, Q, u, ite_true, neg_mul, mul_neg, sum_neg_distrib] using
        ((B.panel s).branchBack.row j).slopeW Q hp (h.le.trans ht))
  have live {p : ℝ → net.Noise T} {d : ℝ}
      (h : Slope (fun r => ((B.panel t).mid.S (B.panel t).i).valW σ T t (p r)) (net.retainV σ t ((B.panel t).mid.S (B.panel t).i).emb))
      (hd : Tendsto (fun r => net.limitW σ T t (.vpar (B.panel t).mid.gain) (p r)) atTop (𝓝 d))
      (hne : d ≠ 0) : ∃ ξ, (B.panel t).mid.normW σ t (B.panel t).i ξ ≠ 0 := by
    obtain ⟨r, hr, h'⟩ := ((h.eventually_ne he).and (hd.eventually_ne hne)).exists
    exact ⟨p r, mul_ne_zero (left_ne_zero_of_mul ((B.panel t).ms t ht (B.panel t).i).ne') (mul_ne_zero h' hr)⟩
  by_cases h : b = 0
  · have hne := mul_ne_zero two_ne_zero (mul_ne_zero hg (B.panel t).mid.ne)
    exact live (hQ t ht (B.panel t).i) hc (by simpa [h] using ne_of_eq_of_ne e hne)
  · exact live (hS t ht (B.panel t).i) hb h

/-- Only three matrix and four vector draws are needed at observation
    time. In particular no retention test on any other dense write. -/
structure Keeps (B : net.GatedW σ T) (t : ℕ) : Prop where
  act : net.retainM σ t (B.panel t).act.key ≠ 0
  lin : net.retainM σ t ((B.panel t).lin.key (B.panel t).pl.i) ≠ 0
  dy : net.retainM σ t (B.panel t).dy.key ≠ 0
  emb : net.retainV σ t ((B.panel t).mid.S (B.panel t).i).emb ≠ 0
  mid : net.retainV σ t (B.panel t).mid.gain ≠ 0
  last : net.retainV σ t (B.panel t).last.gain ≠ 0
  head : net.retainV σ t ((B.panel t).head.col (B.panel t).v) ≠ 0

omit hp hw in
lemma keeps (h : net.Retained σ t) : B.Keeps t :=
  ⟨h.1 _,h.1 _,h.1 _,h.2 _,h.2 _,h.2 _,h.2 _⟩

/-- Both trained VJP edges. At every fixed step, an actual common
    innovation exists for the two factors of each edge. -/
theorem support (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [(B.panel t).lin.expr, RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr]) :
    ∃ ξ, net.limitW σ T t ((B.panel t).dy.row (B.panel t).i).expr ξ ≠ 0 ∧ net.limitW σ T t e ξ ≠ 0 := by
  have hd := B.dy_hits hp hw ht hk.dy hk.last hk.head
  have hx := B.norm_live hp hw ht hk.mid hk.emb
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · obtain ⟨x,hx⟩ := hx
    have hn : ∃ ξ, net.limitW σ T t ((B.panel t).lin.input (B.panel t).pl.i) ξ ≠ 0 :=
      ⟨x, ne_of_eq_of_ne ((B.panel t).xl t ht x) (mul_ne_zero (B.panel t).sv hx)⟩
    obtain ⟨ξ, hu, hd⟩ := joint_projectionsW hp hw ht ((B.panel t).lin.hitsW (B.panel t).pl hk.lin hn) hd
    exact ⟨ξ, hd, hu⟩
  · obtain ⟨x,hx⟩ := hx
    have hn : ∃ ξ, net.limitW σ T t ((B.panel t).act.src (B.panel t).i) ξ ≠ 0 :=
      ⟨x, ne_of_eq_of_ne ((B.panel t).xa t ht _ x) (mul_ne_zero (B.panel t).su hx)⟩
    obtain ⟨ξ, hu, hd⟩ := joint_projectionsW hp hw ht (((B.panel t).act.row (B.panel t).i).hitsW ((B.panel t).act.pick (B.panel t).i) (by rw [(B.panel t).act.shared]; exact hk.act) hn) hd
    refine ⟨ξ, hd, ?_⟩
    change Ops.silu (((B.panel t).act.row (B.panel t).i).outW σ T t ξ) ≠ 0
    rw [Ops.silu_real]
    exact mul_ne_zero hu (Real.sigmoid_pos _).ne'

omit hp hw in
lemma factor_poly (t : ℕ) {e : RE Tag Vec} (he : e ∈ [(B.panel t).lin.expr, RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr]) :
    e.Poly := by
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · exact (B.panel t).lin.poly
  · exact ⟨⟨3 / 2, by norm_num, silu_lipschitz⟩, ((B.panel t).act.row (B.panel t).i).poly⟩

/-- Positive mass, not just two nonzero marginals. -/
theorem mass (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [(B.panel t).lin.expr, RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr]) :
    0 < stdPi (2 * net.K T) {ξ | net.limitW σ T t ((B.panel t).dy.row (B.panel t).i).expr ξ ≠ 0 ∧
      net.limitW σ T t e ξ ≠ 0} := by
  have := isOpenPosMeasure_stdPi (2 * net.K T)
  obtain ⟨_, _, hd⟩ := (hp.limitW σ T t ((B.panel t).dy.row (B.panel t).i).poly).pl
  obtain ⟨_, _, hb⟩ := (hp.limitW σ T t (B.factor_poly t he)).pl
  have ho := (isOpen_ne_fun hd.continuous (continuous_const : Continuous fun _ => (0 : ℝ))).inter
    (isOpen_ne_fun hb.continuous (continuous_const : Continuous fun _ => (0 : ℝ)))
  exact lt_of_le_of_ne bot_le (Ne.symm (ho.measure_ne_zero _ (B.support hp hw ht hk e he)))

/-- The expected energy at any entry and empirical energy of the executed
    AdamNet product VJP converge to the same *positive* mixed moment. -/
theorem trained (ht : t ≤ T) (hk : B.Keeps t) (e : RE Tag Vec)
    (he : e ∈ [(B.panel t).lin.expr, RE.lip Ops.silu ((B.panel t).act.row (B.panel t).i).expr]) :
    let c := ∫ ξ, Ops.mulElem (net.limitW σ T t ((B.panel t).dy.row (B.panel t).i).expr ξ)
      (net.limitW σ T t e ξ) ^ 2 ∂stdPi (2 * net.K T)
    0 < c ∧ RowStats (M := net.nMat T) (fun _ W i =>
      Ops.mulElem (net.trainedW σ T W t ((B.panel t).dy.row (B.panel t).i).expr i) (net.trainedW σ T W t e i) ^ 2) c := by
  obtain ⟨_, hs, hc⟩ := mul_backward_limitW σ hp hw ht ((B.panel t).dy.row (B.panel t).i).poly (B.factor_poly t he)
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
