/- Fixed example and position boxes at the input boundary. Selection commutes
   with neither a reduction nor a broadcast pullback: evaluate the full box,
   then run the width tape at each selected coordinate of the result. -/
import TensorEngine.Proofs.Core.NetsorTie

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Rate MeasureTheory
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor labelOf boxSum boxSum_perm boxSum_cons prodList Reads)
open scoped ENNReal

variable {c : Cert} {p : Prog} {g : GOp} {t : Valued}

/-- Use the checked physical sizes, even when the term carries only an
    implicit label. The selected position does not change this environment. -/
def Inputs.Data.slice (d : Inputs.Data) (c : Cert) (xs : List ℕ) : Inputs.Data :=
  { d with position := xs, count := fun g l =>
    ((termOf g).bind fun t => positionSize (domainTable c).read g t l).getD (d.count g l) }

namespace Positions

abbrev dataEnv (d : Inputs.Data) (c : Cert) (g : GOp) : Env ℝ :=
  (d.slice c []).env ((d.slice c []).values c) g

/-- All slices see the same unsliced feature computation. -/
theorem shared (d : Inputs.Data) (xs : List ℕ) :
    (d.slice c xs).env ((d.slice c xs).values c) g = dataEnv d c g := rfl

private theorem physical {l k : ℕ} (ht : termOf g = some t)
    (h : positionSize (domainTable c).read g t l = some k) (d : Inputs.Data) :
    (dataEnv d c g).ext l = k := by
  simp only [dataEnv, Inputs.Data.env, Inputs.Data.ext, ht, Option.elim, Inputs.Data.extent]
  cases he : (labelOf t.term l).extent
  case unknown => simp [Inputs.Data.slice, ht, h]
  all_goals simp [positionSize, he] at h
  exact h

/-- A summed batch/position coordinate has an actual positive, width-independent
    size, not merely a nominal rate. This includes the sums in the tensor VJP. -/
theorem compile_band (hc : compile c = .ok p) (hg : g ∈ (inputCut c).fixed)
    (ht : termOf g = some t) {j l : ℕ} (hj : j < t.term.nodes.size)
    (hl : l ∈ sumAxes t (t.nd j))
    (hs : (labelOf t.term l).sort = .position ∨ (labelOf t.term l).sort = .batch) :
    ∃ e k, (labelSizes g t).getD l none = some e ∧ Structure.rate c.weights e = 0 ∧
      0 < k ∧ positionSize (domainTable c).read g t l = some k ∧ ∀ d, (dataEnv d c g).ext l = k := by
  have hm := (Inputs.fixed_sublist c).subset hg
  have hlt : l < t.term.labels.size := by
    by_contra hn
    simp [labelOf, Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (le_of_not_gt hn)] at hs
  obtain ⟨_, _, _, _, _, _, _, hw, _⟩ := compile_spec hc
  obtain ⟨u, hu, labs, _⟩ := (widthOnly_sound hw).2.2.2 g hm
  obtain rfl := Option.some.inj (hu.symm.trans ht)
  obtain ⟨e, he, hr⟩ := labs l hlt
  have hn : axAt c g u l ≠ some .width := by
    intro h
    have h' := ((axOf_packed (.inr rfl)).mp h).2
    rcases hs with hs | hs <;> simp [packedAxis, roles, hs] at h' <;> split at h' <;> contradiction
  rw [ite_eq_right hn] at hr
  have hn' : u.nd j ∈ u.term.nodes.toList := by
    simp only [Valued.nd, Term.node, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hj, Option.getD_some]
    simp
  have h := List.findSome?_eq_none_iff.mp (widthOnly_sums hw hm hu _ hn') l hl
  have hk : (labelOf u.term l).extent = .lit 1 ∨ (positionBands c).read g u l = true := by
    rcases hs with hs | hs <;> simpa [hs] using h
  obtain ⟨k, hk, hp⟩ : ∃ k, positionSize (domainTable c).read g u l = some k ∧ 0 < k := by
    rcases hk with h1 | hb
    · exact ⟨1, by simp [positionSize, h1], by decide⟩
    · have hp : (positionSize (domainTable c).read g u l).any (· > 0) = true := (Bool.and_eq_true_iff.mp hb).2
      simpa [Option.any_eq_true] using hp
  exact ⟨e, k, he, hr, hp, hk, physical hu hk⟩

private theorem copies {over : List ℕ} {l T : ℕ} {env : Env ℝ} (hl : l ∈ over)
    (he : env.ext l = T) (f : Tensor ℝ) (x : Coord) :
    boxSum env.ext over f x =
      ∑ i ∈ Finset.range T, boxSum env.ext (over.erase l) f (x.set l i) := by
  rw [boxSum_perm _ (List.perm_cons_erase hl), boxSum_cons, he]

/-- Every input coordinate gets the same seed for a sum, or its
    count-normalized share for a mean. Other reduced axes may occur in
    either order, and neither the rows nor their cotangents are assumed equal. -/
theorem compile_red (hc : compile c = .ok p) (hg : g ∈ (inputCut c).fixed) (ht : termOf g = some t)
    {j a l : ℕ} {ls over : List ℕ} (hj : j < t.term.nodes.size) {b : Bool}
    (hn : t.nd j = .red ls over a b) (hv : t.val j = .how (if b then .sum else .mean))
    (hl : l ∈ over) (hs : (labelOf t.term l).sort = .position ∨ (labelOf t.term l).sort = .batch) :
    ∃ T > 0, ∀ (d : Inputs.Data) (dy : Tensor ℝ),
      let env := dataEnv d c g
      let q : ℝ := if b then 1 else (Valued.count env.ext over : ℝ)
      env.ext l = T ∧ (∀ x, t.v env j x =
        (∑ i ∈ Finset.range T, boxSum env.ext (over.erase l) (t.v env a) (x.set l i)) / q) ∧
        t.send env (t.v env) j dy = [(a, fun x => dy x / q)] := by
  obtain ⟨_, T, _, _, hp, _, he⟩ := compile_band hc hg ht hj (by simpa [hn, sumAxes] using hl) hs
  refine ⟨T, hp, fun d dy => ?_⟩
  intro env q
  obtain ⟨_, ht', hev, _⟩ := (compile_sound hc).fixed d g hg
  cases Option.some.inj (ht'.symm.trans ht)
  refine ⟨he d, fun x => ?_, ?_⟩
  · rw [Valued.v_fix _ hev env hj, ← copies hl (he d)]
    cases b <;> simp [Valued.step, hn, hv, q]
  · cases b <;> simp [Valued.send, hn, hv, q]

/-- A contraction sums distinct products; only the selected coordinate
    changes. The same box decomposition applies to the reverse sums. -/
theorem compile_ein (hc : compile c = .ok p) (hg : g ∈ (inputCut c).fixed) (ht : termOf g = some t)
    {j l : ℕ} {ls args : List ℕ} (hj : j < t.term.nodes.size) (hn : t.nd j = .ein ls args)
    (hl : l ∈ t.summed ls args)
    (hs : (labelOf t.term l).sort = .position ∨ (labelOf t.term l).sort = .batch) :
    ∃ T > 0, ∀ (d : Inputs.Data) (x : Coord),
      let env := dataEnv d c g
      env.ext l = T ∧ t.v env j x = ∑ i ∈ Finset.range T,
        boxSum env.ext ((t.summed ls args).erase l) (fun y => prodList (args.map (t.v env · y))) (x.set l i) := by
  obtain ⟨_, T, _, _, hp, _, he⟩ := compile_band hc hg ht hj
    (by rw [hn, sumAxes]; exact List.mem_append_left _ hl) hs
  refine ⟨T, hp, fun d x => ?_⟩
  intro env
  obtain ⟨_, ht', hev, _⟩ := (compile_sound hc).fixed d g hg
  cases Option.some.inj (ht'.symm.trans ht)
  refine ⟨he d, ?_⟩
  rw [Valued.v_fix _ hev env hj, ← copies hl (he d)]
  simp [Valued.step, hn]

/-- A fixed tuple of examples/positions. The data and parameters are shared;
    only the selected boundary vector (including any raw projection) varies. -/
structure Band (c : Cert) (p : Prog) (μ : Model) (ι : Type) where
  data : Inputs.Data
  coords : ι → List ℕ
  raw : ι → String → Feature
  dim : ∀ i j u, (raw i u).dim = (raw j u).dim
  live : ∀ i, (data.slice c (coords i)).Live c p
  layout : ∀ i, (data.slice c (coords i)).Aligned c p {μ with feature := raw i} (live i)

namespace Band

variable {μ : Model} {ι : Type} (b : Band c p μ ι)

/-- Condition separately on each resulting feature, never separately sample its weights. -/
def model (i : ι) :=
  (b.data.slice c (b.coords i)).condition c p {μ with feature := b.raw i} (b.live i)

private theorem sameSize (i j : ι) (u : String) :
    ((b.model i).feature u).dim = ((b.model j).feature u).dim := by
  simp only [model, Inputs.Data.condition]
  split
  · exact b.dim i j u
  · rfl

private abbrev body (c : Cert) := (inputCut c).body

private theorem sameDim (i j : ι) {n : ℕ} (a : Completion.Draw (p.matrices μ) n) :
    (Projection.direction (body c) p (b.model i) a).dim =
    (Projection.direction (body c) p (b.model j) a).dim := by
  cases a with
  | inl => rfl
  | inr x =>
    simp only [Projection.direction]
    split
    · rfl
    · exact b.sameSize i j _

/-- View one sample at another position. Identical address at every index,
    not merely equal marginal laws. -/
def view (i j : ι) (n : ℕ) (s : Projection.Sample (body c) p (b.model i) n) :
    Projection.Sample (body c) p (b.model j) n := fun a k => s a (Fin.cast (b.sameDim j i a) k)

private theorem sameLaw (i j : ι) (n : ℕ) :
    MeasurePreserving (b.view i j n) (Projection.tableLaw (body c) p (b.model i) n)
      (Projection.tableLaw (body c) p (b.model j) n) := by
  have move {d f : ℕ} (h : f = d) : MeasurePreserving (fun s : Fin d → ℝ => fun k => s (Fin.cast h k))
      (stdG (Fin d)) (stdG (Fin f)) := by
    subst h
    exact MeasurePreserving.id _
  exact measurePreserving_pi _ _ (f := fun a s k => s (Fin.cast (b.sameDim j i a) k))
    fun a => move (b.sameDim j i a)

theorem sameTable (i j : ι) {n : ℕ} (s : Projection.Sample (body c) p (b.model i) n) :
    (Projection.sampled (body c) p (b.model j) (b.view i j n s)).table =
    (Projection.sampled (body c) p (b.model i) s).table := by
  have same {d f : ℕ} (h : f = d) (x : Fin d → ℝ) (k : ℕ) :
      coord (fun i => x (Fin.cast h i)) k = coord x k := by
    subst h
    rfl
  funext q r k
  simp only [Projection.sampled, view, same]
  rfl

/-- On one shared table, every marked output has a positive limiting energy
    at every live position. In particular any continuous scalar map of this
    finite tuple converges (sums and means included). No cross-position
    independence, or positive limit for a sum of the rows, is inferred. -/
theorem limitOps_positions [Fintype ι] (hc : compile c = .ok p) {k : ℕ}
    (hi : (limitOps c .forward)[k]? = some true) (anchor : ι)
    (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {order : ℕ} (hI : RateIdeal I order) :
    ∃ g t L, c.ops[k]? = some g ∧ termOf g = some t ∧ (∀ i : ι, 0 < L i) ∧
      ∀ F : (ι → ℝ) → ℝ, ContinuousAt F L →
        CvI I (Projection.tableLaw (body c) p (b.model anchor))
          (fun n s => F fun i => tableMean (body c) p (b.model i) g t n (b.view anchor i n s)) (F L) := by
  obtain ⟨_, _, g, hg, _⟩ := limitOps_marked hc hi
  obtain ⟨t, ht, _⟩ := (compile_width hc).2.2.2 g (List.mem_of_getElem? hg)
  have each (i : ι) : ∃ l : ℝ, 0 < l ∧
      CvI I (Projection.tableLaw (body c) p (b.model anchor))
        (fun n s => tableMean (body c) p (b.model i) g t n (b.view anchor i n s)) l := by
    obtain ⟨a, u, l, ha, hu, hp, hv⟩ := limitOps_atInputs hc hi (b.data.slice c (b.coords i))
      {μ with feature := b.raw i} (b.live i) (b.layout i) hμ hκ hI
    cases Option.some.inj (hg.symm.trans ha)
    cases Option.some.inj (ht.symm.trans hu)
    exact ⟨l, hp, hv.transport hI.toRateClosed (fun n => (b.sameLaw anchor i n).measurable)
      (fun n => (b.sameLaw anchor i n).map_eq)⟩
  choose L hp hv using each
  exact ⟨g, t, L, hg, ht, hp, fun F hF => CvI.comp_pi hI.toRateClosed hv F hF⟩

end Band

/-! Finite observations of a *joint* tape. Unlike a sum of the energies,
    the energy of a sum requires all the cross moments. -/
section Mix

variable {ι : Type} [Fintype ι] (μ : Model)

def gram (r : ι → Row) (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (ij : ι × ι) : ℝ :=
  (∑ k, p.ev p.zeroVec μ W (r ij.1).expr k * p.ev p.zeroVec μ W (r ij.2).expr k) / n

def mix (r : ι → Row) (w : ι → ℝ) (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (k : Fin n) : ℝ :=
  ∑ i, w i * p.ev p.zeroVec μ W (r i).expr k

private theorem energy (r : ι → Row) (w : ι → ℝ) (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) :
    (∑ k, mix (p := p) μ r w n W k ^ 2) / n =
      ∑ i, ∑ j, w i * w j * gram (p := p) μ r n W (i,j) := by
  simp only [mix, gram, sq, Finset.sum_mul, Finset.mul_sum, Finset.sum_div, ← mul_div_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring

/-- Per-pair width moments and finite linear mixes with coefficients
    continuous in all the scores. Every row must be on the very same tape.
    This is an observation law, not a certificate for a fresh pivot. -/
theorem limitOps_mix (hc : compile c = .ok p) {k : ℕ} (hi : (limitOps c .forward)[k]? = some true)
    (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {order : ℕ} (hI : RateIdeal I order)
    (r : ι → Row) (hr : ∀ i, r i ∈ p.rows) :
    ∃ G : ι × ι → ℝ,
      (∀ ij, CvI I (matsLaw (p.matrices μ)) (fun n W => gram (p := p) μ r n W ij) (G ij)) ∧
      ∀ F : (ι × ι → ℝ) → ι → ℝ, ContinuousAt F G →
        CvI I (matsLaw (p.matrices μ)) (fun n W =>
          (∑ k, mix (p := p) μ r (F (gram (p := p) μ r n W)) n W k ^ 2) / n)
          (∑ i, ∑ j, F G i * F G j * G (i,j)) := by
  obtain ⟨hu, hk, _⟩ := limitOps_marked hc hi
  have h (ij : ι × ι) : ∃ L, CvI I (matsLaw (p.matrices μ))
      (fun n W => gram (p := p) μ r n W ij) L :=
    ⟨_, Prog.rows_converge hI (Model.Proved.loss hc hμ).1 (Prog.noKink hu hk hκ)
      (Prog.pivots hu (Prog.kinkFree_iff.mp hk).1 hκ hI) (hr ij.1) (hr ij.2)⟩
  choose G hG using h
  refine ⟨G, hG, fun F hF => ?_⟩
  have hw (i : ι) : CvI I (matsLaw (p.matrices μ))
      (fun n W => F (gram (p := p) μ r n W) i) (F G i) :=
    CvI.comp_pi hI.toRateClosed hG (fun H => F H i) ((continuous_apply i).continuousAt.comp hF)
  simp_rw [energy]
  exact CvI.finset_sum hI.toRateClosed _ fun i _ =>
    CvI.finset_sum hI.toRateClosed _ fun j _ =>
      ((hw i).mul hI.toRateClosed (hw j)).mul hI.toRateClosed (hG (i,j))

/-- Normalized exponentials satisfy the coefficient hypothesis, including
    at tied or all-zero scores. No positive score variance is assumed. -/
theorem normalized_exp [Nonempty ι] :
    Continuous (fun x : ι → ℝ => fun i => Real.exp (x i) / ∑ j, Real.exp (x j)) := by
  refine continuous_pi fun i => Continuous.div (by fun_prop) (by fun_prop) fun x => ?_
  exact (Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ _⟩).ne'

end Mix

end Positions

end TensorEngine.Core.Netsor
