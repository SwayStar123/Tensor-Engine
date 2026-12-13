import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.BorelFeedback.Cutoff

open Filter MeasureTheory Finset
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {ι : Type} [TopologicalSpace ι] {d : ℕ} {a : ι} {μ : Measure (Row d)}

/-- Nonnegative weights used for polynomially weighted population convergence. -/
structure Weight (w : Row d → ℝ) : Prop where
  meas : Measurable w
  poly : PolyBounded w
  nonneg : ∀ u, 0 ≤ w u

namespace Weight

variable {w v : Row d → ℝ}

lemma const {c : ℝ} (hc : 0 ≤ c) : Weight (fun _ : Row d => c) :=
  ⟨measurable_const,PolyBounded.const _,fun _ => hc⟩

lemma abs (hm : Measurable w) (hp : PolyBounded w) : Weight (fun u => |w u|) := by
  obtain ⟨A,p,h⟩ := hp
  exact ⟨hm.abs,⟨A,p,fun u => by rw [abs_abs]; exact h u⟩,fun u => abs_nonneg _⟩

lemma norm : Weight (fun u : Row d => ‖u‖) :=
  ⟨measurable_norm,⟨1,1,fun u => by simp [abs_of_nonneg (norm_nonneg u)]⟩,norm_nonneg⟩

lemma add (h : Weight w) (h' : Weight v) : Weight (fun u => w u + v u) :=
  ⟨h.meas.add h'.meas,h.poly.add h'.poly,fun u => add_nonneg (h.nonneg u) (h'.nonneg u)⟩

lemma mul (h : Weight w) (h' : Weight v) : Weight (fun u => w u * v u) :=
  ⟨h.meas.mul h'.meas,h.poly.mul h'.poly,fun u => mul_nonneg (h.nonneg u) (h'.nonneg u)⟩

lemma pow (h : Weight w) (q : ℕ) : Weight (fun u => w u ^ q) := by
  induction q with
  | zero => simpa only [pow_zero] using (const (d := d) zero_le_one)
  | succ q ih => simpa only [pow_succ] using ih.mul h

lemma integrable (h : Weight w) (hμ : PolyMoments μ) : Integrable w μ :=
  hμ.integrable h.meas.aestronglyMeasurable h.poly

lemma dominates (h : Weight w) (hv : ∀ u, |v u| ≤ w u) : PolyBounded v := by
  obtain ⟨A,p,hp⟩ := h.poly
  exact ⟨A,p,fun u => (hv u).trans ((le_abs_self _).trans (hp u))⟩

end Weight

/-- A displacement admits an arbitrarily small polynomial majorant near the reference point. -/
def SmallAt (μ : Measure (Row d)) (a : ι) (D : ι → Row d → ℝ) : Prop :=
  ∀ w, Weight w → ∀ ε > (0 : ℝ), ∃ B, Weight B ∧ (∫ u, B u ∂μ) < ε ∧
    ∀ᶠ b in 𝓝 a, ∀ u, w u * D b u ≤ B u

variable {D E : ι → Row d → ℝ}

lemma SmallAt.mono (h : SmallAt μ a D) (he : ∀ᶠ b in 𝓝 a, ∀ u, E b u ≤ D b u) :
    SmallAt μ a E := by
  intro w hw ε hε
  obtain ⟨B,hB,hI,hb⟩ := h w hw ε hε
  refine ⟨B,hB,hI,?_⟩
  filter_upwards [hb,he] with b hb he u
  exact (mul_le_mul_of_nonneg_left (he u) (hw.nonneg u)).trans (hb u)

lemma SmallAt.mul {w : Row d → ℝ} (h : SmallAt μ a D) (hw : Weight w) :
    SmallAt μ a (fun b u => w u * D b u) := by
  intro v hv ε hε
  simpa only [mul_assoc] using h _ (hv.mul hw) ε hε

lemma SmallAt.add (h : SmallAt μ a D) (h' : SmallAt μ a E) (hμ : PolyMoments μ) :
    SmallAt μ a (fun b u => D b u + E b u) := by
  intro w hw ε hε
  obtain ⟨B,hB,hI,hb⟩ := h w hw _ (half_pos hε)
  obtain ⟨C,hC,hJ,hc⟩ := h' w hw _ (half_pos hε)
  refine ⟨_,hB.add hC,?_,?_⟩
  · rw [integral_add (hB.integrable hμ) (hC.integrable hμ)]
    exact (add_lt_add hI hJ).trans_eq (add_halves ε)
  filter_upwards [hb,hc] with b hb hc u
  rw [mul_add]
  exact add_le_add (hb u) (hc u)

/-- Moving observable on a fixed retained coordinate set. -/
structure Sweep (μ : Measure (Row d)) (a : ι) (f : ι → Row d → ℝ) : Prop where
  meas : ∀ b, Measurable (f b)
  bound : ∃ w, Weight w ∧ ∀ᶠ b in 𝓝 a, ∀ u, |f b u| ≤ w u
  small : SmallAt μ a (fun b u => |f b u - f a u|)

namespace Sweep

variable {f g : ι → Row d → ℝ}

lemma fixed {g : Row d → ℝ} (hm : Measurable g) (hp : PolyBounded g) :
    Sweep μ a (fun _ => g) := by
  refine ⟨fun _ => hm,⟨_,Weight.abs hm hp,Eventually.of_forall fun _ _ => le_rfl⟩,?_⟩
  intro w hw ε hε
  exact ⟨_,Weight.const le_rfl,by simpa using hε,Eventually.of_forall fun _ _ => by simp⟩

lemma parameter {t : ι → ℝ} (h : ContinuousAt t a) : Sweep μ a (fun b _ => t b) := by
  refine ⟨fun _ => measurable_const,⟨_,Weight.const (show 0 ≤ |t a|+1 by positivity),?_⟩,?_⟩
  · exact (h.abs.eventually (gt_mem_nhds (lt_add_one _))).mono fun _ hb _ => hb.le
  intro w hw ε hε
  obtain ⟨r,hr,hr'⟩ := exists_pos_mul_lt hε (∫ u, w u ∂μ)
  refine ⟨_,(Weight.const hr.le).mul hw,by rw [integral_const_mul,mul_comm]; exact hr',?_⟩
  filter_upwards [h.eventually (Metric.ball_mem_nhds _ hr)] with b hb u
  rw [mul_comm]
  exact mul_le_mul_of_nonneg_right (by simpa only [Metric.mem_ball,Real.dist_eq] using hb.le) (hw.nonneg _)

lemma add (h : Sweep μ a f) (h' : Sweep μ a g) (hμ : PolyMoments μ) :
    Sweep μ a (fun b u => f b u + g b u) := by
  obtain ⟨B,hB,hb⟩ := h.bound
  obtain ⟨C,hC,hc⟩ := h'.bound
  refine ⟨fun b => (h.meas b).add (h'.meas b),⟨_,hB.add hC,?_⟩,(h.small.add h'.small hμ).mono ?_⟩
  · filter_upwards [hb,hc] with b hb hc u
    exact (abs_add_le _ _).trans (add_le_add (hb u) (hc u))
  exact Eventually.of_forall fun b u => by rw [add_sub_add_comm]; exact abs_add_le _ _

lemma mul (h : Sweep μ a f) (h' : Sweep μ a g) (hμ : PolyMoments μ) :
    Sweep μ a (fun b u => f b u * g b u) := by
  obtain ⟨B,hB,hb⟩ := h.bound
  obtain ⟨C,hC,hc⟩ := h'.bound
  refine ⟨fun b => (h.meas b).mul (h'.meas b),⟨_,hB.mul hC,?_⟩,
    ((h'.small.mul hB).add (h.small.mul hC) hμ).mono ?_⟩
  · filter_upwards [hb,hc] with b hb hc u
    rw [abs_mul]
    exact mul_le_mul (hb u) (hc u) (abs_nonneg _) (hB.nonneg _)
  filter_upwards [hb] with b hb u
  rw [show f b u * g b u - f a u * g a u =
    f b u * (g b u-g a u) + g a u * (f b u-f a u) by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul,abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right (hb u) (abs_nonneg _))
    (mul_le_mul_of_nonneg_right (hc.self_of_nhds u) (abs_nonneg _))

lemma sum {α : Type*} (s : Finset α) {f : α → ι → Row d → ℝ}
    (h : ∀ i ∈ s, Sweep μ a (f i)) (hμ : PolyMoments μ) :
    Sweep μ a (fun b u => ∑ i ∈ s, f i b u) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (fixed (μ := μ) (a := a) measurable_const (PolyBounded.const 0))
  | @insert i s hi ih =>
    simp only [sum_insert hi]
    exact (h i (mem_insert_self _ _)).add (ih fun j hj => h j (mem_insert_of_mem hj)) hμ

end Sweep

/-- Setwise convergence with arbitrary fixed polynomial weights. -/
structure LawSweep (ν : ι → Measure (Row d)) (a : ι) : Prop where
  moments : ∀ b, PolyMoments (ν b)
  integral : ∀ f, Measurable f → PolyBounded f →
    ContinuousAt (fun b => ∫ u, f u ∂ν b) a

lemma LawSweep.moving {ν : ι → Measure (Row d)} {f : ι → Row d → ℝ}
    (h : LawSweep ν a) (hf : Sweep (ν a) a f) :
    ContinuousAt (fun b => ∫ u, f b u ∂ν b) a := by
  obtain ⟨B,hB,hb⟩ := hf.bound
  have hpa := hB.dominates (hb.self_of_nhds)
  apply Metric.continuousAt_iff'.2
  intro ε hε
  obtain ⟨D,hD,hI,hb'⟩ := hf.small _ (Weight.const zero_le_one) (ε/2) (half_pos hε)
  filter_upwards [hb,hb',(h.integral D hD.meas hD.poly).eventually (gt_mem_nhds hI),
    (h.integral _ (hf.meas a) hpa).eventually (Metric.ball_mem_nhds _ (half_pos hε))] with b hb hb' hD' hF
  have ib := (h.moments b).integrable (hf.meas b).aestronglyMeasurable (hB.dominates hb)
  have ia := (h.moments b).integrable (hf.meas a).aestronglyMeasurable hpa
  refine lt_of_le_of_lt (dist_triangle _ (∫ u, f a u ∂ν b) _) ?_
  apply lt_of_lt_of_eq (add_lt_add _ (Metric.mem_ball.mp hF)) (add_halves ε)
  rw [dist_eq_norm,← integral_sub ib ia]
  exact lt_of_le_of_lt (norm_integral_le_of_norm_le (hD.integrable (h.moments b))
    (ae_of_all _ fun u => by simpa only [Pi.sub_apply,Real.norm_eq_abs,one_mul] using hb' u)) hD'

/-- Charge the arbitrary exceptional set to a fixed polynomial weight. No lower bound
    on a finite-sample rank event, or absolute continuity of a moving law, is needed. -/
lemma Sweep.of_envelope {f : ι → Row d → ℝ} (hμ : PolyMoments μ) (hm : ∀ b, Measurable (f b))
    {V : Row d → ℝ} (hV : Weight V) (hb : ∀ᶠ b in 𝓝 a, ∀ u, |f b u| ≤ V u)
    {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hd : Envelope μ r₀ D)
    {N : Set (Row d)} (hN : MeasurableSet N) (hn : μ N = 0)
    (ho : ∀ r, 0 < r → r ≤ r₀ → ∀ᶠ b in 𝓝 a, ∀ u ∉ N, |f b u-f a u| ≤ D r u) :
    Sweep μ a f := by
  classical
  refine ⟨hm,⟨V,hV,hb⟩,?_⟩
  intro w hw ε hε
  obtain ⟨A,hA,p,hp⟩ := hw.poly.exists_nonneg
  have he := envelope_radial_mul hμ hd hA p
  have hr : ∀ᶠ r in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < r ∧ r ≤ r₀ :=
    eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hd.positive))
  obtain ⟨r,⟨hr,hr'⟩,hI⟩ := (hr.and (he.vanishes.eventually (gt_mem_nhds hε))).exists
  obtain ⟨C,m,hC⟩ := he.bound
  let G (u : Row d) := A * (1+‖u‖)^p * D r u
  have hG : Weight G := ⟨(hC r hr hr').1,⟨C,m,fun u => by
    rw [abs_of_nonneg ((hC r hr hr').2 u).1]
    exact ((hC r hr hr').2 u).2⟩,fun u => ((hC r hr hr').2 u).1⟩
  let H (u : Row d) := w u * (V u + V u)
  have hH : Weight H := hw.mul (hV.add hV)
  have hi : Weight (N.indicator H) := by
    refine ⟨hH.meas.indicator hN,hH.dominates ?_,Set.indicator_nonneg (fun u _ => hH.nonneg u)⟩
    intro u
    by_cases hu : u ∈ N
    · simp [hu,abs_of_nonneg (hH.nonneg u)]
    · simpa [hu] using hH.nonneg u
  refine ⟨_,hG.add hi,?_,?_⟩
  · rw [integral_add (hG.integrable hμ) (hi.integrable hμ),integral_indicator hN,
      setIntegral_measure_zero _ hn,add_zero]
    exact hI
  filter_upwards [hb,ho r hr hr'] with b hfb ho u
  by_cases hu : u ∈ N
  · rw [Set.indicator_of_mem hu]
    exact (mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add (hfb _) (hb.self_of_nhds u)))
      (hw.nonneg _)).trans (le_add_of_nonneg_left (hG.nonneg _))
  · rw [Set.indicator_of_notMem hu,add_zero]
    exact mul_le_mul ((le_abs_self _).trans (hp u)) (ho u hu) (abs_nonneg _) (by positivity)

lemma Sweep.oscillating {e l : ℕ} {A : ι → Row d →L[ℝ] Row e} {t : ι → Row l}
    (hμ : PolyMoments μ) (hA : ContinuousAt A a) (ht : ContinuousAt t a)
    {F : (Row d × Row e) × Row l → ℝ} (hf : H2b μ (A a) (t a) F) :
    Sweep μ a (fun b u => F ((u,A b u),t b)) := by
  obtain ⟨r,C,p,N,D,h⟩ := hf
  obtain ⟨hE,hcut⟩ := cutoff_bound hμ h
  have hC : 0 ≤ C := by
    simpa using (abs_nonneg _).trans (h.growth 0 0 (t a) (by simpa using h.envelope.positive.le))
  have hW : Weight (fun u : Row d => C * (1+‖u‖+(‖A a‖+1)*‖u‖)^p) :=
    (Weight.const hC).mul (((Weight.const zero_le_one).add Weight.norm).add
      ((Weight.const (by positivity)).mul Weight.norm) |>.pow _)
  refine Sweep.of_envelope hμ (fun b => h.measurable.comp
    ((measurable_id.prodMk (A b).continuous.measurable).prodMk measurable_const))
      hW ?_ hE h.nullMeas h.null ?_
  · filter_upwards [ht.eventually (Metric.ball_mem_nhds _ h.envelope.positive),
      hA.norm.eventually (gt_mem_nhds (lt_add_one _))] with b ht hA u
    rw [dist_eq_norm] at ht
    exact (h.growth _ _ _ ht.le).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add_right ((A b).le_of_opNorm_le hA.le _) _) _) hC)
  intro δ hδ hδ'
  filter_upwards [ht.eventually (Metric.ball_mem_nhds _ hδ),
    hA.eventually (Metric.ball_mem_nhds _ hδ)] with b ht hA u hu
  rw [dist_eq_norm] at ht hA
  exact hcut _ hδ hδ' u hu _ hA.le _ ht.le

end TensorEngine.BorelFeedback.VarDim
