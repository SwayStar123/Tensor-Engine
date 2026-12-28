/- θ-jets: Borel families whose mixed θ-derivatives, each coordinate differentiated at most once, live on a box and
are controlled there; their cube form and the pull of cube jets into larger cubes (P484 §2, §10). -/
import TensorEngine.Proofs.DyckTracking.POsc

open MeasureTheory Set Finset Real
open scoped Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open Programs.Measurable

variable {k L p : ℕ}

section Pull

/-- A jet in `L` axes pulled back along `ι` into `p` axes; masks outside the range of `ι` vanish. -/
def pullJ (ι : Fin L → Fin p) (J : Jet L) : Jet p :=
  fun a x => if ∀ i, a i = true → i ∈ range ι then J (fun l => a (ι l)) (fun l => x (ι l)) else 0

lemma pullJ_base (ι : Fin L → Fin p) (J : Jet L) (x : Param p) :
    pullJ ι J (base p) x = J (base L) (fun l => x (ι l)) := by
  have hc : ∀ i, base p i = true → i ∈ range ι := fun i hi => by simp [base] at hi
  simp only [pullJ, eq_true hc, ↓reduceIte]
  rfl

lemma slice_pullJ_succ_false (ι : Fin L → Fin p) (J : Jet L) (t : ℝ) :
    slice (pullJ (fun l => (ι l).succ) J) false t = pullJ ι J := by
  funext a x
  have : (∀ i, front false a i = true → i ∈ range fun l => (ι l).succ) ↔ ∀ i, a i = true → i ∈ range ι := by
    simp [Fin.forall_fin_succ, front, Fin.succ_inj]
  simp only [slice, pullJ, this]
  simp [front]

lemma slice_pullJ_succ_true (ι : Fin L → Fin p) (J : Jet L) (t : ℝ) :
    slice (pullJ (fun l => (ι l).succ) J) true t = fun _ _ => 0 := by
  funext a x
  have : ¬ ∀ i, front true a i = true → i ∈ range fun l => (ι l).succ := fun h => by
    obtain ⟨l, hl⟩ := h 0 (by simp [front])
    exact (Fin.succ_ne_zero _) hl
  simp only [slice, pullJ, this, ↓reduceIte]

lemma slice_pullJ_cons (ι : Fin L → Fin p) (J : Jet (L+1)) (b : Bool) (t : ℝ) :
    slice (pullJ (Fin.cons 0 fun l => (ι l).succ : Fin (L+1) → Fin (p+1)) J) b t = pullJ ι (slice J b t) := by
  funext a x
  have : (∀ i, front b a i = true → i ∈ range (Fin.cons 0 fun l => (ι l).succ : Fin (L+1) → Fin (p+1))) ↔
      ∀ i, a i = true → i ∈ range ι := by
    simp only [Fin.forall_fin_succ, front, Fin.cons_zero, Fin.cons_succ]
    refine ⟨fun h i hi => ?_, fun h => ⟨fun _ => ⟨0, by simp⟩, fun i hi => ?_⟩⟩
    · obtain ⟨l, hl⟩ := h.2 i hi
      cases l using Fin.cases with
      | zero => exact absurd hl (Fin.succ_ne_zero _).symm
      | succ l => exact ⟨l, Fin.succ_inj.mp (by simpa using hl)⟩
    · obtain ⟨l, rfl⟩ := h i hi
      exact ⟨l.succ, by simp⟩
  have hv : (fun l : Fin (L+1) => front b a ((Fin.cons 0 fun l => (ι l).succ : Fin (L+1) → Fin (p+1)) l)) =
      front b fun l => a (ι l) := by
    funext l
    cases l using Fin.cases <;> simp [front]
  have hw : (fun l : Fin (L+1) => front t x ((Fin.cons 0 fun l => (ι l).succ : Fin (L+1) → Fin (p+1)) l)) =
      front t fun l => x (ι l) := by
    funext l
    cases l using Fin.cases <;> simp [front]
  simp only [slice, pullJ, this, hv, hw]

/-- Pulling a regular jet back along an order embedding of axes keeps it regular. -/
lemma JReg.pull : ∀ {p L : ℕ} {ι : Fin L → Fin p}, StrictMono ι → ∀ {J : Jet L}, JReg J → JReg (pullJ ι J) := by
  intro p
  induction p with
  | zero => intro L ι _ J _; trivial
  | succ p ih =>
    intro L ι hι J hJ
    by_cases h0 : ∃ l, ι l = 0
    · obtain ⟨l₀, hl₀⟩ := h0
      cases L with
      | zero => exact l₀.elim0
      | succ L =>
        have hz : ι 0 = 0 := by
          by_contra hne
          have := hι (Fin.pos_iff_ne_zero.mpr (fun h => hne (h ▸ hl₀)) : (0 : Fin (L+1)) < l₀)
          exact absurd (hl₀ ▸ this) (Fin.not_lt_zero _)
        have hne (l : Fin L) : ι l.succ ≠ 0 := fun h =>
          absurd (hz ▸ h ▸ hι (Fin.succ_pos l)) (lt_irrefl _)
        obtain ⟨ι', rfl⟩ : ∃ ι' : Fin L → Fin p, ι = Fin.cons 0 fun l => (ι' l).succ :=
          ⟨fun l => (ι l.succ).pred (hne l), by
            funext l
            cases l using Fin.cases with
            | zero => simpa using hz
            | succ l => simp⟩
        have hι' : StrictMono ι' := fun a b hab =>
          Fin.succ_lt_succ_iff.mp (by simpa using hι (Fin.succ_lt_succ_iff.mpr hab))
        refine ⟨fun x hx => ?_, fun b t ht => ?_⟩
        · have := hJ.1 (fun l => x (ι' l)) fun l => hx _
          simp only [slice_pullJ_cons, pullJ_base]
          exact this
        · rw [slice_pullJ_cons]
          exact ih hι' (hJ.2 b t ht)
    · obtain ⟨ι', rfl⟩ : ∃ ι' : Fin L → Fin p, ι = fun l => (ι' l).succ :=
        ⟨fun l => (ι l).pred (fun h => h0 ⟨l, h⟩), funext fun l => (Fin.succ_pred _ _).symm⟩
      have hι' : StrictMono ι' := fun a b hab => Fin.succ_lt_succ_iff.mp (hι hab)
      refine ⟨fun x hx => ?_, fun b t ht => ?_⟩
      · simp only [slice_pullJ_succ_false, slice_pullJ_succ_true]
        exact acPair.const _
      · cases b
        · rw [slice_pullJ_succ_false]
          exact ih hι' hJ
        · rw [slice_pullJ_succ_true]
          exact JReg.zero

end Pull

section Cube

/-- A bounded derivative makes an absolutely continuous function Lipschitz on the unit interval. -/
lemma acPair.abs_sub_le {f f' : ℝ → ℝ} {B : ℝ} (h : acPair f f') (hB : ∀ t ∈ Icc (0 : ℝ) 1, |f' t| ≤ B)
    {s t : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) (ht : t ∈ Icc (0 : ℝ) 1) (hst : s ≤ t) : |f t - f s| ≤ B * (t - s) := by
  have ha := h.1.mono (show uIcc s t ⊆ uIcc (0 : ℝ) 1 by
    rw [Set.uIcc_of_le hst, Set.uIcc_of_le zero_le_one]
    exact Icc_subset_Icc hs.1 ht.2)
  have hd : ∀ᵐ x ∂(volume : Measure ℝ), x ∈ Ioc (0 : ℝ) 1 → f' x = deriv f x :=
    (ae_restrict_iff' measurableSet_Ioc).mp h.2
  have := intervalIntegral.norm_integral_le_of_norm_le hst (f := deriv f) (g := fun _ => B) ?_
    (intervalIntegrable_const (μ := volume))
  · rw [ha.integral_deriv_eq_sub, intervalIntegral.integral_const, smul_eq_mul, mul_comm] at this
    simpa [Real.norm_eq_abs] using this
  · filter_upwards [hd] with x hx hxm
    have hx0 : x ∈ Ioc (0 : ℝ) 1 := ⟨hs.1.trans_lt hxm.1, hxm.2.trans ht.2⟩
    rw [← hx hx0, Real.norm_eq_abs]
    exact hB x ⟨hx0.1.le, hx0.2⟩

/-- A regular jet bounded on the cube changes along its base mask by at most the bound times the coordinate gaps. -/
lemma JReg.abs_sub_le {B : ℝ} : ∀ {p : ℕ} {J : Jet p}, JReg J → (∀ a x, inside x → |J a x| ≤ B) →
    ∀ {x y : Param p}, inside x → inside y → |J (base p) x - J (base p) y| ≤ B * ∑ i, |x i - y i| := by
  intro p
  induction p with
  | zero => intro J _ _ x y _ _; rw [Subsingleton.elim x y]; simp
  | succ p ih =>
    intro J hJ hB x y hx hy
    obtain ⟨s, x', rfl⟩ := exists_front x
    obtain ⟨t, y', rfl⟩ := exists_front y
    obtain ⟨hs, hx'⟩ := inside_front_iff.mp hx
    obtain ⟨ht, hy'⟩ := inside_front_iff.mp hy
    have hg : ∀ τ ∈ Icc (0 : ℝ) 1, |slice J true τ (base p) x'| ≤ B := fun τ hτ => hB _ _ (inside_front hτ hx')
    have h1 : |J (base (p+1)) (front s x') - J (base (p+1)) (front t x')| ≤ B * |s - t| := by
      have := hJ.1 x' hx'
      simp only [slice, front_base] at this hg
      rcases le_total s t with hst | hst
      · rw [abs_sub_comm, abs_sub_comm s t, abs_of_nonneg (sub_nonneg.mpr hst)]
        exact this.abs_sub_le hg hs ht hst
      · rw [abs_of_nonneg (sub_nonneg.mpr hst)]
        exact this.abs_sub_le hg ht hs hst
    have h2 : |J (base (p+1)) (front t x') - J (base (p+1)) (front t y')| ≤ B * ∑ i, |x' i - y' i| := by
      have := ih (hJ.2 false t ht) (fun a z hz => hB _ _ (inside_front ht hz)) hx' hy'
      simpa only [slice, front_base] using this
    rw [Fin.sum_univ_succ]
    simp only [front, Fin.cons_zero, Fin.cons_succ]
    calc _ ≤ _ := _root_.abs_sub_le (J (base (p+1)) (front s x')) (J (base (p+1)) (front t x'))
            (J (base (p+1)) (front t y'))
      _ ≤ B * |s - t| + B * ∑ i, |x' i - y' i| := add_le_add h1 h2
      _ = _ := by ring


/-- The jet `(2r)^|a| Γ a (c + r (2x - 1))` of the box `c ± r`, as a jet on the unit cube. -/
def cubeJ (c : Row L) (r : ℝ) (Γ : Mask L → Row L → ℝ) : Jet L :=
  fun a x => (2 * r) ^ (univ.filter fun i => a i = true).card * Γ a fun i => c i + r * (2 * x i - 1)

/-- A family in `u` and `θ` with a Borel mixed-derivative jet `Γ` on the box `c ± r`: each coordinate of `θ` is
differentiated at most once (the jets of the cube are regular), `Γ` at the base mask is the family itself, and every
mixed derivative on the box has the envelope `A (1 + ‖u‖)^d`. -/
structure TJet (A : ℝ) (d : ℕ) (c : Row L) (r : ℝ) (g : Row k → Row L → ℝ)
    (Γ : Row k → Mask L → Row L → ℝ) : Prop where
  at_base : ∀ u, Γ u (base L) = g u
  meas : ∀ a, Measurable fun z : Row k × Row L => Γ z.1 a z.2
  reg : ∀ u, JReg (cubeJ c r (Γ u))
  growth : ∀ u a θ, ‖θ - c‖ ≤ r → |Γ u a θ| ≤ A * (1 + ‖u‖) ^ d

variable {A : ℝ} {d : ℕ} {c : Row L} {r : ℝ} {g : Row k → Row L → ℝ} {Γ : Row k → Mask L → Row L → ℝ}

lemma norm_box_le (hr : 0 ≤ r) {x : Param L} (hx : inside x) :
    ‖(fun i => c i + r * (2 * x i - 1)) - c‖ ≤ r := by
  refine (pi_norm_le_iff_of_nonneg hr).mpr fun i => ?_
  have := hx i
  simp only [Pi.sub_apply, add_sub_cancel_left, Real.norm_eq_abs, abs_mul, abs_of_nonneg hr]
  exact mul_le_of_le_one_right hr (abs_le.mpr ⟨by linarith [this.1], by linarith [this.2]⟩)

lemma abs_cubeJ_le {G : Mask L → Row L → ℝ} {E : ℝ} (hr : 0 ≤ r) (h : ∀ a θ, ‖θ - c‖ ≤ r → |G a θ| ≤ E)
    (a : Mask L) {x : Param L} (hx : inside x) : |cubeJ c r G a x| ≤ max 1 (2 * r) ^ L * E := by
  have h1 : (2 * r) ^ (univ.filter fun i => a i = true).card ≤ max 1 (2 * r) ^ L :=
    (pow_le_pow_left₀ (by linarith) (le_max_right _ _) _).trans
      (pow_le_pow_right₀ (le_max_left _ _) ((card_le_univ _).trans_eq (Fintype.card_fin L)))
  have hE : 0 ≤ E := (abs_nonneg _).trans (h a c (by simpa using hr))
  rw [cubeJ, abs_mul, abs_of_nonneg (by positivity)]
  exact mul_le_mul h1 (h a _ (norm_box_le hr hx)) (abs_nonneg _) (by positivity)

lemma TJet.nonneg (h : TJet A d c r g Γ) (hr : 0 ≤ r) : 0 ≤ A := by
  have := h.growth 0 (base L) c (by simpa using hr)
  simpa using (abs_nonneg _).trans this

/-- A θ-jet composed with a norm-decreasing Borel map of the inputs. -/
lemma TJet.comp {k' : ℕ} (h : TJet A d c r g Γ) (hr : 0 ≤ r) (φ : Row k' → Row k) (hφ : Measurable φ)
    (hn : ∀ u, ‖φ u‖ ≤ ‖u‖) {g' : Row k' → Row L → ℝ} (hg : ∀ u, g' u = g (φ u)) :
    TJet A d c r g' (fun u => Γ (φ u)) where
  at_base u := (h.at_base (φ u)).trans (hg u).symm
  meas a := (h.meas a).comp ((hφ.comp measurable_fst).prodMk measurable_snd)
  reg u := h.reg (φ u)
  growth u a θ hθ := (h.growth (φ u) a θ hθ).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add_right (hn u) 1) d) (h.nonneg hr))

/-- A θ-jet keeps its envelope at a larger amplitude. -/
lemma TJet.mono_amp {A' : ℝ} (h : TJet A d c r g Γ) (hA : A ≤ A') : TJet A' d c r g Γ where
  at_base := h.at_base
  meas := h.meas
  reg := h.reg
  growth u a θ hθ := (h.growth u a θ hθ).trans (mul_le_mul_of_nonneg_right hA (by positivity))

/-- A θ-jet keeps its envelope at a larger input degree. -/
lemma TJet.mono_deg {d' : ℕ} (h : TJet A d c r g Γ) (hr : 0 ≤ r) (hd : d ≤ d') : TJet A d' c r g Γ where
  at_base := h.at_base
  meas := h.meas
  reg := h.reg
  growth u a θ hθ := (h.growth u a θ hθ).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_right₀ (by linarith [norm_nonneg u]) hd) (h.nonneg hr))

/-- The cube jets of a θ-jet are a parametrised oscillation whose weights are those of the reads `S`. -/
lemma TJet.posc {S : Finset ℕ} (h : TJet A d c r g Γ) (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hS : ∀ u v : Row k, (∀ i : Fin k, i.val ∈ S → u i = v i) → Γ u = Γ v) :
    POsc (2 ^ L * A) d (fun _ j => 2 * if j ∈ S then 1 else 0) fun u => cubeJ c r (Γ u) := by
  have hA := h.nonneg hr0
  have hm : max 1 (2 * r) ^ L ≤ 2 ^ L := pow_le_pow_left₀ (by positivity) (max_le (by norm_num) (by linarith)) L
  have hg (u : Row k) (a : Mask L) {x : Param L} (hx : inside x) :
      |cubeJ c r (Γ u) a x| ≤ 2 ^ L * A * (1 + ‖u‖) ^ d :=
    (abs_cubeJ_le hr0 (h.growth u) a hx).trans (by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_right hm (by positivity))
  refine ⟨by positivity, fun a j => by positivity, fun j _ _ _ => le_rfl, fun a => ?_, h.reg, fun u a x hx => hg u a hx,
    fun j _ u v huv a x hx => ?_⟩
  · have hθ : Measurable fun z : Row k × Param L => fun i => c i + r * (2 * z.2 i - 1) :=
      measurable_pi_iff.mpr fun i => measurable_const.add (measurable_const.mul
        ((measurable_const.mul ((measurable_pi_apply i).comp measurable_snd)).sub measurable_const))
    exact measurable_const.mul ((h.meas a).comp (measurable_fst.prodMk hθ))
  · by_cases hj : j ∈ S
    · have hu := hg u a hx
      have hv := hg v a hx
      have hn : (1 + ‖u‖) ≤ 1 + ‖(u, v)‖ := by linarith [norm_fst_le (u, v)]
      have hn' : (1 + ‖v‖) ≤ 1 + ‖(u, v)‖ := by linarith [norm_snd_le (u, v)]
      have hp := pow_le_pow_left₀ (by positivity) hn d
      have hp' := pow_le_pow_left₀ (by positivity) hn' d
      have h2 : 0 ≤ 2 ^ L * A := by positivity
      calc |cubeJ c r (Γ u) a x - cubeJ c r (Γ v) a x| ≤ |cubeJ c r (Γ u) a x| + |cubeJ c r (Γ v) a x| :=
            abs_sub _ _
        _ ≤ 2 ^ L * A * (1 + ‖(u, v)‖) ^ d + 2 ^ L * A * (1 + ‖(u, v)‖) ^ d :=
            add_le_add (hu.trans (mul_le_mul_of_nonneg_left hp h2)) (hv.trans (mul_le_mul_of_nonneg_left hp' h2))
        _ = 2 ^ L * A * (2 * if j ∈ S then 1 else 0) * (1 + ‖(u, v)‖) ^ d := by
            simp only [hj, ↓reduceIte]
            ring
    · have : Γ u = Γ v := hS u v fun i hi => huv i (fun e => hj (e ▸ hi))
      simp [this, hj]

/-- A θ-jet is continuous on its box. -/
lemma TJet.continuousOn (h : TJet A d c r g Γ) (hr : 0 < r) (u : Row k) :
    ContinuousOn (g u) (Metric.closedBall c r) := by
  have hJ : ∀ (a : Mask L) (x : Param L), inside x →
      |cubeJ c r (Γ u) a x| ≤ max 1 (2 * r) ^ L * (A * (1 + ‖u‖) ^ d) :=
    fun a x hx => abs_cubeJ_le hr.le (h.growth u) a hx
  have hξ (θ : Row L) (hθ : θ ∈ Metric.closedBall c r) : inside fun i => (θ i - c i + r) / (2 * r) := fun i => by
    have := abs_le.mp (by simpa [Real.dist_eq] using (dist_le_pi_dist θ c i).trans (Metric.mem_closedBall.mp hθ))
    exact ⟨div_nonneg (by linarith [this.1]) (by positivity), div_le_one_of_le₀ (by linarith [this.2]) (by positivity)⟩
  have hg (θ : Row L) : g u θ = cubeJ c r (Γ u) (base L) fun i => (θ i - c i + r) / (2 * r) := by
    have hθ : (fun i => c i + r * (2 * ((θ i - c i + r) / (2 * r)) - 1)) = θ := by
      funext i
      field_simp
      ring
    have hc : (univ.filter fun i : Fin L => base L i = true).card = 0 := by simp [base]
    rw [cubeJ, hc, hθ, pow_zero, one_mul, h.at_base]
  have hB0 : 0 ≤ max 1 (2 * r) ^ L * (A * (1 + ‖u‖) ^ d) := by
    have := h.nonneg hr.le
    positivity
  refine (LipschitzOnWith.of_dist_le_mul (K := Real.toNNReal (max 1 (2 * r) ^ L * (A * (1 + ‖u‖) ^ d) * L / (2 * r)))
    fun θ hθ θ' hθ' => ?_).continuousOn
  rw [hg θ, hg θ', Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
  refine (JReg.abs_sub_le (h.reg u) hJ (hξ θ hθ) (hξ θ' hθ')).trans ?_
  have hs : ∑ i, |(θ i - c i + r) / (2 * r) - (θ' i - c i + r) / (2 * r)| ≤ L * (dist θ θ' / (2 * r)) := by
    refine (sum_le_card_nsmul univ _ (dist θ θ' / (2 * r)) fun i _ => ?_).trans_eq (by simp)
    rw [← sub_div, abs_div, abs_of_pos (by positivity : 0 < 2 * r)]
    refine div_le_div_of_nonneg_right ?_ (by positivity)
    simpa [Real.dist_eq] using dist_le_pi_dist θ θ' i
  calc _ ≤ _ := mul_le_mul_of_nonneg_left hs hB0
    _ = _ := by ring

/-- A Borel family with a polynomial θ-jet on the set `S`: on every box of radius at most one inside `S`, with a
constant polynomial in the centre. -/
def PolyJetBy (A : ℝ) (d e : ℕ) (S : Set (Row L)) (g : Row k → Row L → ℝ) : Prop :=
  (Measurable fun z : Row k × Row L => g z.1 z.2) ∧
    ∃ Γ : Row k → Mask L → Row L → ℝ, ∀ (c : Row L) (r : ℝ), 0 < r → r ≤ 1 → Metric.closedBall c r ⊆ S →
      TJet (A * (2 + ‖c‖) ^ e) d c r g Γ

/-- Some envelope constants make `g` a polynomial θ-jet on `S`. Shrinking a radius-one jet needs `JReg` of an affine
sub-cube, an absolutely continuous change of variable on every slice (not proved; well over the size worth carrying
here), so jets are asked on every box of radius at most one inside `S`. -/
def PolyJet (S : Set (Row L)) (g : Row k → Row L → ℝ) : Prop :=
  ∃ (A : ℝ) (d e : ℕ), PolyJetBy A d e S g

/-- A polynomial jet on a set is one on every smaller set. -/
lemma PolyJet.mono_set {S S' : Set (Row L)} {g : Row k → Row L → ℝ} (h : PolyJet S g) (hS : S' ⊆ S) : PolyJet S' g :=
  let ⟨A, d, e, hm, Γ, hT⟩ := h
  ⟨A, d, e, hm, Γ, fun c r hr hr1 hc => hT c r hr hr1 (hc.trans hS)⟩

/-- A polynomial jet is jointly measurable. -/
lemma PolyJet.measurable {S : Set (Row L)} {g : Row k → Row L → ℝ} (h : PolyJet S g) :
    Measurable fun z : Row k × Row L => g z.1 z.2 :=
  let ⟨_, _, _, hm, _⟩ := h
  hm

/-- Around an interior point of its set, a polynomial jet is a jet on a box of radius at most one. -/
lemma PolyJetBy.ball {A : ℝ} {d e : ℕ} {S : Set (Row L)} {g : Row k → Row L → ℝ} (h : PolyJetBy A d e S g) {θ : Row L}
    (hθ : θ ∈ interior S) : ∃ (ρ : ℝ) (Γ : Row k → Mask L → Row L → ℝ), 0 < ρ ∧ ρ ≤ 1 ∧
      TJet (A * (2 + ‖θ‖) ^ e) d θ ρ g Γ := by
  obtain ⟨-, Γ, hT⟩ := h
  obtain ⟨r, hr, hrS⟩ := Metric.isOpen_iff.mp isOpen_interior θ hθ
  have hρ : 0 < min (r / 2) 1 := lt_min (half_pos hr) one_pos
  exact ⟨min (r / 2) 1, Γ, hρ, min_le_right _ _, hT θ _ hρ (min_le_right _ _) fun x hx =>
    interior_subset (hrS (Metric.mem_ball.mpr
      (lt_of_le_of_lt (Metric.mem_closedBall.mp hx) ((min_le_left _ _).trans_lt (half_lt_self hr)))))⟩

/-- A polynomial jet is bounded by a polynomial in the scalars and the input at every interior point of its set. -/
lemma PolyJet.bound {S : Set (Row L)} {g : Row k → Row L → ℝ} (h : PolyJet S g) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ ∀ θ ∈ interior S, ∀ u : Row k, |g u θ| ≤ A * (2 + ‖θ‖) ^ e * (1 + ‖u‖) ^ d := by
  obtain ⟨A, d, e, hA⟩ := h
  refine ⟨|A|, d, e, abs_nonneg _, fun θ hθ u => ?_⟩
  obtain ⟨ρ, Γ, hρ, hρ1, hT⟩ := hA.ball hθ
  have h1 := hT.growth u (base L) θ (by simpa using hρ.le)
  rw [congrFun (hT.at_base u) θ] at h1
  refine h1.trans ?_
  have : 0 ≤ (2 + ‖θ‖) ^ e * (1 + ‖u‖) ^ d := by positivity
  nlinarith [le_abs_self A, abs_nonneg A]

/-- A polynomial jet is continuous in `θ` at every interior point of its set. -/
lemma PolyJet.continuousAt {S : Set (Row L)} {g : Row k → Row L → ℝ} (h : PolyJet S g) {θ : Row L}
    (hθ : θ ∈ interior S) (u : Row k) : ContinuousAt (g u) θ := by
  obtain ⟨A, d, e, hA⟩ := h
  obtain ⟨ρ, Γ, hρ, hρ1, hT⟩ := hA.ball hθ
  exact (hT.continuousOn hρ u).continuousAt (Metric.closedBall_mem_nhds θ hρ)

/-- A polynomially bounded Borel gate that ignores the scalars is a polynomial jet: its mixed derivatives vanish. -/
lemma polyJet_indep {α : Row k → ℝ} (hα : Measurable α) (hb : PolyBounded α) :
    PolyJet Set.univ fun (u : Row k) (_ : Row L) => α u := by
  obtain ⟨A, hA, d, hd⟩ := hb.exists_nonneg
  refine ⟨A, d, 0, hα.comp measurable_fst, fun u a _ => if a = base L then α u else 0, fun c r hr hr1 _ => ?_⟩
  refine ⟨fun u => ?_, fun a => ?_, fun u => ?_, fun u a θ _ => ?_⟩
  · funext θ
    simp
  · by_cases ha : a = base L
    · simp only [ha, ↓reduceIte]
      exact hα.comp measurable_fst
    · simp [ha]
  · have : cubeJ c r (fun a _ => if a = base L then α u else 0) = pullJ (Fin.elim0 : Fin 0 → Fin L) fun _ _ => α u := by
      funext a x
      by_cases ha : a = base L
      · subst ha
        simp [cubeJ, pullJ, base]
      · have : ¬ ∀ i, a i = true → i ∈ range (Fin.elim0 : Fin 0 → Fin L) := fun h' => ha (funext fun i => by
          cases hai : a i
          · rfl
          · exact absurd (h' i hai) (by simp))
        simp only [pullJ, this, cubeJ, ha, ite_false, mul_zero]
    rw [this]
    exact JReg.pull (fun a => a.elim0) trivial
  · by_cases ha : a = base L
    · simpa [ha] using hd u
    · simp only [ha, ite_false, abs_zero]
      positivity

/-- A constant is a polynomial jet. -/
lemma polyJet_const (c : ℝ) : PolyJet Set.univ fun (_ : Row k) (_ : Row L) => c :=
  polyJet_indep measurable_const (PolyBounded.const c)

/-- A gate factoring as a polynomially bounded row function times a scalar function that is bounded with its derivative
on `T` and absolutely continuous along affine sections inside `T` is a polynomial jet in one scalar on the scalars
reading `T`. -/
lemma polyJet_mul {α : Row k → ℝ} {G G' : ℝ → ℝ} {T : Set ℝ} {B : ℝ} (hα : Measurable α) (hαb : PolyBounded α)
    (hG : Measurable G) (hG' : Measurable G') (hb : ∀ s ∈ T, |G s| ≤ B ∧ |G' s| ≤ B)
    (hac : ∀ b r : ℝ, 0 < r → Icc (b - r) (b + r) ⊆ T →
      acPair (fun t => G (b + r * (2 * t - 1))) fun t => 2 * r * G' (b + r * (2 * t - 1))) :
    PolyJet {θ : Row 1 | θ 0 ∈ T} fun (u : Row k) (θ : Row 1) => α u * G (θ 0) := by
  obtain ⟨A, hA, d, hd⟩ := hαb.exists_nonneg
  have hm : Measurable fun z : Row k × Row 1 => α z.1 * G (z.2 0) :=
    (hα.comp measurable_fst).mul (hG.comp ((measurable_pi_apply 0).comp measurable_snd))
  refine ⟨A * |B|, d, 0, hm, fun u a θ => α u * if a 0 then G' (θ 0) else G (θ 0), fun c r hr hr1 hc => ?_⟩
  have hT (θ : Row 1) (hθ : ‖θ - c‖ ≤ r) : θ 0 ∈ T := hc (mem_closedBall_iff_norm.2 hθ)
  refine ⟨fun u => ?_, fun a => ?_, fun u => ?_, fun u a θ hθ => ?_⟩
  · funext θ
    simp [base]
  · by_cases ha : a 0 = true
    · simp only [ha, ↓reduceIte]
      exact (hα.comp measurable_fst).mul (hG'.comp ((measurable_pi_apply 0).comp measurable_snd))
    · simp only [ha]
      exact hm
  · refine ⟨fun x _ => ?_, fun _ _ _ => trivial⟩
    have e0 : (fun t => slice (cubeJ c r fun a θ => α u * if a 0 then G' (θ 0) else G (θ 0)) false t (base 0) x) =
        fun t => α u * G (c 0 + r * (2 * t - 1)) := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
    have e1 : (fun t => slice (cubeJ c r fun a θ => α u * if a 0 then G' (θ 0) else G (θ 0)) true t (base 0) x) =
        fun t => α u * (2 * r * G' (c 0 + r * (2 * t - 1))) := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
      ring
    rw [e0, e1]
    refine (hac (c 0) r hr fun s hs => hT (fun _ => s) ?_).const_mul (α u)
    refine (pi_norm_le_iff_of_nonneg hr.le).2 fun i => ?_
    obtain rfl : i = 0 := Subsingleton.elim _ _
    simpa [abs_le, sub_le_iff_le_add, le_sub_iff_add_le, add_comm] using hs
  · have hg := hb (θ 0) (hT θ hθ)
    have hu : |α u| ≤ A * (1 + ‖u‖) ^ d := hd u
    have hi : |if a 0 = true then G' (θ 0) else G (θ 0)| ≤ |B| := by
      split_ifs
      exacts [hg.2.trans (le_abs_self B), hg.1.trans (le_abs_self B)]
    rw [abs_mul, pow_zero, mul_one]
    calc _ ≤ A * (1 + ‖u‖) ^ d * |B| := mul_le_mul hu hi (abs_nonneg _) (by positivity)
      _ = _ := by ring

/-- The positive part `max (a - θ) 0` along a segment, with its derivative away from the kink. -/
lemma acPair_posPart_sub (a b : ℝ) {r : ℝ} (hr : 0 < r) :
    acPair (fun t => max (a - (b + r * (2 * t - 1))) 0)
      fun t => 2 * r * if b + r * (2 * t - 1) < a then -1 else 0 := by
  have hL : LipschitzWith (Real.toNNReal (2 * r)) fun t => max (a - (b + r * (2 * t - 1))) 0 :=
    LipschitzWith.of_dist_le_mul fun s t => by
      rw [Real.dist_eq, Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
      refine (abs_max_sub_max_le_abs _ _ _).trans (le_of_eq ?_)
      rw [show a - (b + r * (2 * s - 1)) - (a - (b + r * (2 * t - 1))) = -(2 * r * (s - t)) by ring, abs_neg,
        abs_mul, abs_of_pos (by positivity : 0 < 2 * r)]
  refine acPair.of_hasDerivAt hL.lipschitzOnWith.absolutelyContinuousOnInterval ?_
  have h1 : ∀ᵐ t ∂(volume : Measure ℝ), t ≠ ((a - b) / r + 1) / 2 := by simp [ae_iff, measure_singleton]
  filter_upwards [ae_restrict_of_ae h1] with t ht
  have hin : HasDerivAt (fun t : ℝ => a - (b + r * (2 * t - 1))) (-(2 * r)) t :=
    (((((hasDerivAt_id t).const_mul 2).sub_const 1).const_mul r).const_add b).const_sub a |>.congr_deriv (by
      simp
      ring)
  have hc : Continuous fun t : ℝ => b + r * (2 * t - 1) := by fun_prop
  have hne : b + r * (2 * t - 1) ≠ a := fun h => ht (by
    rw [← h]
    field_simp
    ring)
  rcases hne.lt_or_gt with hlt | hgt
  · rw [ite_eq_left hlt, show 2 * r * (-1 : ℝ) = -(2 * r) by ring]
    refine hin.congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt hc continuous_const).mem_nhds hlt] with s hs
    exact max_eq_left (sub_nonneg.2 (le_of_lt hs))
  · rw [ite_eq_right hgt.not_gt, mul_zero]
    refine (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt continuous_const hc).mem_nhds hgt] with s hs
    exact max_eq_right (sub_nonpos.2 (le_of_lt hs))

/-- A polynomially bounded row function minus the scalar, cut at zero, is a polynomial jet: the kink moves with the
row and is crossed absolutely continuously. -/
lemma polyJet_posPart_sub {α : Row k → ℝ} (hα : Measurable α) (hαb : PolyBounded α) :
    PolyJet Set.univ fun (u : Row k) (θ : Row 1) => max (α u - θ 0) 0 := by
  obtain ⟨A, hA, d, hd⟩ := hαb.exists_nonneg
  have h0 : Measurable fun z : Row k × Row 1 => z.2 0 := (measurable_pi_apply 0).comp measurable_snd
  have hm : Measurable fun z : Row k × Row 1 => max (α z.1 - z.2 0) 0 :=
    ((hα.comp measurable_fst).sub h0).max measurable_const
  have hm' : Measurable fun z : Row k × Row 1 => if z.2 0 < α z.1 then (-1 : ℝ) else 0 :=
    Measurable.ite (measurableSet_lt h0 (hα.comp measurable_fst)) measurable_const measurable_const
  refine ⟨A + 1, d, 1, hm, fun u a θ => if a 0 then (if θ 0 < α u then -1 else 0) else max (α u - θ 0) 0,
    fun c r hr hr1 _ => ?_⟩
  refine ⟨fun u => ?_, fun a => ?_, fun u => ?_, fun u a θ hθ => ?_⟩
  · funext θ
    simp [base]
  · by_cases ha : a 0 = true
    · simp only [ha]
      exact hm'
    · simp only [ha]
      exact hm
  · refine ⟨fun x _ => ?_, fun _ _ _ => trivial⟩
    have e0 : (fun t => slice (cubeJ c r fun a θ => if a 0 then (if θ 0 < α u then -1 else 0)
        else max (α u - θ 0) 0) false t (base 0) x) = fun t => max (α u - (c 0 + r * (2 * t - 1))) 0 := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
    have e1 : (fun t => slice (cubeJ c r fun a θ => if a 0 then (if θ 0 < α u then -1 else 0)
        else max (α u - θ 0) 0) true t (base 0) x) =
        fun t => 2 * r * if c 0 + r * (2 * t - 1) < α u then -1 else 0 := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
    rw [e0, e1]
    exact acPair_posPart_sub (α u) (c 0) hr
  · have hu : |α u| ≤ A * (1 + ‖u‖) ^ d := hd u
    have h1 : 1 ≤ (1 + ‖u‖) ^ d := one_le_pow₀ (by linarith [norm_nonneg u])
    have hθ0 : |θ 0| ≤ 1 + ‖c‖ := by
      refine (norm_le_pi_norm θ 0).trans ((norm_le_norm_add_norm_sub' θ c).trans ?_)
      linarith
    have key : (1 : ℝ) ≤ (A + 1) * (2 + ‖c‖) ^ 1 ∧
        A * (1 + ‖u‖) ^ d + (1 + ‖c‖) ≤ (A + 1) * (2 + ‖c‖) ^ 1 * (1 + ‖u‖) ^ d := by
      have hc := norm_nonneg c
      rw [pow_one]
      refine ⟨by nlinarith, ?_⟩
      nlinarith [mul_nonneg (mul_nonneg hA (zero_le_one.trans h1)) (add_nonneg zero_le_one hc),
        mul_le_mul_of_nonneg_left h1 (add_nonneg zero_le_one hc)]
    split_ifs
    · rw [abs_neg, abs_one]
      exact key.1.trans (le_mul_of_one_le_right (zero_le_one.trans key.1) h1)
    · rw [abs_zero]
      exact mul_nonneg (zero_le_one.trans key.1) (zero_le_one.trans h1)
    · refine le_trans ?_ key.2
      rw [abs_of_nonneg (le_max_right _ _)]
      refine max_le ?_ (add_nonneg (mul_nonneg hA (zero_le_one.trans h1)) (by positivity))
      linarith [le_abs_self (α u), neg_abs_le (θ 0)]

end Cube


section POscCalc

variable {A : ℝ} {q : ℕ}

lemma JM.pull {ι : Fin L → Fin p} {Ω : Type} [MeasurableSpace Ω] {J : Ω → Jet L} (h : JM J) :
    JM fun w => pullJ ι (J w) := by
  intro a
  by_cases hc : ∀ i, a i = true → i ∈ range ι
  · have : (fun z : Ω × Param p => pullJ ι (J z.1) a z.2) =
        fun z => J z.1 (fun l => a (ι l)) fun l => z.2 (ι l) := funext fun _ => ite_eq_left hc
    rw [this]
    exact (h fun l => a (ι l)).comp (measurable_fst.prodMk
      (measurable_pi_iff.mpr fun l => (measurable_pi_apply (ι l)).comp measurable_snd))
  · have : (fun z : Ω × Param p => pullJ ι (J z.1) a z.2) = fun _ => 0 := funext fun _ => ite_eq_right hc
    rw [this]
    exact measurable_const

/-- Pulling a parametrised oscillation back along an order embedding of axes keeps its constants. -/
lemma POsc.pull {ι : Fin L → Fin p} (hι : StrictMono ι) {w : Mask L → ℕ → ℝ} {F : Row k → Jet L}
    (h : POsc A q w F) : POsc A q (fun a j => w (fun l => a (ι l)) j) fun u => pullJ ι (F u) where
  nonneg := h.nonneg
  weights a j := h.weights _ j
  mono j a b hab := h.mono j fun l => hab (ι l)
  meas := h.meas.pull
  reg u := (h.reg u).pull hι
  growth u a x hx := by
    unfold pullJ
    split_ifs
    · exact h.growth u _ _ fun l => hx (ι l)
    · simpa using mul_nonneg h.nonneg (by positivity)
  osc j hj u v huv a x hx := by
    unfold pullJ
    split_ifs
    · exact h.osc j hj u v huv _ _ fun l => hx (ι l)
    · simpa using mul_nonneg (mul_nonneg h.nonneg (h.weights _ j)) (by positivity)

/-- Rescaling constant weights by `κ` costs the factor `max 1 κ⁻¹` in the amplitude. -/
lemma POsc.reweight {b : ℕ → ℝ} {F : Row k → Jet p} (h : POsc A q (fun _ => b) F) {κ : ℝ} (hκ : 0 < κ) :
    POsc (A * max 1 κ⁻¹) q (fun _ j => κ * b j) F where
  nonneg := mul_nonneg h.nonneg (zero_le_one.trans (le_max_left _ _))
  weights _ j := mul_nonneg hκ.le (h.weights (base p) j)
  mono _ := monotone_const
  meas := h.meas
  reg := h.reg
  growth u a x hx := (h.growth u a x hx).trans (mul_le_mul_of_nonneg_right
    (le_mul_of_one_le_right h.nonneg (le_max_left _ _)) (by positivity))
  osc j hj u v huv a x hx := by
    have hM : 1 ≤ max 1 κ⁻¹ * κ := by
      calc (1 : ℝ) = κ⁻¹ * κ := (inv_mul_cancel₀ hκ.ne').symm
        _ ≤ max 1 κ⁻¹ * κ := mul_le_mul_of_nonneg_right (le_max_right _ _) hκ.le
    have h1 : A * b j ≤ A * max 1 κ⁻¹ * (κ * b j) := by
      have := mul_le_mul_of_nonneg_left hM (mul_nonneg h.nonneg (h.weights (base p) j))
      linarith
    exact (h.osc j hj u v huv a x hx).trans (mul_le_mul_of_nonneg_right h1 (by positivity))

/-- Constant weights `c * w` give the weights `w` at the price of the factor `c`. -/
lemma POsc.unscale {w : ℕ → ℝ} {F : Row k → Jet p} {c : ℝ} (hw : ∀ j, 0 ≤ w j) (hc : 1 ≤ c)
    (h : POsc A q (fun _ j => c * w j) F) : POsc (A * c) q (fun _ => w) F where
  nonneg := mul_nonneg h.nonneg (zero_le_one.trans hc)
  weights _ := hw
  mono _ := monotone_const
  meas := h.meas
  reg := h.reg
  growth u a x hx := (h.growth u a x hx).trans (mul_le_mul_of_nonneg_right
    (le_mul_of_one_le_right h.nonneg hc) (by positivity))
  osc j hj u v huv a x hx := by
    refine (h.osc j hj u v huv a x hx).trans (le_of_eq ?_)
    ring

/-- The cube jets of a θ-jet, pulled into a cube of more coordinates, are a parametrised oscillation whose weights are
those of the reads `S`. -/
lemma TJet.posc_pull {l : ℕ} {ι : Fin l → Fin p} (hι : StrictMono ι) {S : Finset ℕ} {c : Row l} {g : Row k → Row l → ℝ}
    {Γ : Row k → Mask l → Row l → ℝ} (h : TJet A d c r g Γ) (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hS : ∀ u v : Row k, (∀ i : Fin k, i.val ∈ S → u i = v i) → Γ u = Γ v) :
    POsc (2 ^ l * A * 2) d (fun _ j => if j ∈ S then 1 else 0) fun u => pullJ ι (cubeJ c r (Γ u)) :=
  ((h.posc hr0 hr1 hS).pull hι).unscale (fun j => by split_ifs <;> norm_num) (by norm_num)

/-- A parametrised oscillation times a fixed bounded regular jet is a parametrised oscillation. -/
lemma POsc.mulJ_right {w : Mask p → ℕ → ℝ} {F : Row k → Jet p} (h : POsc A q w F) {G : Jet p} {Ψ : ℝ}
    (hG : JReg G) (hGm : ∀ a, Measurable (G a)) (hΨ : ∀ a x, inside x → |G a x| ≤ Ψ) :
    POsc (2 ^ p * A * Ψ) q w fun u => mulJ (F u) G := by
  have hΨ0 : 0 ≤ Ψ := (abs_nonneg _).trans (hΨ (base p) 0 inside_zero)
  have hc : Monotone fun _ : Mask p => Ψ := monotone_const
  have hA := h.nonneg
  refine ⟨by positivity, h.weights, h.mono, h.meas.mulJ fun a => (hGm a).comp measurable_snd,
    fun u => (h.reg u).mulJ hG, fun u a x hx => ?_, fun j hj u v huv a x hx => ?_⟩
  · have hb := mulJ_bound (φ := fun _ => A * (1 + ‖u‖) ^ q) (ψ := fun _ => Ψ) monotone_const monotone_const
      (fun _ => by positivity) (fun _ => hΨ0) (fun a x hx => h.growth u a x hx)
      (fun a x hx => hΨ a x hx) a x hx
    refine hb.trans_eq ?_
    ring
  · have hb := mulJ_bound (φ := fun a => A * w a j * (1 + ‖(u, v)‖) ^ q) (ψ := fun _ => Ψ)
      (fun a b hab => mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (h.mono j hab) h.nonneg)
        (by positivity))
      monotone_const (fun a => by
        have := h.weights a j
        positivity) (fun _ => hΨ0)
      (f := F u - F v) (g := G) (fun a x hx => h.osc j hj u v huv a x hx) (fun a x hx => hΨ a x hx) a x hx
    rw [mulJ_sub_left] at hb
    refine hb.trans_eq ?_
    ring

end POscCalc

/-- Polynomial growth and polynomially bounded difference quotients. -/
def PolyLip (Φ : Row L → ℝ) : Prop :=
  ∃ (A : ℝ) (e : ℕ), 0 ≤ A ∧ (∀ x, |Φ x| ≤ A * (1 + ‖x‖) ^ e) ∧
    ∀ x y, |Φ x - Φ y| ≤ A * (1 + ‖x‖ + ‖y‖) ^ e * ‖x - y‖

/-- Every point has a neighbourhood on which the function is bounded. -/
def LocBdd (Φ : Row L → ℝ) : Prop := ∀ x, ∃ V ∈ 𝓝 x, ∃ B, ∀ y ∈ V, |Φ y| ≤ B

/-- A locally bounded function is bounded on every compact set. -/
lemma LocBdd.bddOn {Φ : Row L → ℝ} (h : LocBdd Φ) {S : Set (Row L)} (hS : IsCompact S) :
    ∃ B, ∀ x ∈ S, |Φ x| ≤ B := by
  refine hS.induction_on (p := fun S => ∃ B, ∀ x ∈ S, |Φ x| ≤ B) ⟨0, by simp⟩
    (fun s t hst ⟨B, hB⟩ => ⟨B, fun x hx => hB x (hst hx)⟩)
    (fun s t ⟨B, hB⟩ ⟨B', hB'⟩ => ⟨max B B', fun x hx => hx.elim (fun hx => (hB x hx).trans (le_max_left _ _))
      fun hx => (hB' x hx).trans (le_max_right _ _)⟩) fun x _ => ?_
  obtain ⟨V, hV, B, hB⟩ := h x
  exact ⟨S ∩ V, inter_mem_nhdsWithin S hV, B, fun y hy => hB y hy.2⟩

end TensorEngine.DyckTracking
