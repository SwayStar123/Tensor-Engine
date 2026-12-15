import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import Mathlib.MeasureTheory.Measure.Portmanteau

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

universe u

open NT Programs Programs.OuterAS
variable {H d B T : ℕ}

/-- Characterize a joint row ket by all PL readings of the supplied execution [defn:ket]. -/
def RowKet (rows : (n : ℕ) → Draw H d n → Fin n → SiteValues T B)
    (m : Measure (SiteValues T B)) : Prop :=
  IsProbabilityMeasure m ∧ ∀ F : SiteValues T B → ℝ, SitePL F → ∃ A : Readout H d,
    (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z = (∑ i, F (rows n z i)) / n) ∧
      A.ket = ∫ v, F v ∂m

def trainedRow (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (γ : Gains H) (l : Fin (H+1)) (back : Bool) (n : ℕ)
    (z : Draw H d n) (j : Fin n) (i : Site T B) : ℝ :=
  let W := trained (AbcdParam.mup (H+1)) φ ξ R (1-ρ)
    (fun _ s _ _ k => (γ s k)⁻¹) i.1.val z
  if back then (n : ℝ) * sensitivity φ ξ W l.val i.2 j
  else φ (preact φ ξ W l.val i.2 j)

/-- Looking up an earlier state of a snoc history agrees with stopping at that step. -/
private lemma history_lookup (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (decay : ℝ) (ν : Divisor H d) {n : ℕ} (z : Draw H d n)
    (t : ℕ) (s : Fin (t+1)) :
    history p φ ξ R decay ν z t s = trained p φ ξ R decay ν s.val z := by
  induction t with
  | zero =>
    have he : s = Fin.last 0 := Fin.ext (by have := s.isLt; simp only [Fin.val_last]; omega)
    subst s
    rfl
  | succ t ih =>
    refine Fin.lastCases rfl (fun u => ?_) s
    simpa only [history, Fin.snoc_castSucc, Fin.val_castSucc] using ih u

/-- Register addresses for the whole trained history in one finite execution. -/
private theorem trained_row_registers (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (T : ℕ) :
    ∃ (P : PrimitiveProgram H (d+1) 0) (K : ℕ)
      (addr : Fin (H+1) → Bool → Site T B → Fin (K+K)),
      ∀ n, 0 < n → ∀ (z : Draw H d n) j l b i,
        P.rows K 0 z j (addr l b i) = trainedRow φ ξ R ρ γ l b n z j i := by
  obtain ⟨P, K, addr, _, h⟩ := mu_history_registers (p := 0) (m := 0) φ ξ R hs ρ T
    (fun _ => γ) (fun s _ l => Blocks.PLx.const (γ s l)) Fin.elim0
    (fun _ _ => 0) (by
      intro k x y hx hy
      exact Blocks.PLx.const 0)
  refine ⟨P, K, fun l b i => addr (if b then .adjoint i.1 l i.2 else .feature i.1 l i.2), ?_⟩
  intro n hn z j l b i
  have hslot := (h n hn 0 z j).1
  cases b with
  | false =>
    simpa only [muSlotValue, history_lookup, trainedRow, Bool.false_eq_true, ite_false] using
      hslot (.feature i.1 l i.2)
  | true =>
    simpa only [muSlotValue, history_lookup, trainedRow, ite_true] using
      hslot (.adjoint i.1 l i.2)

/-- The ket row of a primitive prefix is a coordinatewise PL Gaussian image. -/
private lemma ketRow_regular (P : PrimitiveProgram H (d+1) 0) (K : ℕ) :
    Outer.CoordPL (P.encoded.ketRow 0 K K) :=
  (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr) (σ := P.encoded.scale)
    (K := K) (kernPL_at P.encoded 0) (le_refl K)).1

/-- A coordinate projection transports both the finite test and its Gaussian integral. -/
private lemma register_rowKet (P : PrimitiveProgram H (d+1) 0) (K : ℕ)
    (addr : Site T B → Fin (K+K)) :
    RowKet (fun _ z j i => P.rows K 0 z j (addr i))
      ((stdPi K).map (fun u i => P.encoded.ketRow 0 K K u (addr i))) := by
  let π : Rows (K+K) →+ SiteValues T B :=
    { toFun := fun w i => w (addr i)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hπ (w : Rows (K+K)) : ‖π w‖ ≤ ‖w‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun i => norm_le_pi_norm w (addr i)
  have hZ : Measurable (fun (u : Rows K) (i : Site T B) => P.encoded.ketRow 0 K K u (addr i)) :=
    measurable_pi_iff.2 fun i =>
      (measurable_pi_apply (addr i)).comp (ketRow_regular P K).continuous.measurable
  refine ⟨(Measure.isProbabilityMeasure_map_iff hZ.aemeasurable).2 inferInstance, ?_⟩
  rintro F ⟨C, p, hp⟩
  refine ⟨⟨P, K, fun w => F (π w), |C|, p, hp.comp_hom π hπ⟩, fun _ _ _ => rfl, ?_⟩
  exact (integral_map hZ.aemeasurable hp.continuous.aestronglyMeasurable).symm

/-- A joint history at each neuron uses one draw across all steps [eqn:muP_op_update_wd]. -/
theorem trained_row_kets (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (T : ℕ) :
    ∃ m : Fin (H+1) → Bool → Measure (SiteValues T B), ∀ l back,
      RowKet (trainedRow φ ξ R ρ γ l back) (m l back) := by
  obtain ⟨P, K, addr, h⟩ := trained_row_registers φ ξ R hs ρ γ T
  refine ⟨fun l b => (stdPi K).map (fun u i => P.encoded.ketRow 0 K K u (addr l b i)), ?_⟩
  intro l b
  obtain ⟨hm, ht⟩ := register_rowKet P K (addr l b)
  refine ⟨hm, ?_⟩
  intro F hF
  obtain ⟨A, he, hk⟩ := ht F hF
  refine ⟨A, ?_, hk⟩
  intro n hn z
  have hx (j : Fin n) : (fun i => P.rows K 0 z j (addr l b i)) =
      trainedRow φ ξ R ρ γ l b n z j := funext (h n hn z j l b)
  simpa only [hx] using he n hn z

/-- Input coordinates are counted; hidden gradient and activation histories use independent copies. -/
def barLaw (m : Fin (H+1) → Bool → Measure (SiteValues T B)) (ξ : Fin B → Fin d → ℝ)
    (l : Layer H) : Measure (SiteValues T B) :=
  if h₀ : l.val = 0 then
    ∑ j : Fin d, (m 0 true).map (fun g i => g i * ξ i.2 j)
  else if h : l.val ≤ H then
    let g := m ⟨l.val, by omega⟩ true
    let x := m ⟨l.val-1, by omega⟩ false
    (g.prod x).map (fun z i => z.1 i * z.2 i)
  else m (Fin.last H) false

/-- Factor a scaled physical Jacobian into row histories at the same time and datum. -/
private def edgeField {n : ℕ} (row : Fin (H+1) → Bool → Fin n → SiteValues T B)
    (ξ : Fin B → Fin d → ℝ) : Edge H d n → SiteValues T B
  | .input i j => fun a => row 0 true i a * ξ a.2 j
  | .middle k i j => fun a => row k.succ true i a * row k.castSucc false j a
  | .output j => row (Fin.last H) false j

/-- The optimizer sees the full history of each edge with the μP gradient multiplier. -/
private lemma rawUpdate_eq_response (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) {n : ℕ} (z : Draw H d n) (e : Edge H d n) :
    let p := AbcdParam.mup (H+1)
    let ν : Divisor H d := fun _ u _ _ l => (γ u l)⁻¹
    let χ := fun s : Fin (t+1) => R.error s.val (logits φ ξ (trained p φ ξ R (1-ρ) ν s.val z))
    rawUpdate p φ ξ R t (history p φ ξ R (1-ρ) ν z t) e =
      response R.Q e.layer t χ
        (edgeField (T := t) (fun l b => trainedRow φ ξ R ρ γ l b n z) ξ e) := by
  dsimp only
  unfold rawUpdate response
  apply congrArg (R.Q e.layer t)
  funext s
  have ht : timeIndex t s.val = s := Fin.ext (min_eq_left (Nat.le_of_lt_succ s.isLt))
  rw [ht]
  unfold optimizerInput
  rw [history_lookup, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  cases e with
  | input i j =>
    have hn : (0 : Layer H) ≠ Fin.last (H+1) := by
      intro h
      have he : 0 = H+1 := congrArg Fin.val h
      omega
    have hd : (AbcdParam.mup (H+1)).d (Edge.input (H := H) i j).layer -
        (AbcdParam.mup (H+1)).a (Edge.input (H := H) i j).layer = 1 := by
      simp only [Edge.layer, AbcdParam.mup, AbcdParam.uniform, if_neg hn]
      norm_num
    rw [hd, Real.rpow_one]
    simp only [jacobian, edgeField, trainedRow, Fin.val_zero, ite_true]
    ring
  | middle k i j =>
    have hn : (k.succ.castSucc : Layer H) ≠ Fin.last (H+1) := by
      intro h
      have he : k.val + 1 = H + 1 := congrArg Fin.val h
      have hk := k.isLt
      omega
    have hd : (AbcdParam.mup (H+1)).d (Edge.middle (d := d) k i j).layer -
        (AbcdParam.mup (H+1)).a (Edge.middle (d := d) k i j).layer = 1 := by
      simp only [Edge.layer, AbcdParam.mup, AbcdParam.uniform, if_neg hn]
      norm_num
    rw [hd, Real.rpow_one]
    simp only [jacobian, edgeField, trainedRow, Fin.val_succ, Fin.val_castSucc, ite_true,
      Bool.false_eq_true, ite_false]
    ring
  | output j =>
    have hd : (AbcdParam.mup (H+1)).d (Edge.output (H := H) (d := d) j).layer -
        (AbcdParam.mup (H+1)).a (Edge.output (H := H) (d := d) j).layer = 0 := by
      simp only [Edge.layer, AbcdParam.mup, AbcdParam.uniform, ite_true]
      norm_num
    rw [hd, Real.rpow_zero]
    simp only [jacobian, edgeField, trainedRow, Fin.val_last, Bool.false_eq_true, ite_false]
    ring

/-- Convergence of a readout also identifies its ket on the one-width Gaussian laws. -/
private lemma readout_cvp (A : Readout H d) :
    CvP (primitiveLaw H (d+1)) (fun _ z => A.eval z) A.ket := by
  obtain ⟨C, p, h⟩ := A.regular
  exact nexort_in_probability A.program (K := A.K) h (X := fun _ z => z)
    (θ := fun _ _ => 0) (c₀ := 0) (fun n => MeasurePreserving.id _) (fun i => i.elim0)

/-- Bounded Lipschitz tests determine the measure of a represented row. -/
private lemma rowKet_unique {rows : (n : ℕ) → Draw H d n → Fin n → SiteValues T B}
    {m m' : Measure (SiteValues T B)} (h : RowKet rows m) (h' : RowKet rows m') : m = m' := by
  let μ : ProbabilityMeasure (SiteValues T B) := ⟨m, h.1⟩
  let ν : ProbabilityMeasure (SiteValues T B) := ⟨m', h'.1⟩
  have ht : Tendsto (fun _ : ℕ => μ) atTop (𝓝 ν) := by
    apply tendsto_iff_forall_lipschitz_integral_tendsto.2
    rintro f _ ⟨L, hL⟩
    have hf : SitePL f := ⟨L, 0, fun x y => by
      simpa only [pow_zero, mul_one, Real.dist_eq, dist_eq_norm, Real.norm_eq_abs] using
        hL.dist_le_mul x y⟩
    obtain ⟨A, he, hk⟩ := h.2 f hf
    obtain ⟨A', he', hk'⟩ := h'.2 f hf
    have ha : CvP (primitiveLaw H (d+1)) (fun _ z => A'.eval z) A.ket :=
      CvP.congr_ae ((eventually_gt_atTop (0 : ℕ)).mono fun n hn =>
        ae_of_all _ fun z => (he n hn z).trans (he' n hn z).symm) (readout_cvp A)
    have heq := (hk.symm.trans (ha.unique (readout_cvp A'))).trans hk'
    change Tendsto (fun _ : ℕ => ∫ x, f x ∂m) atTop (𝓝 (∫ x, f x ∂m'))
    rw [heq]
    exact tendsto_const_nhds
  exact congrArg (fun q : ProbabilityMeasure (SiteValues T B) => q.toMeasure)
    (tendsto_nhds_unique tendsto_const_nhds ht)

/-- Evaluate the uniform outer law at converging parameters on the same Gaussian draws. -/
private lemma prefix_vstat {K r J : ℕ} (P : PrimitiveProgram H (d+1) 0)
    {q : Rows J × (Fin r → Rows (K+K)) → ℝ} {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p)
    (c : (n : ℕ) → Draw H d n → Rows J) (c₀ : Rows J)
    (hc : ∀ i, CvP (primitiveLaw H (d+1)) (fun n z => c n z i) (c₀ i)) :
    CvP (primitiveLaw H (d+1))
      (fun n z => Outer.vstat (fun w => q (c n z, w)) (P.rows K 0 z))
      (Outer.vlim (P.encoded.ketRow 0 K K) r (fun w => q (c₀, w))) := by
  let Z := P.encoded.ketRow 0 K K
  have hZ := ketRow_regular P K
  have hrows : Outer.LawConv (primitiveLaw H (d+1)) (fun _ z => P.rows K 0 z) Z :=
    fun f L p hf => readout_cvp (⟨P, K, f, L, p, hf⟩ : Readout H d)
  let V (v : Rows J) := Outer.vlim Z r (fun w => q (v, w))
  obtain ⟨L', hV⟩ := Outer.vlim_pl hZ r hq
  intro ε hε
  obtain ⟨δ, hδ, hclose⟩ := Metric.continuousAt_iff.mp (hV.continuous.continuousAt (x := c₀))
    (ε / 2) (half_pos hε)
  have hbad := Outer.unif_vstat hZ hrows r hq (‖c₀‖ + 1) (ε / 2) (half_pos hε)
  have hfar : Outer.Vanish (primitiveLaw H (d+1))
      (fun n => {z | min δ 1 ≤ ‖c n z - c₀‖}) :=
    GenX.NonSmooth.tendsto_norm_of_cvP hc (lt_min hδ one_pos)
  apply (hbad.union hfar).mono
  intro n z hz
  by_contra hn
  have hnear : ‖c n z - c₀‖ < min δ 1 :=
    lt_of_not_ge (fun h => hn (Or.inr h))
  have hball : ‖c n z‖ ≤ ‖c₀‖ + 1 := by
    linarith [norm_sub_norm_le (c n z) c₀, hnear.trans_le (min_le_right _ _)]
  have h₁ : |Outer.vstat (fun w => q (c n z, w)) (P.rows K 0 z) - V (c n z)| < ε / 2 :=
    lt_of_not_ge fun h => hn (Or.inl ⟨c n z, hball, h⟩)
  have h₂ : |V (c n z) - V c₀| < ε / 2 := by
    have hd : dist (c n z) c₀ < δ := by
      simpa only [dist_eq_norm] using hnear.trans_le (min_le_left _ _)
    simpa only [Real.dist_eq] using hclose hd
  change ε ≤ |Outer.vstat (fun w => q (c n z, w)) (P.rows K 0 z) - V c₀| at hz
  linarith [abs_sub_le (Outer.vstat (fun w => q (c n z, w)) (P.rows K 0 z)) (V (c n z)) (V c₀)]

/-- Split a joint test into ordinary finite coordinates for the PL composition calculus. -/
private lemma pairKernel_regular {J N : ℕ}
    (q : Rows J × (Fin 2 → Rows N) → ℝ)
    (hq : ∀ {k : ℕ} (c : Rows k → Rows J) (w : Fin 2 → Rows k → Rows N),
      (∀ i, Blocks.PLx (fun v => c v i)) → (∀ j i, Blocks.PLx (fun v => w j v i)) →
      Blocks.PLx (fun v => q (c v, fun j => w j v))) :
    ∃ L p, Limits.PLn q L p := by
  let e : Fin J ⊕ (Fin 2 × Fin N) ≃ Fin (J + 2*N) :=
    (Equiv.sumCongr (Equiv.refl _) finProdFinEquiv).trans finSumFinEquiv
  let pack : Rows J × (Fin 2 → Rows N) →+ Rows (J + 2*N) :=
    { toFun := fun x k => (e.symm k).elim x.1 (fun ji => x.2 ji.1 ji.2)
      map_zero' := by
        funext k
        cases he : e.symm k <;> simp [he]
      map_add' := by
        intro x y
        funext k
        cases he : e.symm k <;> simp [he] }
  have hnorm (x : Rows J × (Fin 2 → Rows N)) : ‖pack x‖ ≤ ‖x‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun k => ?_
    change ‖(e.symm k).elim x.1 (fun ji => x.2 ji.1 ji.2)‖ ≤ ‖x‖
    cases e.symm k with
    | inl i => exact (norm_le_pi_norm x.1 i).trans (norm_fst_le x)
    | inr ji => exact ((norm_le_pi_norm (x.2 ji.1) ji.2).trans
        (norm_le_pi_norm x.2 ji.1)).trans (norm_snd_le x)
  let c (v : Rows (J + 2*N)) (i : Fin J) := v (e (.inl i))
  let w (j : Fin 2) (v : Rows (J + 2*N)) (i : Fin N) := v (e (.inr (j,i)))
  obtain ⟨L, p, hp⟩ := hq c w (fun _ => Blocks.PLx.coord _) (fun _ _ => Blocks.PLx.coord _)
  have h := (show Limits.PLn _ L p from hp).comp_hom pack hnorm
  refine ⟨|L|, p, ?_⟩
  simpa only [c, w, pack, AddMonoidHom.coe_mk, ZeroHom.coe_mk, Equiv.symm_apply_apply,
    Sum.elim_inl, Sum.elim_inr] using h

/-- Integrate the order-two frozen kernel against the product of its Gaussian innovations. -/
private lemma pair_vlim {K N J : ℕ} {Z : Rows K → Rows N} (hZ : Outer.CoordPL Z)
    {q : Rows J × (Fin 2 → Rows N) → ℝ} {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p) (c : Rows J) :
    let F := fun u : Rows K × Rows K => q (c, ![Z u.1, Z u.2])
    Integrable F ((stdPi K).prod (stdPi K)) ∧
      Outer.vlim Z 2 (fun w => q (c, w)) = ∫ u, F u ∂(stdPi K).prod (stdPi K) := by
  let F := fun u : Rows K × Rows K => q (c, ![Z u.1, Z u.2])
  have hcont : Continuous F := by
    apply hq.continuous.comp
    apply continuous_const.prodMk
    refine continuous_pi_iff.2 fun i => ?_
    fin_cases i
    · exact hZ.continuous.comp continuous_fst
    · exact hZ.continuous.comp continuous_snd
  let C := (|q 0| + |L|) * (1 + ‖c‖) ^ (p+1)
  let g (u : Rows K) := (1 + ‖Z u‖) ^ (p+1)
  have hg : Integrable g (stdPi K) := hZ.integrable_pow (p+1)
  have hi : Integrable F ((stdPi K).prod (stdPi K)) := by
    apply ((hg.mul_prod hg).const_mul C).mono' hcont.aestronglyMeasurable
    refine ae_of_all _ fun u => ?_
    simpa [F, g, C, Fin.prod_univ_two] using hq.growth_split c ![Z u.1, Z u.2]
  exact ⟨hi, (integral_prod F hi).symm⟩

/-- Apply an edge test to two row slots, summing over the fixed input coordinates. -/
private def barTest (ξ : Fin B → Fin d → ℝ) (l : Layer H) (F : SiteValues T B → ℝ)
    (x y : Fin (H+1) → Bool → SiteValues T B) : ℝ :=
  if h₀ : l.val = 0 then
    ∑ j : Fin d, F (fun a => x 0 true a * ξ a.2 j)
  else if h : l.val ≤ H then
    F (fun a => x ⟨l.val, by omega⟩ true a * y ⟨l.val-1, by omega⟩ false a)
  else F (x (Fin.last H) false)

/-- The ordered-pair average retains collisions and reduces to a row average at the boundaries. -/
private lemma barTest_average {n : ℕ} (hn : 0 < n)
    (row : Fin (H+1) → Bool → Fin n → SiteValues T B)
    (ξ : Fin B → Fin d → ℝ) (l : Layer H) (F : SiteValues T B → ℝ) :
    (∑ i, (∑ j, barTest ξ l F (fun k b => row k b i) (fun k b => row k b j)) / (n : ℝ)) / n =
      layerSum (fun e => F (edgeField row ξ e)) l / (n : ℝ) ^ (2 * countExponent l) := by
  have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.mpr hn).ne'
  by_cases h₀ : l.val = 0
  · simp [barTest, layerSum, h₀, edgeField, countExponent, nsmul_eq_mul, hn',
      show (2 : ℝ) * (1/2) = 1 by norm_num]
  by_cases h : l.val ≤ H
  · have hlast : l ≠ Fin.last (H+1) := by
      intro he
      rw [he] at h
      exact (Nat.not_succ_le_self H) h
    have hk : (⟨l.val - 1, by omega⟩ : Fin H).succ = (⟨l.val, by omega⟩ : Fin (H+1)) := by
      apply Fin.ext
      change l.val - 1 + 1 = l.val
      omega
    simp only [layerSum, barTest, dif_neg h₀, dif_pos h, edgeField, hk, countExponent,
      if_neg (not_or_intro h₀ hlast), Fin.castSucc_mk, mul_one, Real.rpow_two, ← Finset.sum_div, div_div, pow_two]
  · have hv : l.val = H+1 := by
      have hlt := l.isLt
      omega
    have hl : l = Fin.last (H+1) := Fin.ext hv
    simp [barTest, layerSum, h₀, h, edgeField, countExponent, hl, nsmul_eq_mul, hn',
      show (2 : ℝ) * (1/2) = 1 by norm_num]

/-- Squared optimizer responses remain PL after reading the logits and the two row slots. -/
private lemma barKernel_regular {N : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (t : ℕ) (l : Layer H)
    (addr : Fin (H+1) → Bool → Site t B → Fin N) :
    let test := fun (c : Rows ((t+1)*B)) (v : SiteValues t B) =>
      response R.Q l t (fun s => R.error s.val (fun a => c (finProdFinEquiv (s,a)))) v ^ 2
    let field := fun (w : Rows N) k b (a : Site t B) => w (addr k b a)
    ∃ L p, Limits.PLn (fun u : Rows ((t+1)*B) × (Fin 2 → Rows N) =>
      barTest ξ l (test u.1) (field (u.2 0)) (field (u.2 1))) L p := by
  dsimp only
  apply pairKernel_regular
  intro k c w hc hw
  have ht (v : Rows k → SiteValues t B) (hv : ∀ i, Blocks.PLx (fun x => v x i)) :
      Blocks.PLx (fun x => response R.Q l t
        (fun s => R.error s.val (fun a => c x (finProdFinEquiv (s,a)))) (v x) ^ 2) := by
    have hr : Blocks.PLx (fun x => response R.Q l t
        (fun s => R.error s.val (fun a => c x (finProdFinEquiv (s,a)))) (v x)) :=
      Blocks.PLx.comp_pl (hs.optimizer l t) fun s =>
        Blocks.PLx.sum Finset.univ fun a _ =>
          (Blocks.PLx.comp_pl (hs.signals s.val a) (fun b => hc (finProdFinEquiv (s,b)))).mul
            (hv (timeIndex t s.val,a))
    simpa only [pow_two] using hr.mul hr
  by_cases h₀ : l.val = 0
  · simp only [barTest, dif_pos h₀]
    exact Blocks.PLx.sum Finset.univ fun j _ => ht _ fun a => (hw 0 _).mul_const (ξ a.2 j)
  · by_cases h : l.val ≤ H
    · simp only [barTest, dif_neg h₀, dif_pos h]
      exact ht _ fun a => (hw 0 _).mul (hw 1 _)
    · simp only [barTest, dif_neg h₀, dif_neg h]
      exact ht _ fun a => hw 0 _

/-- Pushing two independent innovations through the register projections gives the bar law. -/
private lemma barTest_integral {S : Type*} [MeasurableSpace S] (μ : Measure S)
    [IsProbabilityMeasure μ] (x : Fin (H+1) → Bool → S → SiteValues T B)
    (hx : ∀ k b, Measurable (x k b)) (ξ : Fin B → Fin d → ℝ) (l : Layer H)
    (F : SiteValues T B → ℝ) (hf : Continuous F) (hf₀ : ∀ v, 0 ≤ F v)
    (hi : Integrable (fun u : S × S =>
      barTest ξ l F (fun k b => x k b u.1) (fun k b => x k b u.2)) (μ.prod μ)) :
    (∫ u : S × S, barTest ξ l F (fun k b => x k b u.1) (fun k b => x k b u.2) ∂μ.prod μ) =
      ∫ v, F v ∂barLaw (fun k b => μ.map (x k b)) ξ l := by
  by_cases h₀ : l.val = 0
  · let input (j : Fin d) (v : SiteValues T B) : SiteValues T B := fun a => v a * ξ a.2 j
    have hm (j : Fin d) : Measurable (input j) :=
      measurable_pi_iff.2 fun a => (measurable_pi_apply a).mul measurable_const
    let term (j : Fin d) (u : S) := F (input j (x 0 true u))
    have hsum : Integrable (fun u => ∑ j, term j u) μ := by
      simpa [barTest, h₀, term, input] using hi.integral_prod_left
    have hterm (j : Fin d) : Integrable (term j) μ := by
      refine hsum.mono' ((hf.measurable.comp ((hm j).comp (hx 0 true))).aestronglyMeasurable) ?_
      refine ae_of_all _ fun u => ?_
      rw [Real.norm_eq_abs, abs_of_nonneg (hf₀ _)]
      exact Finset.single_le_sum (f := fun j => term j u) (fun i _ => hf₀ _) (Finset.mem_univ j)
    have hind (j : Fin d) : Integrable F ((μ.map (x 0 true)).map (input j)) := by
      rw [Measure.map_map (hm j) (hx 0 true)]
      exact (integrable_map_measure hf.aestronglyMeasurable ((hm j).comp (hx 0 true)).aemeasurable).2
        (hterm j)
    rw [integral_prod _ hi]
    simp only [barTest, barLaw, dif_pos h₀, integral_const, probReal_univ, one_smul]
    change (∫ u, ∑ j, term j u ∂μ) = ∫ v, F v ∂(∑ j, (μ.map (x 0 true)).map (input j))
    rw [integral_finsetSum Finset.univ (fun j _ => hterm j), integral_finsetSum_measure (fun j _ => hind j)]
    apply Finset.sum_congr rfl
    intro j _
    rw [Measure.map_map (hm j) (hx 0 true)]
    exact (integral_map ((hm j).comp (hx 0 true)).aemeasurable hf.aestronglyMeasurable).symm
  · by_cases h : l.val ≤ H
    · let g := x ⟨l.val, by omega⟩ true
      let y := x ⟨l.val-1, by omega⟩ false
      let mulSite (z : SiteValues T B × SiteValues T B) : SiteValues T B := fun a => z.1 a * z.2 a
      have hm : Measurable mulSite := measurable_pi_iff.2 fun a =>
        ((measurable_pi_apply a).comp measurable_fst).mul ((measurable_pi_apply a).comp measurable_snd)
      have hg : MeasurePreserving g μ (μ.map g) := ⟨hx _ _, rfl⟩
      have hy : MeasurePreserving y μ (μ.map y) := ⟨hx _ _, rfl⟩
      have hp := hg.prod hy
      simp only [barLaw, barTest, dif_neg h₀, dif_pos h]
      change _ = ∫ v, F v ∂((μ.map g).prod (μ.map y)).map mulSite
      rw [← hp.map_eq, Measure.map_map hm hp.measurable]
      exact (integral_map (hm.comp hp.measurable).aemeasurable hf.aestronglyMeasurable).symm
    · rw [integral_prod _ hi]
      simp only [barTest, barLaw, dif_neg h₀, dif_neg h, integral_const, probReal_univ, one_smul]
      exact (integral_map (hx _ _).aemeasurable hf.aestronglyMeasurable).symm

/-- Def 2.10.7 normalizes the actual history-dependent bar by its population energy [eqn:muP_op_update_gclip]. -/
theorem mu_bar_energy (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (m : Fin (H+1) → Bool → Measure (SiteValues t B))
    (hm : ∀ k b, RowKet (trainedRow φ ξ R ρ γ k b) (m k b)) :
    let χ := fun s : Fin (t+1) => R.error s.val (fun a => (A γ s.val (.logit a)).ket)
    (A γ t (.updateEnergy l)).ket =
      ∫ v, response R.Q l t χ v ^ 2 ∂barLaw m ξ l := by
  classical
  let e : Site t B ≃ Fin ((t+1)*B) := finProdFinEquiv
  let c (n : ℕ) (z : Draw H d n) (i : Fin ((t+1)*B)) :=
    (A γ (e.symm i).1.val (.logit (e.symm i).2)).eval z
  let c₀ (i : Fin ((t+1)*B)) := (A γ (e.symm i).1.val (.logit (e.symm i).2)).ket
  let χ (v : Rows ((t+1)*B)) (s : Fin (t+1)) := R.error s.val (fun a => v (e (s,a)))
  let F (v : Rows ((t+1)*B)) (x : SiteValues t B) := response R.Q l t (χ v) x ^ 2
  change (A γ t (.updateEnergy l)).ket =
    ∫ v, response R.Q l t (fun s => R.error s.val (fun a => (A γ s.val (.logit a)).ket)) v ^ 2 ∂_
  have hχ₀ : χ c₀ = fun s => R.error s.val (fun a => (A γ s.val (.logit a)).ket) := by
    simp only [χ, c₀, Equiv.symm_apply_apply]
  rw [← hχ₀]
  obtain ⟨P, K, addr, haddr⟩ := trained_row_registers φ ξ R hs ρ γ t
  let field (w : Rows (K+K)) (k : Fin (H+1)) (b : Bool) (i : Site t B) := w (addr k b i)
  let Z := P.encoded.ketRow 0 K K
  let x (k : Fin (H+1)) (b : Bool) (u : Rows K) := field (Z u) k b
  have hm' : m = fun k b => (stdPi K).map (x k b) := by
    funext k b
    apply rowKet_unique (hm k b)
    have he : trainedRow (T := t) φ ξ R ρ γ k b =
        fun n (z : Draw H d n) j => field (P.rows K 0 z j) k b := by
      funext n z j a
      exact (haddr n (Nat.zero_lt_of_lt j.isLt) z j k b a).symm
    rw [he]
    exact register_rowKet P K (addr k b)
  let q (u : Rows ((t+1)*B) × (Fin 2 → Rows (K+K))) :=
    barTest ξ l (F u.1) (field (u.2 0)) (field (u.2 1))
  obtain ⟨L, p, hq⟩ := barKernel_regular φ ξ R hs t l addr
  have hreg : Limits.PLn q L p := hq
  have hv := prefix_vstat P hreg c c₀ (fun i => readout_cvp (A γ (e.symm i).1.val (.logit (e.symm i).2)))
  have heval (n : ℕ) (hn : 0 < n) (z : Draw H d n) :
      Outer.vstat (fun w => q (c n z, w)) (P.rows K 0 z) = (A γ t (.updateEnergy l)).eval z := by
    let rows := fun k b => trainedRow (T := t) φ ξ R ρ γ k b n z
    have hx (i : Fin n) : field (P.rows K 0 z i) = fun k b => rows k b i := by
      funext k b a
      exact haddr n hn z i k b a
    have hc : χ (c n z) = fun s : Fin (t+1) => R.error s.val (logits φ ξ
        (trained (AbcdParam.mup (H+1)) φ ξ R (1-ρ) (fun _ u _ _ k => (γ u k)⁻¹) s.val z)) := by
      funext s
      apply congrArg (R.error s.val)
      funext a
      have h := hA γ s.val (.logit a) n hn z
      simp only [c, Equiv.symm_apply_apply]
      exact h
    rw [hA γ t (.updateEnergy l) n hn z]
    change Outer.vstat (r := 2) (fun w => q (c n z, w)) (P.rows K 0 z) = _
    rw [Outer.vstat_succ]
    simp_rw [Outer.vstat_succ (r := 0), Outer.vstat_zero]
    change (∑ i, (∑ j, barTest ξ l (F (c n z)) (field (P.rows K 0 z i))
      (field (P.rows K 0 z j))) / (n : ℝ)) / n = _
    simp only [hx]
    rw [barTest_average hn rows ξ l (F (c n z))]
    unfold frozenStatistic
    apply congrArg (fun u : ℝ => u / (n : ℝ) ^ (2 * countExponent l))
    by_cases h₀ : l.val = 0
    · have he : (0 : Layer H) = l := (Fin.ext h₀).symm
      simp only [layerSum, dif_pos h₀, rawUpdate_eq_response, F, hc, rows, Edge.layer, he]
    · by_cases h : l.val ≤ H
      · have he : (⟨l.val-1, by omega⟩ : Fin H).succ.castSucc = l := by
          apply Fin.ext
          change l.val-1+1 = l.val
          omega
        simp only [layerSum, dif_neg h₀, dif_pos h, rawUpdate_eq_response, F, hc, rows, Edge.layer, he]
      · have he : l.val = H+1 := by
          have hlt := l.isLt
          omega
        have hl : Fin.last (H+1) = l := Fin.ext he.symm
        simp only [layerSum, dif_neg h₀, dif_neg h, rawUpdate_eq_response, F, hc, rows, Edge.layer, hl]
  have hket := (readout_cvp (A γ t (.updateEnergy l))).unique
    (CvP.congr_ae ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => ae_of_all _ (heval n hn)) hv)
  obtain ⟨hint, hprod⟩ := pair_vlim (ketRow_regular P K) hreg c₀
  have hx (k : Fin (H+1)) (b : Bool) : Measurable (x k b) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply (addr k b i)).comp (ketRow_regular P K).continuous.measurable
  obtain ⟨C, a, hf⟩ := (response_tests (T := t) R l t (hs.optimizer l t) (χ c₀)).2
  rw [hm']
  exact hket.trans (hprod.trans (barTest_integral (stdPi K) x hx ξ l (F c₀)
    hf.continuous (fun _ => sq_nonneg _) hint))

/-- Population update energy and the clipped weight equation against executed product probes. -/
def ClippedMuStep (θ : Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) (A : KetTable H d B) (t : ℕ) : Prop :=
  let mode := Rule.update (some θ)
  let γ := muGains mode ρ A t
  let χ := fun s : Fin (t+1) => R.error s.val (fun a => (A γ s.val (.logit a)).ket)
  ∃ m : Fin (H+1) → Bool → Measure (SiteValues t B),
    (∀ k b, RowKet (trainedRow φ ξ R ρ γ k b) (m k b)) ∧ ∀ l : Layer H,
      let energy := ∫ v, response R.Q l t χ v ^ 2 ∂barLaw m ξ l
      (A γ t (.updateEnergy l)).ket = energy ∧
      ∀ (row col : Readout H d) (v : Fin d → ℝ), ∃ before after bar,
        PairReadings φ ξ R ρ (muGains mode ρ A (t+1)) t l (productProbe row col v) before after bar ∧
        after.ket = ρ * before.ket - R.η * (normDivisor (some θ) l (Real.sqrt energy))⁻¹ * bar.ket

/-- The clipped μP logits have a deterministic limit with the gclip update on product probes. -/
theorem clipped_mu_limit (θ : Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) :
    let mode := Rule.update (some θ)
    ∃ A : KetTable H d B, Represents A φ ξ R ρ ∧ (∀ t, ClippedMuStep θ φ ξ R ρ A t) ∧
      ∀ (T : ℕ) {S : Type u} [MeasurableSpace S] (μ : Measure S) (Z : (n : ℕ) → S → Draw H d n),
        (∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) →
        ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
          (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  intro mode
  obtain ⟨A, hA, hlim⟩ := mu_limit_of_pos.{u} mode φ ξ R hs ρ
  refine ⟨A, hA, ?_, ?_⟩
  · intro t
    let γ := muGains mode ρ A t
    let χ := fun s : Fin (t+1) => R.error s.val (fun a => (A γ s.val (.logit a)).ket)
    obtain ⟨m, hm⟩ := trained_row_kets φ ξ R hs ρ γ t
    refine ⟨m, hm, ?_⟩
    intro l
    let energy := ∫ v, response R.Q l t χ v ^ 2 ∂barLaw m ξ l
    have he : (A γ t (.updateEnergy l)).ket = energy :=
      mu_bar_energy φ ξ R hs ρ γ t l A hA m hm
    refine ⟨he, ?_⟩
    intro row col v
    have hw := mu_weight_equation φ ξ R ρ (muGains mode ρ A (t+1)) t l
    obtain ⟨before, after, bar, hp⟩ := hw.2 hs row col v
    refine ⟨before, after, bar, hp, ?_⟩
    have hgain : muGains mode ρ A (t+1) t l = (normDivisor (some θ) l (Real.sqrt energy))⁻¹ := by
      simp only [muGains, if_pos rfl]
      change (normDivisor (some θ) l (Real.sqrt (A γ t (.updateEnergy l)).ket))⁻¹ = _
      rw [he]
    rw [← hgain]
    exact hw.1 _ before after bar hp
  · intro T S inst μ Z hZ
    exact hlim T (fun _ _ l => clip_divisor_pos θ l _) μ Z hZ

end TensorEngine.TP4bLimits.Clip
