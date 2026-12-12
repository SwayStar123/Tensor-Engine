import TensorEngine.Proofs.VardimRate.BorelTails.DepthBudget
import TensorEngine.Proofs.VardimRate.BorelTails.ForwardBudget
import TensorEngine.Proofs.VardimRate.BorelTails.ForwardIdentification
import TensorEngine.Proofs.VardimRate.BorelTails.PrefixStep
import TensorEngine.Proofs.VardimRate.BorelWitness

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The native-window regression design at a fixed positive reference ratio. -/
abbrev localDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c) :=
  vardimDesign (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hp
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr)

/-- Bookkeeping for same/opposite seeds and weighted output tests at the fixed reference ratio. -/
lemma polynomial_local_budget (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    let A := localDesign P hP.1 r hr
    let H := TailScale.power (exponent P.D q b)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  have hβ := polynomial_exponent_valid P.D hq hb
  obtain ⟨d,x,hp,ht⟩ := depth_plan P q b hq hb hP hD
  have hg := rowGate_mem P.spec (Tc := fun _ => PolyBounded) (fun _ => PolyBounded.const 0)
    (fun hf g ha => hf.comp g ha) (fun k hk => (hP.2.1 k hk).polyBounded (zero_le_one.trans hq))
  have hs := hp.budget (localDesign P hP.1 r hr) (measurable_rowGate P.spec hP.1)
    hg hβ (div_mul_cancel₀ _ hβ.1.ne').le
  exact ⟨hβ,_,_,_,hs.1,hs.2,ht⟩

/-- Finite-width law transport, with an arbitrary deterministic centre. -/
lemma executed_tail_eq_resampled (P : Observable C) (hp : MeasProgram P.spec P.D)
    (hm : Measurable P.test) (tr : ℕ → Bool) (htr : ∀ k < P.D, tr k = P.spec.tr k)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (a ε : ℝ) :
    tail P n a ε = Limits.weightLaw (outerWidth n) P.D
      {E | ε ≤ |winAvg (n P.cls) (fun j =>
        classTest P.spec P.cls P.test (GenX.resGen P.spec.mat tr (paddedInput P.spec P.D n) P.D E j)) - a|} := by
  let S := P.spec
  let B : Set (Fin P.D → ℕ → ℝ) := {U | ε ≤ |empiricalAverage S n U P.cls P.test - a|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((measurable_empiricalAverage_history S n P.cls hm).sub_const a).abs
  have hX := hp.measurable_paddedInput n
  change law S n ((fun W => execute S n W P.D) ⁻¹' B) = _
  rw [← Measure.map_apply (measurable_execute S hX hn le_rfl) hB, resampled_law S hX htr le_rfl hn,
    Measure.map_apply (measurable_cropped_resampled S hX tr) hB]
  congr 1
  ext E
  simp only [B, Set.mem_preimage, Set.mem_ofPred_eq, empiricalAverage_crop, resampled,
    Forward.prefixRows_self]
  rfl

/-- The local law only needs polynomial bounds on the actual masked row inputs. -/
lemma masked_dev_transfer (P : Observable C) (hp : MeasProgram P.spec P.D)
    (hg : ∀ k, PolyBounded (rowGate P.spec P.D k)) (hm : Measurable P.test)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ) (z : PosProfile C) :
    tail P z.1 (center P r) ε =
      Limits.weightLaw ((localDesign P hp r hr).N z) P.D
        (devEvent (localDesign P hp r hr) P.D z P.cls (classTest P.spec P.cls P.test) ε) := by
  have htr : ∀ k < P.D, P.spec.tr k = P.spec.tr k := fun _ _ => rfl
  have hT := polyClass (mat := P.spec.mat) (tr := P.spec.tr)
    (σ := fun a => localScale P.spec r (cls P.spec.mat P.spec.tr a)) (θ := localTheta P.spec P.spec.tr r)
    (measurable_rowGate P.spec hp) hg
  have hc := integral_limLaw_eq_realLimit P.spec htr hp hr hT P.cls hm
  rw [executed_tail_eq_resampled P hp hm _ htr z.1 z.2, center, ← hc]
  rfl

/-- Polynomially bounded gates give the population-law identification at a positive reference ratio. -/
lemma local_dev_transfer (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (_hb : 0 ≤ b)
    (hP : Polynomial P q b) (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ)
    (z : PosProfile C) :
    tail P z.1 (center P r) ε =
      Limits.weightLaw ((localDesign P hP.1 r hr).N z) P.D
        (devEvent (localDesign P hP.1 r hr) P.D z P.cls (classTest P.spec P.cls P.test) ε) := by
  exact masked_dev_transfer P hP.1 (rowGate_mem P.spec (Tc := fun _ => PolyBounded)
    (fun _ => PolyBounded.const 0) (fun hf g ha => hf.comp g ha)
    (fun k hk => (hP.2.1 k hk).polyBounded (zero_le_one.trans hq))) hP.2.2.1 r hr ε z

/-- Local fixed-centre tail, with a minimum-normalised ratio neighbourhood. -/
theorem polynomial_local_tail (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c)
    (ε : ℝ) (hε : 0 < ε) :
    Cheap (localDesign P hP.1 r hr) (.power (exponent P.D q b))
      (fun z : PosProfile C => tail P z.1 (center P r) ε) := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := polynomial_local_budget P q b hq hb hP hD r hr
  have hI := borel_tail_prefix_all (localDesign P hP.1 r hr) _ G R X hH
    (measurable_rowGate P.spec hP.1) P.D hbase hB
  have ha := adm_classTest (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hP.1
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr) P.cls P.test
  have h := hI.growth _ (measurable_classTest P.spec P.cls hP.2.2.1) hT P.cls ha ε hε
  obtain ⟨K, hK, a, ha', hev⟩ := h
  refine ⟨K, hK, a, ha', hev.mono fun z hz => ?_⟩
  exact (local_dev_transfer P q b hq hb hP r hr ε z).le.trans hz

/-- Finite subcover, centre continuity, and sum of prefactors at the minimum local exponent constant. -/
lemma local_tails_to_box (P : Observable C) (hp : MeasProgram P.spec P.D) (H : TailScale)
    (hpos : ∀ x ≥ 1, 0 ≤ H.eval x)
    (hc : ContinuousOn (center P) {r | ∀ c, 0 < r c}) {R : ℝ} (_hR : 1 ≤ R)
    (hl : ∀ (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ), 0 < ε →
      Cheap (localDesign P hp r hr) H (fun z : PosProfile C => tail P z.1 (center P r) ε))
    (ε : ℝ) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) H.eval ε := by
  classical
  let F (b : C) : Set (C → ℝ) := {v | v b = 1}
  let B : Set (C → ℝ) := Set.Icc (fun _ => 1) (fun _ => R) ∩ ⋃ b, F b
  have hB : IsCompact B := isCompact_Icc.inter_right
    (isClosed_iUnion_of_finite fun b => isClosed_eq (continuous_apply b) continuous_const)
  let Pos : Set (C → ℝ) := {v | ∀ b, 0 < v b}
  have hOpen : IsOpen Pos := by
    simpa only [Pos, Set.ofPred_forall] using isOpen_iInter_of_finite fun b =>
      isOpen_lt continuous_const (continuous_apply b)
  have hr (r : B) : r.val ∈ Pos := fun c => zero_lt_one.trans_le (r.property.1.1 c)
  have hlocal (r : B) :
      ∃ O : Set (C → ℝ), IsOpen O ∧ r.val ∈ O ∧
      ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ n ∈ box R, minimumRatios n ∈ O →
        tail P n (center P (minimumRatios n)) ε ≤
          ENNReal.ofReal (K * Real.exp (-(a * H.eval (minDim n)))) := by
    obtain ⟨K, hK, a, ha, hev⟩ := hl r.val (hr r) (ε/2) (half_pos hε)
    change {z : PosProfile C | tail P z.1 (center P r.val) (ε / 2) ≤
      ENNReal.ofReal (K * Real.exp (-(a * H.eval (minDim z.1))))} ∈ ratioFilter C r.val at hev
    obtain ⟨U, hU, hbound⟩ := mem_comap.1 hev
    have hcont := hc.continuousAt (hOpen.mem_nhds (hr r))
    have hv : {v : C → ℝ | |center P v - center P r.val| < ε/2} ∈ 𝓝 r.val :=
      (Metric.tendsto_nhds.1 hcont (ε/2) (half_pos hε)).mono fun _ h => by
        simpa only [Real.dist_eq] using h
    refine ⟨interior (U ∩ {v | |center P v - center P r.val| < ε/2}), isOpen_interior,
      mem_interior_iff_mem_nhds.2 (inter_mem hU hv), K, hK, a, ha, fun n hn hnO => ?_⟩
    have hn' : Balanced n R (minDim n) := hn
    have hnO' := interior_subset hnO
    refine (measure_mono (fun W hW => ?_)).trans (@hbound ⟨n, hn'.pos⟩ hnO'.1)
    change ε ≤ |average P n W - center P (minimumRatios n)| at hW
    change ε/2 ≤ |average P n W - center P r.val|
    have hs := abs_sub_le (average P n W) (center P r.val) (center P (minimumRatios n))
    rw [abs_sub_comm (center P r.val)] at hs
    have hv' : |center P (minimumRatios n) - center P r.val| < ε/2 := hnO'.2
    linarith
  choose O hO hrO K hK a ha hbound using hlocal
  have hcover : B ⊆ ⋃ r : B, O r := fun r hr => Set.mem_iUnion.2 ⟨⟨r, hr⟩, hrO ⟨r, hr⟩⟩
  obtain ⟨t, ht⟩ := hB.elim_finite_subcover O hO hcover
  let K' : ℝ := 1 + ∑ r ∈ t, K r
  let d : ℝ := 1 + ∑ r ∈ t, (a r)⁻¹
  have hK' : 0 < K' := by
    exact add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg fun r _ => (hK r).le)
  have hd : 0 < d := add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg fun r _ => (inv_pos.2 (ha r)).le)
  refine ⟨K', hK', d⁻¹, inv_pos.2 hd, fun n hn => ?_⟩
  have hn' : Balanced n R (minDim n) := hn
  have hm : minimumRatios n ∈ B := by
    obtain ⟨h1, h2⟩ := minimumRatios_normal hn'.pos
    have hv : (0 : ℝ) < minDim n := zero_lt_one.trans_le hn'.one_le
    exact ⟨⟨h1, fun b => (div_le_iff₀ hv).2 (hn'.upper b)⟩, Set.mem_iUnion (s := F).2 h2⟩
  obtain ⟨r, hr, hnr⟩ := Set.mem_iUnion₂.1 (ht hm)
  have hKle : K r ≤ K' := (Finset.single_le_sum (fun r _ => (hK r).le) hr).trans (le_add_of_nonneg_left zero_le_one)
  have hale : d⁻¹ ≤ a r := by
    have hinv : (a r)⁻¹ ≤ d :=
      (Finset.single_le_sum (fun r _ => (inv_pos.2 (ha r)).le) hr).trans (le_add_of_nonneg_left zero_le_one)
    simpa only [inv_inv] using (inv_le_inv₀ hd (inv_pos.2 (ha r))).2 hinv
  refine (hbound r n hn hnr).trans (ENNReal.ofReal_le_ofReal ?_)
  exact mul_le_mul hKle (Real.exp_le_exp.2 (neg_le_neg
    (mul_le_mul_of_nonneg_right hale (hpos _ hn'.one_le)))) (Real.exp_pos _).le hK'.le

/-- P453 moment-free Borel rate with transposes; real labels for the upper bound and a moving box centre. -/
theorem vardim_borel_stretched_balanced (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ exponent P.D q b) ε := by
  have hc := continuousOn_realLimit P.spec hP.1
    (fun k hk => (hP.2.1 k hk).polyBounded (le_trans zero_le_one hq))
    P.cls hP.2.2.1 (hP.2.2.2.polyBounded hb)
  exact local_tails_to_box P hP.1 (.power _) (fun x hx => Real.rpow_nonneg (by linarith) _)
    hc hR (polynomial_local_tail P q b hq hb hP hD) ε hε

omit [Nonempty C] in
/-- In forward mode all Gram width factors are one and no opposite block is active. -/
lemma allPositiveLimits (P : Observable C) :
    WeightLimits P.spec (fun _ => false) (fun _ => 1) (fun _ => 1) ⊤ := by
  exact ⟨fun a => tendsto_const_nhds.congr fun z => by
    rw [sq, padScale_mul_div (fun _ => one_ne_zero) z.2 rfl, classWin_cls, classMat_cls,
      ite_eq_right Bool.false_ne_true]
    field_simp [(Nat.cast_pos.2 (z.2 (P.spec.source (P.spec.mat a)))).ne'],
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false P.spec.mat k j),
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false P.spec.mat k j)⟩

/-- Forward design with no ratio constraints, using each original matrix's source normalization. -/
abbrev allPositiveDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (hf : P.spec.Forward P.D) :=
  vardimDesign (S := P.spec) (tr := fun _ => false) (fun k hk => (hf k hk).symm) hp
    (fun _ => one_ne_zero) (allPositiveLimits P)

/-- Polynomial forward seed degree budget: the first input is constant and all output degrees are one. -/
lemma polynomial_forward_budget (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) :
    let A := allPositiveDesign P hP.1 hf
    let H := TailScale.power (forwardExponent P.D q b)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  let β := forwardExponent P.D q b
  let d := if P.D ≤ 1 then 1 else q
  have hd : 0 < d := by
    unfold d
    split
    · exact one_pos
    · exact zero_lt_one.trans_le hq
  have hβ : (TailScale.power β).Valid := forward_exponent_valid P.D hq hb
  have hb' : b*β ≤ 2 := by
    rcases hb.eq_or_lt with he|hp
    · rw [← he, zero_mul]
      norm_num
    · rw [mul_comm, ← le_div_iff₀ hp]
      unfold β forwardExponent
      rw [ite_eq_right hp.ne']
      exact min_le_right _ _
  have hd' : 2*d*β ≤ 2 := by
    have hu : β ≤ 1/d := by
      unfold d
      split
      · rw [div_one]
        exact hβ.2
      · rename_i h
        unfold β forwardExponent
        rw [ite_eq_right h]
        exact (min_le_left _ _).trans (min_le_right _ _)
    linarith [(le_div_iff₀ hd).1 hu]
  have hg (k : ℕ) (hk : k < P.D) : Growth d
      (fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u) := by
    by_cases h : P.D ≤ 1
    · have he : k = 0 := by omega
      subst k
      let F := fun u : Fin 0 → ℝ => P.spec.σ 0 * P.spec.φ 0 0 u
      refine ⟨|F 0|+1,by positivity,fun u => ?_⟩
      rw [show u = 0 from Subsingleton.elim _ _, norm_zero, add_zero, Real.one_rpow, mul_one]
      exact le_add_of_nonneg_right zero_le_one
    · rw [show d = q from ite_eq_right h]
      exact hP.2.1 k hk
  have hcomp : ∀ {i j} {f : (Fin j → ℝ) → ℝ}, Growth d f →
      ∀ r : (Fin i → ℝ) → Fin j → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → Growth d (fun u => f (r u)) :=
    fun h => h.comp hd.le
  have hr := rowGate_mem P.spec (Tc := fun _ => Growth d)
    (fun _ => ⟨1,one_pos,fun _ => by
      rw [abs_zero]
      positivity⟩) hcomp hg
  have hi {k j} (hj : j ≤ k) := unit_inp_mem (T := fun _ => Growth d) hcomp hr hj
  obtain ⟨R,X,hs,hbgt⟩ := one_orientation_budget (allPositiveDesign P hP.1 hf) hβ
    (fun _ _ _ => rfl) (measurable_rowGate P.spec hP.1)
    (fun i => ((hr i).control hd.le one_pos).controlled one_pos one_lt_two) P.D
    (fun _ _ _ hj _ hl => ((hi hj).mul (hi hl)).linearTest (by positivity) hβ.1 hd')
  exact ⟨hβ, LinearTest (.power β), R, X, hs, hbgt,
    (hP.2.2.2.comp hb _ (norm_classTest_arg_le P.spec P.cls)).linearTest hb hβ.1 hb'⟩

/-- Controlled forward seed budget: finite products preserve the control power on linear row envelopes. -/
lemma controlled_forward_budget (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) :
    let A := allPositiveDesign P hP.1 hf
    let H := TailScale.logarithmic (2 / h)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  have hH : (TailScale.logarithmic (2/h)).Valid := (one_lt_div hh).2 hh₂
  have hcomp : ∀ {i j} {f : (Fin j → ℝ) → ℝ}, Control h f →
      ∀ r : (Fin i → ℝ) → Fin j → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → Control h (fun u => f (r u)) :=
    fun hF => hF.comp hh
  have hr := rowGate_mem P.spec (Tc := fun _ => Control h)
    (fun _ => ⟨1,one_pos,1,one_pos,fun _ => by
      rw [abs_zero]
      positivity⟩) hcomp hP.2.1
  have hi {k j} (hj : j ≤ k) := unit_inp_mem (T := fun _ => Control h) hcomp hr hj
  obtain ⟨R,X,hs,hbgt⟩ := one_orientation_budget (allPositiveDesign P hP.1 hf) hH
    (fun _ _ _ => rfl) (measurable_rowGate P.spec hP.1) (fun i => (hr i).controlled hh hh₂)
    P.D (fun _ _ _ hj _ hl => ((hi hj).mul (hi hl)).linearTest hh hh₂)
  exact ⟨hH, LinearTest (.logarithmic (2/h)), R, X, hs, hbgt,
    (hP.2.2.2.comp hh _ (norm_classTest_arg_le P.spec P.cls)).linearTest hh hh₂⟩

/-- Turn the forward design's resampled invariant into the native all-profile tail. -/
lemma forward_transfer (P : Observable C) (hp : MeasProgram P.spec P.D) (hf : P.spec.Forward P.D)
    (hm : Measurable P.test) (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop)
    (R X : ℕ → ℝ → ℝ) (hI : BorelTailInvariant (allPositiveDesign P hp hf) H G R X P.D)
    (hT : G P.D (classTest P.spec P.cls P.test)) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) H.eval ε := by
  let A := allPositiveDesign P hp hf
  by_cases hv : Cheap A H (fun _ => 1)
  · obtain ⟨K,hK,a,ha,hu⟩ := hv
    refine ⟨K,hK,a,ha,fun n hn => ?_⟩
    exact prob_le_one.trans (eventually_top.1 hu ⟨n,hn⟩)
  have hzero : rowGate P.spec P.D P.D = 0 := by
    funext u
    simp [rowGate]
  have hi (j : ℕ) (hj : j ≤ P.D) := hI.prior_inputs (measurable_rowGate P.spec hp) hv hzero hj
  have hc := forward_integral P.spec hp hf hi P.cls hm
  have htr : ∀ k < P.D, false = P.spec.tr k := fun k hk => (hf k hk).symm
  have had := adm_classTest (S := P.spec) (tr := fun _ => false) htr hp
    (fun _ => one_ne_zero) (allPositiveLimits P) P.cls P.test
  obtain ⟨K,hK,a,ha,hu⟩ := hI.growth _ (measurable_classTest P.spec P.cls hm) hT P.cls had ε hε
  refine ⟨K,hK,a,ha,fun n hn => ?_⟩
  dsimp only
  rw [executed_tail_eq_resampled P hp hm _ htr n hn,center,← hc]
  exact eventually_top.1 hu ⟨n,hn⟩

/-- P453 polynomial Borel forward upper bound at every positive profile. -/
theorem vardim_borel_stretched_forward (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1))
      (fun x => x ^ forwardExponent P.D q b) ε := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := polynomial_forward_budget P q b hq hb hP hD hf
  exact forward_transfer P hP.1 hf hP.2.2.1 _ G R X
    (borel_tail_prefix_all _ _ G R X hH (measurable_rowGate P.spec hP.1) P.D hbase hB) hT ε hε

/-- P453 controlled forward upper bound at every positive profile. -/
theorem vardim_borel_controlled_log_rate (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) (logScale (2 / h)) ε := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := controlled_forward_budget P h hh hh₂ hP hf
  exact forward_transfer P hP.1 hf hP.2.2.1 _ G R X
    (borel_tail_prefix_all _ _ G R X hH (measurable_rowGate P.spec hP.1) P.D hbase hB) hT ε hε

/-- Bounded polynomial gates and bounded readout give the exponential scale at every depth. -/
theorem vardim_borel_bounded_rate (P : Observable C) (hP : Polynomial P 0 0)
    (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) id ε := by
  have hg (k : ℕ) (hk : k < P.D) :
      Growth 1 fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u := by
    obtain ⟨A, hA, hg⟩ := hP.2.1 k hk
    refine ⟨A, hA, fun u => (hg u).trans ?_⟩
    rw [Real.rpow_zero, Real.rpow_one]
    exact mul_le_mul_of_nonneg_left (by linarith [norm_nonneg u]) hA.le
  have hP' : Polynomial P 1 0 := ⟨hP.1, hg, hP.2.2⟩
  change Upper P (box R) (fun n => center P (minimumRatios n)) (fun x : ℝ => x) ε
  simpa [exponent, id] using vardim_borel_stretched_balanced P 1 0 le_rfl le_rfl hP' hD R ε hR hε

lemma stepGate_growth (k : ℕ) (q : ℝ) (hq : 0 ≤ q) :
    Growth q (fun u : Fin k → ℝ => 1 * stepGate k u) := by
  refine ⟨1, one_pos, fun u => ?_⟩
  simp only [one_mul]
  refine le_trans ?_ (Real.one_le_rpow (by linarith [norm_nonneg u]) hq)
  cases k
  · exact abs_one.le
  · change |if 0 < u 0 then (1 : ℝ) else 0| ≤ 1
    split_ifs <;> norm_num

private lemma control_of_bounded {k : ℕ} {f : (Fin k → ℝ) → ℝ} (h : ℝ) (hg : Growth 0 f) :
    Control h f := by
  obtain ⟨A, hA, hbound⟩ := hg
  refine ⟨A, hA, 1, one_pos, fun u => (hbound u).trans ?_⟩
  rw [Real.rpow_zero]
  exact mul_le_mul_of_nonneg_left (Real.one_le_exp (by positivity)) hA.le

/-- Existing non-PL step gates give a nonconstant instance of the forward, bounded and controlled assumptions. -/
lemma step_tail_instances (h : ℝ) (_hh : 0 < h) (_hh₂ : h < 2) :
    let P : Observable Bool := ⟨stepSpec, 2, false, stepTest⟩
    Polynomial P 0 0 ∧ Polynomial P 1 0 ∧ ControlledAt P h ∧ P.spec.Forward P.D := by
  have hp := (stepGate_program (S := stepSpec) (fun _ => rfl) rfl).1
  have hm : Measurable stepTest := (measurable_step 1).comp (measurable_pi_apply 1)
  have hg : Growth 0 stepTest := by
    refine ⟨1, one_pos, fun u => ?_⟩
    unfold stepTest
    split_ifs <;> norm_num
  exact ⟨⟨hp, fun k _ => stepGate_growth k 0 le_rfl, hm, hg⟩,
    ⟨hp, fun k _ => stepGate_growth k 1 zero_le_one, hm, hg⟩,
    ⟨hp, fun k _ => control_of_bounded h (stepGate_growth k 0 le_rfl), hm, control_of_bounded h hg⟩,
    fun _ _ => rfl⟩

/-- The transposed step witness gives a genuine rectangular box instance of the hypotheses. -/
lemma transpose_tail_instance :
    Polynomial (⟨transposeSpec, 2, false, fun u => u 1⟩ : Observable Bool) 1 1 := by
  refine ⟨transpose_hyps.1, fun k _ => stepGate_growth k 1 zero_le_one,
    measurable_pi_apply 1, 1, one_pos, fun u => ?_⟩
  rw [one_mul, Real.rpow_one]
  exact (Real.norm_eq_abs (u 1) ▸ norm_le_pi_norm u 1).trans (by linarith)

#print axioms vardim_borel_stretched_balanced
#print axioms vardim_borel_stretched_forward
#print axioms vardim_borel_controlled_log_rate
#print axioms vardim_borel_bounded_rate

end TensorEngine.VardimReal.BorelTails
