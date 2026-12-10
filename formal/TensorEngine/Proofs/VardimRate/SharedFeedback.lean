/- Forward moment feedback under P72's shared-innovation coupling (Prop 20; numbering cited from P72, not in
   docs/papers) on the whole profile lattice (our extension of `vardim_shared_innovations_as`). The stage induction
   carries the moments μ_{<k} with ΛΛᵀ of the stage-k sample factor (`stage_tendsto`): each Gram entry and each moment
   is a class average of a jointly pseudo-Lipschitz test at the converging parameter μ
   (`TypicalAlong.tendsto_mv`), and the limits are those of the program frozen at α = `Spec.alpha 1`
   (`alpha_eq_integral`), so the centre is the ratio-free class-row limit (`vardim_shared_feedback_as`). -/
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimPL.FeedbackContinuity
import TensorEngine.Proofs.VardimPL.FeedbackWitness
import TensorEngine.Proofs.VardimRate.Shared

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs Programs.Measurable ProgramsModes

/-- The limit factor of the first k instructions reads only their inputs. -/
theorem limStage_congr {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) {φ φ' : (k : ℕ) → (Fin k → ℝ) → ℝ} :
    ∀ {k : ℕ}, (∀ j < k, φ j = φ' j) → limStage mat σ φ k = limStage mat σ φ' k
  | 0, _ => funext fun a => a.elim0
  | k + 1, h => by
    have hinp : inp σ φ k = inp σ φ' k := funext fun a => funext fun u => by
      unfold inp
      by_cases ha : a ≤ k
      · rw [dif_pos ha, dif_pos ha, h a (Nat.lt_succ_of_le ha)]
      · rw [dif_neg ha, dif_neg ha]
    have ih := limStage_congr mat σ (k := k) fun j hj => h j (hj.trans k.lt_succ_self)
    have hΓ : limGram σ φ (limStage mat σ φ' k) = limGram σ φ' (limStage mat σ φ' k) :=
      funext fun a => funext fun b => by
        unfold limGram
        rw [hinp]
    funext a t
    simp only [limStage, ih, hΓ]

/-- A jointly pseudo-Lipschitz map grows like K((1 + R)(1 + r))^(p+1) on ‖μ‖ ≤ R, ‖u‖ ≤ r. -/
theorem abs_append_le {a b : ℕ} {F : (Fin (a + b) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : Limits.PseudoLipschitz F L p) :
    ∃ K : ℝ, ∀ (μ : Fin a → ℝ) (u : Fin b → ℝ) (R r : ℝ), ‖μ‖ ≤ R → ‖u‖ ≤ r →
      |F (Fin.append μ u)| ≤ K * ((1 + R) * (1 + r)) ^ (p + 1) := by
  refine ⟨|F 0| + |L|, fun μ u R r hμ hu => (hF.growth _).trans
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) (by positivity))⟩
  nlinarith [Programs.norm_append_le μ u, norm_nonneg μ, norm_nonneg u,
    mul_nonneg ((norm_nonneg μ).trans hμ) ((norm_nonneg u).trans hu)]

namespace Forward

variable {T k : ℕ} {E : ℕ → Fin T → ℝ}

/-- A family growing like K((1 + R)(1 + ‖v‖))^q on ‖μ‖ ≤ R and jointly continuous: its class averages along a converging
parameter and a converging ΛΛᵀ converge (`TypicalAlong.tendsto_mv`). -/
theorem Typical.tendsto_family (hE : Typical k E) {ι : Type*} {l : Filter ι} {N : ι → ℕ} (hN : Tendsto N l atTop)
    {Λ : ι → Fin k → Fin k → ℝ} {A : Fin k → Fin k → ℝ}
    (hg : ∀ a b, Tendsto (fun z => ∑ t, Λ z a t * Λ z b t) l (𝓝 (∑ t, A a t * A b t)))
    {m : ℕ} {f : (Fin m → ℝ) → (Fin k → ℝ) → ℝ} {θ : ι → Fin m → ℝ} {x : Fin m → ℝ} (hθ : Tendsto θ l (𝓝 x))
    (hc : Continuous fun q : (Fin m → ℝ) × (Fin k → ℝ) => f q.1 q.2) {K : ℝ} {q : ℕ}
    (hK : ∀ μ v (R : ℝ), ‖μ‖ ≤ R → |f μ v| ≤ K * ((1 + R) * (1 + ‖v‖)) ^ q) :
    Tendsto (fun z => prefixAverage k (fun u => f (θ z) (mv (Λ z) u)) E (N z)) l
      (𝓝 (∫ ξ, f x (mv A ξ) ∂stdPi k)) :=
  (hE.along hN).tendsto_mv hg hθ (hc.comp (continuous_const.prodMk continuous_id)).measurable
    ⟨_, (controlled_const (K * (1 + (‖x‖ + 1)) ^ q)).mul (controlled_one_add_norm_pow q), fun y hy v =>
      (hK y v _ (norm_le_of_mem_closedBall hy)).trans_eq (by rw [mul_pow, ← mul_assoc])⟩
    (ae_of_all _ fun _ => hc.continuousAt)

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C) {L : ℝ} {p : ℕ}

omit [Fintype C] [Nonempty C] in
/-- The reference factor of the first k instructions does not depend on a horizon beyond k. -/
theorem refFactor_horizon (hk : k ≤ T) : refFactor S k k = refFactor S T k :=
  limStage_congr S.mat _ fun j hj => funext fun u => by
    simp only [rowGate, if_pos hj, if_pos (hj.trans_le hk)]

omit [Fintype C] [Nonempty C] in
/-- The stage-k Gram tests read the frozen moments below k only. -/
theorem gramTest_freeze_congr {α β : ℕ → ℝ} (h : ∀ t < k, α t = β t) :
    gramTest (S.freeze α) T k = gramTest (S.freeze β) T k := by
  have hinp : inp (fun _ => 1) (rowGate (S.freeze α) T) k = inp (fun _ => 1) (rowGate (S.freeze β) T) k := by
    funext a u
    unfold inp
    by_cases ha : a ≤ k
    · rw [dif_pos ha, dif_pos ha, rowGate_freeze_congr S T fun t ht => h t (ht.trans_le ha)]
    · rw [dif_neg ha, dif_neg ha]
  unfold gramTest
  rw [hinp]

omit [Fintype C] [Nonempty C] in
/-- A frozen prefix input at the parameter μ reads σ_a φ_a(μ_{<a}, its masked row). -/
theorem inp_freeze_eg (μ : Fin k → ℝ) {a : ℕ} (ha : a ≤ k) (haT : a < T) (u : Fin k → ℝ) :
    inp (fun _ => 1) (rowGate (S.freeze (eg μ)) T) k a u = S.σ a * S.φ a (fun t : Fin a => eg μ t)
      (fun t : Fin a => if S.outputClass t = S.inputClass a then u (Fin.castLE ha t) else 0) := by
  unfold inp
  rw [dif_pos ha, rowGate_freeze_apply, if_pos haT, one_mul]
  exact congrArg (fun w => S.σ a * S.φ a (fun t : Fin a => eg μ t) w) (funext fun t => dif_pos t.isLt)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
theorem norm_eg_le {a : ℕ} (μ : Fin k → ℝ) : ‖fun t : Fin a => eg μ t‖ ≤ ‖μ‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg μ)).2 fun t => by
    unfold eg
    split_ifs
    · exact norm_le_pi_norm μ _
    · simp

omit [Fintype C] [Nonempty C] in
theorem norm_inputRow_le {a : ℕ} (ha : a ≤ k) (u : Fin k → ℝ) :
    ‖fun t : Fin a => if S.outputClass t = S.inputClass a then u (Fin.castLE ha t) else 0‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun t => by
    split_ifs
    · exact norm_le_pi_norm u _
    · simp

omit [Fintype C] [Nonempty C] in
theorem continuous_classMask (c : C) :
    Continuous fun (u : Fin k → ℝ) (t : Fin k) => if S.outputClass t = c then u t else 0 :=
  continuous_pi fun t => continuous_if_const _ (fun _ => continuous_apply t) fun _ => continuous_const

omit [Fintype C] [Nonempty C] in
/-- The frozen prefix inputs grow like K((1 + R)(1 + ‖u‖))^(p+1) on ‖μ‖ ≤ R and are jointly continuous in (μ, u). -/
theorem inp_freeze_family (P : FeedbackPLProgram S T L p) (a : ℕ) :
    (∃ K : ℝ, ∀ (μ u : Fin k → ℝ) (R : ℝ), ‖μ‖ ≤ R →
      |inp (fun _ => 1) (rowGate (S.freeze (eg μ)) T) k a u| ≤ K * ((1 + R) * (1 + ‖u‖)) ^ (p + 1)) ∧
    Continuous fun q : (Fin k → ℝ) × (Fin k → ℝ) => inp (fun _ => 1) (rowGate (S.freeze (eg q.1)) T) k a q.2 := by
  by_cases h : a ≤ k ∧ a < T
  · obtain ⟨K, hK⟩ := abs_append_le (P.input_pl a h.2)
    refine ⟨⟨K, fun μ u R hμ => ?_⟩, ?_⟩
    · rw [inp_freeze_eg S μ h.1 h.2]
      simpa only [Fin.append_left, Fin.append_right] using
        hK _ _ R ‖u‖ ((norm_eg_le μ).trans hμ) (norm_inputRow_le S h.1 u)
    · have hm : Continuous fun q : (Fin k → ℝ) × (Fin k → ℝ) => fun t : Fin a => eg q.1 t :=
        continuous_pi fun t => (continuous_eg (k := k) t).comp continuous_fst
      have hw : Continuous fun q : (Fin k → ℝ) × (Fin k → ℝ) =>
          fun t : Fin a => if S.outputClass t = S.inputClass a then q.2 (Fin.castLE h.1 t) else 0 :=
        continuous_pi fun t => continuous_if_const _ (fun _ => (continuous_apply _).comp continuous_snd)
          fun _ => continuous_const
      exact ((P.continuous_input h.2).comp (hm.prodMk hw)).congr fun q => (inp_freeze_eg S q.1 h.1 h.2 q.2).symm
  · have h0 (μ u : Fin k → ℝ) : inp (fun _ => 1) (rowGate (S.freeze (eg μ)) T) k a u = 0 := by
      unfold inp
      by_cases ha : a ≤ k
      · rw [dif_pos ha, rowGate_freeze_apply, if_neg fun haT => h ⟨ha, haT⟩, mul_zero]
      · rw [dif_neg ha]
    refine ⟨⟨0, fun μ u R _ => by rw [h0, abs_zero, zero_mul]⟩, ?_⟩
    simp only [h0]
    exact continuous_const

omit [Nonempty C] in
/-- Appending an instruction keeps the earlier cropped columns. -/
theorem cropHistory_resampled_succ (n : C → ℕ) (E : Seeds n T) (t : Fin k) :
    cropHistory S n (resampled S (fun _ => false) n T (k + 1) E) t.castSucc =
      cropHistory S n (resampled S (fun _ => false) n T k E) t := by
  have hrow (j : Fin (outerWidth n)) :
      resampled S (fun _ => false) n T (k + 1) E j t.castSucc = resampled S (fun _ => false) n T k E j t := by
    rw [resampled, resampled, resGen_succ_row, Fin.snoc_castSucc]
    rfl
  funext i
  simp only [cropHistory, Fin.coe_castSucc, hrow]

omit [Nonempty C] in
theorem moments_resampled_succ (n : C → ℕ) (E : Seeds n T) {b : ℕ} (hb : b ≤ k) :
    moments S n (cropHistory S n (resampled S (fun _ => false) n T (k + 1) E)) b =
      moments S n (cropHistory S n (resampled S (fun _ => false) n T k E)) b :=
  moments_congr S n _ _ b (hb.trans k.le_succ) hb fun t => cropHistory_resampled_succ S n E (Fin.castLE hb t)

omit [Nonempty C] in
/-- The k-th moment of the stage-k history is the class average of its moment map at the earlier moments. -/
theorem moments_eq_linearAverage (n : C → ℕ) (hk : k ≤ T) (E : Seeds n T) :
    moments S n (cropHistory S n (resampled S (fun _ => false) n T k E)) k =
      linearAverage n (S.momentClass k) (classTest S (S.momentClass k)
        (S.ψ k fun t : Fin k => moments S n (cropHistory S n (resampled S (fun _ => false) n T k E)) t))
        (sampleFactor S n T k E) E := by
  rw [moments, dif_pos le_rfl]
  exact empiricalAverage_crop_resampled S n hk E _ _

omit [Nonempty C] in
/-- The limit scalar α_k is the reference mean of its moment map in the program frozen at α. -/
theorem alpha_eq_integral (P : FeedbackPLProgram S T L p) (hf : S.Forward T) (hk : k < T) :
    S.alpha (fun _ => 1) k = ∫ ξ, classTest S (S.momentClass k) (S.ψ k fun t : Fin k => S.alpha (fun _ => 1) t)
      (mv (refFactor (S.freeze (S.alpha fun _ => 1)) T k) ξ) ∂stdPi k := by
  have PF := (P.freeze_pl (S.alpha fun _ => 1)).mono hk.le
  have hψ : Continuous (S.ψ k fun t : Fin k => S.alpha (fun _ => 1) t) :=
    (P.continuous_moment hk).comp (continuous_const.prodMk continuous_id)
  rw [Spec.alpha.eq_1, freeze_realLimit_congr S (fun _ => 1) (a := fun t => if t < k then S.alpha (fun _ => 1) t else 0)
      (b := S.alpha fun _ => 1) (k := k) (fun j hj => if_pos hj),
    realLimit_eq_referenceMean _ PF.toMeas (ctrlClass (fun _ _ _ => rfl) (measurable_rowGate _ PF.toMeas)
      (controlled_rowGate _ fun j hj => (PF.pl j hj).controlled)) (fun j hj => hf j (hj.trans hk)) _ hψ.measurable,
    referenceMean, refFactor_horizon _ hk.le]
  rfl

variable (P : FeedbackPLProgram S T L p) (hf : S.Forward T)
include P hf

/-- On a typical innovation sequence, the stage-k moments tend to α = `Spec.alpha 1` and ΛΛᵀ of the stage-k sample
factor to that of the reference factor of the program frozen at α, on the whole profile lattice. -/
theorem stage_tendsto (hE : ∀ k ≤ T, Typical k E) : ∀ k ≤ T,
    (∀ b < k, Tendsto (fun n => moments S n (cropHistory S n (resampled S (fun _ => false) n T k (restrictSeeds n E))) b)
      (profileAtTop C) (𝓝 (S.alpha (fun _ => 1) b))) ∧
    ∀ a b : Fin k, Tendsto (fun n => ∑ t, sampleFactor S n T k (restrictSeeds n E) a t *
      sampleFactor S n T k (restrictSeeds n E) b t) (profileAtTop C)
        (𝓝 (∑ t, refFactor (S.freeze (S.alpha fun _ => 1)) T k a t *
          refFactor (S.freeze (S.alpha fun _ => 1)) T k b t)) := by
  have PF := P.freeze_pl (S.alpha fun _ => 1)
  have hφF (j : ℕ) (hj : j < T) := (PF.pl j hj).controlled
  intro k
  induction k with
  | zero => exact fun _ => ⟨fun b hb => absurd hb (Nat.not_lt_zero b), fun a => a.elim0⟩
  | succ k ih =>
    intro hk
    have hkT : k < T := hk
    obtain ⟨ihm, ihg⟩ := ih hkT.le
    have hμ : Tendsto (fun n (t : Fin k) => moments S n
        (cropHistory S n (resampled S (fun _ => false) n T k (restrictSeeds n E))) t) (profileAtTop C)
        (𝓝 fun t : Fin k => S.alpha (fun _ => 1) t) := tendsto_pi_nhds.2 fun t => ihm t t.isLt
    refine ⟨fun b hb => ?_, fun a b => ?_⟩
    · refine Tendsto.congr (fun n => (moments_resampled_succ S n _ (Nat.le_of_lt_succ hb)).symm) ?_
      rcases (Nat.le_of_lt_succ hb).lt_or_eq with hb' | hbk
      · exact ihm b hb'
      rw [hbk]
      -- The new moment is a class average of its moment map at the converging earlier moments.
      obtain ⟨K, hK⟩ := abs_append_le (P.moment_pl k hkT)
      have hlim := (hE k hkT.le).tendsto_family (tendsto_apply_profileAtTop (S.momentClass k)) ihg
        (f := fun μ u => classTest S (S.momentClass k) (S.ψ k μ) u) hμ
        ((P.continuous_moment hkT).comp (continuous_fst.prodMk
          ((continuous_classMask S (S.momentClass k)).comp continuous_snd))) (K := K) (q := p + 1)
        fun μ v R hμR => by
          have h := hK μ _ R ‖v‖ hμR (norm_classTest_arg_le S (S.momentClass k) v)
          simp only [Fin.append_left, Fin.append_right] at h
          exact h
      rw [← alpha_eq_integral S P hf hkT] at hlim
      exact hlim.congr fun n => (moments_eq_linearAverage S n hkT.le _).symm
    -- Each Gram entry is a class average of the Gram test frozen at the converging moments.
    by_cases hm : S.mat a = S.mat b
    · have hm' : (S.freeze (S.alpha fun _ => 1)).mat a = (S.freeze (S.alpha fun _ => 1)).mat b := hm
      simp only [sampleFactor_gram_sum S, refFactor_gram_sum _ PF.toMeas hφF, if_pos hm, if_pos hm']
      have ha : (a : ℕ) ≤ k := Nat.le_of_lt_succ a.isLt
      have hb : (b : ℕ) ≤ k := Nat.le_of_lt_succ b.isLt
      have hΓ := TPCor.limGram_succ_borel S.mat (fun _ => false) (fun _ => 1)
        (rowGate (S.freeze (S.alpha fun _ => 1)) T) (measurable_rowGate _ PF.toMeas) ha hb
      rw [limStage_false, limStage_false] at hΓ
      rw [show refGram (S.freeze (S.alpha fun _ => 1)) T (k + 1) a b =
        refGram (S.freeze (S.alpha fun _ => 1)) T k a b from hΓ]
      obtain ⟨⟨Ka, hKa⟩, hca⟩ := inp_freeze_family (k := k) S P a
      obtain ⟨⟨Kb, hKb⟩, hcb⟩ := inp_freeze_family (k := k) S P b
      have hlim := (hE k hkT.le).tendsto_family (tendsto_apply_profileAtTop (S.inputClass a)) ihg
        (f := fun μ u => gramTest (S.freeze (eg μ)) T k a b u) hμ (hca.mul hcb) (K := Ka * Kb)
        (q := (p + 1) + (p + 1)) fun μ v R hμR => by
          have h1 := hKa μ v R hμR
          have h2 := hKb μ v R hμR
          calc _ = |inp (fun _ => 1) (rowGate (S.freeze (eg μ)) T) k a v| *
                |inp (fun _ => 1) (rowGate (S.freeze (eg μ)) T) k b v| := abs_mul _ _
            _ ≤ Ka * ((1 + R) * (1 + ‖v‖)) ^ (p + 1) * (Kb * ((1 + R) * (1 + ‖v‖)) ^ (p + 1)) :=
                mul_le_mul h1 h2 (abs_nonneg _) ((abs_nonneg _).trans h1)
            _ = _ := by ring
      rw [gramTest_freeze_congr S (α := eg fun t : Fin k => S.alpha (fun _ => 1) t) (β := S.alpha fun _ => 1)
        fun t ht => dif_pos ht] at hlim
      refine hlim.congr' ?_
      filter_upwards [eventually_pos_profileAtTop] with n hn
      rw [sampleGram_succ S n _ ha hb, sampleGram_eq_linearAverage S hf hkT ha hb hm n hn,
        gramTest_freeze_congr S
          (α := fun t => moments S n (cropHistory S n (resampled S (fun _ => false) n T k (restrictSeeds n E))) t)
          (β := eg fun t : Fin k => moments S n
            (cropHistory S n (resampled S (fun _ => false) n T k (restrictSeeds n E))) t)
          fun t ht => by rw [eg, dif_pos ht]]
      rfl
    · have hm' : ¬(S.freeze (S.alpha fun _ => 1)).mat a = (S.freeze (S.alpha fun _ => 1)).mat b := hm
      simp only [sampleFactor_gram_sum S, refFactor_gram_sum _ PF.toMeas hφF, if_neg hm, if_neg hm']
      exact tendsto_const_nhds

/-- On a typical innovation sequence, every class average of a pseudo-Lipschitz test of (μ, class row) tends to the
ratio-free class-row limit on the whole profile lattice. -/
theorem tendsto_feedback_average (hE : ∀ k ≤ T, Typical k E) (c : C) {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ}
    {pf : ℕ} (hfL : Limits.PseudoLipschitz f Lf pf) :
    Tendsto (fun n => empiricalAverage S n (sharedHistory S n E) c
      (fun u => f (Fin.append (fun b : Fin T => moments S n (sharedHistory S n E) b) u))) (profileAtTop C)
      (𝓝 (S.classRowLimit T (fun _ => 1) c f)) := by
  obtain ⟨hm, hg⟩ := stage_tendsto S P hf hE T le_rfl
  have PF := P.freeze_pl (S.alpha fun _ => 1)
  obtain ⟨K, hK⟩ := abs_append_le hfL
  have hlim := (hE T le_rfl).tendsto_family (tendsto_apply_profileAtTop c) hg
    (f := fun μ u => classTest S c (fun w => f (Fin.append μ w)) u)
    (tendsto_pi_nhds.2 fun b => hm b b.isLt) (hfL.continuous.comp ((Fin.continuous_append T T).comp
      (continuous_fst.prodMk ((continuous_classMask S c).comp continuous_snd))))
    (K := K) (q := pf + 1) fun μ v R hμR => hK μ _ R ‖v‖ hμR (norm_classTest_arg_le S c v)
  have hψ : Continuous fun u : Fin T → ℝ => f (Fin.append (fun b : Fin T => S.alpha (fun _ => 1) b) u) :=
    hfL.continuous.comp ((Fin.continuous_append T T).comp (continuous_const.prodMk continuous_id))
  have hc : S.classRowLimit T (fun _ => 1) c f = ∫ ξ, classTest S c
      (fun w => f (Fin.append (fun b : Fin T => S.alpha (fun _ => 1) b) w))
      (mv (refFactor (S.freeze (S.alpha fun _ => 1)) T T) ξ) ∂stdPi T := by
    unfold Spec.classRowLimit
    rw [realLimit_eq_referenceMean _ PF.toMeas (ctrlClass (fun _ _ _ => rfl) (measurable_rowGate _ PF.toMeas)
      (controlled_rowGate _ fun j hj => (PF.pl j hj).controlled)) hf c hψ.measurable]
    rfl
  rw [hc]
  exact hlim.congr fun n => (empiricalAverage_crop_resampled S n le_rfl _ c _).symm

end Forward

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- TP1 [L:3771] with forward moment feedback under P72's shared-innovation coupling (Prop 20, our extension of
`vardim_shared_innovations_as`): for jointly pseudo-Lipschitz inputs and moment maps, every profile's coupled history
has the exact program law, the class average of the class rows (moments, masked history) is that of the history, and
on one null set every pseudo-Lipschitz test's class average tends to the ratio-free class-row limit as the minimum
width grows. -/
theorem vardim_shared_feedback_as (P : FeedbackPLProgram S T L p) (hf : S.Forward T) :
    (∀ n : C → ℕ, (∀ b, 0 < n b) →
      (Forward.sharedLaw T).map (Forward.sharedHistory S n) = (law S n).map (fun W => execute S n W T)) ∧
    (∀ (n : C → ℕ) (c : C) (f : (Fin (T + T) → ℝ) → ℝ) (W : WIdx S n → ℝ), classAverage S T c n f W =
      empiricalAverage S n (execute S n W T) c
        (fun u => f (Fin.append (fun b : Fin T => moments S n (execute S n W T) b) u))) ∧
    ∀ᵐ E ∂Forward.sharedLaw T, ∀ (c : C) (f : (Fin (T + T) → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ),
      Limits.PseudoLipschitz f Lf pf → ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ, N ≤ minDim n →
        |empiricalAverage S n (Forward.sharedHistory S n E) c
            (fun u => f (Fin.append (fun b : Fin T => moments S n (Forward.sharedHistory S n E) b) u)) -
          S.classRowLimit T (fun _ => 1) c f| < ε := by
  refine ⟨fun n => Forward.sharedHistory_law S hf (P.toMeasFb.measurable_paddedInput n), fun n c f W => ?_, ?_⟩
  · have h : (fun b : Fin T => outMoment S n W b) = fun b : Fin T => moments S n (execute S n W T) b :=
      funext fun b => (moments_execute S n W b.isLt.le).symm
    simp only [classAverage, classRows, empiricalAverage, h]
  · filter_upwards [Forward.ae_typical (T := T)] with E hE c f Lf pf hfL
    exact tendsto_profileAtTop_iff.1 (Forward.tendsto_feedback_average S P hf hE c hfL)

/-- `rmsSpec`'s RMSNorm-type feedback on two classes: h⁰ = A·1 (class 0 → 1), h¹ = B h⁰ and
h² = B (h⁰ / √(max μ₁ 0 + 1)) (class 1 → 0), μ₁ the class-1 mean of (h⁰)². -/
def rmsVarSpec : Spec Bool where
  M := 2
  source := ![false, true]
  target := ![true, false]
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  σ := fun _ => 1
  φ := rmsGate
  ψ := rmsMoment
  momentClass := fun _ => true

/-- A witness for `vardim_shared_feedback_as`: a forward program on two classes whose third input reads the moment
μ₁, jointly pseudo-Lipschitz (`rmsSpec_feedback`). -/
theorem rmsVarSpec_shared_feedback_as :
    FeedbackPLProgram rmsVarSpec 3 2 1 ∧ rmsVarSpec.Forward 3 ∧
    rmsVarSpec.inputClass 0 = false ∧ rmsVarSpec.outputClass 0 = true ∧ rmsVarSpec.inputClass 2 = true ∧
    rmsVarSpec.outputClass 2 = false ∧ rmsVarSpec.momentClass 1 = true ∧
    rmsVarSpec.φ 2 (fun _ => 1) (fun _ => 1) ≠ rmsVarSpec.φ 2 (fun _ => 0) (fun _ => 1) ∧
    ∀ᵐ E ∂Forward.sharedLaw 3, ∀ (c : Bool) (f : (Fin (3 + 3) → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ),
      Limits.PseudoLipschitz f Lf pf → ∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ minDim n →
        |empiricalAverage rmsVarSpec n (Forward.sharedHistory rmsVarSpec n E) c (fun u => f (Fin.append
            (fun b : Fin 3 => moments rmsVarSpec n (Forward.sharedHistory rmsVarSpec n E) b) u)) -
          rmsVarSpec.classRowLimit 3 (fun _ => 1) c f| < ε := by
  have hP : FeedbackPLProgram rmsVarSpec 3 2 1 :=
    ⟨rmsSpec_feedback.L_nonneg, rmsSpec_feedback.input_pl, rmsSpec_feedback.moment_pl⟩
  exact ⟨hP, fun _ _ => rfl, rfl, rfl, rfl, rfl, rfl, rmsSpec_reads_moment,
    (vardim_shared_feedback_as rmsVarSpec hP fun _ _ => rfl).2.2⟩

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.vardim_shared_feedback_as
#print axioms TensorEngine.VardimReal.rmsVarSpec_shared_feedback_as
