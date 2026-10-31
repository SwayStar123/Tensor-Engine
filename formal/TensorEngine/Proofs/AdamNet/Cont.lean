/- Continuity of the limit constants of an AdamNet in the learning-rate scale η (every learning rate times η,
   `Net.scaleLr`).

   A limit constant c(η) is the in-probability limit of an executed quantity X_n(η). By `ContClose.lean`,
   X_n(η_n) → c(η₀) along every sequence η_n → η₀; a diagonal argument (`tendsto_of_diag`) turns this into
   continuity of c (`continuousAt_of_seq`). Instances: the limit moments (`mStar_cont`, `momStar_cont`) and the limit
   mean squares of the own-update directions of a matrix (`ownDir_cont`) and of vector parameters (`vownDir_cont`;
   means: `vownDirMean_cont`), the limit own updates `ownStar`, `vownStar` divided by η² (`ownStar_scaleLr`,
   `vownStar_scaleLr`, `ownStar_div_tendsto`, `vownStar_div_tendsto`). At η = 0 the directions are those of the static
   network (`ownDir_zero`: `Zero.lean`'s step-1 direction `dir`; `vownDir_zero`), so a nonzero one gives a positive
   own update at every small η > 0 (`exists_ownStar_pos_of_dir`, `exists_vownStar_pos`). -/
import TensorEngine.Proofs.AdamNet.ContClose
import TensorEngine.Proofs.AdamNet.Zero

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.InProb

variable {M : ℕ}

/-- **A diagonal argument**: if Y k → c k in probability for every k, and Y (κ n) → c₀ in probability (at width n)
    along every κ → ∞, then c k → c₀. -/
lemma tendsto_of_diag {Y : ℕ → RV M} {c : ℕ → ℝ} {c₀ : ℝ} (hY : ∀ k, ToConst (Y k) (c k))
    (hd : ∀ κ : ℕ → ℕ, Tendsto κ atTop atTop → ToConst (fun n Ws => Y (κ n) n Ws) c₀) :
    Tendsto c atTop (𝓝 c₀) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε3 : 0 < ε / 3 := by positivity
  have hhalf : (0 : ENNReal) < 1 / 2 := by simp
  obtain ⟨N, hN, hNY⟩ := extraction_forall_of_eventually fun k =>
    (hY k (ε / 3) hε3).eventually (gt_mem_nhds hhalf)
  let κ : ℕ → ℕ := fun n => Nat.findGreatest (fun k => N k ≤ n) n
  have hκN : ∀ k, κ (N k) = k := fun k => le_antisymm
    (hN.le_iff_le.1 (Nat.findGreatest_spec (P := fun j => N j ≤ N k) (hN.id_le k) le_rfl))
    (Nat.le_findGreatest (hN.id_le k) le_rfl)
  have hκ : Tendsto κ atTop atTop := tendsto_atTop_atTop.2 fun K =>
    ⟨N K, fun n hn => Nat.le_findGreatest ((hN.id_le K).trans hn) hn⟩
  obtain ⟨K, hK⟩ := eventually_atTop.1
    (((hd κ hκ (ε / 3) hε3).comp hN.tendsto_atTop).eventually (gt_mem_nhds hhalf))
  refine ⟨K, fun k hk => ?_⟩
  have h1 := hNY k
  have h2 := hK k hk
  simp only [Function.comp_apply, hκN] at h2
  obtain ⟨Ws, hW⟩ : ∃ Ws, Ws ∉ {Ws | ε / 3 ≤ |Y k (N k) Ws - c k|} ∪ {Ws | ε / 3 ≤ |Y k (N k) Ws - c₀|} := by
    by_contra hcon
    push Not at hcon
    have hU := (measure_union_le (μ := matsLaw M (N k)) _ _).trans_lt (ENNReal.add_lt_add h1 h2)
    rw [Set.eq_univ_of_forall hcon, measure_univ, ENNReal.add_halves] at hU
    exact lt_irrefl _ hU
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hW
  rw [Real.dist_eq]
  calc |c k - c₀| ≤ |c k - Y k (N k) Ws| + |Y k (N k) Ws - c₀| := abs_sub_le _ _ _
    _ < ε / 3 + ε / 3 := by
      rw [abs_sub_comm]
      exact add_lt_add hW.1 hW.2
    _ < ε := by linarith

/-- **Continuity from sequences**: c is continuous at x₀ when the executed quantities X x converge in probability to
    c x' along every sequence x n → x' (at width n). -/
lemma continuousAt_of_seq {X : ℝ → RV M} {c : ℝ → ℝ} {x₀ : ℝ}
    (h : ∀ (x : ℕ → ℝ) (x' : ℝ), Tendsto x atTop (𝓝 x') → ToConst (fun n Ws => X (x n) n Ws) (c x')) :
    ContinuousAt c x₀ :=
  tendsto_nhds_iff_seq_tendsto.2 fun x hx => tendsto_of_diag (Y := fun k => X (x k))
    (fun k => h (fun _ => x k) (x k) tendsto_const_nhds) fun κ hκ => h (x ∘ κ) x₀ (hx.comp hκ)

end TensorEngine.Programs.InProb

namespace TensorEngine.Programs.AdamNet

open GenX InProb

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

/-- A convergent sequence and its limit have a common bound. -/
lemma exists_abs_bound {η : ℕ → ℝ} {η₀ : ℝ} (hη : Tendsto η atTop (𝓝 η₀)) :
    ∃ Λ, (∀ n, |η n| ≤ Λ) ∧ |η₀| ≤ Λ := by
  obtain ⟨C, hC⟩ := isBounded_iff_forall_norm_le.1 (Metric.isBounded_range_of_tendsto η hη)
  exact ⟨max C |η₀|, fun n => ((Real.norm_eq_abs _).symm.le.trans (hC _ ⟨n, rfl⟩)).trans (le_max_left _ _),
    le_max_right _ _⟩

/-- A function continuous at 0 and positive there makes η² c(η) positive on some (0, η₁). -/
lemma exists_sq_mul_pos {c : ℝ → ℝ} (hc : ContinuousAt c 0) (hpos : 0 < c 0) :
    ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < η ^ 2 * c η := by
  obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.1 (hc.eventually (lt_mem_nhds hpos))
  refine ⟨δ, hδ, fun η hη => mul_pos (pow_pos hη.1 2) (hball ?_)⟩
  rw [Real.dist_eq, sub_zero, abs_of_pos hη.1]
  exact hη.2

namespace Net

/-- The limit mean square of the own-update direction of matrix k at its forward use e, Adam step t + 1, at learning
    rates scaled by η: E (lr_k F(R*))² with F the limit outer average of the last Adam term (`ownLim`); the limit own
    update `ownStar` of `net.scaleLr η` divided by η² (`ownStar_scaleLr`). -/
def ownDir (T : ℕ) (k : Mat) (e : RE Tag Vec) (t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, (net.mlr k * (net.scaleLr η).ownLim T k e t ((net.scaleLr η).oRow k false e (t + 1)
    ((net.scaleLr η).uStar T ((net.scaleLr η).Ostar T) ξ) ((net.scaleLr η).zStar T ((net.scaleLr η).Ostar T) ξ))) ^ 2
    ∂(stdPi ((net.scaleLr η).K T))

/-- The limit mean square of the own-update direction of vector parameters vs d at Adam step t + 1, read at the rows
    rs d, at learning rates scaled by η: `vownStar` of `net.scaleLr η` divided by η² (`vownStar_scaleLr`). -/
def vownDir (T : ℕ) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, net.vdirQ vs rs t η ((net.scaleLr η).uStar T ((net.scaleLr η).Ostar T) ξ)
    ((net.scaleLr η).zStar T ((net.scaleLr η).Ostar T) ξ) ^ 2 ∂(stdPi ((net.scaleLr η).K T))

/-- Its limit mean: `vownMean` of `net.scaleLr η` divided by η (`vownMean_scaleLr`). -/
def vownDirMean (T : ℕ) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, net.vdirQ vs rs t η ((net.scaleLr η).uStar T ((net.scaleLr η).Ostar T) ξ)
    ((net.scaleLr η).zStar T ((net.scaleLr η).Ostar T) ξ) ∂(stdPi ((net.scaleLr η).K T))

variable {net}

/-- **The limit own update at learning rates scaled by η is η² times the limit direction.** -/
theorem ownStar_scaleLr (T : ℕ) (k : Mat) (e : RE Tag Vec) (t : ℕ) (η : ℝ) :
    (net.scaleLr η).ownStar T k e t = η ^ 2 * net.ownDir T k e t η := by
  unfold ownStar ownDir
  rw [← integral_const_mul]
  refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
  show (η * net.mlr k * _) ^ 2 = η ^ 2 * (net.mlr k * _) ^ 2
  ring

omit [Fintype Mat] in
/-- The own update of vector parameters of the scaled net is η times its direction. -/
lemma vownQ_scaleLr {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) :
    (net.scaleLr η).vownQ vs rs t u z = η * net.vdirQ vs rs t η u z := by
  unfold vownQ vdirQ
  rw [mul_sum]
  refine sum_congr rfl fun d _ => ?_
  rw [vparR_scaleLr, vparR_scaleLr, accUpd_succ]
  ring

/-- **The limit vector own update at learning rates scaled by η is η² times the limit direction.** -/
theorem vownStar_scaleLr (T : ℕ) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) :
    (net.scaleLr η).vownStar T vs rs t = η ^ 2 * net.vownDir T vs rs t η := by
  unfold vownStar vownDir
  rw [← integral_const_mul]
  refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
  simp only [vownQ_scaleLr]
  ring

/-- **The limit mean of a vector own update at learning rates scaled by η is η times the limit mean direction.** -/
theorem vownMean_scaleLr (T : ℕ) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) :
    (net.scaleLr η).vownMean T vs rs t = η * net.vownDirMean T vs rs t η := by
  unfold vownMean vownDirMean
  rw [← integral_const_mul]
  simp only [vownQ_scaleLr]

variable (hreg : net.Reg) (hwf : net.WF) {T : ℕ}
include hreg hwf

/-- **The limit moments are continuous in the learning-rate scale.** -/
theorem mStar_cont {j : ℕ} (hj : j < net.K T) (η₀ : ℝ) :
    ContinuousAt (fun η => (net.scaleLr η).mStar T ((net.scaleLr η).Ostar T) j) η₀ :=
  continuousAt_of_seq (X := fun η n (Ws : Idx (net.nMat T) n → ℝ) => (net.scaleLr η).mE T j n Ws)
    fun x x' hx => by
      obtain ⟨Λ, hΛ, hΛ₀⟩ := exists_abs_bound hx
      exact mE_seq hreg hwf hx hΛ hΛ₀ hj

/-- **The limit moment of every instruction at every step t ≤ T is continuous in the learning-rate scale.** -/
theorem momStar_cont {t : ℕ} (ht : t ≤ T) (a : Tag) (η₀ : ℝ) :
    ContinuousAt (fun η => net.momR ((net.scaleLr η).mStar T ((net.scaleLr η).Ostar T)) t a) η₀ := by
  unfold momR
  split
  · exact mStar_cont hreg hwf (slot_lt_K ht a) η₀
  · exact continuousAt_const

/-- **The limit own-update direction is continuous in the learning-rate scale**: matrix k at its forward use e (by
    instruction a), Adam step t + 1 ≤ T. -/
theorem ownDir_cont {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec} (ha : net.ins a = .fwd k e)
    (η₀ : ℝ) : ContinuousAt (net.ownDir T k e t) η₀ :=
  continuousAt_of_seq (X := fun η n (Ws : Idx (net.nMat T) n → ℝ) => (∑ i, (net.mlr k * ((∑ j, net.oQL k t
      ((net.scaleLr η).oRow k false e (t + 1) ((net.scaleLr η).aA T Ws i) ((net.scaleLr η).aZ T Ws i))
      ((net.scaleLr η).oRow k false e (t + 1) ((net.scaleLr η).aA T Ws j) ((net.scaleLr η).aZ T Ws j))) / n)) ^ 2) / n)
    fun x x' hx => by
      obtain ⟨Λ, hΛ, hΛ₀⟩ := exists_abs_bound hx
      exact own_seq hreg hwf hx hΛ hΛ₀ ht ha

/-- **The limit own update divided by η² tends to the own-update direction at η = 0** as η → 0, η ≠ 0. -/
theorem ownStar_div_tendsto {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) :
    Tendsto (fun η => (net.scaleLr η).ownStar T k e t / η ^ 2) (𝓝[≠] 0) (𝓝 (net.ownDir T k e t 0)) :=
  ((ownDir_cont hreg hwf ht ha 0).tendsto.mono_left nhdsWithin_le_nhds).congr'
    (eventually_nhdsWithin_of_forall fun η hη => by
      show _ = (net.scaleLr η).ownStar T k e t / η ^ 2
      rw [ownStar_scaleLr, mul_div_cancel_left₀ _ (pow_ne_zero 2 hη)])

/-- **A positive own-update direction at η = 0 gives a positive limit own update at every small η > 0.** -/
theorem exists_ownStar_pos {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) (hpos : 0 < net.ownDir T k e t 0) :
    ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < (net.scaleLr η).ownStar T k e t := by
  simpa only [ownStar_scaleLr] using exists_sq_mul_pos (ownDir_cont hreg hwf ht ha 0) hpos

/-- **The limit own-update direction of vector parameters is continuous in the learning-rate scale**: the vector
    parameters vs d at Adam step t + 1 ≤ T, read at the regular rows rs d. -/
theorem vownDir_cont {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) (η₀ : ℝ) : ContinuousAt (net.vownDir T vs rs t) η₀ := by
  obtain ⟨L, hL⟩ := pl_coord_sq
  exact continuousAt_of_seq (X := fun η n (Ws : Idx (net.nMat T) n → ℝ) =>
      (∑ i, net.vdirQ vs rs t η ((net.scaleLr η).aA T Ws i) ((net.scaleLr η).aZ T Ws i) ^ 2) / n)
    fun x x' hx => by
      obtain ⟨Λ, hΛ, hΛ₀⟩ := exists_abs_bound hx
      have h := vdir_seq (T := T) (Λ := Λ) hreg hwf hx hΛ hΛ₀ ht vs hrs hL
      beta_reduce at h
      exact h

/-- **The limit mean own-update direction of vector parameters is continuous in the learning-rate scale.** -/
theorem vownDirMean_cont {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) (η₀ : ℝ) : ContinuousAt (net.vownDirMean T vs rs t) η₀ :=
  continuousAt_of_seq (X := fun η n (Ws : Idx (net.nMat T) n → ℝ) =>
      (∑ i, net.vdirQ vs rs t η ((net.scaleLr η).aA T Ws i) ((net.scaleLr η).aZ T Ws i)) / n)
    fun x x' hx => by
      obtain ⟨Λ, hΛ, hΛ₀⟩ := exists_abs_bound hx
      have h := vdir_seq (T := T) (Λ := Λ) hreg hwf hx hΛ hΛ₀ ht vs hrs pl_coord_one
      beta_reduce at h
      exact h

/-- **The limit vector own update divided by η² tends to its direction at η = 0** as η → 0, η ≠ 0. -/
theorem vownStar_div_tendsto {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) :
    Tendsto (fun η => (net.scaleLr η).vownStar T vs rs t / η ^ 2) (𝓝[≠] 0) (𝓝 (net.vownDir T vs rs t 0)) :=
  ((vownDir_cont hreg hwf ht vs hrs 0).tendsto.mono_left nhdsWithin_le_nhds).congr'
    (eventually_nhdsWithin_of_forall fun η hη => by
      show _ = (net.scaleLr η).vownStar T vs rs t / η ^ 2
      rw [vownStar_scaleLr, mul_div_cancel_left₀ _ (pow_ne_zero 2 hη)])

/-- **A positive vector own-update direction at η = 0 gives a positive limit vector own update at every small
    η > 0.** -/
theorem exists_vownStar_pos {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) (hpos : 0 < net.vownDir T vs rs t 0) :
    ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < (net.scaleLr η).vownStar T vs rs t := by
  simpa only [vownStar_scaleLr] using exists_sq_mul_pos (vownDir_cont hreg hwf ht vs hrs 0) hpos

/-- **At η = 0 the own-update direction is the step-1 direction of the static network** (`Zero.lean`): at every
    limit row the last Adam term is Adam's first step of the step-0 gradient entry and the input is its step-0 value. -/
theorem ownDir_zero {t : ℕ} (ht : t + 1 ≤ T) (k : Mat) (e : RE Tag Vec) :
    net.ownDir T k e t 0 = ∫ ξ, (net.mlr k * (net.scaleLr 0).dir T ((net.scaleLr 0).Ostar T) k false e ξ) ^ 2
      ∂(stdPi ((net.scaleLr 0).K T)) := by
  have hreg0 := scaleLr_reg hreg 0
  have hwf0 := scaleLr_wf hwf 0
  have hz : (net.scaleLr 0).ZeroLr := ⟨fun k => zero_mul _, fun v => zero_mul _⟩
  have hst := static_ae hreg0 (outerPL_star T hreg0) hz fun sel hsel _ _ hf => avg_limit hreg0 hwf0 sel hsel hf
  have hc := stepReg_acfg hreg0 (hreg0.meps k)
  unfold ownDir
  refine integral_congr_ae (hst.mono fun ξ hξ => ?_)
  show (net.mlr k * _) ^ 2 = (net.mlr k * _) ^ 2
  congr 2
  unfold ownLim dir Outer.outerLim
  refine integral_congr_ae (hst.mono fun ξ' hξ' => ?_)
  beta_reduce
  show (net.scaleLr 0).oQL k t _ _ = _
  rw [oQL_fwd (net := net.scaleLr 0), reR_static hz hξ' ht]
  simp only [Bool.false_eq_true, ↓reduceIte]
  congr 1
  have hg : (fun r : Fin (t + 1) => (net.scaleLr 0).mOuterR k r ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
      ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ')
      ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ')) = fun _ => (net.scaleLr 0).entry0 T
        ((net.scaleLr 0).Ostar T) k ξ ξ' := funext fun r => by
    simp only [mOuterR, reR_static hz hξ (by omega : (r : ℕ) ≤ T), reR_static hz hξ' (by omega : (r : ℕ) ≤ T)]
  unfold kernStep
  rw [hg, adS_const_hist _ hc, adS₁_eq _ hc]

/-- **At η = 0 the vector own-update direction is Adam's first step of the step-0 gradient times the step-0 input**
    at a.e. static limit row (`Zero.lean`). -/
theorem vdirQ_zero_ae {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) :
    ∀ᵐ ξ ∂(stdPi ((net.scaleLr 0).K T)), net.vdirQ vs rs t 0 ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
      ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) = ∑ d, -net.vlr (vs d) * adS₁ (net.acfg (net.veps (vs d)))
        ((net.scaleLr 0).vOuterR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
          ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) (vs d) 0) *
        (net.scaleLr 0).reR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
          ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) 0 (rs d) := by
  have hreg0 := scaleLr_reg hreg 0
  have hz : (net.scaleLr 0).ZeroLr := ⟨fun k => zero_mul _, fun v => zero_mul _⟩
  have hst := static_ae hreg0 (outerPL_star T hreg0) hz fun sel hsel _ _ hf =>
    avg_limit hreg0 (scaleLr_wf hwf 0) sel hsel hf
  filter_upwards [hst] with ξ hξ
  unfold vdirQ
  refine sum_congr rfl fun d _ => ?_
  have hc := stepReg_acfg hreg (hreg.veps (vs d))
  have hg : (fun r : Fin (t + 1) => (net.scaleLr 0).vOuterR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
      ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) (vs d) r) = fun _ => (net.scaleLr 0).vOuterR
        ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ) ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ)
        (vs d) 0 := funext fun r => by
    simp only [vOuterR_scaleLr, reR_static hz hξ (by omega : (r : ℕ) ≤ T)]
  rw [hg, adS_const_hist _ hc, adS₁_eq _ hc, reR_static hz hξ ht]

/-- **At η = 0 the vector own-update direction is Adam's first step of the step-0 gradient times the step-0 input**,
    at the static limit rows. -/
theorem vownDir_zero {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    (rs : Fin D → RE Tag Vec) :
    net.vownDir T vs rs t 0 = ∫ ξ, (∑ d, -net.vlr (vs d) * adS₁ (net.acfg (net.veps (vs d)))
      ((net.scaleLr 0).vOuterR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
        ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) (vs d) 0) *
      (net.scaleLr 0).reR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
        ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) 0 (rs d)) ^ 2 ∂(stdPi ((net.scaleLr 0).K T)) := by
  unfold vownDir
  refine integral_congr_ae ((vdirQ_zero_ae hreg hwf ht vs rs).mono fun ξ hξ => ?_)
  show net.vdirQ vs rs t 0 _ _ ^ 2 = _
  rw [hξ]

/-- **A nonzero step-1 direction at η = 0 gives a positive limit own update at every small η > 0**: matrix k with a
    nonzero learning rate at its forward use e (by instruction a), Adam step t + 1 ≤ T. -/
theorem exists_ownStar_pos_of_dir {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat}
    {e : RE Tag Vec} (ha : net.ins a = .fwd k e) (hk : net.mlr k ≠ 0)
    (hdir : 0 < ∫ ξ, (net.scaleLr 0).dir T ((net.scaleLr 0).Ostar T) k false e ξ ^ 2 ∂(stdPi ((net.scaleLr 0).K T))) :
    ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < (net.scaleLr η).ownStar T k e t := by
  refine exists_ownStar_pos hreg hwf ht ha ?_
  rw [ownDir_zero hreg hwf ht k e]
  simp only [mul_pow]
  rw [integral_const_mul]
  exact mul_pos (pow_pos (abs_pos.2 hk) 2 |>.trans_eq (sq_abs _)) hdir

end Net

end TensorEngine.Programs.AdamNet
