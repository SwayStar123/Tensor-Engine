/- Continuity of the limit constants of an AdamNet in the learning-rate scale η (every learning rate times η,
   `Net.scaleLr`).

   A limit constant c(η) is the in-probability limit of an executed quantity X_n(η). By `ContClose.lean`,
   X_n(η_n) → c(η₀) along every sequence η_n → η₀; a diagonal argument (`tendsto_of_diag`) turns this into
   continuity of c (`continuousAt_of_seq`). Instances: the limit moments (`mStar_cont`, `momStar_cont`) and the limit
   mean square of the own-update direction of a matrix (`ownDir_cont`), which is the limit own update `ownStar` divided
   by η² (`ownStar_scaleLr`, `ownStar_div_tendsto`). At η = 0 the direction is the step-1 direction `dir` of the static
   network (`ownDir_zero`), so a nonzero step-1 direction gives a positive own update at every small η > 0
   (`exists_ownStar_pos`). -/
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

namespace Net

/-- The limit mean square of the own-update direction of matrix k at its forward use e, Adam step t + 1, at learning
    rates scaled by η: E (lr_k F(R*))² with F the limit outer average of the last Adam term (`ownLim`); the limit own
    update `ownStar` of `net.scaleLr η` divided by η² (`ownStar_scaleLr`). -/
def ownDir (T : ℕ) (k : Mat) (e : RE Tag Vec) (t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, (net.mlr k * (net.scaleLr η).ownLim T k e t ((net.scaleLr η).oRow k false e (t + 1)
    ((net.scaleLr η).uStar T ((net.scaleLr η).Ostar T) ξ) ((net.scaleLr η).zStar T ((net.scaleLr η).Ostar T) ξ))) ^ 2
    ∂(stdPi ((net.scaleLr η).K T))

variable {net}

/-- **The limit own update at learning rates scaled by η is η² times the limit direction.** -/
theorem ownStar_scaleLr (T : ℕ) (k : Mat) (e : RE Tag Vec) (t : ℕ) (η : ℝ) :
    (net.scaleLr η).ownStar T k e t = η ^ 2 * net.ownDir T k e t η := by
  unfold ownStar ownDir
  rw [← integral_const_mul]
  refine integral_congr_ae (Eventually.of_forall fun ξ => ?_)
  show (η * net.mlr k * _) ^ 2 = η ^ 2 * (net.mlr k * _) ^ 2
  ring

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
  obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.1 ((ownDir_cont hreg hwf ht ha 0).eventually (lt_mem_nhds hpos))
  refine ⟨δ, hδ, fun η hη => ?_⟩
  rw [ownStar_scaleLr]
  exact mul_pos (pow_pos hη.1 2) (hball (by rw [Real.dist_eq, sub_zero, abs_of_pos hη.1]; exact hη.2))

/-- **At η = 0 the own-update direction is the step-1 direction of the static network** (`Zero.lean`): at every
    limit row the last Adam term is Adam's first step of the step-0 gradient entry and the input is its step-0 value. -/
theorem ownDir_zero (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {t : ℕ} (ht : t + 1 ≤ T) (k : Mat) (e : RE Tag Vec) :
    net.ownDir T k e t 0 = ∫ ξ, (net.mlr k * (net.scaleLr 0).dir T ((net.scaleLr 0).Ostar T) k false e ξ) ^ 2
      ∂(stdPi ((net.scaleLr 0).K T)) := by
  have hreg0 := scaleLr_reg hreg 0
  have hwf0 := scaleLr_wf hwf 0
  have hz : (net.scaleLr 0).ZeroLr := ⟨fun k => zero_mul _, fun v => zero_mul _⟩
  have hst := static_ae hreg0 (outerPL_star T hreg0) hz fun sel hsel _ _ hf => avg_limit hreg0 hwf0 sel hsel hf
  have hc := stepReg_acfg hreg0 hβ (hreg0.meps k)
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

/-- **A nonzero step-1 direction at η = 0 gives a positive limit own update at every small η > 0**: matrix k with a
    nonzero learning rate at its forward use e (by instruction a), Adam step t + 1 ≤ T. -/
theorem exists_ownStar_pos_of_dir (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat}
    {e : RE Tag Vec} (ha : net.ins a = .fwd k e) (hk : net.mlr k ≠ 0)
    (hdir : 0 < ∫ ξ, (net.scaleLr 0).dir T ((net.scaleLr 0).Ostar T) k false e ξ ^ 2 ∂(stdPi ((net.scaleLr 0).K T))) :
    ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, 0 < (net.scaleLr η).ownStar T k e t := by
  refine exists_ownStar_pos hreg hwf ht ha ?_
  rw [ownDir_zero hreg hwf hβ ht k e]
  simp only [mul_pow]
  rw [integral_const_mul]
  exact mul_pos (pow_pos (abs_pos.2 hk) 2 |>.trans_eq (sq_abs _)) hdir

end Net

end TensorEngine.Programs.AdamNet
