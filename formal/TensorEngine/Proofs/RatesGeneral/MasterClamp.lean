/- The executed program under `PhiReg` alone. `PhiReg` constrains φ_a, ψ_a only at moments within Θ + 1 of the
   origin, so the executed program (φ_a, ψ_a arbitrary elsewhere) need not be measurable. `clampF` reads f at the
   clamped moments (a continuous, hence measurable, function that is again `PhiReg` with the same constants); the
   clamped program has the same limit parameters and the same executed G-vars and moments as the original on the
   event that the clamped program's moments stay within Θ + 1 (`exec_agree`). -/
import TensorEngine.Proofs.RatesGeneral.Param
import TensorEngine.Proofs.Programs.General.X.Congr

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls)

/-! ### The clamp -/

/-- The moments clamped coordinatewise to [−(Θ + 1), Θ + 1]. -/
def clampM (Θ : ℝ) {a : ℕ} (m : Fin a → ℝ) : Fin a → ℝ := fun b => max (-(Θ + 1)) (min (Θ + 1) (m b))

/-- f read at the clamped moments (0 beyond the horizon K, where `PhiReg` says nothing). -/
def clampF (Θ : ℝ) (K : ℕ) (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun a m u => if a ≤ K then f a (clampM Θ m) u else 0

lemma clampM_eq {Θ : ℝ} {a : ℕ} {m : Fin a → ℝ} (h : ‖m‖ ≤ Θ + 1) : clampM Θ m = m := by
  funext b
  have := abs_le.1 (Real.norm_eq_abs (m b) ▸ (norm_le_pi_norm m b).trans h)
  simp only [clampM]
  rw [min_eq_right this.2, max_eq_right this.1]

lemma continuous_clampM (Θ : ℝ) (a : ℕ) : Continuous (clampM Θ : (Fin a → ℝ) → Fin a → ℝ) :=
  continuous_pi fun b => continuous_const.max (continuous_const.min (continuous_apply b))

lemma norm_clampM_le {Θ : ℝ} (hΘ : 0 ≤ Θ) {a : ℕ} (m : Fin a → ℝ) : ‖clampM Θ m‖ ≤ Θ + 1 := by
  refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun b => ?_
  rw [Real.norm_eq_abs, abs_le]
  simp only [clampM]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

lemma clampF_eq {Θ : ℝ} {K a : ℕ} (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (ha : a ≤ K) {m : Fin a → ℝ}
    (hm : ‖m‖ ≤ Θ + 1) (u : Fin a → ℝ) : clampF Θ K f a m u = f a m u := by
  simp [clampF, ha, clampM_eq hm]

/-! ### Regularity and continuity of the clamped function -/

lemma abs_clamp_aux {Θ x y : ℝ} (hΘ : 0 ≤ Θ) (hx : |x| ≤ Θ + 1) (hy : |y| ≤ Θ + 1) (hxy : |x - y| ≤ 1) :
    |x - max (-Θ) (min Θ y)| ≤ 1 ∧ |y - max (-Θ) (min Θ y)| ≤ 1 ∧ |max (-Θ) (min Θ y)| ≤ Θ := by
  rw [abs_le] at hx hy hxy
  simp only [abs_le]
  rcases le_total y Θ with h1 | h1
  · rcases le_total (-Θ) y with h2 | h2
    · rw [min_eq_right h1, max_eq_right h2]
      refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith
    · rw [min_eq_right h1, max_eq_left h2]
      refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith
  · rw [min_eq_left h1, max_eq_right (by linarith)]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith

/-- Two moment vectors in the box of radius Θ + 1 within 1 of each other lie within 1 of a common vector of norm
    at most Θ (the clamp of the second to radius Θ). -/
lemma exists_center {Θ : ℝ} (hΘ : 0 ≤ Θ) {a : ℕ} {m m₂ : Fin a → ℝ} (hm : ‖m‖ ≤ Θ + 1) (hm₂ : ‖m₂‖ ≤ Θ + 1)
    (h : ‖m - m₂‖ ≤ 1) :
    ∃ m₀ : Fin a → ℝ, ‖m₀‖ ≤ Θ ∧ ‖m - m₀‖ ≤ 1 ∧ ‖m₂ - m₀‖ ≤ 1 := by
  have key : ∀ b, |m b - max (-Θ) (min Θ (m₂ b))| ≤ 1 ∧ |m₂ b - max (-Θ) (min Θ (m₂ b))| ≤ 1 ∧
      |max (-Θ) (min Θ (m₂ b))| ≤ Θ := fun b =>
    abs_clamp_aux hΘ (by simpa using (norm_le_pi_norm m b).trans hm) (by simpa using (norm_le_pi_norm m₂ b).trans hm₂)
      (by simpa using (norm_le_pi_norm (m - m₂) b).trans h)
  refine ⟨fun b => max (-Θ) (min Θ (m₂ b)), ?_, ?_, ?_⟩ <;>
    refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun b => ?_ <;> rw [Real.norm_eq_abs]
  · exact (key b).2.2
  · simpa using (key b).1
  · exact (key b).2.1

/-- A `PhiReg` function is continuous on the box of moments of radius Θ + 1. -/
lemma continuousOn_phiReg {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {c : ℕ → QC} {Θ : ℝ} {K : ℕ}
    (hf : PhiReg f c Θ K) (hΘ : 0 ≤ Θ) {a : ℕ} (ha : a ≤ K) :
    ContinuousOn (fun p : (Fin a → ℝ) × (Fin a → ℝ) => f a p.1 p.2) {p | ‖p.1‖ ≤ Θ + 1} := by
  intro p₂ hp₂
  have hp₂' : ‖p₂.1‖ ≤ Θ + 1 := hp₂
  set g : (Fin a → ℝ) × (Fin a → ℝ) → ℝ := fun p =>
    (c a).L * (1 + ‖p.2‖ + ‖p₂.2‖) ^ (c a).p * (‖p.1 - p₂.1‖ + ‖p.2 - p₂.2‖) with hg
  have hgc : Continuous g := by fun_prop
  have hg0 : Tendsto g (𝓝 p₂) (𝓝 0) := by
    have := hgc.tendsto p₂
    simpa [hg] using this
  have hev : ∀ᶠ p in 𝓝 p₂, ‖p.1 - p₂.1‖ < 1 :=
    (continuous_norm.comp (continuous_fst.sub continuous_const)).continuousAt.eventually_lt continuousAt_const
      (by simp)
  rw [ContinuousWithinAt, tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Filter.Eventually.of_forall fun _ => norm_nonneg _) ?_
    (hg0.mono_left nhdsWithin_le_nhds)
  filter_upwards [eventually_nhdsWithin_of_eventually_nhds hev, self_mem_nhdsWithin] with p hp hpS
  obtain ⟨m₀', hm₀', h1, h2⟩ := exists_center hΘ (show ‖p.1‖ ≤ Θ + 1 from hpS) hp₂' (le_of_lt hp)
  have hq' := hf a ha m₀' hm₀'
  rw [Real.norm_eq_abs]
  simpa using hq'.2 p.1 p₂.1 p.2 p₂.2 h1 h2

lemma continuous_clampF {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {c : ℕ → QC} {Θ : ℝ} {K : ℕ}
    (hf : PhiReg f c Θ K) (hΘ : 0 ≤ Θ) (a : ℕ) :
    Continuous fun p : (Fin a → ℝ) × (Fin a → ℝ) => clampF Θ K f a p.1 p.2 := by
  by_cases ha : a ≤ K
  · simp only [clampF, ha, ite_true]
    exact (continuousOn_phiReg hf hΘ ha).comp_continuous
      (((continuous_clampM Θ a).comp continuous_fst).prodMk continuous_snd) fun p => norm_clampM_le hΘ p.1
  · simp only [clampF, ha, ite_false]
    exact continuous_const

/-- `QPL` reads F only on the ball ‖θ − θ₀‖ ≤ 1. -/
lemma QPL.congr_ball {m : ℕ} {Ξ : Type*} [SeminormedAddCommGroup Ξ] {F G : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC}
    (h : ∀ θ, ‖θ - θ₀‖ ≤ 1 → ∀ e, F θ e = G θ e) (hF : QPL F θ₀ c) : QPL G θ₀ c :=
  ⟨fun θ e hθ => (h θ hθ e) ▸ hF.1 θ e hθ, fun θ θ' e e' hθ hθ' => by
    rw [← h θ hθ e, ← h θ' hθ' e']
    exact hF.2 θ θ' e e' hθ hθ'⟩

/-- `PhiReg` reads f only at moments within Θ + 1 of the origin, where clamping is the identity. -/
lemma phiReg_clampF {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {c : ℕ → QC} {Θ : ℝ} {K : ℕ}
    (hf : PhiReg f c Θ K) : PhiReg (clampF Θ K f) c Θ K := fun a ha m₀ hm₀ =>
  (hf a ha m₀ hm₀).congr_ball fun m hm u =>
    (clampF_eq f ha ((norm_le_norm_add_norm_sub' m m₀).trans (by linarith)) u).symm

/-! ### Measurability of the clamped program -/

section Meas

variable {n : ℕ} {ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

lemma measurable_momF_of (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2) {a : ℕ} :
    ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have e : (fun G : Fin n → Fin a → ℝ => momF ψ G b) = fun G => if h : b ≤ a then
      (∑ i, ψ b (fun c : Fin b => momF ψ G c) (fun c => G i (Fin.castLE h c))) / n else 0 := by
    funext G
    rw [momF_eq]
  rw [e]
  by_cases h : b ≤ a
  · simp only [h, ↓reduceDIte]
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => momF ψ G c) :=
      measurable_pi_iff.2 fun c => ih c c.isLt
    have hr : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => G i (Fin.castLE h c)) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp (measurable_pi_apply i)
    exact (hψ b).comp (hm.prodMk hr)
  · simp only [h, ↓reduceDIte]
    exact measurable_const

lemma meas_xM_of {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (σ : ℕ → ℝ)
    (hφ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => φ a p.1 p.2)
    (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2) : Meas (xM σ φ ψ) := by
  intro n a
  rw [measurable_pi_iff]
  intro j
  have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun b : Fin a => momF ψ G b) :=
    measurable_pi_iff.2 fun b => measurable_momF_of hψ b
  exact measurable_const.mul ((hφ a).comp (hm.prodMk (measurable_pi_apply j)))

end Meas

/-! ### The clamped program has the same limit and the same executed program on the good event -/

section Agree

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ} {Θ : ℝ} (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)

include hΘ0 hΘ

/-- The limit moments of every stage j ≤ K are bounded by Θ. -/
lemma norm_starMom_le {j : ℕ} (hj : j ≤ K) (a : ℕ) :
    ‖fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K j) 4 b b‖ ≤ Θ :=
  (pi_norm_le_iff_of_nonneg hΘ0).2 fun b => by
    rw [Real.norm_eq_abs]
    exact pg_abs_le hΘ0 (star_abs_le mat tr σ φ ψ hΘ0 hΘ hj) 4 b b

/-- The limit parameters of the clamped program are those of the program. -/
lemma star_clampF {k : ℕ} (hk : k ≤ K) :
    thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K k = thetaStarG mat tr σ φ ψ K k :=
  thetaStarG_congr_at mat tr σ K k fun a ha u =>
    ⟨(clampF_eq φ (by omega) ((norm_starMom_le mat tr σ hΘ0 hΘ (by omega) a).trans (by linarith)) u).symm,
     (clampF_eq ψ (by omega) ((norm_starMom_le mat tr σ hΘ0 hΘ (by omega) a).trans (by linarith)) u).symm⟩

/-- The clamped program reads φ at the limit moments: the limit row map is that of the program. -/
lemma zG_clampF : zG mat tr σ (clampF Θ K φ) K (thetaStarG mat tr σ φ ψ K K) = zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) :=
  zG_congr_phi mat tr σ (φ := clampF Θ K φ) (φ' := φ) _ fun a ha u =>
    clampF_eq φ ha.le ((norm_starMom_le mat tr σ hΘ0 hΘ le_rfl a).trans (by linarith)) u

/-- The limit pivots of the clamped program are those of the program. -/
lemma pivot_clampF {u : ℕ} (hu : u ≤ K) :
    Programs.cholRec (cls mat tr)
        (gramG mat tr σ (clampF Θ K φ) u (thetaStarG mat tr σ (clampF Θ K φ) (clampF Θ K ψ) K u)) u u
      = Programs.cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u := by
  rw [star_clampF mat tr σ hΘ0 hΘ hu, ← gramG_congr_phi mat tr σ (φ' := clampF Θ K φ) _ fun a ha u' =>
    (clampF_eq φ (ha.trans hu) ((norm_starMom_le mat tr σ hΘ0 hΘ hu a).trans (by linarith)) u').symm]

end Agree

/-- Some earlier moment of the array is outside the ball of radius Θ + 1. -/
def Bad (Θ : ℝ) (K : ℕ) (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n : ℕ} (G : Fin n → Fin K → ℝ) : Prop :=
  ∃ b < K, Θ + 1 < |momF ψ G b|

section Exec

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {K : ℕ} {Θ : ℝ} (hΘ0 : 0 ≤ Θ) {n : ℕ} (Ws : Programs.Idx M n → ℝ)

include hΘ0

/-- **The executed program agrees with the clamped one on the good event** (same G-vars, same moments b ≤ K). -/
theorem exec_agree
    (hgood : ¬ Bad Θ K (clampF Θ K ψ) (gvarsT mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) n K Ws)) :
    gvarsT mat tr (xM σ φ ψ) n K Ws = gvarsT mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) n K Ws ∧
      ∀ b ≤ K, momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        = momF (clampF Θ K ψ) (gvarsT mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) n K Ws) b := by
  set G := gvarsT mat tr (xM σ (clampF Θ K φ) (clampF Θ K ψ)) n K Ws with hG
  have hnorm : ∀ k ≤ K, ‖fun b : Fin k => momF (clampF Θ K ψ) G b‖ ≤ Θ + 1 := fun k hk =>
    (pi_norm_le_iff_of_nonneg (by linarith)).2 fun b => by
      rw [Real.norm_eq_abs]
      by_contra hc
      exact hgood ⟨b, b.isLt.trans_le hk, not_le.1 hc⟩
  obtain ⟨hK, hmom⟩ := gvarsT_moment_congr mat tr σ (clampF Θ K φ) (clampF Θ K ψ) φ ψ K Ws fun k hk u =>
    ⟨clampF_eq φ hk.le (hnorm k hk.le) u, clampF_eq ψ hk.le (hnorm k hk.le) u⟩
  refine ⟨hK, fun b hb => ?_⟩
  rw [hK]
  rcases hb.lt_or_eq with hb | hbK
  · rw [← hG] at hmom
    exact hK ▸ hmom b hb
  · rw [hbK, momF_eq, momF_eq]
    simp only [le_refl, ↓reduceDIte]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hm : (fun c : Fin K => momF ψ G c) = fun c : Fin K => momF (clampF Θ K ψ) G c := funext fun c => by
      have := hmom c c.isLt
      rwa [hK] at this
    rw [hm]
    exact (clampF_eq ψ le_rfl (hnorm K le_rfl) _).symm

end Exec

end TensorEngine.RatesGen
