/- TP3's mean modes for moment-free NETSOR⊤ (`thm:NetsorTMeanConvergence`, docs/papers/tp3.md [X:11-32]): the test
   average converges in every L^r to Lean's limit (`master_lr`: the VarDim theorem through `Bridge`, its limit
   identified with `zG`'s by uniqueness of limits in probability), and the mean of one row converges, uniformly in the
   row (`row_mean`: rows are exchangeable, so E ψ(row_β) is the mean of the average). -/
import TensorEngine.Proofs.ProgramsModes.Bridge
import TensorEngine.Proofs.NormLimit.Scale
import TensorEngine.Proofs.VardimPL.Master

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open VardimReal Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- The test average of the program. -/
def avgT (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (Ws : Idx M n → ℝ) : ℝ := (∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n

/-- Lean's limit E ψ(Z). -/
def limT (ψ : (Fin K → ℝ) → ℝ) : ℝ := ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂stdPi K

lemma pl_mono {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L L' : ℝ} {p p' : ℕ} (hf : Limits.PseudoLipschitz f L p)
    (hL : |L| ≤ L') (hp : p ≤ p') : Limits.PseudoLipschitz f L' p' := fun u v => by
  have hb : (1 : ℝ) ≤ 1 + ‖u‖ + ‖v‖ := by linarith [norm_nonneg u, norm_nonneg v]
  calc |f u - f v| ≤ |L| * (1 + ‖u‖ + ‖v‖) ^ p * ‖u - v‖ := hf.abs_const u v
    _ ≤ L' * (1 + ‖u‖ + ‖v‖) ^ p' * ‖u - v‖ :=
      mul_le_mul_of_nonneg_right (mul_le_mul hL (pow_le_pow_right₀ hb hp) (by positivity)
        ((abs_nonneg L).trans hL)) (norm_nonneg _)

/-- The one-class spec of a pseudo-Lipschitz program is a `PLProgram` (common constants over the horizon). -/
theorem plProgram (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) :
    ∃ L p, PLProgram (uSpec mat tr σ φ) K L p := by
  choose L p hL using hφ
  refine ⟨∑ k ∈ range K, |σ k| * |L k|, ∑ k ∈ range K, p k,
    ⟨sum_nonneg fun k _ => by positivity, fun _ _ _ _ _ => rfl, fun k hk => ?_⟩⟩
  have hk' : k ∈ range K := mem_range.2 hk
  have h : Limits.PseudoLipschitz (fun u => σ k * φ k u) (|σ k| * |L k|) (p k) := fun u v => by
    rw [← mul_sub, abs_mul, mul_assoc, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by simpa only [mul_assoc] using (hL k).abs_const u v) (abs_nonneg _)
  exact pl_mono h ((abs_of_nonneg (by positivity)).le.trans
    (single_le_sum (f := fun k => |σ k| * |L k|) (fun _ _ => by positivity) hk'))
    (single_le_sum (f := p) (fun _ _ => Nat.zero_le _) hk')

variable {mat tr σ φ K}

/-- **L^r convergence** of the test average to E ψ(Z), with the convergence in probability. -/
theorem master_lr (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    CvP (fun n => matsLaw M n) (avgT mat tr σ φ K ψ) (limT mat tr σ φ K ψ) ∧
      ∀ r : ℕ, 1 ≤ r →
        (∀ᶠ n in atTop, Integrable (fun Ws => |avgT mat tr σ φ K ψ n Ws - limT mat tr σ φ K ψ| ^ r) (matsLaw M n)) ∧
        Tendsto (fun n => ∫ Ws, |avgT mat tr σ φ K ψ n Ws - limT mat tr σ φ K ψ| ^ r ∂matsLaw M n) atTop (𝓝 0) := by
  obtain ⟨L, p, P⟩ := plProgram mat tr σ φ K hφ
  have hn : ∀ c : Unit, Tendsto (fun m : ℕ => (((fun m (_ : Unit) => m) m c : ℕ) : ℝ) / m) atTop
      (𝓝 ((fun _ => (1 : ℝ)) c)) :=
    fun _ => tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (by exact_mod_cast hm)).symm)
  obtain ⟨hcv, -, hr⟩ := netsor_master_vardim_real_pl (uSpec mat tr σ φ) P () ψ hψ (fun _ => 1)
    (fun _ => one_pos) (fun m _ => m) hn
  set c := (uSpec mat tr σ φ).realLimit (fun _ => 1) () ψ
  have hav : ∀ n W, empiricalAverage (uSpec mat tr σ φ) (wd n) (execute (uSpec mat tr σ φ) (wd n) W K) () ψ =
      avgT mat tr σ φ K ψ n (toIdx mat tr σ φ n W) := fun n W => empiricalAverage_eq mat tr σ φ n K W ψ
  have hcv' : CvP (fun n => matsLaw M n) (avgT mat tr σ φ K ψ) c := fun ε hε => by
    refine (hcv ε hε).congr fun n => ?_
    simp only [hav]
    exact (toIdx_measurePreserving mat tr σ φ n).measure_preimage_emb (toIdx_measurableEmbedding mat tr σ φ n)
      {Ws | ε ≤ |avgT mat tr σ φ K ψ n Ws - c|}
  have hlim : c = limT mat tr σ φ K ψ := NormNet.cvp_unique hcv' fun ε hε =>
    netsorGen_master_free mat tr σ φ hφ K ψ Lψ pψ hψ ε hε
  rw [hlim] at hcv' hr
  refine ⟨hcv', fun r hr1 => ⟨(hr r hr1).1.mono fun n h => ?_, (hr r hr1).2.congr fun n => ?_⟩⟩
  · simp only [hav] at h
    exact ((toIdx_measurePreserving mat tr σ φ n).integrable_comp_emb (toIdx_measurableEmbedding mat tr σ φ n)
      (g := fun Ws => |avgT mat tr σ φ K ψ n Ws - limT mat tr σ φ K ψ| ^ r)).1 h
  · simp only [hav]
    exact (toIdx_measurePreserving mat tr σ φ n).integral_comp (toIdx_measurableEmbedding mat tr σ φ n)
      (fun Ws => |avgT mat tr σ φ K ψ n Ws - limT mat tr σ φ K ψ| ^ r)

lemma measurable_phi (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (k : ℕ) :
    Measurable (φ k) := by
  obtain ⟨L, p, h⟩ := hφ k
  exact h.continuous.measurable

lemma pl_abs {ψ : (Fin K → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    Limits.PseudoLipschitz (fun u => |ψ u|) Lψ pψ := fun u v => (abs_abs_sub_abs_le _ _).trans (hψ u v)

/-- The law of the rows is invariant under coordinate permutations, as integrals. -/
lemma integral_perm (hφm : ∀ k, Measurable (φ k)) {n : ℕ} {F : (Fin n → Fin K → ℝ) → ℝ} (hF : Measurable F)
    (π : Equiv.Perm (Fin n)) :
    ∫ Ws, F (fun i => gvarsT mat tr σ φ n K Ws (π i)) ∂matsLaw M n =
      ∫ Ws, F (gvarsT mat tr σ φ n K Ws) ∂matsLaw M n := by
  have hm := measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K
  have hp : Measurable (fun Ws i => gvarsT mat tr σ φ n K Ws (π i)) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp hm
  rw [← integral_map hp.aemeasurable hF.aestronglyMeasurable, rows_exchangeable mat tr σ φ hφm π K,
    integral_map hm.aemeasurable hF.aestronglyMeasurable]

/-- Eventually every row's test value is integrable. -/
lemma integrable_row (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∀ᶠ n in atTop, ∀ β : Fin n, Integrable (fun Ws => ψ (gvarsT mat tr σ φ n K Ws β)) (matsLaw M n) := by
  have hφm := measurable_phi hφ
  have hm := fun n => measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K
  set c := limT mat tr σ φ K fun u => |ψ u|
  refine ((master_lr (mat := mat) (tr := tr) (σ := σ) hφ (pl_abs hψ)).2 1 le_rfl).1.mono fun n hn β => ?_
  simp only [pow_one] at hn
  refine Integrable.mono' (((hn.add (integrable_const |c|)).const_mul n))
    ((hψ.continuous.measurable.comp ((measurable_pi_apply β).comp (hm n))).aestronglyMeasurable)
    (Eventually.of_forall fun Ws => ?_)
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos β).ne'
  have hs : |ψ (gvarsT mat tr σ φ n K Ws β)| ≤ n * avgT mat tr σ φ K (fun u => |ψ u|) n Ws := by
    rw [avgT, mul_div_cancel₀ _ hn0]
    exact single_le_sum (f := fun i => |ψ (gvarsT mat tr σ φ n K Ws i)|) (fun _ _ => abs_nonneg _) (mem_univ β)
  rw [Real.norm_eq_abs]
  refine hs.trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg n))
  show _ ≤ |avgT mat tr σ φ K (fun u => |ψ u|) n Ws - c| + |c|
  have := abs_sub_abs_le_abs_sub (avgT mat tr σ φ K (fun u => |ψ u|) n Ws) c
  linarith [le_abs_self (avgT mat tr σ φ K (fun u => |ψ u|) n Ws), abs_nonneg c]

/-- **E ψ(row_β) → E ψ(Z)**, uniformly in the row. -/
theorem row_mean (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∀ β : Fin n, Integrable (fun Ws => ψ (gvarsT mat tr σ φ n K Ws β)) (matsLaw M n) ∧
      |∫ Ws, ψ (gvarsT mat tr σ φ n K Ws β) ∂matsLaw M n - limT mat tr σ φ K ψ| < ε := by
  have hφm := measurable_phi hφ
  have h1 := (master_lr (mat := mat) (tr := tr) (σ := σ) hφ hψ).2 1 le_rfl
  simp only [pow_one] at h1
  filter_upwards [(tendsto_order.1 h1.2).2 ε hε, integrable_row hφ hψ] with n hn hint β
  refine ⟨hint β, ?_⟩
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos β).ne'
  have hav : Integrable (avgT mat tr σ φ K ψ n) (matsLaw M n) :=
    (integrable_finsetSum _ fun α _ => hint α).div_const _
  have hrow : ∀ α, ∫ Ws, ψ (gvarsT mat tr σ φ n K Ws α) ∂matsLaw M n =
      ∫ Ws, ψ (gvarsT mat tr σ φ n K Ws β) ∂matsLaw M n := fun α => by
    simpa using integral_perm (mat := mat) (tr := tr) (σ := σ) hφm (F := fun G => ψ (G β))
      (hψ.continuous.measurable.comp (measurable_pi_apply β)) (Equiv.swap α β)
  have hmean : ∫ Ws, avgT mat tr σ φ K ψ n Ws ∂matsLaw M n = ∫ Ws, ψ (gvarsT mat tr σ φ n K Ws β) ∂matsLaw M n := by
    simp only [avgT]
    rw [integral_div, integral_finsetSum _ fun α _ => hint α,
      sum_congr rfl fun α _ => hrow α, sum_const, card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_div_cancel_left₀ _ hn0]
  have hsub : ∫ Ws, (avgT mat tr σ φ K ψ n Ws - limT mat tr σ φ K ψ) ∂matsLaw M n =
      ∫ Ws, avgT mat tr σ φ K ψ n Ws ∂matsLaw M n - limT mat tr σ φ K ψ := by
    rw [integral_sub hav (integrable_const _)]
    simp
  rw [← hmean, ← hsub]
  exact (abs_integral_le_integral_abs).trans_lt hn

end TensorEngine.ProgramsModes
