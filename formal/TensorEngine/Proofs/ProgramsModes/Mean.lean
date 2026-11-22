/- Mean estimates and TP3's PL modes for the executed rows of square moment-free NETSOR⊤. -/
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.ProgramsModes.Bridge
import TensorEngine.Proofs.ProgramsModes.ClassRows

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open VardimReal Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- The one-class spec of a pseudo-Lipschitz program is a `PLProgram` (common constants over the horizon). -/
theorem plProgram (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) :
    ∃ L p, PLProgram (uSpec mat tr σ φ) K L p := by
  choose L p hL using hφ
  refine ⟨∑ k ∈ range K, |σ k| * |L k|, ∑ k ∈ range K, p k,
    ⟨sum_nonneg fun k _ => by positivity, fun _ _ _ _ _ => rfl, fun k hk => ?_⟩⟩
  have hk' : k ∈ range K := mem_range.2 hk
  exact ((hL k).const_mul (σ k)).mono ((abs_of_nonneg (by positivity)).le.trans
    (single_le_sum (f := fun k => |σ k| * |L k|) (fun _ _ => by positivity) hk'))
    (single_le_sum (f := p) (fun _ _ => Nat.zero_le _) hk')

variable {mat tr σ φ K}

/-- **L^r convergence** of the test average to E ψ(Z), with the convergence in probability. -/
theorem master_lr (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ}
    {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    let D := momentFreeRowModel mat tr σ φ K
    CvP D.law (D.average ψ) (D.expectation ψ) ∧
      ∀ r : ℕ, 1 ≤ r → MeanPower D.law (D.average ψ) (D.expectation ψ) r := by
  let D := momentFreeRowModel mat tr σ φ K
  obtain ⟨L, p, P⟩ := plProgram mat tr σ φ K hφ
  have hn : ∀ c : Unit, Tendsto (fun m : ℕ => (((fun m (_ : Unit) => m) m c : ℕ) : ℝ) / m) atTop
      (𝓝 ((fun _ => (1 : ℝ)) c)) :=
    fun _ => tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (by exact_mod_cast hm)).symm)
  obtain ⟨hcv, -, hr⟩ := netsor_master_vardim_real_pl (uSpec mat tr σ φ) P () ψ hψ (fun _ => 1)
    (fun _ => one_pos) (fun m _ => m) hn
  set c := (uSpec mat tr σ φ).realLimit (fun _ => 1) () ψ
  have hav : ∀ n W, empiricalAverage (uSpec mat tr σ φ) (wd n) (execute (uSpec mat tr σ φ) (wd n) W K) () ψ =
      D.average ψ n (toIdx (uSpec mat tr σ φ) n W) := fun n W => empiricalAverage_eq mat tr σ φ n K W ψ
  have hcv' : CvP (fun n => matsLaw M n) (D.average ψ) c := fun ε hε => by
    refine (hcv ε hε).congr fun n => ?_
    simp only [hav]
    exact (toIdx_measurePreserving (uSpec mat tr σ φ) n).measure_preimage_emb (toIdx_measurableEmbedding (uSpec mat tr σ φ) n)
      {Ws | ε ≤ |D.average ψ n Ws - c|}
  have hlim : c = D.expectation ψ := CvP.unique hcv' fun ε hε =>
    netsorGen_master_free mat tr σ φ hφ K ψ Lψ pψ hψ ε hε
  rw [hlim] at hcv' hr
  refine ⟨hcv', fun r hr1 => ⟨(hr r hr1).1.mono fun n h => ?_, (hr r hr1).2.congr fun n => ?_⟩⟩
  · simp only [hav] at h
    exact ((toIdx_measurePreserving (uSpec mat tr σ φ) n).integrable_comp_emb (toIdx_measurableEmbedding (uSpec mat tr σ φ) n)
      (g := fun Ws => |D.average ψ n Ws - D.expectation ψ| ^ r)).1 h
  · simp only [hav]
    exact (toIdx_measurePreserving (uSpec mat tr σ φ) n).integral_comp (toIdx_measurableEmbedding (uSpec mat tr σ φ) n)
      (fun Ws => |D.average ψ n Ws - D.expectation ψ| ^ r)

lemma measurable_phi (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (k : ℕ) :
    Measurable (φ k) := by
  obtain ⟨L, p, h⟩ := hφ k
  exact h.continuous.measurable

/-- The one-class seed equivalence transfers integrability at every width. -/
lemma integrable_row (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) :
    (momentFreeRowModel mat tr σ φ K).IntegrableRows := by
  intro f L p hf n i
  let S := uSpec mat tr σ φ
  obtain ⟨Lφ, pφ, Q⟩ := plProgram mat tr σ φ K hφ
  have hi := historyRows_integrable (ρ := fun _ => 1) (n := wd) Q () f L p hf n i
  change Integrable (fun W => f (history S () (execute S (wd n) W K) i)) (law S (wd n)) at hi
  apply ((toIdx_measurePreserving S n).integrable_comp_emb (toIdx_measurableEmbedding S n)
    (g := fun Ws => f (gvarsT mat tr σ φ n K Ws i))).mp
  simpa only [S, history_execute, Function.comp_def] using hi

/-- TP3's square PL row modes, strengthening [X:24] to a sub-σ-algebra at each width. -/
theorem netsor_general_modes.{u} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p)
    (K : ℕ) : RowModel.Modes.{u} (momentFreeRowModel mat tr σ φ K) := by
  let D := momentFreeRowModel mat tr σ φ K
  have hrow (n : ℕ) : Measurable (gvarsT mat tr σ φ n K) :=
    measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) (measurable_phi hφ) (n := n) K
  refine D.modes_of_estimates tendsto_id ?_ (integrable_row (mat := mat) (tr := tr) (σ := σ) hφ) ?_ ?_
  · refine ⟨hrow, (continuous_zG mat tr σ φ hφ (thetaStarG mat tr σ φ K K)).measurable, ?_, ?_⟩
    · intro f L p hf
      obtain ⟨_, _, hz⟩ := (locPL_comp_zG mat tr σ φ hφ (thetaStarG mat tr σ φ K K) hf).pl_at
      exact integrable_stdPi_of_growth hz.continuous.aestronglyMeasurable hz.growth
    · intro n
      -- Expose the executed row law so the permutation is indexed by Fin n.
      change Blocks.Exchangeable ((matsLaw M n).map (gvarsT mat tr σ φ n K))
      intro π
      let perm (x : Fin n → Fin K → ℝ) (i : Fin n) := x (π i)
      have hπ : Measurable perm :=
        measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
      -- Compose the two pushforwards to apply the permutation law on matrix seeds.
      calc
        ((matsLaw M n).map (gvarsT mat tr σ φ n K)).map perm
            = (matsLaw M n).map (perm ∘ gvarsT mat tr σ φ n K) :=
          Measure.map_map (μ := matsLaw M n) hπ (hrow n)
        _ = (matsLaw M n).map (gvarsT mat tr σ φ n K) :=
          rows_exchangeable mat tr σ φ (measurable_phi hφ) π K
  · intro f L p hf
    exact (master_lr (mat := mat) (tr := tr) (σ := σ) hφ hf).2
  · intro f L p hf
    exact (ProgramsAS.netsor_general_master_as.{u} mat tr σ φ hφ K f L p hf).1

end TensorEngine.ProgramsModes
