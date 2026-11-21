import TensorEngine.Proofs.Programs.BPLikePlus.ClassCovariance
import TensorEngine.Proofs.Programs.BPLikePlus.Widths
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory ProbabilityTheory Filter Topology
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Probability and positive integral mean-power convergence on width-dependent sample spaces. -/
def CvPAndLr {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] (P : ∀ m, Measure (Ω m))
    (A : ∀ m, Ω m → ℝ) (a : ℝ) : Prop :=
  CvP P A a ∧ ∀ r : ℕ, 1 ≤ r →
    (∀ᶠ m in atTop, Integrable (fun x => |A m x - a| ^ r) (P m)) ∧
    Tendsto (fun m => ∫ x, |A m x - a| ^ r ∂P m) atTop (𝓝 0)

/-- PL on the concatenation of the computed registers and one CDC row. -/
def JointRowPL {T : ℕ} (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : Prop :=
  ∃ L p, Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
    f (fun i => w (Fin.castAdd T i)) (fun j => w (Fin.natAdd T j))) L p

theorem JointRowPL.continuous {T : ℕ} {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) :
    Continuous (fun w : (Fin T → ℝ) × (Fin T → ℝ) => f w.1 w.2) := by
  obtain ⟨L, p, hp⟩ := hf
  exact (hp.continuous.comp (Fin.continuous_append T T)).congr fun w => by
    simp only [Function.comp_apply, Fin.append_left, Fin.append_right]

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) (ρ : C → ℝ)
  {L : ℝ} {p : ℕ}

/-- Uniform moments on balanced profiles upgrade the joint register-and-row test to every integral Lʳ. -/
theorem feedback_average_lr [Fintype C] (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) {a : ℝ}
    (hc : CvP (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f) a) :
    CvPAndLr (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f) a := by
  sorry

/-- Passing to the joint Gaussian sample preserves bad-event probabilities and all error moments. -/
theorem ClassSeeds.transfer_limit [Fintype C] (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (A : ∀ N, E.Sample N → ℝ) (hm : ∀ N, Measurable (A N)) (a : ℝ)
    (hs : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      CvPAndLr (fun m => law S (u m)) (fun m W => A (u m) (E.sample (u m) W)) a) :
    CvPAndLr (fun m => E.sampleLaw (n m)) (fun m => A (n m)) a := by
  have hpos (u : ℕ → C → ℕ) (hu : ∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) :
      ∀ᶠ m in atTop, ∀ c, 0 < u m c := by
    obtain ⟨R, hR⟩ := eventually_balanced hρ hu
    exact hR.mono fun m ⟨_, hB⟩ => hB.pos
  have hpow (N : C → ℕ) (r : ℕ) : Measurable (fun x => |A N x - a| ^ r) :=
    ((hm N).sub_const a).abs.pow_const r
  refine ⟨cvp_along_relative_widths hρ hw hn E.sampleLaw A a ?_, fun r hr => ⟨?_, ?_⟩⟩
  · intro u hu ε hε
    apply ((hs u hu).1 ε hε).congr'
    filter_upwards [hpos u hu] with m hN
    exact (gaussian_class_inputs E (u m) hN).hasLaw.measure_eq
      (measurableSet_le measurable_const ((hm (u m)).sub_const a).abs)
  · apply eventually_along_relative_widths hρ hw hn (fun N => Integrable (fun x => |A N x - a| ^ r) (E.sampleLaw N))
    intro u hu
    filter_upwards [hpos u hu, ((hs u hu).2 r hr).1] with m hN hI
    exact ((gaussian_class_inputs E (u m) hN).integrable_comp (hpow (u m) r).aestronglyMeasurable).mp hI
  · apply tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => ∫ x, |A N x - a| ^ r ∂(E.sampleLaw N))
    intro u hu
    apply (((hs u hu).2 r hr).2).congr'
    filter_upwards [hpos u hu] with m hN
    exact (gaussian_class_inputs E (u m) hN).hasLaw.integral_comp (hpow (u m) r).aestronglyMeasurable

/-- A joint test stays PL when its row argument is decoded. -/
theorem ClassSeeds.decode_test (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
    JointRowPL (fun m u => f m (E.decode c u)) := by
  sorry

/-- A PL test on an affine projection of the actual G-vars has the corresponding Gaussian target. -/
theorem affine_class_test {d : ℕ} (μ : Fin T → ℝ) (K : Matrix (Fin T) (Fin T) ℝ) (hK : K.PosSemidef)
    (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
    {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) :
    JointRowPL (fun _ u => f (v + B *ᵥ u)) ∧
    (∫ u, f (v + B *ᵥ u) ∂(IV.ivRow μ K)) = ∫ z, f z ∂(IV.ivRow (v + B *ᵥ μ) (B * K * Bᵀ)) := by
  sorry

namespace ClassSeeds

/-- Read register b as a test at the full horizon, including b = T. -/
def momentTest (b : ℕ) (hb : b ≤ T) (m u : Fin T → ℝ) : ℝ :=
  E.body.ψ b (fun i => m (Fin.castLE hb i)) (fun i => u (Fin.castLE hb i))

theorem momentTest_spec (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (b : ℕ) (hb : b ≤ T) :
    JointRowPL (E.momentTest b hb) ∧
    (∀ N q, E.average N q (S.momentClass b) (E.momentTest b hb) = E.moment N q b) ∧
    ∀ m u, E.momentTest b hb m (E.decode (S.momentClass b) u) =
      E.encoded.ψ b (fun i => m (Fin.castLE hb i)) (fun i => u (Fin.castLE hb i)) := by
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨Lb, pb, hpl⟩ := FeedbackPLProgram.momentPL_le E.body P hT hb
    let idx : Fin (b + b) → Fin (T + T) := Fin.append (fun i : Fin b => Fin.castAdd T (Fin.castLE hb i))
      (fun i : Fin b => Fin.natAdd T (Fin.castLE hb i))
    have h := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
      (F := fun i _ (w : Fin (T + T) → ℝ) => w (idx i)) (fun i => GenX.plx_coord (idx i))
    simpa only [JointRowPL, momentTest, idx, Fin.append_left, Fin.append_right] using GenX.Plx.pl h
  · intro N q
    -- Each earlier register reads only the prefix ending at its own index.
    have hm : (fun i : Fin b => moments E.body N (E.run N q b) i.val) =
        (fun i : Fin b => E.moment N q i.val) := by
      funext i
      exact moments_congr E.body N (E.run N q b) (E.run N q i.val) i.val i.isLt.le le_rfl
        (fun j => E.run_cast N q i.isLt.le j)
    conv_rhs => rw [moment, moments, dite_eq_left le_rfl]
    unfold average empiricalAverage momentTest
    apply congrArg (fun x : ℝ => x / N (S.momentClass b))
    apply Finset.sum_congr rfl
    intro j _
    change E.body.ψ b (fun i : Fin b => E.moment N q i) _ = E.body.ψ b _ _
    rw [hm]
    apply congrArg (E.body.ψ b (fun i => E.moment N q i))
    funext i
    change (if S.outputClass i = S.momentClass b then E.run N q T (Fin.castLE hb i) j else 0) =
      (if S.outputClass i = S.momentClass b then E.run N q b i j else 0)
    rw [E.run_cast N q hb i]
  · intro m u
    by_cases h : b < D
    · simp [momentTest, body, encoded, h]
    · have hD : D ≤ b := Nat.le_of_not_gt h
      have hs (s : Fin D) : eg (fun i => u (Fin.castLE hb i)) s = eg u s := by
        simp [eg, s.isLt.trans_le hD, (s.isLt.trans_le hD).trans_le hb]
      simp only [momentTest, body, encoded, if_neg h]
      apply congrArg (S.ψ b (fun i => m (Fin.castLE hb i)))
      funext i
      simp only [decode, Fin.val_castLE, hs]

end ClassSeeds
end TensorEngine.VardimReal
