import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.GaussianMatrix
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
  obtain ⟨Lf, pf, hpl⟩ := hf
  -- Feed the original registers and the decoded row to the joint test.
  have h := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ (w : Fin (T + T) → ℝ) => Fin.append (fun i : Fin T => w (Fin.castAdd T i))
      (E.decode c (fun j : Fin T => w (Fin.natAdd T j))) r) fun r => by
    induction r using Fin.addCases with
    | left i =>
      simp only [Fin.append_left]
      exact GenX.plx_coord _
    | right i =>
      simp only [Fin.append_right, ClassSeeds.decode]
      by_cases hi : i.val < D
      · simp only [dif_pos hi]
        -- A seed in this class is an affine sum of raw row coordinates.
        by_cases hc : (E.slot.symm ⟨i, hi⟩).1 = c
        · simp only [if_pos hc]
          let s := E.slot.symm ⟨i, hi⟩
          exact (GenX.plx_const (E.mean s.1 s.2)).add (LocPL.finset_sum _ fun j _ =>
            (GenX.plx_const (CFC.sqrt (E.cov s.1) s.2 j)).mul (GenX.plx_eg_right (E.slot ⟨s.1, j⟩)))
        · simp only [if_neg hc]
          exact GenX.plx_const 0
      · simp only [dif_neg hi]
        exact GenX.plx_coord _
  simpa only [JointRowPL, Fin.append_left, Fin.append_right] using GenX.Plx.pl h

/-- A PL test on an affine projection of the actual G-vars has the corresponding Gaussian target. -/
theorem affine_class_test {d : ℕ} (μ : Fin T → ℝ) (K : Matrix (Fin T) (Fin T) ℝ) (hK : K.PosSemidef)
    (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
    {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) :
    JointRowPL (fun _ u => f (v + B *ᵥ u)) ∧
    (∫ u, f (v + B *ᵥ u) ∂(IV.ivRow μ K)) = ∫ z, f z ∂(IV.ivRow (v + B *ᵥ μ) (B * K * Bᵀ)) := by
  constructor
  · -- Each affine coordinate reads only the row half of the joint argument.
    have hcoord (i : Fin d) : GenX.Plx (fun w : Fin (T + T) → ℝ =>
        (v + B *ᵥ (fun j => w (Fin.natAdd T j))) i) := by
      change GenX.Plx (fun w : Fin (T + T) → ℝ => v i + ∑ j, B i j * w (Fin.natAdd T j))
      exact (GenX.plx_const (v i)).add (LocPL.finset_sum _ fun j _ =>
        (GenX.plx_const (B i j)).mul (GenX.plx_coord (Fin.natAdd T j)))
    exact GenX.Plx.pl (LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0)
      (F := fun i _ (w : Fin (T + T) → ℝ) => (v + B *ᵥ (fun j => w (Fin.natAdd T j))) i) hcoord)
  · let A := B * CFC.sqrt K
    let Q := B * K * Bᵀ
    -- The projected noise has Gram matrix Q for every rank of B and K.
    have hgram : A * Aᵀ = Q := by
      dsimp only [A, Q]
      rw [Matrix.transpose_mul, ← Matrix.mul_assoc, Matrix.mul_assoc B (CFC.sqrt K) _,
        CLT.sqrt_mul_transpose hK]
    have hQ : Q.PosSemidef := hgram ▸ Blocks.posSemidef_mul_transpose A
    have hmap : (stdPi T).map (fun z => A *ᵥ z) = (stdPi d).map (fun z => CFC.sqrt Q *ᵥ z) :=
      Blocks.map_rows_eq A (CFC.sqrt Q) (hgram.trans (CLT.sqrt_mul_transpose hQ).symm)
    -- Integrate the same translated test against the two equal centered laws.
    let g : (Fin d → ℝ) → ℝ := fun z => f ((v + B *ᵥ μ) + z)
    have hg : Measurable g := hf.continuous.measurable.comp (measurable_const.add measurable_id)
    have htest : (∫ x, g (A *ᵥ x) ∂(stdPi T)) = ∫ x, g (CFC.sqrt Q *ᵥ x) ∂(stdPi d) := by
      rw [← integral_map (Blocks.measurable_mulVec A).aemeasurable hg.aestronglyMeasurable,
        hmap, integral_map (Blocks.measurable_mulVec (CFC.sqrt Q)).aemeasurable hg.aestronglyMeasurable]
    have hproj : Measurable (fun u => f (v + B *ᵥ u)) :=
      hf.continuous.measurable.comp (measurable_const.add (Blocks.measurable_mulVec B))
    rw [IV.ivRow_eq μ K, IV.ivRow_eq (v + B *ᵥ μ) Q,
      integral_map (IV.measurable_mulVec_add μ (CFC.sqrt K)).aemeasurable hproj.aestronglyMeasurable,
      integral_map (IV.measurable_mulVec_add (v + B *ᵥ μ) (CFC.sqrt Q)).aemeasurable
        hf.continuous.measurable.aestronglyMeasurable]
    simpa only [g, A, Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc] using htest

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
