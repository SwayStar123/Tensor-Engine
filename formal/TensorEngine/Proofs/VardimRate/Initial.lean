import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Proofs.VardimRate.Summability

open MeasureTheory Filter
open scoped Matrix ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Gaussian input coordinates grouped by dimension class, with a possibly singular factor per class. -/
structure GaussianInputs (C : Type) where
  d : ℕ
  cls : Fin d → C
  mean : Fin d → ℝ
  loading : Matrix (Fin d) (Fin d) ℝ

namespace GaussianInputs

variable {C : Type} [DecidableEq C] (I : GaussianInputs C)

def classMean (c : C) (j : Fin I.d) : ℝ := if I.cls j = c then I.mean j else 0

def classLoading (c : C) : Matrix (Fin I.d) (Fin I.d) ℝ := Matrix.of fun j b =>
  if I.cls j = c ∧ I.cls b = c then I.loading j b else 0

abbrev Rows (n : C → ℕ) := (c : C) → Fin (n c) → Fin I.d → ℝ

/-- Apply the class-specific affine map to the initial slots and copy the supplied history suffix. -/
def decode (c : C) {a : ℕ} (u : Fin a → ℝ) (k : ℕ) : Fin (I.d + k) → ℝ :=
  IV.encRow (I.classMean c) (I.classLoading c) u k

variable (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)

/-- Prepend one fresh square matrix on the constant input one for each Gaussian seed. -/
def encoded : Spec C where
  M := S.M + I.d
  source := Fin.addCases S.source I.cls
  target := Fin.addCases S.target I.cls
  mat := IV.encMat S.mat I.d
  tr := IV.encTr S.tr I.d
  σ := IV.encSig S.σ I.d
  φ a _ u := if I.d ≤ a then φ (a - I.d) (I.decode (S.inputClass (a - I.d)) u (a - I.d)) else 1
  ψ := fun _ _ _ => 0
  momentClass := fun a => if h : a < I.d then I.cls ⟨a, h⟩ else S.momentClass (a - I.d)

abbrev SeedVectors (n : C → ℕ) := (j : Fin I.d) → Fin (n (I.cls j)) → ℝ

/-- Read the fresh matrix-on-ones outputs and the original matrix blocks jointly. -/
def seedSplit (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ) : I.SeedVectors n × (WIdx S n → ℝ) :=
  (fun j i => execute (I.encoded S φ) n W I.d j i,
   fun a => W ⟨Fin.castAdd I.d a.1,
     Fin.cast (by simp only [encoded, Fin.addCases_left]) a.2.1,
     Fin.cast (by simp only [encoded, Fin.addCases_left]) a.2.2⟩)

def split (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ) : I.Rows n × (WIdx S n → ℝ) :=
  let q := I.seedSplit S φ n W
  (fun c i j => I.decode c (fun l : Fin I.d => eg (q.1 l) i) 0 (Fin.castAdd 0 j), q.2)

variable [Fintype C]

/-- The native product law on initial rows and rectangular program matrices. -/
def inputLaw (n : C → ℕ) : Measure (I.Rows n × (WIdx S n → ℝ)) :=
  (Measure.pi fun c : C => Measure.pi fun _ : Fin (n c) =>
    (stdPi I.d).map (fun ξ => I.classMean c + I.classLoading c *ᵥ ξ)).prod (law S n)

/-- R2 uses independent unit Gaussian seed vectors even at width one. -/
theorem seedSplit_law (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law (I.encoded S φ) n).map (I.seedSplit S φ n) =
      (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))).prod (law S n) := by
  sorry

private theorem iid_piCurry {ι : Type} [Fintype ι] (κ : ι → Type) [∀ a, Fintype (κ a)]
    {E : Type} [MeasurableSpace E] (μ : Measure E) [IsProbabilityMeasure μ] :
    MeasurePreserving (fun (x : Sigma κ → E) a (b : κ a) => x ⟨a, b⟩)
      (Measure.pi fun _ : Sigma κ => μ) (Measure.pi fun a => Measure.pi fun _ : κ a => μ) := by
  refine ⟨(MeasurableEquiv.piCurry (fun (a : ι) (_ : κ a) => E)).measurable, ?_⟩
  simpa only [Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_piCurry (fun (a : ι) (_ : κ a) => μ)

private theorem seedRows_preserving (n : C → ℕ) :
    MeasurePreserving (fun (q : I.SeedVectors n) c (i : Fin (n c)) =>
      I.classMean c + I.classLoading c *ᵥ fun l => eg (q l) i)
      (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j)))
      (Measure.pi fun c : C => Measure.pi fun _ : Fin (n c) =>
        (stdPi I.d).map (fun ξ => I.classMean c + I.classLoading c *ᵥ ξ)) := by
  let R := (c : C) × Fin (n c)
  let A := (_ : R) × Fin I.d
  let B := (j : Fin I.d) × Fin (n (I.cls j))
  let active (b : B) : A := ⟨⟨I.cls b.1, b.2⟩, b.1⟩
  -- The seed slot and its row number recover the selected coordinate.
  have hinj : Function.Injective active := by
    rintro ⟨j, i⟩ ⟨k, t⟩ h
    have hj : j = k := congrArg (fun a : A => a.2) h
    subst k
    have hi : i.val = t.val := congrArg (fun a : A => a.1.2.val) h
    exact congrArg (Sigma.mk j) (Fin.ext hi)
  let pick (x : A → ℝ) (j : Fin I.d) (i : Fin (n (I.cls j))) := x (active ⟨j, i⟩)
  have hproj : MeasurePreserving (fun (x : A → ℝ) b => x (active b)) (stdG A) (stdG B) :=
    ⟨measurable_pi_iff.2 fun b => measurable_pi_apply (active b), stdG_map_comp hinj⟩
  have hpick : MeasurePreserving pick (stdG A) (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))) :=
    (iid_piCurry (fun j : Fin I.d => Fin (n (I.cls j))) (ProbabilityTheory.gaussianReal 0 1)).comp hproj
  -- Group the same full table first into row vectors, then by dimension class.
  let rows (x : A → ℝ) : I.Rows n := fun c i j => x ⟨⟨c, i⟩, j⟩
  let ν := Measure.pi fun c : C => Measure.pi fun _ : Fin (n c) => stdPi I.d
  have hrows : MeasurePreserving rows (stdG A) ν :=
    (iid_piCurry (fun c => Fin (n c)) (stdPi I.d)).comp
      (iid_piCurry (fun _ : R => Fin I.d) (ProbabilityTheory.gaussianReal 0 1))
  let aff (c : C) (u : Fin I.d → ℝ) := I.classMean c + I.classLoading c *ᵥ u
  have haff (c : C) : MeasurePreserving (aff c) (stdPi I.d) ((stdPi I.d).map (aff c)) :=
    (IV.measurable_mulVec_add (I.classMean c) (I.classLoading c)).measurePreserving (stdPi I.d)
  let F (x : I.Rows n) : I.Rows n := fun c i => aff c (x c i)
  have hF : MeasurePreserving F ν (Measure.pi fun c : C =>
      Measure.pi fun _ : Fin (n c) => (stdPi I.d).map (aff c)) :=
    measurePreserving_pi _ _ fun c : C => measurePreserving_pi _ _ fun _ : Fin (n c) => haff c
  let D (q : I.SeedVectors n) : I.Rows n := fun c i => aff c (fun l => eg (q l) i)
  have hread (c : C) (i : Fin (n c)) (l : Fin I.d) :
      Measurable (fun q : I.SeedVectors n => eg (q l) i) := by
    by_cases h : i.val < n (I.cls l)
    · simp only [eg, dif_pos h]
      exact (measurable_pi_apply (⟨i.val, h⟩ : Fin (n (I.cls l)))).comp (measurable_pi_apply l)
    · simp only [eg, dif_neg h]
      exact measurable_const
  have hD : Measurable D :=
    measurable_pi_iff.2 fun c => measurable_pi_iff.2 fun i =>
      (haff c).measurable.comp (measurable_pi_iff.2 (hread c i))
  -- An active column reads the same entry on both sides. Every other column has zero loading.
  have he : D ∘ pick = F ∘ rows := by
    funext x c i j
    change I.classMean c j + ∑ l, I.classLoading c j l * eg (pick x l) i =
      I.classMean c j + ∑ l, I.classLoading c j l * rows x c i l
    apply congrArg (I.classMean c j + ·)
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hl : I.cls l = c
    · subst c
      exact congrArg (I.classLoading (I.cls l) j l * ·) (eg_of_lt (pick x l) i)
    · simp only [classLoading, Matrix.of_apply, hl, and_false, if_false, zero_mul]
  refine ⟨hD, ?_⟩
  change (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))).map D = _
  rw [← hpick.map_eq, Measure.map_map hD hpick.measurable, he]
  exact (hF.comp hrows).map_eq

/-- R2, the VarDim analogue of the joint finite-width law in netsor_initial_vectors. -/
theorem split_law (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law (I.encoded S φ) n).map (I.split S φ n) = I.inputLaw S n := by
  -- Only the constant prefix gates enter the seed projection, even for an arbitrary suffix.
  have hc (k : ℕ) (hk : k < I.d) :
      Continuous (fun u : Fin k → ℝ => (I.encoded S φ).σ k * (I.encoded S φ).φ k 0 u) := by
    simp only [encoded, if_neg (not_le.mpr hk)]
    exact continuous_const
  have hm : Measurable (I.seedSplit S φ n) := by
    unfold seedSplit
    refine Measurable.prodMk ?_ (measurable_pi_iff.2 fun _ => measurable_pi_apply _)
    exact measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun i =>
      (continuous_execute (I.encoded S φ) n (fun _ _ _ _ _ => rfl) hc I.d le_rfl j i).measurable
  have hs : MeasurePreserving (I.seedSplit S φ n) (law (I.encoded S φ) n)
      ((Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))).prod (law S n)) :=
    ⟨hm, I.seedSplit_law S φ n hn⟩
  -- At horizon zero the decoder consists exactly of its affine input coordinates.
  have hzero (c : C) (u : Fin I.d → ℝ) (j : Fin I.d) :
      I.decode c u 0 (Fin.castAdd 0 j) = (I.classMean c + I.classLoading c *ᵥ u) j := by
    simp only [decode, IV.encRow, Fin.val_castAdd, j.isLt, ↓reduceDIte, eg_of_lt, Pi.add_apply,
      Matrix.mulVec, dotProduct]
  simp only [split, hzero]
  exact (((I.seedRows_preserving n).prod (MeasurePreserving.id (law S n))).comp hs).map_eq

/-- Forward MatMul with explicit initial rows, using the same matrix at every reuse. -/
def executeWithInputs (n : C → ℕ) (V : I.Rows n) (W : WIdx S n → ℝ) : (k : ℕ) → Fin k → ℕ → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let G := executeWithInputs n V W k
    let c := S.source (S.mat k)
    Fin.snoc G (eg (Ops.linear (factor S n (S.mat k)) (matrix S W (S.mat k)) fun i =>
      S.σ k * φ k (Fin.append (V c i) (history S c G i))))

def inputAverage (n : C → ℕ) {T : ℕ} (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ)
    (q : I.Rows n × (WIdx S n → ℝ)) : ℝ :=
  (∑ i : Fin (n c), ψ (Fin.append (q.1 c i) (history S c (I.executeWithInputs S φ n q.1 q.2 T) i))) / n c

def encodedTest {T : ℕ} (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) (u : Fin (I.d + T) → ℝ) : ℝ :=
  ψ (I.decode c u T)

/-- R2, decoding commutes with every subsequent matrix use, including class changes and reuse. -/
theorem decode_execution {T : ℕ} (hf : S.Forward T) (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ)
    (c : C) (i : Fin (n c)) :
    let q := I.split S φ n W
    let A := I.encoded S φ
    I.decode c (history A c (execute A n W (I.d + T)) i) T =
      Fin.append (q.1 c i) (history S c (I.executeWithInputs S φ n q.1 q.2 T) i) := by
  sorry

/-- The affine decoder preserves the PL gate and test assumptions on the finite tape. -/
theorem encoded_regular {T : ℕ} (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    (I.encoded S φ).Forward (I.d + T) ∧ (∃ L p, PLProgram (I.encoded S φ) (I.d + T) L p) ∧
      ∃ L p, Limits.PseudoLipschitz (I.encodedTest c ψ) L p := by
  classical
  refine ⟨?_, ?_, IV.pl_test_enc (I.classMean c) (I.classLoading c) hψ⟩
  · intro a ha
    change IV.encTr S.tr I.d a = false
    by_cases h : a < I.d
    · exact if_pos h
    · rw [IV.encTr, if_neg h]
      exact hf (a - I.d) (by omega)
  · -- Each suffix gate reads the affine decoder for its own input class.
    have hgate (a : ℕ) (ha : a < I.d + T) : ∃ L p, Limits.PseudoLipschitz
        (fun u => (I.encoded S φ).σ a * (I.encoded S φ).φ a 0 u) L p := by
      by_cases h : I.d ≤ a
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        obtain ⟨L, p, hk⟩ := hφ k (by omega)
        simp only [encoded, IV.encSig, if_neg (show ¬ I.d + k < I.d by omega),
          if_pos (Nat.le_add_right I.d k)]
        have hsub := Nat.add_sub_cancel_left (n := I.d) (m := k)
        generalize I.d + k - I.d = b at hsub ⊢
        subst b
        exact IV.pl_test_enc (I.classMean (S.inputClass k)) (I.classLoading (S.inputClass k)) hk
      · refine ⟨0, 0, ?_⟩
        intro u v
        simp only [encoded, if_neg h, sub_self, abs_zero, zero_mul, le_refl]
    -- The sum of absolute constants and maximum degree also cover an empty tape.
    choose L p hpl using fun a : Fin (I.d + T) => hgate a a.isLt
    refine ⟨∑ a, |L a|, Finset.univ.sup p, ⟨Finset.sum_nonneg (fun _ _ => abs_nonneg _),
      fun _ _ _ _ _ => rfl, ?_⟩⟩
    intro a ha
    exact (hpl ⟨a, ha⟩).mono
      (Finset.single_le_sum (f := fun b => |L b|) (fun _ _ => abs_nonneg _) (Finset.mem_univ ⟨a, ha⟩))
      (Finset.le_sup (f := p) (Finset.mem_univ ⟨a, ha⟩))

/-- Equality of the native and encoded deviation probabilities at each positive profile. -/
theorem input_deviation_eq {T : ℕ} (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : C → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} =
      law (I.encoded S φ) n {W | ε ≤ |empiricalAverage (I.encoded S φ) n
        (execute (I.encoded S φ) n W (I.d + T)) c (I.encodedTest c ψ) - a|} := by
  sorry

variable [Nonempty C] {T : ℕ} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)

include hf hφ hψ in
/-- P72 Theorem 1(2) with Gaussian initial rows and tests including the inputs (R2, TP1 [L:3771]). -/
theorem forward_rate (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} := by
  obtain ⟨hf', ⟨_, _, P⟩, _, _, hψ'⟩ := I.encoded_regular S φ hf hφ c ψ hψ
  obtain ⟨K, hK⟩ := vardim_forward_rate _ P hf' c _ hψ' ε hε s
  refine ⟨K, fun n hn => ?_⟩
  let a : ℝ := (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)
  -- Evaluate the profile predicate at n and transfer its probability to the encoded law.
  calc
    I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} =
        _ := I.input_deviation_eq S φ (T := T) hf hφ c ψ hψ n hn ε a
    _ ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := hK n hn

include hf hφ hψ in
/-- P72 Theorem 1(3) on every coupling of the native Gaussian inputs and weights (R2, TP1 [L:3811]). -/
theorem as_of_summable (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
    (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (q : ∀ m, Ω → I.Rows (n m) × (WIdx S (n m) → ℝ))
    (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, μ.map (q m) = I.inputLaw S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => I.inputAverage S φ (n m) c ψ (q m ω)) atTop
      (𝓝 ((I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ))) := by
  exact ProgramsAS.ae_tendsto_of_summable (X := fun m => I.inputAverage S φ (n m) c ψ)
    (fun ε hε => (I.forward_rate S φ hf hφ c ψ hψ ε hε s).tsum_ne_top n hn hs) μ q hq hlaw

#print axioms forward_rate
#print axioms as_of_summable

end GaussianInputs
end TensorEngine.VardimReal
