import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.Forward
import TensorEngine.Proofs.VardimRate.RateSummability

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

instance inputLaw_isProbabilityMeasure (n : C → ℕ) : IsProbabilityMeasure (I.inputLaw S n) := by
  unfold inputLaw
  infer_instance

theorem weights_preserving (n : C → ℕ) : MeasurePreserving Prod.snd (I.inputLaw S n) (law S n) := by
  unfold inputLaw
  exact measurePreserving_snd

/-- A fan-in normalized rectangular block on ones produces independent standard Gaussian rows. -/
theorem onesBlock_law (m d : ℕ) (hd : 0 < d) :
    MeasurePreserving (fun z : Fin m × Fin d → ℝ =>
      Ops.linear (1 / Real.sqrt d) (fun i l => z (i, l)) (fun _ => 1))
      (stdG (Fin m × Fin d)) (stdPi m) := by
  have hrows : MeasurePreserving (fun (z : Fin m × Fin d → ℝ) i l => z (i, l))
      (stdG (Fin m × Fin d)) (Limits.weightLaw m d) :=
    ⟨by fun_prop, Blocks.stdG_nested m d⟩
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hv : (1 / Real.sqrt d) ^ 2 * (d : ℝ) = 1 := by
    rw [div_pow, one_pow, Real.sq_sqrt hd'.le, one_div, inv_mul_cancel₀ hd'.ne']
  have hlin : MeasurePreserving (fun W : Fin m → Fin d → ℝ =>
      Ops.linear (1 / Real.sqrt d) W (fun _ => 1)) (Limits.weightLaw m d) (stdPi m) := by
    refine ⟨measurable_pi_iff.2 fun i => ?_, ?_⟩
    · simp only [Ops.linear_apply, mul_one]
      exact (Finset.measurable_sum (f := fun l (W : Fin m → Fin d → ℝ) => W i l) _ fun l _ =>
        (measurable_pi_apply l).comp (measurable_pi_apply i)).mul_const _
    · simpa only [one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one, hv, Real.toNNReal_one, stdPi] using
        Limits.map_linear_gaussian (m := m) (1 / Real.sqrt d) (fun _ : Fin d => (1 : ℝ))
  exact hlin.comp hrows

private theorem seedBlock_cast {m r s : ℕ} (hr : m = r) (hs : m = s)
    (W : Fin r → Fin s → ℝ) (i : Fin m) :
    eg (Ops.linear (1 / Real.sqrt s) W (fun _ => 1)) i =
      Ops.linear (1 / Real.sqrt m) (fun p q => W (Fin.cast hr p) (Fin.cast hs q)) (fun _ => 1) i := by
  -- At the common width the zero extension evaluates at the original finite row.
  subst r
  subst s
  simpa only [Fin.cast_eq_self] using
    (eg_of_lt (Ops.linear (1 / Real.sqrt m) W (fun _ => 1)) i)

private theorem iid_piCurry {ι : Type} [Fintype ι] (κ : ι → Type) [∀ a, Fintype (κ a)]
    {E : Type} [MeasurableSpace E] (μ : Measure E) [IsProbabilityMeasure μ] :
    MeasurePreserving (fun (x : Sigma κ → E) a (b : κ a) => x ⟨a, b⟩)
      (Measure.pi fun _ : Sigma κ => μ) (Measure.pi fun a => Measure.pi fun _ : κ a => μ) := by
  refine ⟨(MeasurableEquiv.piCurry (fun (a : ι) (_ : κ a) => E)).measurable, ?_⟩
  -- The measurable equivalence reads the coordinate at the pair ⟨a, b⟩.
  have hfun : ⇑(MeasurableEquiv.piCurry (fun (a : ι) (_ : κ a) => E)) =
      (fun (x : Sigma κ → E) a (b : κ a) => x ⟨a, b⟩) := rfl
  simpa only [Measure.infinitePi_eq_pi, hfun] using
    Measure.infinitePi_map_piCurry (fun (a : ι) (_ : κ a) => μ)

/-- Gaussian initial rows: the encoding uses independent unit Gaussian seed vectors even at width one. -/
theorem seedSplit_law (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law (I.encoded S φ) n).map (I.seedSplit S φ n) =
      (Measure.pi fun j : Fin I.d => stdPi (n (I.cls j))).prod (law S n) := by
  classical
  let A := I.encoded S φ
  let d (j : Fin I.d) := n (I.cls j)
  let Entry := Σ j : Fin I.d, Fin (d j) × Fin (d j)
  have hrow (j : Fin I.d) : d j = n (A.target (Fin.natAdd S.M j)) := by
    simp only [d, A, encoded, Fin.addCases_right]
  have hcol (j : Fin I.d) : d j = n (A.source (Fin.natAdd S.M j)) := by
    simp only [d, A, encoded, Fin.addCases_right]
  -- Read all fresh entries and all original entries as one family of distinct coordinates.
  let fresh : Entry → WIdx A n := Sigma.map (Fin.natAdd S.M) fun j =>
    Prod.map (Fin.cast (hrow j)) (Fin.cast (hcol j))
  let orig : WIdx S n → WIdx A n := Sigma.map (Fin.castAdd I.d) fun w =>
    Prod.map (Fin.cast (by simp only [A, encoded, Fin.addCases_left]))
      (Fin.cast (by simp only [A, encoded, Fin.addCases_left]))
  have hf : Function.Injective fresh := by
    refine Function.Injective.sigma_map (fun _ _ h => (Fin.natAdd_inj S.M).1 h) fun j => ?_
    exact (Fin.cast_injective _).prodMap (Fin.cast_injective _)
  have ho : Function.Injective orig := by
    refine Function.Injective.sigma_map (Fin.castAdd_injective S.M I.d) fun w => ?_
    exact (Fin.cast_injective _).prodMap (Fin.cast_injective _)
  let select := Sum.elim fresh orig
  have hinj : Function.Injective select := hf.sumElim ho fun x a h =>
    IV.natAdd_ne_castAdd x.1 a.1 (congrArg Sigma.fst h)
  have hselect : MeasurePreserving (fun (W : WIdx A n → ℝ) b => W (select b))
      (law A n) (stdG (Entry ⊕ WIdx S n)) :=
    ⟨measurable_pi_iff.2 fun b => measurable_pi_apply (select b), stdG_map_comp hinj⟩
  have hsplit := measurePreserving_sumPiEquivProdPi
    (X := fun _ : Entry ⊕ WIdx S n => ℝ) (fun _ => ProbabilityTheory.gaussianReal 0 1)
  -- Group the fresh coordinates by matrix label, allowing a different width at every label.
  have hgroup : MeasurePreserving (fun (z : Entry → ℝ) (j : Fin I.d) (p : Fin (d j) × Fin (d j)) =>
      z ⟨j, p⟩) (stdG Entry) (Measure.pi fun j : Fin I.d => stdG (Fin (d j) × Fin (d j))) :=
    iid_piCurry (fun j : Fin I.d => Fin (d j) × Fin (d j)) (ProbabilityTheory.gaussianReal 0 1)
  have hblocks := measurePreserving_pi (fun j : Fin I.d => stdG (Fin (d j) × Fin (d j)))
    (fun j => stdPi (d j)) (fun j => onesBlock_law (d j) (d j) (hn (I.cls j)))
  have hprod := (hblocks.comp hgroup).prod (MeasurePreserving.id (law S n))
  -- In the prefix the gate and scale are both one, so execution reads precisely these row sums.
  have heq : I.seedSplit S φ n = fun W =>
      (fun j => Ops.linear (1 / Real.sqrt (d j)) (fun i l => W (fresh ⟨j, i, l⟩)) (fun _ => 1),
       fun a => W (orig a)) := by
    funext W
    apply Prod.ext
    · funext j i
      change execute A n W I.d j i = _
      have hm : A.mat j = Fin.natAdd S.M j := by
        change IV.encMat S.mat I.d j = _
        simp only [IV.encMat, dif_pos j.isLt, Fin.natAdd]
      have ht : A.tr j = false := if_pos j.isLt
      have hx (t : ℕ) : input A n (execute A n W j.val) t = 1 := by
        simp only [input, A, encoded, IV.encSig, if_pos j.isLt, if_neg (Nat.not_le_of_lt j.isLt), mul_one]
      rw [execute_at A n W j]
      simp only [next, ht, Bool.false_eq_true, if_false, hx]
      -- Select the fresh block before transporting its row and column widths.
      let read (w : Fin A.M) : ℝ :=
        eg (Ops.linear (factor A n w) (matrix A W w) (fun _ => 1)) i
      calc
        read (A.mat j) = read (Fin.natAdd S.M j) := congrArg read hm
        _ = _ := seedBlock_cast (hrow j) (hcol j) (matrix A W (Fin.natAdd S.M j)) i
    · rfl
  rw [heq]
  exact ((hprod.comp hsplit).comp hselect).map_eq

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

/-- Gaussian initial rows: the VarDim analogue of the joint finite-width law in netsor_initial_vectors. -/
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
  let D (q : I.SeedVectors n) : I.Rows n := fun c i =>
    I.classMean c + I.classLoading c *ᵥ fun l => eg (q l) i
  -- Identify the map on each draw before pushing the measure forward.
  have hsplit : I.split S φ n = Prod.map D id ∘ I.seedSplit S φ n := by
    funext W
    apply Prod.ext
    · funext c i j
      exact hzero c (fun l => eg ((I.seedSplit S φ n W).1 l) i) j
    · rfl
  rw [hsplit]
  exact (((I.seedRows_preserving n).prod (MeasurePreserving.id (law S n))).comp hs).map_eq

/-- Forward MatMul on initial rows agrees with `execute` on `encoded` by `decode_execution`. -/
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

private lemma decode_history_of_suffix {k : ℕ} (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ)
    (G : Fin k → ℕ → ℝ) (hs : ∀ j : Fin k,
      execute (I.encoded S φ) n W (I.d + k) (Fin.natAdd I.d j) = G j)
    (c : C) (i : Fin (n c)) :
    I.decode c (history (I.encoded S φ) c (execute (I.encoded S φ) n W (I.d + k)) i) k =
      Fin.append ((I.split S φ n W).1 c i) (history S c G i) := by
  let A := I.encoded S φ
  have seedClass (l : Fin I.d) : A.outputClass l = I.cls l := by
    simp only [A, Spec.outputClass, encoded, IV.encTr, if_pos l.isLt, Bool.false_eq_true,
      if_false, IV.encMat, dif_pos l.isLt]
    change Fin.addCases S.target I.cls (Fin.natAdd S.M l) = I.cls l
    rw [Fin.addCases_right]
  funext t
  refine Fin.addCases (fun j => ?_) (fun j => ?_) t
  · rw [Fin.append_left]
    change I.decode c (history A c (execute A n W (I.d + k)) i) k (Fin.castAdd k j) =
      I.decode c (fun l : Fin I.d => eg ((I.seedSplit S φ n W).1 l) i) 0 (Fin.castAdd 0 j)
    simp only [decode, IV.encRow, Fin.val_castAdd, dif_pos j.isLt]
    apply congrArg (I.classMean c j + ·)
    refine Finset.sum_congr rfl fun l _ => ?_
    -- Only seeds in this class survive the loading matrix.
    by_cases hl : I.cls l = c
    · have hi : (i : ℕ) < n (I.cls l) := by simpa only [hl] using i.isLt
      have hlk : (l : ℕ) < I.d + k := by omega
      simp only [eg, dif_pos hlk, dif_pos l.isLt, dif_pos hi]
      apply congrArg (I.classLoading c j l * ·)
      change history A c (execute A n W (I.d + k)) i (Fin.castAdd k l) = execute A n W I.d l i
      simp only [history, Fin.val_castAdd, seedClass, if_pos hl]
      -- Both prefix slots read the same instruction, independently of the stopping time.
      rw [execute_at A n W (Fin.castAdd k l), execute_at A n W l]
      exact congrArg (fun b : ℕ => next A n W (execute A n W b) i) (Fin.val_castAdd k l)
    · simp [classLoading, hl]
  · rw [Fin.append_right]
    have hj : ¬ I.d + (j : ℕ) < I.d := by omega
    simp only [decode, IV.encRow, Fin.val_natAdd, dif_neg hj]
    change eg (history A c (execute A n W (I.d + k)) i) (Fin.natAdd I.d j).val = _
    rw [eg_of_lt]
    -- The suffix instruction keeps the original output class in either orientation.
    have hc : A.outputClass (I.d + j) = S.outputClass j := by
      simp only [A, Spec.outputClass, encoded, IV.encTr, IV.encMat, if_neg hj, dif_neg hj,
        Nat.add_sub_cancel_left, Fin.addCases_left]
    simp only [history, Fin.val_natAdd, hc]
    -- Evaluate the suffix equality at this row under the common class test.
    exact congrArg (fun x : ℝ => if S.outputClass j = c then x else 0) (congrFun (hs j) (i : ℕ))

private lemma linear_original_block (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ)
    (m : Fin S.M) (x : ℕ → ℝ) :
    let A := I.encoded S φ
    eg (Ops.linear (factor A n (Fin.castAdd I.d m)) (matrix A W (Fin.castAdd I.d m)) fun j => x j) =
      eg (Ops.linear (factor S n m) (matrix S (I.split S φ n W).2 m) fun j => x j) := by
  intro A
  have hs : n (A.source (Fin.castAdd I.d m)) = n (S.source m) := by
    simp only [A, encoded, Fin.addCases_left]
  have ht : n (A.target (Fin.castAdd I.d m)) = n (S.target m) := by
    simp only [A, encoded, Fin.addCases_left]
  funext i
  by_cases hi : i < n (S.target m)
  · have hi' : i < n (A.target (Fin.castAdd I.d m)) := ht.symm ▸ hi
    simp only [eg, dif_pos hi', dif_pos hi, Ops.linear_apply]
    apply congrArg₂ (· * ·)
    · -- Reindex the rectangular sum by the identical native column numbers.
      exact Fintype.sum_equiv (finCongr hs) _ _ fun j => rfl
    · exact congrArg (fun b : ℕ => 1 / Real.sqrt b) hs
  · have hi' : ¬ i < n (A.target (Fin.castAdd I.d m)) := ht.symm ▸ hi
    simp only [eg, dif_neg hi', dif_neg hi]

/-- Gaussian initial rows: decoding commutes with every subsequent matrix use, including class changes and reuse. -/
theorem decode_execution {T : ℕ} (hf : S.Forward T) (n : C → ℕ) (W : WIdx (I.encoded S φ) n → ℝ)
    (c : C) (i : Fin (n c)) :
    let q := I.split S φ n W
    let A := I.encoded S φ
    I.decode c (history A c (execute A n W (I.d + T)) i) T =
      Fin.append (q.1 c i) (history S c (I.executeWithInputs S φ n q.1 q.2 T) i) := by
  intro q A
  let G := I.executeWithInputs S φ n q.1 q.2
  refine decode_history_of_suffix I S φ n W (G T) ?_ c i
  -- Induct on the unmasked suffix vectors so the next gate can read any source class.
  revert hf
  induction T with
  | zero => exact fun _ j => j.elim0
  | succ k ih =>
    intro hf
    have hs := ih (fun b hb => hf b (Nat.lt_succ_of_lt hb))
    intro j
    refine Fin.lastCases ?_ (fun b => ?_) j
    · change execute A n W (I.d + k + 1) (Fin.last (I.d + k)) = G (k + 1) (Fin.last k)
      simp only [G, execute, executeWithInputs, Fin.snoc_last]
      have hlt : ¬ I.d + k < I.d := by omega
      have ht : S.tr k = false := hf k (Nat.lt_succ_self k)
      have hm : A.mat (I.d + k) = Fin.castAdd I.d (S.mat k) := by
        simp only [A, encoded, IV.encMat, dif_neg hlt, Nat.add_sub_cancel_left]
      have ht' : A.tr (I.d + k) = false := by
        simp only [A, encoded, IV.encTr, if_neg hlt, Nat.add_sub_cancel_left, ht]
      have hc : A.inputClass (I.d + k) = S.source (S.mat k) := by
        simp only [Spec.inputClass, ht', Bool.false_eq_true, if_false, hm]
        simp only [A, encoded, Fin.addCases_left]
      have hgate (u μ : Fin (I.d + k) → ℝ) :
          A.φ (I.d + k) μ u = φ k (I.decode (S.inputClass k) u k) := by
        change (if I.d ≤ I.d + k then
          (fun b => φ b (I.decode (S.inputClass b) u b)) (I.d + k - I.d) else 1) = _
        rw [if_pos (Nat.le_add_right I.d k), Nat.add_sub_cancel_left]
      have hσ : A.σ (I.d + k) = S.σ k := by
        simp only [A, encoded, IV.encSig, if_neg hlt, Nat.add_sub_cancel_left]
      -- The induction hypothesis identifies the decoded input at each native source row.
      have hx : (fun r : Fin (n (S.source (S.mat k))) => input A n (execute A n W (I.d + k)) r) =
          fun r => S.σ k * φ k (Fin.append (q.1 (S.source (S.mat k)) r)
            (history S (S.source (S.mat k)) (G k) r)) := by
        funext r
        -- Resolve the native input class before transporting the decoded row.
        have hsrc : S.inputClass k = S.source (S.mat k) := by
          simp only [Spec.inputClass, ht, Bool.false_eq_true, ite_false]
        rw [input, hσ, hgate, hc, hsrc]
        exact congrArg (fun v : Fin (I.d + k) → ℝ => S.σ k * φ k v)
          (decode_history_of_suffix I S φ n W (G k) hs (S.source (S.mat k)) r)
      simp only [next, ht', Bool.false_eq_true, if_false]
      -- Transport the whole rectangular operation before replacing its input vector.
      let u := input A n (execute A n W (I.d + k))
      let run (w : Fin A.M) : ℕ → ℝ :=
        eg (Ops.linear (factor A n w) (matrix A W w) (fun j => u j))
      calc
        run (A.mat (I.d + k)) = run (Fin.castAdd I.d (S.mat k)) := congrArg run hm
        _ = eg (Ops.linear (factor S n (S.mat k)) (matrix S q.2 (S.mat k)) (fun j => u j)) :=
          linear_original_block I S φ n W (S.mat k) u
        _ = _ := congrArg (fun v : Fin (n (S.source (S.mat k))) → ℝ =>
          eg (Ops.linear (factor S n (S.mat k)) (matrix S q.2 (S.mat k)) v)) hx
    · change execute A n W (I.d + k + 1) (Fin.natAdd I.d b).castSucc = G (k + 1) b.castSucc
      simpa only [G, execute, executeWithInputs, Fin.snoc_castSucc] using hs b

lemma measurable_decode (c : C) (k : ℕ) : Measurable fun u : Fin (I.d + k) → ℝ => I.decode c u k :=
  measurable_pi_iff.2 fun r => by
    obtain ⟨_, _, hpl⟩ := (IV.plx_encRow_self (I.classMean c) (I.classLoading c) k r).pl
    exact hpl.continuous.measurable

lemma measurable_encodedTest {T : ℕ} (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable (I.encodedTest c ψ) :=
  hψ.comp (I.measurable_decode c T)

theorem encoded_forward {T : ℕ} (hf : S.Forward T) : (I.encoded S φ).Forward (I.d + T) := by
  intro a ha
  change IV.encTr S.tr I.d a = false
  by_cases h : a < I.d
  · exact if_pos h
  · rw [IV.encTr, if_neg h]
    exact hf (a - I.d) (by omega)

/-- A gate class containing the constants and closed under the affine decoders contains every encoded gate. -/
theorem encoded_gate_mem {T : ℕ} {Pr : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (h1 : ∀ k, Pr k fun _ => 1)
    (hdec : ∀ (c : C) (k : ℕ) {f : (Fin (I.d + k) → ℝ) → ℝ}, Pr (I.d + k) f → Pr (I.d + k) fun u => f (I.decode c u k))
    (hφ : ∀ k < T, Pr (I.d + k) fun u => S.σ k * φ k u) :
    ∀ a < I.d + T, Pr a fun u => (I.encoded S φ).σ a * (I.encoded S φ).φ a 0 u := by
  intro a ha
  by_cases h : I.d ≤ a
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
    have hk := hdec (S.inputClass k) k (hφ k (by omega))
    simp only [encoded, IV.encSig, if_neg (show ¬ I.d + k < I.d by omega), if_pos (Nat.le_add_right I.d k)]
    have hsub := Nat.add_sub_cancel_left (n := I.d) (m := k)
    generalize I.d + k - I.d = b at hsub ⊢
    subst b
    exact hk
  · simpa only [encoded, IV.encSig, if_pos (not_le.1 h), if_neg h, one_mul] using h1 a

/-- The encoded program of Borel gates is a measurable moment-free program. -/
theorem encoded_measProgram {T : ℕ} (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u) :
    Forward.MeasProgram (I.encoded S φ) (I.d + T) :=
  ⟨fun _ _ _ _ _ => rfl, I.encoded_gate_mem S φ (Pr := fun _ f => Measurable f) (fun _ => measurable_const)
    (fun c k _ hf => hf.comp (I.measurable_decode c k)) hφm⟩

/-- The affine decoder preserves the PL gate and test assumptions on the finite tape. -/
theorem encoded_regular {T : ℕ} (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    (I.encoded S φ).Forward (I.d + T) ∧ (∃ L p, PLProgram (I.encoded S φ) (I.d + T) L p) ∧
      ∃ L p, Limits.PseudoLipschitz (I.encodedTest c ψ) L p := by
  classical
  refine ⟨I.encoded_forward S φ hf, ?_, IV.pl_test_enc (I.classMean c) (I.classLoading c) hψ⟩
  -- Each suffix gate reads the affine decoder for its own input class.
  have hgate := I.encoded_gate_mem S φ (Pr := fun _ f => ∃ L p, Limits.PseudoLipschitz f L p)
    (fun _ => ⟨0, 0, fun u v => by simp⟩) (fun c k _ ⟨_, _, hf⟩ => IV.pl_test_enc _ _ hf) hφ
  -- The sum of absolute constants and maximum degree also cover an empty tape.
  choose L p hpl using fun a : Fin (I.d + T) => hgate a a.isLt
  refine ⟨∑ a, |L a|, Finset.univ.sup p, ⟨Finset.sum_nonneg (fun _ _ => abs_nonneg _),
    fun _ _ _ _ _ => rfl, ?_⟩⟩
  intro a ha
  -- Use the same finite instruction index in the sum and the supremum.
  let t : Fin (I.d + T) := ⟨a, ha⟩
  exact (hpl t).mono
    (Finset.single_le_sum (f := fun b => |L b|) (fun _ _ => abs_nonneg _) (Finset.mem_univ t))
    (Finset.le_sup (f := p) (Finset.mem_univ t))

private lemma measurable_input_split (n : C → ℕ) : Measurable (I.split S φ n) := by
  let A := I.encoded S φ
  -- Up to the seed boundary every gate is constant, independently of the suffix gates.
  have hseed (l : Fin I.d) (r : ℕ) : Continuous fun W : WIdx A n → ℝ => execute A n W I.d l r := by
    refine continuous_execute A n (T := I.d) (fun _ _ _ _ _ => rfl) ?_ I.d le_rfl l r
    intro b hb
    simp only [A, encoded, if_neg (Nat.not_le_of_gt hb)]
    exact continuous_const
  change Measurable fun W => ((I.split S φ n W).1, (I.split S φ n W).2)
  refine Measurable.prodMk ?_ (measurable_pi_iff.2 fun m => measurable_pi_apply _)
  refine measurable_pi_iff.2 fun c => measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  change Measurable fun W : WIdx A n → ℝ => I.decode c
    (fun l : Fin I.d => eg (fun r : Fin (n (I.cls l)) => execute A n W I.d l r) i) 0 (Fin.castAdd 0 j)
  simp only [decode, IV.encRow, Fin.val_castAdd, dif_pos j.isLt]
  refine measurable_const.add (Finset.measurable_sum _ fun l _ => measurable_const.mul ?_)
  -- The padded seed evaluation is either an executed coordinate or constant zero.
  by_cases hi : (i : ℕ) < n (I.cls l)
  · simpa only [eg, dif_pos l.isLt, dif_pos hi] using (hseed l i).measurable
  · simp only [eg, dif_pos l.isLt, dif_neg hi]
    exact measurable_const

private lemma measurable_input_row (n : C → ℕ) {k : ℕ}
    {G : I.Rows n × (WIdx S n → ℝ) → Fin k → ℕ → ℝ}
    (hG : ∀ j r, Measurable fun q => G q j r) (c : C) (i : Fin (n c)) :
    Measurable fun q : I.Rows n × (WIdx S n → ℝ) => Fin.append (q.1 c i) (history S c (G q) i) := by
  refine measurable_pi_iff.2 fun t => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) t
  · simp only [Fin.append_left]
    exact (measurable_pi_apply j).comp ((measurable_pi_apply i).comp ((measurable_pi_apply c).comp measurable_fst))
  · simp only [Fin.append_right, history]
    by_cases hj : S.outputClass j = c
    · simpa only [if_pos hj] using hG j i
    · simp only [if_neg hj]
      exact measurable_const

private lemma measurable_inputAverage {T : ℕ} (hφ : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) (n : C → ℕ) :
    Measurable (I.inputAverage S φ n c ψ) := by
  let Q := I.Rows n × (WIdx S n → ℝ)
  let G (k : ℕ) (q : Q) := I.executeWithInputs S φ n q.1 q.2 k
  -- Each native coordinate is measurable in the joint draw of rows and matrices.
  have hG : ∀ k ≤ T, ∀ (j : Fin k) (r : ℕ), Measurable fun q : Q => G k q j r := by
    intro k
    induction k with
    | zero => exact fun _ j => j.elim0
    | succ k ih =>
      intro hk j r
      have hkT := Nat.lt_of_succ_le hk
      let b := S.source (S.mat k)
      have hx (v : Fin (n b)) : Measurable fun q : Q =>
          S.σ k * φ k (Fin.append (q.1 b v) (history S b (G k q) v)) :=
        (hφ k hkT).comp (measurable_input_row I S n (G := G k) (ih hkT.le) b v)
      refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [G, executeWithInputs, Fin.snoc_last]
        by_cases hr : r < n (S.target (S.mat k))
        · simp only [eg, dif_pos hr, Ops.linear_apply]
          refine (Finset.measurable_sum _ fun v _ => ?_).mul_const _
          exact ((measurable_pi_apply (⟨S.mat k, ⟨r, hr⟩, v⟩ : WIdx S n)).comp measurable_snd).mul (hx v)
        · simp only [eg, dif_neg hr]
          exact measurable_const
      · simpa only [G, executeWithInputs, Fin.snoc_castSucc] using ih hkT.le j r
  unfold inputAverage
  exact (Finset.measurable_sum _ fun i _ => hψ.comp
    (measurable_input_row I S n (G := G T) (hG T le_rfl) c i)).div_const _

/-- Gaussian initial rows: at each positive profile the native average has the law of the encoded executed average. -/
theorem inputAverage_law {T : ℕ} (hf : S.Forward T) (hφ : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) (n : C → ℕ) (hn : ∀ b, 0 < n b) :
    (I.inputLaw S n).map (I.inputAverage S φ n c ψ) = (law (I.encoded S φ) n).map fun W =>
      empiricalAverage (I.encoded S φ) n (execute (I.encoded S φ) n W (I.d + T)) c (I.encodedTest c ψ) := by
  rw [← I.split_law S φ n hn, Measure.map_map (measurable_inputAverage I S φ hφ c hψ n)
    (measurable_input_split I S φ n)]
  refine congrArg (Measure.map · (law (I.encoded S φ) n)) (funext fun W => ?_)
  unfold empiricalAverage encodedTest inputAverage
  exact congrArg (fun x : ℝ => x / n c) (Finset.sum_congr rfl fun i _ =>
    congrArg ψ (I.decode_execution S φ hf n W c i).symm)

/-- Equality of the native and encoded deviation probabilities at each positive profile. -/
theorem input_deviation_eq {T : ℕ} (hf : S.Forward T) (hφ : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) (n : C → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} =
      law (I.encoded S φ) n {W | ε ≤ |empiricalAverage (I.encoded S φ) n
        (execute (I.encoded S φ) n W (I.d + T)) c (I.encodedTest c ψ) - a|} := by
  have hB : MeasurableSet {x : ℝ | ε ≤ |x - a|} := measurableSet_le measurable_const (measurable_id.sub_const a).abs
  -- Both events are preimages of one measurable set under the two equal-law averages.
  have h := congrArg (· {x : ℝ | ε ≤ |x - a|}) (I.inputAverage_law S φ hf hφ c hψ n hn)
  have he : Measurable fun W => empiricalAverage (I.encoded S φ) n (execute (I.encoded S φ) n W (I.d + T)) c
      (I.encodedTest c ψ) := (Forward.measurable_empiricalAverage_history _ n c (I.measurable_encodedTest c hψ)).comp
    (Forward.measurable_execute _ ((I.encoded_measProgram S φ hφ).measurable_paddedInput n) hn le_rfl)
  rwa [Measure.map_apply (measurable_inputAverage I S φ hφ c hψ n) hB, Measure.map_apply he hB] at h

omit [DecidableEq C] in
lemma measurable_gates {T : ℕ} (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p) :
    ∀ k < T, Measurable fun u => S.σ k * φ k u := fun k hk =>
  let ⟨_, _, h⟩ := hφ k hk
  h.continuous.measurable

variable [Nonempty C] {T : ℕ} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)

include hf hφ hψ in
/-- The PL rate with Gaussian initial rows and tests including the inputs (TP1 [L:3771]). -/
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
        _ := I.input_deviation_eq S φ hf (I.measurable_gates S φ hφ) c hψ.continuous.measurable n hn ε a
    _ ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := hK n hn

include hf hφ hψ in
/-- Complete convergence on every coupling of the native Gaussian inputs and weights (TP1 [L:3811]). -/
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

include hf hφ hψ in
/-- An initial G-var ignored by the executed observable also drops out of its Gaussian limit. -/
theorem realLimit_of_inputAverage_eq {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (g : (Fin T → ℝ) → ℝ) {Lg : ℝ} {pg : ℕ} (hg : Limits.PseudoLipschitz g Lg pg)
    (heq : ∀ n q, I.inputAverage S φ n c ψ q = empiricalAverage S n (execute S n q.2 T) c g)
    (ρ : C → ℝ) (hρ : ∀ b, 0 < ρ b) :
    (I.encoded S φ).realLimit ρ c (I.encodedTest c ψ) = S.realLimit ρ c g := by
  obtain ⟨hf', _, _⟩ := I.encoded_regular S φ hf hφ c ψ hψ
  let a := (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)
  have hunit : S.realLimit (fun _ => 1) c g = a := by
    apply Forward.unit_realLimit_eq_of_profile_rate S P c g hg a
    intro ε hε
    obtain ⟨K, hK⟩ := I.forward_rate S φ hf hφ c ψ hψ ε hε 1
    refine ⟨K, fun n hn => ?_⟩
    let B := {W | ε ≤ |empiricalAverage S n (execute S n W T) c g - a|}
    have hm : MeasurableSet B := measurableSet_le measurable_const
      (((continuous_empiricalAverage S (N := n) P hg.continuous c).measurable.sub_const a).abs)
    -- The pullback along the weight projection is the native deviation event.
    have hpre : Prod.snd ⁻¹' B = {q | ε ≤ |I.inputAverage S φ n c ψ q - a|} := by
      apply Set.ext
      intro q
      change (ε ≤ |empiricalAverage S n (execute S n q.2 T) c g - a|) ↔
        ε ≤ |I.inputAverage S φ n c ψ q - a|
      rw [heq n q]
    calc
      law S n B = I.inputLaw S n (Prod.snd ⁻¹' B) :=
        ((I.weights_preserving S n).measure_preimage hm.nullMeasurableSet).symm
      _ ≤ _ := by
        rw [hpre]
        exact hK n hn
  -- Each forward stage determines both the Gaussian covariance and the row in the integrand.
  unfold Spec.realLimit Spec.realRow
  rw [Forward.stage_eq_one (I.encoded S φ) hf' ρ hρ, Forward.stage_eq_one S hf ρ hρ]
  exact hunit.symm

end GaussianInputs
end TensorEngine.VardimReal
