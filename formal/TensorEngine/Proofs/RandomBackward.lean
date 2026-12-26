/- P509: which transposed reads of an init draw have the fresh (Gaussian) second moment. A fresh read, the cotangent
   built from other draws only, has it exactly (`fresh_energy`, from the core's `Premises.fresh` on the cotangent's
   sources), and its whole-vector energy concentrates by its fourth moment (`fresh_vector`, `fresh_tail`). A read of
   k W (k Wᵀ dy), reusing the draw, need not (`reuse_excess`, witnessed by Rademacher entries in `reuse_rademacher`). -/
import TensorEngine.AbsInt.GaussDraw
import TensorEngine.AbsInt.Moments
import TensorEngine.Proofs.Core.Premises
import TensorEngine.Proofs.Programs.Univ.Witnesses
import TensorEngine.Proofs.RuleCheck.Link8
import TensorEngine.Proofs.StepConstants.Fourth
import TensorEngine.Proofs.Steps

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.RandomBackward

variable {m n : ℕ}

section Fresh

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  {W : Fin m → Fin n → Ω → ℝ} {s : ℝ} {g : Ω → Fin m → ℝ} {w : ℕ} {draws atoms : List ℕ} {grown : Bool}

/-- An init law of centred entries of second moment `s²`, pairwise independent within each column. -/
structure EntryLaw (W : Fin m → Fin n → Ω → ℝ) (s : ℝ) : Prop where
  two : ∀ i j, MemLp (W i j) 2
  centred : ∀ i j, ∫ ω, W i j ω = 0
  second : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2
  pair : ∀ j i a, i ≠ a → IndepFun (W i j) (W a j)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
theorem EntryLaw.orth (L : EntryLaw W s) (j : Fin n) (i a : Fin m) (h : i ≠ a) :
    ∫ ω, W i j ω * W a j ω = 0 :=
  Gram.entry_orth_of_indep_centred (L.pair j i a h) (L.two i j) (L.two a j) (L.centred i j)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- An iid-declared init (centred, independent entries of second moment `s²`) is an `EntryLaw`. -/
theorem iid_law (h2 : ∀ i j, MemLp (W i j) 2) (hi : iIndepFun (fun q : Fin m × Fin n => W q.1 q.2))
    (h0 : ∀ i j, ∫ ω, W i j ω = 0) (hv : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) : EntryLaw W s :=
  ⟨h2, h0, hv, fun j i a h => hi.indepFun
    (show ((i, j) : Fin m × Fin n) ≠ (a, j) from fun e => h (congrArg Prod.fst e))⟩

/-- How draw ids bind to the sampling model (trusted, as `AbsInt.Facts`' sources): ids name source σ-algebras
    injectively, disjoint sources are independent, each column of `W` reads source `w`, the cotangent `g` reads the
    sources of `atoms`, and `w ∈ draws` declares `W`'s init law. No independence of `g` and `W` is assumed. -/
structure Binding (w : ℕ) (draws atoms : List ℕ) (W : Fin m → Fin n → Ω → ℝ) (s : ℝ) (g : Ω → Fin m → ℝ) where
  name : ℕ → String
  inj : Function.Injective name
  S : String → ℝ → MeasurableSpace Ω
  N : ℝ
  sources : AbsInt.Sources S volume
  law : w ∈ draws → EntryLaw W s
  owner : ∀ j, Measurable[S (name w) N] fun ω i => W i j ω
  reads : Measurable[⨆ l ∈ atoms.map name, S l N] g

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- With the binding's independent sources, the core's `Premises.fresh` on the cotangent's sources makes each column
    independent of it. -/
theorem Binding.independent (B : Binding w draws atoms W s g) (ok : Core.Premises.fresh w draws atoms grown)
    (j : Fin n) : IndepFun (fun ω i => W i j ω) g := by
  have sep := (Core.Premises.fresh_sound ok).2.2
  refine AbsInt.indepFun_of_sources B.sources (N := B.N) (p := B.name w) (D := atoms.map B.name) ?_
    (B.owner j) B.reads
  intro h
  obtain ⟨i, hi, he⟩ := List.mem_map.mp h
  exact sep i hi (List.mem_singleton.mpr (B.inj he))

/-- A fresh transposed read has the fresh second moment exactly: E (k Wᵀ g)_j² = k² s² Σ_i E g_i². -/
theorem fresh_energy (B : Binding w draws atoms W s g) (ok : Core.Premises.fresh w draws atoms grown)
    (hg : ∀ i, MemLp (fun ω => g ω i) 2) (k : ℝ) (j : Fin n) :
    ∫ ω, (Ops.linearT k (fun i a => W i a ω) (g ω) j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, ∫ ω, (g ω i) ^ 2) := by
  have L := B.law (Core.Premises.fresh_sound ok).2.1
  exact linear_backward_random_identity_holds m n k s W (fun i ω => g ω i) j
    (fun i => L.two i j) hg (L.orth j) (fun i => L.second i j) (B.independent ok j)

end Fresh

section Witness

open AbsInt

/-- The witness's draw names: id `k` is `k` letters. -/
def drawName (k : ℕ) : String := String.ofList (List.replicate k 'a')

theorem drawName_inj : Function.Injective drawName := fun a b h => by
  simpa [drawName] using congrArg String.length h

/-- The witness's sources: id 0 (the matrix) draws row 0 of the iid N(0, 1) coordinates, id 1 (the side draw) row 1. -/
def freshBlocks (l : String) (_ : ℝ) : Set (ℕ × ℕ) :=
  if l = drawName 0 then {q | q.1 = 0} else if l = drawName 1 then {q | q.1 = 1} else ∅

theorem freshBlocks_disjoint (N : ℝ) (l l' : String) (h : l ≠ l') :
    Disjoint (freshBlocks l N) (freshBlocks l' N) := by
  unfold freshBlocks
  rw [Set.disjoint_left]
  intro q hq hq'
  split_ifs at hq hq' <;> subst_vars
  all_goals first | exact h rfl | exact hq | exact hq' | (simp only [Set.mem_ofPred_eq] at hq hq'; omega)

/-- A nondegenerate `fresh_energy`: W an m x n table of iid N(0, 1) entries (source 0), g a vector of iid N(0, 1)
    entries of the side source 1; `Premises.fresh 0 [0] [1] false` holds, the binding is inhabited, and every
    column's transposed read has second moment m. -/
theorem fresh_witness (m n : ℕ) :
    letI : MeasureSpace (ℕ × ℕ → ℝ) := ⟨gaussianEntries⟩
    ∃ _ : Binding 0 [0] [1] (fun (i : Fin m) (j : Fin n) (ω : ℕ × ℕ → ℝ) => ω (0, Nat.pair i j)) 1
        (fun ω (i : Fin m) => ω (1, i)),
      Core.Premises.fresh 0 [0] [1] false ∧
        ∀ j : Fin n, ∫ ω : ℕ × ℕ → ℝ,
          (Ops.linearT 1 (fun (i : Fin m) (a : Fin n) => ω (0, Nat.pair i a)) (fun (i : Fin m) => ω (1, i)) j) ^ 2
            = m := by
  let _ : MeasureSpace (ℕ × ℕ → ℝ) := ⟨gaussianEntries⟩
  have : IsProbabilityMeasure (volume : Measure (ℕ × ℕ → ℝ)) :=
    show IsProbabilityMeasure gaussianEntries from inferInstance
  have h2 : ∀ q, MemLp (fun ω : ℕ × ℕ → ℝ => ω q) 2 := fun q => (coord_hasLaw q).memLp (memLp_id_gaussianReal 2)
  have hsq : ∀ q, ∫ ω : ℕ × ℕ → ℝ, (ω q) ^ 2 = 1 := fun q => by
    have := (coord_hasLaw q).integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
    simp only [Function.comp_def, integral_sq_gaussianReal_zero] at this
    exact this.trans (by norm_num)
  have h0 : ∀ q, ∫ ω : ℕ × ℕ → ℝ, ω q = 0 := fun q =>
    ((coord_hasLaw q).integral_eq).trans integral_id_gaussianReal
  have hW : iIndepFun (fun (q : Fin m × Fin n) (ω : ℕ × ℕ → ℝ) => ω (0, Nat.pair q.1 q.2)) :=
    coord_iIndep.precomp fun a b h => by
      obtain ⟨⟨a1, a2⟩, ⟨b1, b2⟩⟩ := (⟨a, b⟩ : _ × _)
      simp only [Prod.mk.injEq, true_and] at h
      have := Nat.pair_eq_pair.mp h
      exact Prod.ext (Fin.ext this.1) (Fin.ext this.2)
  let B : Binding 0 [0] [1] (fun (i : Fin m) (j : Fin n) (ω : ℕ × ℕ → ℝ) => ω (0, Nat.pair i j)) 1
      (fun ω (i : Fin m) => ω (1, i)) :=
    { name := drawName
      inj := drawName_inj
      S := fun l N => coordSigma (freshBlocks l N)
      N := 0
      sources := sources_of_blocks coord_iIndep freshBlocks freshBlocks_disjoint
      law := fun _ => iid_law (fun _ _ => h2 _) hW
        (fun _ _ => h0 _)
        (fun i j => by rw [hsq, one_pow])
      owner := fun j => by
        let _ := coordSigma (freshBlocks (drawName 0) 0)
        exact Measurable.of_eval fun i => measurable_coordSigma (by simp [freshBlocks])
      reads := by
        let _ := ⨆ l ∈ [1].map drawName, coordSigma (freshBlocks l 0)
        exact Measurable.of_eval fun i =>
          (measurable_coordSigma (B := freshBlocks (drawName 1) 0) (by simp [freshBlocks, drawName])).mono
            (le_iSup₂ (f := fun l (_ : l ∈ [1].map drawName) => coordSigma (freshBlocks l 0)) (drawName 1)
              (by simp)) le_rfl }
  have ok : Core.Premises.fresh 0 [0] [1] false := by decide
  refine ⟨B, ok, fun j => ?_⟩
  have := fresh_energy B ok (fun i => h2 _) 1 j
  simp only [hsq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, one_pow,
    one_mul] at this
  exact this

end Witness

open TensorEngine.Rules TensorEngine.Rules.Exp TensorEngine.Rules.Claims in
/-- The rule model's init backward hypothesis of a linear op (`BwdHyp.linearInit`) from a fresh read:
    `Premises.fresh` on the bound sources discharges `bwdHyp_linearInit_of_claim`'s independence hypothesis. -/
theorem fresh_row {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {A : Finset String} {r : String → ℝ} {op : OpInfo} (hk : op.kind = "linear") {a : Assumptions} {st : String}
    {xs : List Exp} {σ k : Exp} {μ gr : Option Exp} (hst : structureOf op a = pure st)
    (hno : a.gradientScale ≠ "training" ∨ gr = none) (d b : ℝ → ℕ) (hb : ∀ N, 0 < b N) (kf sd : ℝ → ℝ)
    (W : ∀ N, Fin (d N) → Fin (b N) → Ω N → ℝ) (Gy : ∀ N, Ω N → Fin (d N) → ℝ)
    {w : ℕ} {draws atoms : List ℕ} {grown : Bool} (B : ∀ N, Binding w draws atoms (W N) (sd N) (Gy N))
    (ok : Core.Premises.fresh w draws atoms grown) (hg : ∀ N i, MemLp (fun ω => Gy N ω i) 2)
    (hn : SizeTheta A r d (fans op).2) (hs : Upper A r (fun N => sd N ^ 2) σ)
    (hk2 : Upper A r (fun N => kf N ^ 2) k) :
    BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) (some k) a (EQ Ω d Gy)
      [EQ Ω b fun N ω => Ops.linearT (kf N) (fun i j => W N i j ω) (Gy N ω)] := by
  have L := fun N => (B N).law (Core.Premises.fresh_sound ok).2.1
  exact bwdHyp_linearInit_of_claim hk hst hno d b hb kf sd W Gy (fun N => (L N).two) hg
    (fun N j i i' h => (L N).orth j i i' h) (fun N => (L N).second) (fun N => (B N).independent ok) hn hs hk2

section Vector

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- A fixed cotangent `g` read through a standardized fresh matrix (independent columns, independent entries within
    each, fourth moment `κ`): the energy's deviation from its mean, V = ‖Wᵀ g‖² − n ‖g‖², has
    E V² = n (2 ‖g‖⁴ + (κ − 3) Σ g_i⁴). -/
theorem fresh_vector (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → ℝ) (κ : ℝ)
    (hc : iIndepFun (fun j ω i => W i j ω)) (hr : ∀ j, iIndepFun (fun i => W i j))
    (hL : ∀ i j, MemLp (W i j) 4) (h0 : ∀ i j, ∫ ω, W i j ω = 0)
    (h2 : ∀ i j, ∫ ω, W i j ω ^ 2 = 1) (h4 : ∀ i j, ∫ ω, W i j ω ^ 4 = κ) :
    Integrable (fun ω => (∑ j, ((Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - ∑ i, g i ^ 2)) ^ 2) ∧
      ∫ ω, (∑ j, ((Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - ∑ i, g i ^ 2)) ^ 2 =
        (n : ℝ) * (2 * (∑ i, g i ^ 2) ^ 2 + (κ - 3) * ∑ i, g i ^ 4) := by
  set T := ∑ i, g i ^ 2
  let Y := fun j ω => Ops.linearT 1 (fun i l => W i l ω) g j
  let Z := fun j ω => Y j ω ^ 2 - T
  have hY : ∀ j, MemLp (Y j) 4 := by
    intro j
    simp only [Y, Ops.linearT_apply, mul_one]
    exact memLp_finsetSum _ fun i _ => (hL i j).const_mul (g i)
  have hS : ∀ j, MemLp (fun ω => Y j ω ^ 2) 2 := by
    intro j
    have h := (hY j).mul (hY j) (r := 2)
    simp only [Pi.mul_def] at h
    simpa only [sq] using h
  have hZ : ∀ j, MemLp (Z j) 2 := fun j => (hS j).sub (memLp_const T)
  have hE : ∀ j, ∫ ω, Y j ω ^ 2 = T := by
    intro j
    simpa only [Y, one_pow, one_mul] using
      linear_backward_random_independent m n 1 1 W g j
        (fun i => (hL i j).mono_exponent (by norm_num)) (hr j) (fun i => h0 i j) (fun i => by simpa using h2 i j)
  have hZi : iIndepFun Z := by
    have := hc.comp (fun _ (x : Fin m → ℝ) => (∑ i, g i * x i) ^ 2 - T) (fun _ => by fun_prop)
    simpa only [Z, Y, Ops.linearT_apply, mul_one, Function.comp_def] using this
  have hZe : ∀ j, ∫ ω, Z j ω = 0 := by
    intro j
    simp only [Z]
    rw [integral_sub ((hS j).integrable one_le_two) (integrable_const _), hE]
    simp
  have hZs : ∀ j, ∫ ω, Z j ω ^ 2 = 2 * T ^ 2 + (κ - 3) * ∑ i, g i ^ 4 := by
    intro j
    have hY4 : (∫ ω, (Y j ω ^ 2) ^ 2) = 3 * T ^ 2 + (κ - 3) * ∑ i, g i ^ 4 := by
      have hp : ∀ x : ℝ, (x ^ 2) ^ 2 = x ^ 4 := fun x => by ring
      have hsum : ∀ ω, Y j ω = ∑ i, g i * W i j ω := fun ω => by
        simp only [Y, Ops.linearT_apply, mul_one]
      simp only [hp, hsum]
      exact StepConstants.weighted_sum_fourth m (fun i => W i j) g κ (hr j)
        (fun i => hL i j) (fun i => h0 i j) (fun i => h2 i j) (fun i => h4 i j)
    have hp : ∀ ω, Z j ω ^ 2 = (Y j ω ^ 2) ^ 2 - (2 * T) * Y j ω ^ 2 + T ^ 2 := fun ω => by
      simp only [Z]
      ring
    have hi : Integrable (fun ω => (Y j ω ^ 2) ^ 2) := (hS j).integrable_sq
    have hi' : Integrable (fun ω => 2 * T * Y j ω ^ 2) := ((hS j).integrable one_le_two).const_mul (2 * T)
    have hd : Integrable (fun ω => (Y j ω ^ 2) ^ 2 - 2 * T * Y j ω ^ 2) := hi.sub hi'
    simp_rw [hp]
    rw [integral_add hd (integrable_const _), integral_sub hi hi', integral_const_mul, hE, hY4]
    simp only [integral_const, probReal_univ, one_smul]
    ring
  refine ⟨(memLp_finsetSum Finset.univ fun j _ => hZ j).integrable_sq, ?_⟩
  have hz := uncorrelated_of_iIndepFun Z hZ hZi hZe
  have h := Gram.expand_orth Z (fun _ => 1) (Gram.pairInt_of_memLp hZ) hz
  simp only [one_mul, one_pow, hZs, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  exact h

/-- Chebyshev on `fresh_vector`: for ‖g‖² = T > 0 and η > 0 the fresh energy leaves [1 − η, 1 + η] · n T with
    probability at most (2 + (κ − 3) Σ g_i⁴ / T²) / (n η²). -/
theorem fresh_tail (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → ℝ) (κ : ℝ)
    (hc : iIndepFun (fun j ω i => W i j ω)) (hr : ∀ j, iIndepFun (fun i => W i j))
    (hL : ∀ i j, MemLp (W i j) 4) (h0 : ∀ i j, ∫ ω, W i j ω = 0)
    (h2 : ∀ i j, ∫ ω, W i j ω ^ 2 = 1) (h4 : ∀ i j, ∫ ω, W i j ω ^ 4 = κ)
    (hT : 0 < ∑ i, g i ^ 2) (hn : 0 < n) {η : ℝ} (hη : 0 < η) :
    (volume : Measure Ω).real {ω | η * (n * ∑ i, g i ^ 2) ≤
        |∑ j, (Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - n * ∑ i, g i ^ 2|} ≤
      (2 + (κ - 3) * (∑ i, g i ^ 4) / (∑ i, g i ^ 2) ^ 2) / (n * η ^ 2) := by
  set T := ∑ i, g i ^ 2
  obtain ⟨hI, hV⟩ := fresh_vector W g κ hc hr hL h0 h2 h4
  set V := fun ω => ∑ j, ((Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - T)
  have hVe : ∀ ω, ∑ j, (Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - n * T = V ω := fun ω => by
    simp [V, Finset.sum_sub_distrib]
  have ht : 0 < (η * (n * T)) ^ 2 := by positivity
  have hsub : {ω | η * (n * T) ≤ |∑ j, (Ops.linearT 1 (fun i l => W i l ω) g j) ^ 2 - n * T|} ⊆
      {ω | (η * (n * T)) ^ 2 ≤ V ω ^ 2} := by
    intro ω hω
    simp only [Set.mem_ofPred_eq, hVe] at hω ⊢
    rw [← sq_abs (V ω)]
    exact pow_le_pow_left₀ (by positivity) hω 2
  have hmk := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun ω => sq_nonneg (V ω)) hI ((η * (n * T)) ^ 2)
  have hle : (volume : Measure Ω).real {ω | (η * (n * T)) ^ 2 ≤ V ω ^ 2} ≤ (∫ ω, V ω ^ 2) / (η * (n * T)) ^ 2 := by
    rw [le_div_iff₀ ht, mul_comm]
    exact hmk
  refine (measureReal_mono hsub).trans (hle.trans (le_of_eq ?_))
  rw [hV]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  field_simp
  ring

end Vector

section Reuse

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Reuse can break the fresh law. With `g = k Wᵀ dy` built from the same iid draw, the forward read `k W g` has energy
    exceeding the fresh prediction (p outputs, each k² s² Σ_j E g_j²) by k⁴ m ((m − 2) s⁴ + μ₄) Σ dy², at least
    k⁴ m (m − 1) s⁴ Σ dy²: the ratio 1 + (m − 2 + μ₄ / s⁴) / p is unbounded in the aspect m / p. -/
theorem reuse_excess (p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ)
    (hL : ∀ i j, MemLp (W i j) 4) (hi : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (h0 : ∀ i j, ∫ ω, W i j ω = 0) (h2 : ∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2)
    (h4 : ∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) (hp : 0 < p) :
    let G := fun ω => Ops.linearT k (fun i' j => W i' j ω) dy
    ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (G ω) i) ^ 2 =
        p * (k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (G ω j) ^ 2)) + k ^ 4 * (m * ((m - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2) ∧
      k ^ 4 * (m * (m - 1) * s ^ 4 * ∑ i, dy i ^ 2) ≤ k ^ 4 * (m * ((m - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2) := by
  intro G
  obtain ⟨-, hcol, henergy, hk4, -⟩ := transpose_reuse_action_identity_holds m p k s μ4 W dy hL hi h0 h2 h4
  refine ⟨?_, ?_⟩
  · simp only [G, henergy, hcol, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · rcases Nat.eq_zero_or_pos m with hm | hm
    · simp [hm]
    have := hk4 hp hm
    have hd : 0 ≤ ∑ i, dy i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hm' : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    have : m * (m - 1) * s ^ 4 * ∑ i, dy i ^ 2 ≤ m * ((m - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2 := by
      have : (m : ℝ) * ((m - 1) * s ^ 4) ≤ m * ((m - 2) * s ^ 4 + μ4) :=
        mul_le_mul_of_nonneg_left (by linarith) hm'
      nlinarith
    exact mul_le_mul_of_nonneg_left this (by positivity)

end Reuse

/-- A nondegenerate instance of `reuse_excess`: iid Rademacher entries on the product space, dy = e₀ and k = 1.
    The reused read's energy is m (m + p − 1) against the fresh prediction p m. -/
theorem reuse_rademacher (p : ℕ) (hp : 0 < p) :
    letI : MeasureSpace (Fin p × Fin m → ℝ) := ⟨Measure.pi fun _ => Programs.Univ.rademacher⟩
    let dy : Fin p → ℝ := fun i => if i = ⟨0, hp⟩ then 1 else 0
    let G := fun ω : Fin p × Fin m → ℝ => Ops.linearT 1 (fun i' j => ω (i', j)) dy
    ∑ i, ∫ ω, (Ops.linear 1 (fun i' j => ω (i', j)) (G ω) i) ^ 2 = m * (m + p - 1) ∧
      p * ∑ j, ∫ ω, (G ω j) ^ 2 = p * m := by
  let _ : MeasureSpace (Fin p × Fin m → ℝ) := ⟨Measure.pi fun _ => Programs.Univ.rademacher⟩
  have : IsProbabilityMeasure (volume : Measure (Fin p × Fin m → ℝ)) :=
    show IsProbabilityMeasure (Measure.pi fun _ => Programs.Univ.rademacher) from inferInstance
  intro dy G
  have hint : ∀ (q : Fin p × Fin m) (f : ℝ → ℝ), Continuous f →
      ∫ ω : Fin p × Fin m → ℝ, f (ω q) = (f 1 + f (-1)) / 2 := by
    intro q f hf
    rw [← Programs.Univ.integral_rademacher f,
      ← (measurePreserving_eval (fun _ : Fin p × Fin m => Programs.Univ.rademacher) q).map_eq,
      integral_map (measurable_pi_apply q).aemeasurable hf.aestronglyMeasurable]
    rfl
  have hb : ∀ q : Fin p × Fin m, ∀ᵐ ω : Fin p × Fin m → ℝ, ω q ∈ Set.Icc (-1 : ℝ) 1 := fun q =>
    (measurePreserving_eval (fun _ => Programs.Univ.rademacher) q).quasiMeasurePreserving.ae
      Programs.Univ.rademacher_ae
  have hL : ∀ i j, MemLp (fun ω : Fin p × Fin m → ℝ => ω (i, j)) 4 := fun i j =>
    memLp_of_bounded (hb (i, j)) (measurable_pi_apply _).aestronglyMeasurable 4
  have hi : iIndepFun (fun q : Fin p × Fin m => fun ω : Fin p × Fin m → ℝ => ω (q.1, q.2)) :=
    iIndepFun_pi (X := fun _ => id) fun _ => aemeasurable_id
  obtain ⟨h1, -⟩ := reuse_excess (m := m) p 1 1 1 (fun i j (ω : Fin p × Fin m → ℝ) => ω (i, j)) dy hL hi
    (fun i j => by simpa using hint (i, j) id continuous_id) (fun i j => by simpa using hint (i, j) (· ^ 2) (continuous_pow 2))
    (fun i j => by norm_num [hint (i, j) (· ^ 4) (continuous_pow 4)]) hp
  obtain ⟨-, hcol, -⟩ := transpose_reuse_action_identity_holds m p 1 1 1 (fun i j (ω : Fin p × Fin m → ℝ) => ω (i, j)) dy hL hi
    (fun i j => by simpa using hint (i, j) id continuous_id) (fun i j => by simpa using hint (i, j) (· ^ 2) (continuous_pow 2))
    (fun i j => by norm_num [hint (i, j) (· ^ 4) (continuous_pow 4)])
  have hdy : ∑ i, dy i ^ 2 = 1 := by simp [dy]
  have hG : ∑ j, ∫ ω, (G ω j) ^ 2 = m := by
    simp only [G, hcol, hdy, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  refine ⟨h1.trans ?_, by rw [hG]⟩
  simp only [G] at hG
  beta_reduce
  rw [hG, hdy]
  ring

end TensorEngine.RandomBackward

