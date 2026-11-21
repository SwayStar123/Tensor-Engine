import TensorEngine.Proofs.ProgramsModes.Feedback
import TensorEngine.Proofs.ProgramsAS.Initial

open MeasureTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

/-- The initial-vector modes are on the actual independent pair of Gaussian inputs and matrices. -/
def initialRowModel :
    RowModel (fun n => (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) (Fin (d + K) → ℝ) id (K + (d + K)) where
  law n := IV.ivLaw M n μ S
  row n q i :=
    let G := IV.gvarsV mat tr σ φ ψ n q.1 K q.2
    Fin.append (fun b : Fin K => IV.momV ψ q.1 G b) (Fin.append (q.1 i) (G i))
  noise := stdPi (d + K)
  limitRow ξ := Fin.append (fun b : Fin K => IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K b)
    (IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ)
  law_prob _ := inferInstance
  noise_prob := inferInstance

/-- Discard the synthetic prefix moments and read the affine Gaussian inputs from the encoded history. -/
def decodeInitialRow (v : Fin ((d + K) + (d + K)) → ℝ) : Fin (K + (d + K)) → ℝ :=
  Fin.append (fun b : Fin K => v (Fin.castAdd (d + K) (Fin.natAdd d b)))
    (IV.encRow μ (CFC.sqrt S) (fun j => v (Fin.natAdd (d + K) j)) K)

/-- A joint test of the decoded row is PL on the encoded moment and vector coordinates. -/
theorem decodeInitialRow_pl {f : (Fin (K + (d + K)) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    ∃ L' p', Limits.PseudoLipschitz (f ∘ decodeInitialRow μ S K) L' p' := by
  have hprefix (v : Fin ((d + K) + (d + K)) → ℝ) :
      (fun b : Fin K => eg (fun j => v (Fin.castAdd (d + K) j)) (d + b)) =
        fun b => v (Fin.castAdd (d + K) (Fin.natAdd d b)) :=
    funext fun b => eg_of_lt _ (Fin.natAdd d b)
  have hg := (IV.plx_enc μ (CFC.sqrt S) (K := K) (h := fun m u => f (Fin.append m u)) (L := L) (p := p)
    (by simpa only [Fin.append_castAdd_natAdd] using hf)).pl
  simpa only [decodeInitialRow, Function.comp_def, hprefix] using hg

/-- One decoder works pointwise at finite width and on the identical Gaussian limit seed. -/
theorem initialRows_decode :
    let encoded := feedbackRowModel (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d)
      (IV.encPhi μ (CFC.sqrt S) φ) (IV.encPsi μ (CFC.sqrt S) ψ) (d + K)
    (∀ n (W : Idx (M + d) n → ℝ) i, decodeInitialRow μ S K (encoded.row n W i) =
      (initialRowModel mat tr σ φ ψ μ S K).row n (IV.vOf μ (CFC.sqrt S) W, IV.restr W) i) ∧
    ∀ ξ, decodeInitialRow μ S K (encoded.limitRow ξ) = (initialRowModel mat tr σ φ ψ μ S K).limitRow ξ := by
  sorry

variable {φ ψ} (hφ : IV.JointPLV φ) (hψ : IV.JointPLV ψ)
include hφ hψ

/-- Exchangeability descends through the exact joint encoding of vectors and matrices (P67 R1). -/
theorem initialRows_symmetric : (initialRowModel mat tr σ φ ψ μ S K).SymmetricRows := by
  let D := initialRowModel mat tr σ φ ψ μ S K
  let A := CFC.sqrt S
  let E := feedbackRowModel (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d)
    (IV.encPhi μ A φ) (IV.encPsi μ A ψ) (d + K)
  let decode := decodeInitialRow μ S K
  have hE : E.SymmetricRows :=
    feedbackRows_symmetric (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (d + K)
      (IV.jointPL_encPhi μ A hφ) (IV.jointPL_encPsi μ A hψ)
  obtain ⟨hfinite, hlimit⟩ := initialRows_decode mat tr σ φ ψ μ S K
  -- Prove measurability on the entire input space, including pairs outside the Gaussian support.
  have hrow (n : ℕ) : Measurable (D.row n) := by
    let G := fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => IV.gvarsV mat tr σ φ ψ n q.1 K q.2
    have hψm := IV.measurable_of_jointPLV hψ
    have hg : Measurable G := IV.measurable_gvarsV mat tr σ hψm (IV.measurable_of_jointPLV hφ) K
    have hm : Measurable (fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
        fun b : Fin K => IV.momV ψ q.1 (G q) b) :=
      measurable_pi_iff.2 fun b => IV.measurable_momV hψm measurable_fst hg b
    refine measurable_pi_iff.2 fun i => ?_
    have hi : Measurable (fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) => Fin.append (q.1 i) (G q i)) :=
      (Fin.continuous_append d K).measurable.comp (((measurable_pi_apply i).comp measurable_fst).prodMk
        ((measurable_pi_apply i).comp hg))
    exact (Fin.continuous_append K (d + K)).measurable.comp (hm.prodMk hi)
  -- Each coordinate projection gives a PL test of the decoder.
  have hd : Measurable decode := by
    refine measurable_pi_iff.2 fun j => ?_
    obtain ⟨_, _, hj⟩ := decodeInitialRow_pl μ S K (pseudoLipschitz_coord j)
    exact hj.continuous.measurable
  have hlim : decode ∘ E.limitRow = D.limitRow := funext hlimit
  change D.SymmetricRows
  refine ⟨hrow, ?_, ?_, ?_⟩
  · rw [← hlim]
    exact hd.comp hE.measurable_limit
  · intro f L p hf
    obtain ⟨L', p', hg⟩ := decodeInitialRow_pl μ S K hf
    rw [← hlim]
    exact hE.integrable_limit (f ∘ decode) L' p' hg
  · intro n
    let split := fun W : Idx (M + d) n → ℝ => (IV.vOf μ A W, IV.restr W)
    have hs : Measurable split := IV.measurable_encSplit μ A
    have hsplit : (E.law n).map split = D.law n := by
      change (matsLaw (M + d) n).map (fun W => (IV.vOf μ A W, IV.restr W)) = IV.ivLaw M n μ S
      rw [IV.map_encSplit, IV.ivLaw, IV.ivRow_eq]
    let rows (x : Fin n → Fin ((d + K) + (d + K)) → ℝ) (i : Fin n) := decode (x i)
    have hrows : Measurable rows := measurable_pi_iff.2 fun i => hd.comp (measurable_pi_apply i)
    -- Splitting the seed or decoding the executed array gives the same initial rows.
    have hcomp : D.row n ∘ split = rows ∘ E.row n :=
      funext fun W => funext fun i => (hfinite n W i).symm
    let ν := (E.law n).map (E.row n)
    have hmap : (D.law n).map (D.row n) = ν.map rows := calc
      (D.law n).map (D.row n) = ((E.law n).map split).map (D.row n) :=
        congrArg (Measure.map (D.row n)) hsplit.symm
      _ = (E.law n).map (D.row n ∘ split) := Measure.map_map (hrow n) hs
      _ = (E.law n).map (rows ∘ E.row n) := by rw [hcomp]
      _ = ν.map rows := (Measure.map_map hrows (hE.measurable_row n)).symm
    rw [hmap]
    intro π
    let perm {α : Type} (x : Fin n → α) (i : Fin n) := x (π i)
    have hp (α : Type) [MeasurableSpace α] : Measurable (perm (α := α)) :=
      measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
    -- The rowwise decoder commutes with reindexing, so the encoded permutation law applies.
    calc
      (ν.map rows).map perm = ν.map (perm ∘ rows) := Measure.map_map (hp _) hrows
      _ = ν.map (rows ∘ perm) := rfl
      _ = (ν.map perm).map rows := (Measure.map_map hrows (hp _)).symm
      _ = ν.map rows := congrArg (Measure.map rows) (hE.exchangeable n π)

/-- The Gaussian-pair pushforward transfers each row's PL integral through the exact decoder. -/
theorem initialRows_integrable : (initialRowModel mat tr σ φ ψ μ S K).IntegrableRows := by
  intro f L p hf n i
  let D := initialRowModel mat tr σ φ ψ μ S K
  let A := CFC.sqrt S
  let split := fun W : Idx (M + d) n → ℝ => (IV.vOf μ A W, IV.restr W)
  have hsplit : MeasurePreserving split (matsLaw (M + d) n) (D.law n) := by
    refine ⟨IV.measurable_encSplit μ A, ?_⟩
    change (matsLaw (M + d) n).map (fun W => (IV.vOf μ A W, IV.restr W)) = IV.ivLaw M n μ S
    rw [IV.map_encSplit, IV.ivLaw, IV.ivRow_eq]
  obtain ⟨L', p', hg⟩ := decodeInitialRow_pl μ S K hf
  let E := feedbackRowModel (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d)
    (IV.encPhi μ A φ) (IV.encPsi μ A ψ) (d + K)
  -- The encoded row law is the Gaussian law of all M + d matrices.
  have hi : Integrable (fun W => f (decodeInitialRow μ S K (E.row n W i))) (matsLaw (M + d) n) :=
    feedbackRows_integrable (IV.encMat mat d) (IV.encTr tr d) (IV.encSig σ d) (d + K)
      (IV.jointPL_encPhi μ A hφ) (IV.jointPL_encPsi μ A hψ) (f ∘ decodeInitialRow μ S K) L' p' hg n i
  have hF := hf.continuous.measurable.comp ((measurable_pi_apply i).comp
    ((initialRows_symmetric mat tr σ μ S K hφ hψ).measurable_row n))
  -- Pull the integrability goal back along the Gaussian seed split.
  apply (hsplit.integrable_comp hF.aestronglyMeasurable).mp
  -- The decoder identifies the two scalar tests at each seed.
  refine hi.congr (ae_of_all (matsLaw (M + d) n) fun W => ?_)
  have hrow : decodeInitialRow μ S K (E.row n W i) = D.row n (split W) i :=
    (initialRows_decode mat tr σ φ ψ μ S K).1 n W i
  exact congrArg f hrow

/-- Transfer every mean power through the finite-width encoding before taking a width coupling. -/
theorem initialAverage_powerMeans : (initialRowModel mat tr σ φ ψ μ S K).PowerMeans := by
  sorry

/-- P68 (4)–(5) for a PL read of the actual initial vectors, G-vars and moments. -/
theorem initialAverage_complete : (initialRowModel mat tr σ φ ψ μ S K).CompleteAverages := by
  have hc := (ProgramsAS.iv_master_complete mat tr σ μ S K hφ hψ).2.1
  intro f L p hf
  apply hc (fun m u => f (Fin.append m u)) L p
  simpa only [Fin.append_castAdd_natAdd] using hf

/-- Gaussian input modes (P67 Theorem 1, P68 (5), TP3 [N:54], [X:11-32], [X:103-116], [X:148-161]). -/
theorem netsor_initial_vectors_modes : (initialRowModel mat tr σ φ ψ μ S K).Modes :=
  (initialRowModel mat tr σ φ ψ μ S K).modes_of_estimates tendsto_id
    (initialRows_symmetric mat tr σ μ S K hφ hψ) (initialRows_integrable mat tr σ μ S K hφ hψ)
    (initialAverage_powerMeans mat tr σ μ S K hφ hψ)
    (initialAverage_complete mat tr σ μ S K hφ hψ)

#print axioms netsor_initial_vectors_modes

end TensorEngine.ProgramsModes
