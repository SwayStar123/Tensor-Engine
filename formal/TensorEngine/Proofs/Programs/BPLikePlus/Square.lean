import Mathlib.Probability.HasLaw
import TensorEngine.Proofs.ProgramsAS.Initial
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.BPLikePlus.Parity

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.Programs.IV

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)

/-- TP2 defn:BPlike [F:157-165] on executed inputs, recomputing every scalar on the flipped run. -/
def BPLikeFeedback (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ) : Prop :=
  ∀ k < K, ∀ n, ∀ᵐ q ∂(ivLaw M n μ S),
    let V := q.1
    let W := q.2
    let V' := fun j i => if ro i then -V j i else V j i
    ∀ j, inpV σ φ ψ V' (gvarsV mat tr σ φ ψ n V' k W) j =
      pm (tr k) * inpV σ φ ψ V (gvarsV mat tr σ φ ψ n V k W) j

/-- Signed Nonlin⁺ and Moment maps give the semantic parity on the actual run. -/
theorem bplikeFeedback_of_signed (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
    (ro : Fin d → Bool) (scalarOdd : ℕ → Bool) (K : ℕ)
    (hp : SignedMomentFeedback (width := fun k => d + k) φ ψ (oddV ro tr) scalarOdd tr K) :
    BPLikeFeedback mat tr σ φ ψ μ S ro K := by
  sorry

variable (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

local notation "Z" => zV mat tr σ φ ψ μ (CFC.sqrt S) K
local notation "α" => momLimV mat tr σ φ ψ μ (CFC.sqrt S) K

/-- Restrict a full user row to the Gaussian inputs and the first b matrix outputs. -/
def rowPrefix {K b : ℕ} (hb : b ≤ K) (u : Fin (d + K) → ℝ) : Fin (d + b) → ℝ :=
  fun i => u (Fin.castLE (Nat.add_le_add_left hb d) i)

/-- The input of a multiplication in TP2's covariance recursion, including its per-use scale. -/
def populationInput (a : ℕ → ℝ) (k : Fin K) (u : Fin (d + K) → ℝ) : ℝ :=
  σ k * φ k (fun b => a b) (rowPrefix k.isLt.le u)

local notation "X" => populationInput σ φ K α

/-- The readout reflection preserves the joint sampling law, including correlated readouts. -/
theorem ivLaw_readout_reflection (ro : Fin d → Bool) (hμ : ∀ i, ro i = true → μ i = 0)
    (hS : ∀ i j, ro i ≠ ro j → S i j = 0) (n : ℕ) :
    MeasurePreserving (fun q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ) =>
      ((fun j i => if ro i then -(q.1 j i) else q.1 j i), q.2))
      (ivLaw M n μ S) (ivLaw M n μ S) := by
  sorry

/-- A matrix output acquires its orientation sign when the sampled readouts are reflected. -/
theorem gvarsV_readout_reflection (ro : Fin d → Bool) (hBP : BPLikeFeedback mat tr σ φ ψ μ S ro K)
    (n : ℕ) : ∀ᵐ q ∂(ivLaw M n μ S), ∀ j,
      gvarsV mat tr σ φ ψ n (fun l i => if ro i then -(q.1 l i) else q.1 l i) K q.2 j =
        flipB tr (gvarsV mat tr σ φ ψ n q.1 K q.2 j) := by
  sorry

/-- ZMoment expressed on the full row, including a terminal moment after the last multiplication. -/
theorem momLimV_eq_row_expect (hφ : JointPLV φ) (hψ : JointPLV ψ) {b : ℕ} (hb : b ≤ K) :
    α b = ∫ ξ, ψ b (fun t => α t) (rowPrefix hb (Z ξ)) ∂(stdPi (d + K)) := by
  sorry

private theorem inpV_from_full_row (k : Fin K) {n : ℕ} (V : Fin n → Fin d → ℝ)
    (W : Idx M n → ℝ) (j : Fin n) :
    σ k * φ k (fun b => momV ψ V (gvarsV mat tr σ φ ψ n V K W) b)
      (rowPrefix k.isLt.le (Fin.append (V j) (gvarsV mat tr σ φ ψ n V K W j))) =
    inpV σ φ ψ V (gvarsV mat tr σ φ ψ n V k W) j := by
  let G := fun a => gvarsV mat tr σ φ ψ n V a W
  -- Each snoc preserves every coordinate of the earlier execution.
  have hprefix {a b : ℕ} (h : a ≤ b) (l : Fin n) (r : Fin a) :
      G b l (Fin.castLE h r) = G a l r := by
    induction b, h using Nat.le_induction with
    | base => rfl
    | succ b hb ih =>
      change gvarsV mat tr σ φ ψ n V (b + 1) W l (Fin.castSucc (Fin.castLE hb r)) = _
      rw [gvarsV, Fin.snoc_castSucc]
      exact ih
  -- Each moment reads only earlier moments and the corresponding prefix of the row.
  have moments : ∀ b, b ≤ k.val → momV ψ V (G K) b = momV ψ V (G k) b := by
    intro b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      rw [momV_eq V (G K) b, momV_eq V (G k) b, dif_pos (hb.trans k.isLt.le), dif_pos hb]
      refine congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun l _ => ?_)
      exact congrArg₂ (ψ b) (funext fun c => ih c c.isLt (c.isLt.le.trans hb))
        (congrArg (Fin.append (V l)) (funext fun c => hprefix k.isLt.le l (Fin.castLE hb c)))
  unfold rowPrefix inpV
  rw [append_castLE]
  exact congrArg (fun x : ℝ => σ k * x) (congrArg₂ (φ k)
    (funext fun b => moments b b.isLt.le) (congrArg (Fin.append (V j)) (funext (hprefix k.isLt.le j))))

/-- Every earlier opposite output has zero mixed moment with the new input under the limiting row law. -/
theorem opposite_output_input_zero (ro : Fin d → Bool) (hμ : ∀ i, ro i = true → μ i = 0)
    (hS : ∀ i j, ro i ≠ ro j → S i j = 0) (hφ : JointPLV φ) (hψ : JointPLV ψ)
    (hBP : BPLikeFeedback mat tr σ φ ψ μ S ro K) (i k : Fin K) (hik : i < k)
    (hm : mat i = mat k) (ht : tr i ≠ tr k) :
    (∫ ξ, Z ξ (Fin.natAdd d i) * X k (Z ξ) ∂(stdPi (d + K))) = 0 := by
  let f (m : Fin K → ℝ) (u : Fin (d + K) → ℝ) :=
    u (Fin.natAdd d i) * (σ k * φ k (fun b => m (Fin.castLE k.isLt.le b)) (rowPrefix k.isLt.le u))
  -- Select the register and row coordinates read by φ at use k.
  let idx : Fin (k.val + (d + k.val)) → Fin (K + (d + K)) :=
    Fin.append (fun b : Fin k => Fin.castAdd (d + K) (Fin.castLE k.isLt.le b))
      (fun c => Fin.natAdd K (Fin.castLE (Nat.add_le_add_left k.isLt.le d) c))
  obtain ⟨L, p, hpl⟩ := hφ k
  have hslice := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ (w : Fin (K + (d + K)) → ℝ) => w (idx r)) (fun r => GenX.plx_coord (idx r))
  have hinput : GenX.Plx (fun w : Fin (K + (d + K)) → ℝ =>
      φ k (fun b => w (Fin.castAdd (d + K) (Fin.castLE k.isLt.le b)))
        (rowPrefix k.isLt.le (fun c => w (Fin.natAdd K c)))) := by
    simpa only [idx, rowPrefix, Fin.append_left, Fin.append_right] using hslice
  have hf : GenX.Plx (fun w : Fin (K + (d + K)) → ℝ =>
      f (fun b => w (Fin.castAdd (d + K) b)) (fun c => w (Fin.natAdd K c))) :=
    (GenX.plx_coord (Fin.natAdd K (Fin.natAdd d i))).mul ((GenX.plx_const (σ k)).mul hinput)
  obtain ⟨Lf, pf, hfpl⟩ := hf.pl
  let c := ∫ ξ, Z ξ (Fin.natAdd d i) * X k (Z ξ) ∂(stdPi (d + K))
  let avg (n : ℕ) (q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) :=
    (∑ j, gvarsV mat tr σ φ ψ n q.1 K q.2 j i *
      inpV σ φ ψ q.1 (gvarsV mat tr σ φ ψ n q.1 k q.2) j) / n
  -- The full joint test computes the executed mixed statistic at every width.
  have hrate := (ProgramsAS.iv_master_complete mat tr σ μ S K hφ hψ).2.1 f Lf pf hfpl
  have hcv : CvP (fun n => ivLaw M n μ S) avg c := by
    refine CvP.congr (fun n q => ?_) (hrate.of_subset Rate.rateIdeal_invSqRate.null)
    refine congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun j _ => ?_)
    simp only [f, Fin.append_right]
    exact congrArg (fun x : ℝ => gvarsV mat tr σ φ ψ n q.1 K q.2 j i * x)
      (inpV_from_full_row mat tr σ φ ψ K k q.1 q.2 j)
  let reflect (n : ℕ) (q : (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) :=
    ((fun j i => if ro i then -(q.1 j i) else q.1 j i), q.2)
  have hpres (n : ℕ) : MeasurePreserving (reflect n) (ivLaw M n μ S) (ivLaw M n μ S) :=
    ivLaw_readout_reflection μ S ro hμ hS n
  -- Opposite orientations give opposite signs to the two factors on the reflected run.
  have hodd (n : ℕ) : ∀ᵐ q ∂(ivLaw M n μ S), avg n (reflect n q) = -avg n q := by
    filter_upwards [gvarsV_readout_reflection mat tr σ φ ψ μ S K ro hBP n, hBP k k.isLt n] with q hg hx
    dsimp only [avg, reflect]
    rw [← neg_div, ← Finset.sum_neg_distrib]
    refine congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun j _ => ?_)
    rw [hg j, hx j, flipB_apply]
    cases hi : tr i <;> cases hk : tr k <;> simp [pm, hi, hk] at ht ⊢
  -- Invariance gives limit c for the negative statistic, whose limit is also -c.
  have href := CvP.transport (fun n => (hpres n).measurable) (fun n => (hpres n).map_eq) hcv
  have hneg : CvP (fun n => ivLaw M n μ S) (fun n q => -avg n q) c :=
    CvP.congr_ae (Eventually.of_forall hodd) href
  change c = 0
  linarith only [hneg.unique (hcv.comp (fun x => -x) continuous_neg.continuousAt)]

/-- The centered Gaussian hat of an original multiplication in the initial-vector encoding. -/
abbrev outputHat (k : Fin K) :=
  GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ (CFC.sqrt S) φ)
    (encPsi μ (CFC.sqrt S) ψ) (d + K) (d + k.val)

/-- The scaled input used in the encoded normal equations is the user's Nonlin⁺ at its moment limits. -/
theorem encoded_xStar_eq (k : Fin K) (ξ : Fin (d + K) → ℝ) :
    GenX.xStar (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ (CFC.sqrt S) ψ)
      (φ := encPhi μ (CFC.sqrt S) φ) (d + K) (d + k.val) ξ = X k (Z ξ) := by
  sorry

local notation "H" => outputHat mat tr σ φ ψ μ S K

/-- The zero fit solves the square normal equations inductively, including at zero pivots. -/
theorem output_eq_hat_of_orthogonal (hφ : JointPLV φ)
    (hz : ∀ i k : Fin K, i < k → mat i = mat k → tr i ≠ tr k →
      (∫ ξ, Z ξ (Fin.natAdd d i) * X k (Z ξ) ∂(stdPi (d + K))) = 0) :
    ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ := by
  have hnormal := GenX.zdot_identification (encMat mat d) (encTr tr d) (encSig σ d)
    (encPsi μ (CFC.sqrt S) ψ) (jointPL_encPhi μ (CFC.sqrt S) hφ) (d + K)
  -- Decoding applies the affine input map only to the first d coordinates.
  have hread (k : Fin K) (ξ : Fin (d + K) → ℝ) : Z ξ (Fin.natAdd d k) =
      GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ (CFC.sqrt S) φ) (d + K)
        (thetaV mat tr σ φ ψ μ (CFC.sqrt S) K (d + K)) ξ (Fin.natAdd d k) := by
    unfold zV encRow
    rw [dif_neg (not_lt.2 (by simp)), eg, dif_pos (Fin.natAdd d k).isLt]
  suffices step : ∀ s (hs : s < K) (ξ : Fin (d + K) → ℝ),
      Z ξ (Fin.natAdd d ⟨s, hs⟩) = H ⟨s, hs⟩ ξ from fun k => step k k.isLt
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro hs ξ
    have fit := (hnormal.2.2 (d + s) (Nat.add_lt_add_left hs d)).2.2.1
    -- The zero coefficient vector solves each opposite-class normal equation.
    have hout := fit (fun _ => 0) (by
      intro t ht hclass
      simp only [zero_mul, ite_self, Finset.sum_const_zero]
      obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hclass
      -- An encoded input seed uses a matrix label disjoint from every program label.
      have hdt : d ≤ t := by
        by_contra! hseed
        rw [encMat_lt mat hseed, encMat_ge mat (Nat.le_add_right d s)] at hm
        exact natAdd_ne_castAdd _ _ hm
      obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hdt
      have hrs : r < s := by omega
      have hrK := hrs.trans hs
      simp only [encMat_ge mat (Nat.le_add_right d _), Nat.add_sub_cancel_left, Fin.castAdd_inj] at hm
      simp only [encTr_ge tr (Nat.le_add_right d _), Nat.add_sub_cancel_left] at htr
      -- Earlier hats equal their outputs, so the right hand side is the given mixed moment.
      calc
        0 = ∫ η, Z η (Fin.natAdd d ⟨r, hrK⟩) * X ⟨s, hs⟩ (Z η) ∂(stdPi (d + K)) :=
          (hz ⟨r, hrK⟩ ⟨s, hs⟩ hrs hm htr).symm
        _ = _ := integral_congr_ae (Eventually.of_forall fun η => congrArg₂ (· * ·)
          (ih r hrs hrK η) (encoded_xStar_eq mat tr σ φ ψ μ S K ⟨s, hs⟩ η).symm)) ξ
    exact (hread ⟨s, hs⟩ ξ).trans (by simpa only [zero_mul, ite_self, Finset.sum_const_zero, add_zero] using hout)

/-- The covariance cases of eqn:selfParamExtendedMuSigma [F:316-331] in the user's row coordinates. -/
structure ExtendedCovariance (a : ℕ → ℝ) (cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ) : Prop where
  psd : cov.PosSemidef
  inputs : ∀ i j : Fin d, cov (Fin.castAdd K i) (Fin.castAdd K j) = S i j
  mixed : ∀ (i : Fin d) (t : Fin K), cov (Fin.castAdd K i) (Fin.natAdd d t) = 0
  matmuls : ∀ i j : Fin K, cov (Fin.natAdd d i) (Fin.natAdd d j) = if mat i = mat j ∧ tr i = tr j then
    ∫ u, populationInput σ φ K a i u * populationInput σ φ K a j u ∂(ivRow (Fin.append μ 0) cov) else 0

/-- An affine row of initial inputs and Gaussian hats has TP2's possibly singular Gaussian law. -/
theorem gaussian_law_of_output_hats
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ) :
    ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ, cov.PosSemidef ∧
      HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K)) := by
  sorry

/-- The encoded hat covariance gives exactly the input, mixed and same-orientation covariance blocks. -/
theorem extendedCovariance_of_output_hats (hS : S.PosSemidef) (hφ : JointPLV φ)
    (hh : ∀ (k : Fin K) ξ, Z ξ (Fin.natAdd d k) = H k ξ)
    {cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ} (hcov : cov.PosSemidef)
    (hlaw : HasLaw Z (ivRow (Fin.append μ 0) cov) (stdPi (d + K))) :
    ExtendedCovariance mat tr σ φ μ S K α cov := by
  sorry

end TensorEngine.Programs.IV
