/- P154 B0 and the probabilistic half of B2, for `PNInitHolder` at Gaussian init. The L blocks' init matrices form one
   coordinate vector (`blocks`), and the network's padded init maps are the canonical maps `Fcan` of those coordinates
   (`Fpad_eq_Fcan`), so the init law enters only through the law of that vector, the product Gaussian `gaussPi`. Two
   facts about it drive the one-layer step: a block of coordinates that a function of the others does not read is a
   fresh standard Gaussian matrix independent of it, integrated last (`lintegral_fresh`), and a standard Gaussian
   matrix applied to a fixed vector b is |b| times a standard Gaussian vector (`act_law`). -/
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.InitMoments
import TensorEngine.Proofs.TrainedRules.WitnessSpace

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Trained.Witness

/-- The coordinates of L blocks' init matrices: entry (l, i, j) of block l's first (m x n) or second (n x m) matrix. -/
abbrev BlkIdx (L n m : ℕ) := (Fin L × Fin m × Fin n) ⊕ (Fin L × Fin n × Fin m)

/-- A coordinate's place in the order A_0, B_0, A_1, B_1, …: 2l for block l's first matrix, 2l + 1 for its second. -/
def rank {L n m : ℕ} : BlkIdx L n m → ℕ
  | .inl c => 2 * c.1
  | .inr c => 2 * c.1 + 1

@[simp] theorem rank_inl {L n m : ℕ} (c : Fin L × Fin m × Fin n) : rank (.inl c : BlkIdx L n m) = 2 * c.1 := rfl

@[simp] theorem rank_inr {L n m : ℕ} (c : Fin L × Fin n × Fin m) : rank (.inr c : BlkIdx L n m) = 2 * c.1 + 1 := rfl

/-- The coordinates before place t. -/
def past (L n m t : ℕ) : Finset (BlkIdx L n m) := univ.filter fun c => rank c < t

/-- Φ reads only the coordinates in S. -/
def ReadsOnly {ι α : Type} (S : Finset ι) (Φ : (ι → ℝ) → α) : Prop :=
  ∀ ω ω' : ι → ℝ, (∀ s ∈ S, ω s = ω' s) → Φ ω = Φ ω'

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's first matrix read from the coordinates: sd Z with Z the coordinates (l, ·, ·). -/
def cA (N : ℝ) {L : ℕ} (ω : BlkIdx L (n N) (m N) → ℝ) (l : Fin L) : Fin (m N) → Fin (n N) → ℝ :=
  fun i j => (M.Wa l).sd N * ω (.inl (l, i, j))

/-- Block l's second matrix read from the coordinates. -/
def cB (N : ℝ) {L : ℕ} (ω : BlkIdx L (n N) (m N) → ℝ) (l : Fin L) : Fin (n N) → Fin (m N) → ℝ :=
  fun i j => (M.Wb l).sd N * ω (.inr (l, i, j))

/-- Block l's hidden vector relu(A_l N(y)) on the coordinates. -/
noncomputable def cH (N : ℝ) {L : ℕ} (ω : BlkIdx L (n N) (m N) → ℝ) (l : Fin L) (y : Fin (n N) → ℝ) :
    Fin (m N) → ℝ :=
  reluV (Ops.linear ((M.Wa l).kf N) (M.cA N ω l) (Ops.rmsnorm M.eps y))

/-- Block l's branch B_l relu(A_l N(y)) on the coordinates. -/
noncomputable def cU (N : ℝ) {L : ℕ} (ω : BlkIdx L (n N) (m N) → ℝ) (l : Fin L) (y : Fin (n N) → ℝ) :
    Fin (n N) → ℝ :=
  Ops.linear ((M.Wb l).kf N) (M.cB N ω l) (M.cH N ω l y)

/-- The canonical init maps on the block coordinates: F_l(y) = y + k B_l relu(A_l N(y)) for l < L, the identity
    after. They read M's multipliers, standard deviations and ε, and no random quantity of M. -/
noncomputable def Fcan (N : ℝ) (L : ℕ) (ω : BlkIdx L (n N) (m N) → ℝ) (l : ℕ) (y : Fin (n N) → ℝ) :
    Fin (n N) → ℝ :=
  if h : l < L then fun i => y i + M.kres N * M.cU N ω ⟨l, h⟩ y i else y

end PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

/-- The L blocks' Gaussian init matrices at a draw, as one coordinate vector. -/
def blocks (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ) (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ)
    (L : ℕ) (N : ℝ) (ω : Ω N) : BlkIdx L (n N) (m N) → ℝ
  | .inl c => Za c.1 N c.2.1 c.2.2 ω
  | .inr c => Zb c.1 N c.2.1 c.2.2 ω

/-- **The network's padded init maps are the canonical maps of its block coordinates**, at every draw. -/
theorem Fpad_eq_Fcan {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ} (hg : PNIsGauss M Lb Ze Za Zb Zo) (N : ℝ) (ω : Ω N) :
    M.Fpad (Lb N) N ω = M.Fcan N (Lb N) (blocks Za Zb (Lb N) N ω) := by
  obtain ⟨-, ha, hb, -⟩ := hg
  funext l y
  by_cases hl : l < Lb N
  · have eA : (M.Wa l).W0' N ω = M.cA N (blocks Za Zb (Lb N) N ω) ⟨l, hl⟩ :=
      funext fun i => funext fun j => ha N l hl i j ω
    have eB : (M.Wb l).W0' N ω = M.cB N (blocks Za Zb (Lb N) N ω) ⟨l, hl⟩ :=
      funext fun i => funext fun j => hb N l hl i j ω
    simp only [PNNet.Fpad, PNNet.Fcan, hl, ↓reduceIte, ↓reduceDIte]
    funext i
    simp only [PNNet.Fi, PNNet.bb, PNNet.bh, PNNet.ba, PNNet.bu, PNNet.linAt, PNNet.cU, PNNet.cH, eA, eB]
  · simp only [PNNet.Fpad, PNNet.Fcan, hl, ↓reduceIte, ↓reduceDIte]

/-! ### the product Gaussian -/

variable {ι κ : Type} [Fintype ι] [DecidableEq ι] [Fintype κ]

/-- The coordinates along an injection are again iid standard Gaussian. -/
theorem gaussPi_map_restrict {e : κ → ι} (he : Function.Injective e) :
    (gaussPi ι).map (fun ω q => ω (e q)) = gaussPi κ := by
  have hi : iIndepFun (fun q (ω : ι → ℝ) => ω (e q)) (gaussPi ι) := (iIndep_coord (ι := ι)).precomp he
  rw [(iIndepFun_iff_map_fun_eq_pi_map fun q => (measurable_pi_apply (e q)).aemeasurable).1 hi]
  exact congrArg Measure.pi (funext fun q => (hasLaw_coord (e q)).map_eq)

/-- **A fresh block is integrated last**: if Φ reads only S and the block e avoids S, the block's coordinates are a
    standard Gaussian matrix independent of Φ. -/
theorem lintegral_fresh {α : Type} [MeasurableSpace α] (S : Finset ι) {e : κ → ι} (he : Function.Injective e)
    (hS : ∀ q, e q ∉ S) {Φ : (ι → ℝ) → α} (hΦ : Measurable Φ) (hd : ReadsOnly S Φ) {f : α × (κ → ℝ) → ℝ≥0∞}
    (hf : Measurable f) :
    ∫⁻ ω, f (Φ ω, fun q => ω (e q)) ∂gaussPi ι = ∫⁻ ω, ∫⁻ G, f (Φ ω, G) ∂gaussPi κ ∂gaussPi ι := by
  have hR : Measurable fun ω : ι → ℝ => fun q => ω (e q) := measurable_pi_iff.2 fun q => measurable_pi_apply (e q)
  have hdis : Disjoint S (univ.image e) := Finset.disjoint_left.2 fun s hs hs' => by
    obtain ⟨q, -, rfl⟩ := Finset.mem_image.1 hs'
    exact hS q hs
  have hind : IndepFun Φ (fun ω q => ω (e q)) (gaussPi ι) :=
    indep_of_depends_on S (univ.image e) hdis Φ _ hΦ hR hd fun ω ω' h =>
      funext fun q => h _ (Finset.mem_image_of_mem e (Finset.mem_univ q))
  have hmap := hind.map_prod_eq_prod_map_map hΦ.aemeasurable hR.aemeasurable
  rw [gaussPi_map_restrict he] at hmap
  calc ∫⁻ ω, f (Φ ω, fun q => ω (e q)) ∂gaussPi ι
      = ∫⁻ z, f z ∂(gaussPi ι).map (fun ω => (Φ ω, fun q => ω (e q))) := (lintegral_map hf (hΦ.prodMk hR)).symm
    _ = ∫⁻ a, ∫⁻ G, f (a, G) ∂gaussPi κ ∂(gaussPi ι).map Φ := by
      rw [hmap]
      exact lintegral_prod f hf.aemeasurable
    _ = _ := lintegral_map hf.lintegral_prod_right' hΦ

/-- **A standard Gaussian n x m matrix applied to a fixed b ∈ ℝ^m is |b| g with g ~ N(0, I_n).** -/
theorem act_law {n m : ℕ} (b : Fin m → ℝ) :
    (gaussPi (Fin n × Fin m)).map (fun G i => ∑ j, G (i, j) * b j) =
      (Programs.stdPi n).map (fun g => Real.sqrt (sqLen b) • g) := by
  classical
  let A : Matrix (Fin n) (Fin n × Fin m) ℝ := Matrix.of fun i c => if c.1 = i then b c.2 else 0
  let B : Matrix (Fin n) (Fin n) ℝ := Real.sqrt (sqLen b) • (1 : Matrix (Fin n) (Fin n) ℝ)
  have hAB : A * A.transpose = B * B.transpose := by
    ext i i'
    rw [Matrix.mul_apply, Matrix.mul_apply]
    simp only [A, B, Matrix.transpose_apply, Matrix.of_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul,
      Fintype.sum_prod_type, mul_ite, ite_mul, mul_zero, zero_mul, mul_one, Finset.sum_ite_eq, Finset.mem_univ,
      ite_true]
    rw [Finset.sum_comm]
    by_cases h : i = i'
    · subst h
      simp [← sq, sqLen, Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (b j))]
    · simp [h, Ne.symm h]
  have hA : (fun G : Fin n × Fin m → ℝ => Matrix.mulVec A G) = fun G i => ∑ j, G (i, j) * b j := by
    funext G i
    simp only [A, Matrix.mulVec, dotProduct, Matrix.of_apply, Fintype.sum_prod_type, ite_mul, zero_mul]
    rw [Finset.sum_comm]
    simp [mul_comm]
  have hB : (fun g : Fin n → ℝ => Matrix.mulVec B g) = fun g => Real.sqrt (sqLen b) • g := by
    funext g
    simp only [B, Matrix.smul_mulVec, Matrix.one_mulVec]
  have h := Blocks.map_rows_eq A B hAB
  rw [hA, hB] at h
  exact h

end TensorEngine.Rules.TrainedDeep
