/- Rectangular-class Ż (definitions). The class-level objects of a block program's embedded limit
   (`Blocks.emb`, `thetaStarG` of the square program with one m × m matrix per (w, row channel, column channel)).

   For a use k of the dense matrix w (dO w × dI w blocks), the embedded instruction (k; a, b) = `eIdx k a b` applies the
   square block (a, b) of w (output channel a, input channel b) with scale s_w = 1/√(dI w) (`eσ`), and an earlier use t
   of w in the other orientation contributes the pairs (t; b, a), the transposed block. Per input channel b the inputs
   of k's class form their own Gram-Schmidt recursion (`bGram`, `bChol`, `bDir`, `bRes`); the opposite side is
   summed over the output channels (`cGram`: the class-normalised Gram, average over the outD k channels), its
   Gram-Schmidt recursion (`cChol`, `cDir`) and its Gaussians (`bGauss` the Gaussian part of channel b of t's output,
   `cXi` standardised by `cChol`); `cZdotC` the class-level coefficient. The factor of w is κ = 1/√(m dI) in both
   orientations. In the embedded limit the Ż term of channel a of k is `bZdot`: the embedded row map's Ż terms summed
   over the input channels b, i.e. the Ż of the Gram-Schmidt residual of k's input, not the whole coherent part (which also carries the earlier same-class uses' Ż terms through the
   Cholesky factor).
   * `Channel`, `Coef`: `rect_res_channel`, `rect_zdot_coef` (the Ż term is Σ_t bZdotC_t D_t over the earlier opposite
     uses with class-filtered Gaussian projection coefficients), `rect_zdot_bessel`, `rect_zdot_gia`, `rect_zdot_gia_all`;
   * `Gain`: `rect_zdot_gain`, the coherent gain κ² n_in (n_in / n_out) at fixed block sizes;
   * `Class`, `ClassGauss`: the class-normalised Gram-Schmidt recursion (`rect_zdot_class`, `rect_class_gs`);
   * `Gauss`, `FirstUse`: the Gaussian-row calculus and the rows of a first use of its class, used by the witnesses;
   * `Witness`, `WitnessT`, `Profile`, `OppPair`: explicit programs attaining the bounds (`rect_zdot_witness`,
     `rect_zdot_witness_tr`, `rect_zdot_profile`, `rect_zdot_two_uses`);
   * `RectRay`, `ClassRay`, `RayTransfer`: arbitrary class sizes (`rect_ray_witness`, `class_ray_witness`,
     `class_ray_witness_block`, `class_ray_transfer`), and `RayReal` (`class_ray_transfer_real`, real ratios). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Embed

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-- The embedded matrix labels are pairwise distinct (the default labelling `Spec.mk'`): no padding pair shares a
    class with a pair inside the block sizes. -/
def LabInj : Prop :=
  ∀ (w w' : Fin S.M) (a a' b b' : Fin D), S.lab w a b = S.lab w' a' b' → w = w' ∧ a = a' ∧ b = b'

lemma Spec.outD_le (k : ℕ) : S.outD k ≤ D := by
  unfold Spec.outD
  split
  · exact S.hI _
  · exact S.hO _

lemma Spec.inD_le (k : ℕ) : S.inD k ≤ D := by
  unfold Spec.inD
  split
  · exact S.hO _
  · exact S.hI _

/-- Output channel a of block instruction k as a padded channel. -/
abbrev Spec.chO (k : ℕ) (a : Fin (S.outD k)) : Fin D := Fin.castLE (S.outD_le k) a

/-- Input channel b of block instruction k as a padded channel. -/
abbrev Spec.chI (k : ℕ) (b : Fin (S.inD k)) : Fin D := Fin.castLE (S.inD_le k) b

/-- The embedded instruction of block instruction k, output channel a, input channel b (`sub_block`). -/
def eIdx (k : ℕ) (a b : Fin D) : ℕ := k * (D * D) + ((b : ℕ) + D * (a : ℕ))

lemma eIdx_lt {K k : ℕ} (hk : k < K) (a b : Fin D) : eIdx k a b < K * (D * D) := by
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  unfold eIdx
  calc k * (D * D) + ((b : ℕ) + D * (a : ℕ)) < (k + 1) * (D * D) := by nlinarith
    _ ≤ K * (D * D) := Nat.mul_le_mul_right _ hk

/-- t uses the matrix of k in the other orientation (block-level classes). -/
abbrev OppUse (t k : ℕ) : Prop := cls S.mat S.tr t = oppClass S.mat S.tr k

/-- A row with coordinate e replaced by x (unchanged when e is out of range). -/
def updAt {N : ℕ} (ξ : Fin N → ℝ) (e : ℕ) (x : ℝ) : Fin N → ℝ := fun i => if (i : ℕ) = e then x else ξ i

/-! ### The embedded limit at the horizon of K block instructions -/

/-- The embedded limit parameters at the horizon. -/
abbrev rθ (K : ℕ) : GenX.ParG (K * (D * D)) :=
  thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D))

/-- The embedded limit row state (G-vars, directions) on the Gaussian row ξ. -/
abbrev rSt (K : ℕ) (ξ : Fin (K * (D * D)) → ℝ) : Fin (K * (D * D)) → Fin 2 → ℝ :=
  GenX.stG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ

/-- The embedded limit Ż coefficient of instruction e on the earlier instruction e' (`zdotC`). -/
abbrev eZdotC (K e e' : ℕ) : ℝ := zdotC (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) e e'

/-- The limit input σ_k Φ_k of block instruction k at channel b: the limit moments, the assembled limit rows. -/
def bInp (K k : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  S.σ k * S.Φ k (fun c : Fin k => GenX.pg (rθ S K) 4 (c * (D * D)) (c * (D * D)))
    (fun t : Fin k => asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) b

/-! ### The own-class side: one Gram-Schmidt recursion per input channel -/

/-- The limit Gram matrix of the inputs at channel b (block instructions s, u). -/
def bGram (K : ℕ) (b : Fin D) (s u : ℕ) : ℝ :=
  ∫ ξ, bInp S K s b ξ * bInp S K u b ξ ∂(stdPi (K * (D * D)))

/-- Its Cholesky factor within each class (matrix and orientation). -/
def bChol (K : ℕ) (b : Fin D) : ℕ → ℕ → ℝ := cholRec (cls S.mat S.tr) (bGram S K b)

/-- The Gram-Schmidt directions at channel b. -/
def bDir (K : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) (s : ℕ) : ℝ :=
  (bChol S K b s s)⁻¹ * (bInp S K s b ξ
    - ∑ u : Fin s, if cls S.mat S.tr u = cls S.mat S.tr s then bChol S K b s u * bDir K b ξ u else 0)
termination_by s
decreasing_by exact u.isLt

/-- The limit Gram-Schmidt residual of channel b of the input of k against the earlier uses of its class. -/
def bRes (K k : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  bInp S K k b ξ
    - ∑ s : Fin k, if cls S.mat S.tr s = cls S.mat S.tr k then bChol S K b k s * bDir S K b ξ s else 0

/-! ### The opposite side, class-normalised -/

/-- The Gaussian part Ẑ_e = Σ_(u ≤ e, class of e) L_eu ξ_u of embedded instruction e. -/
def eGauss (K e : ℕ) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ u : Fin (K * (D * D)), if (u : ℕ) ≤ e ∧ cls (eMat S) (eTr S) u = cls (eMat S) (eTr S) e then
    GenX.pg (rθ S K) 0 e u * ξ u else 0

/-- The Gaussian part of channel b of the output of block instruction t: the sum over its input channels a. -/
def bGauss (K t : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ a : Fin (S.inD t), eGauss S K (eIdx t b (S.chI t a)) ξ

/-- The class-normalised Gram of the inputs of the uses opposite to k: (1/outD k) Σ_(a < outD k) E[ỹ_t(a) ỹ_s(a)]. -/
def cGram (K k t s : ℕ) : ℝ :=
  (∑ a : Fin (S.outD k), ∫ ξ, bInp S K t (S.chO k a) ξ * bInp S K s (S.chO k a) ξ ∂(stdPi (K * (D * D))))
    / S.outD k

/-- Its Cholesky factor (the class-normalised Gram-Schmidt recursion). -/
def cChol (K k : ℕ) : ℕ → ℕ → ℝ := cholRec (cls S.mat S.tr) (cGram S K k)

/-- The class-normalised Gram-Schmidt directions at channel a. -/
def cDir (K k : ℕ) (a : Fin D) (ξ : Fin (K * (D * D)) → ℝ) (t : ℕ) : ℝ :=
  (cChol S K k t t)⁻¹ * (bInp S K t a ξ
    - ∑ u : Fin t, if cls S.mat S.tr u = cls S.mat S.tr t then cChol S K k t u * cDir K k a ξ u else 0)
termination_by t
decreasing_by exact u.isLt

/-- The class Gaussians at channel b: Ẑ_t(b) √(dI w / outD k) (covariance `cGram`), standardised by `cChol`. -/
def cXi (K k : ℕ) (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) (t : ℕ) : ℝ :=
  (cChol S K k t t)⁻¹ * (Real.sqrt (S.dI (S.mat k)) / Real.sqrt (S.outD k) * bGauss S K t b ξ
    - ∑ u : Fin t, if cls S.mat S.tr u = cls S.mat S.tr t then cChol S K k t u * cXi K k b ξ u else 0)
termination_by t
decreasing_by exact u.isLt

/-- The class-level Ż coefficient of k on the opposite use t: (1/√(dI w · outD k)) Σ_(b < inD k) E[ξ^C_t(b) res_k(b)]. -/
def cZdotC (K k t : ℕ) : ℝ :=
  (∑ b : Fin (S.inD k), ∫ ξ, cXi S K k (S.chI k b) ξ t * bRes S K k (S.chI k b) ξ ∂(stdPi (K * (D * D))))
    / (Real.sqrt (S.dI (S.mat k)) * Real.sqrt (S.outD k))

/-! ### The embedded Ż term and its coefficients, summed over the channels -/

/-- The Ż term of channel a of block instruction k: Σ over its input channels b of the embedded row map's Ż term
    Σ_(e' < e, opposite class) c*_(e', e) dir_(e') at e = (k; a, b) (the third sum of `newG`): the Ż of the
    Gram-Schmidt RESIDUAL of k's input; the whole coherent part also carries the earlier same-class uses' Ż terms
    projected through the Cholesky factor (the first sum of `newG`). -/
def bZdot (K k : ℕ) (a : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ b : Fin (S.inD k), ∑ t : Fin (eIdx k a (S.chI k b)),
    if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k a (S.chI k b)) then
      eZdotC S K (eIdx k a (S.chI k b)) t * sg (rSt S K ξ) 1 t
    else 0

/-- The block Ż coefficient of channel a of k on the opposite use t: Σ_b of the pair coefficients ((k; a, b), (t; b, a)). -/
def bZdotC (K k t : ℕ) (a : Fin D) : ℝ :=
  ∑ b : Fin (S.inD k), eZdotC S K (eIdx k a (S.chI k b)) (eIdx t (S.chI k b) a)

/-- The projection coefficient E[ξ_(t; b, a) res_k(b)] of channel b's residual on the Gaussian of the pair (t; b, a). -/
def bProj (K k t : ℕ) (a b : Fin D) : ℝ :=
  ∫ ξ, rd ξ (eIdx t b a) * bRes S K k b ξ ∂(stdPi (K * (D * D)))

/-- The squared size of the class-filtered projection of channel b's residual: its coefficients on the Gaussians of all
    pairs of the earlier opposite uses (the part of the input built through the transpose). -/
def bBuilt (K k : ℕ) (b : Fin D) : ℝ :=
  ∑ t : Fin k, if OppUse S t k then ∑ a : Fin (S.outD k), bProj S K k t (S.chO k a) b ^ 2 else 0

end TensorEngine.Blocks
