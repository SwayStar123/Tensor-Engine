/- The limit of the master theorems with initial vectors and initial scalars (`Program.limitRow`, `Program.starMoment`)
   is TP4 Def 7.3's Z and θ̊. Route: the encoding's inputs are truncated after the horizon (jointly pseudo-Lipschitz),
   `GenX.zdot_identification` applies at horizon d + K, and the fresh classes of the initial vectors are never an
   instruction's class or its opposite, so its sums over Fin (d + k) reindex to Fin k. -/
import Mathlib.Analysis.Calculus.LineDeriv.Basic
import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.Programs.Initial.BPLike
import TensorEngine.Proofs.Programs.Initial.Law

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs

namespace GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (hφ : JointPL φ)
include hφ

/-- Remark F.2's normal equations C a = b have a solution (the span coefficients of Ż, by the adjunction). -/
theorem zdot_normal_exists {K k : ℕ} (hk : k < K) :
    ∃ a : ℕ → ℝ, ∀ t < k, cls mat tr t = oppClass mat tr k →
      ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
          a t' * gramG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) t t' else 0)
        = ∫ ξ, zHat mat tr σ φ ψ K t ξ * xStar mat tr σ ψ (φ := φ) K k ξ ∂(stdPi K) := by
  obtain ⟨b, hb⟩ := zdot_span mat tr σ ψ hφ hk
  refine ⟨b, fun t ht htc => ?_⟩
  rw [← zdot_adjoint mat tr σ ψ hφ hk ht htc, hb, map_sum]
  refine Finset.sum_congr rfl fun t' _ => ?_
  rw [map_smul, smul_eq_mul]
  split_ifs <;> simp [l2Form_apply, xP, gramG, xStar]

end GenX

namespace IV

open GenX
open Limits (PseudoLipschitz)

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

/-! ### Classes of the encoding -/

lemma cls_enc_add (k : ℕ) : (cls (encMat mat d) (encTr tr d) (d + k) : ℕ) = cls mat tr k := by
  simp only [cls, encMat_ge mat (Nat.le_add_right d k), encTr_ge tr (Nat.le_add_right d k), Nat.add_sub_cancel_left,
    Fin.val_castAdd]

lemma opp_enc_add (k : ℕ) : (oppClass (encMat mat d) (encTr tr d) (d + k) : ℕ) = oppClass mat tr k := by
  simp only [oppClass, encMat_ge mat (Nat.le_add_right d k), encTr_ge tr (Nat.le_add_right d k),
    Nat.add_sub_cancel_left]
  split <;> simp [fClass, bClass]

lemma cls_enc_fresh {s : ℕ} (hs : s < d) : 2 * M ≤ (cls (encMat mat d) (encTr tr d) s : ℕ) := by
  simp only [cls, encMat, dif_pos hs]
  omega

lemma cls_enc_iff {i k : ℕ} :
    cls (encMat mat d) (encTr tr d) (d + i) = cls (encMat mat d) (encTr tr d) (d + k) ↔ cls mat tr i = cls mat tr k := by
  rw [Fin.ext_iff, Fin.ext_iff, cls_enc_add, cls_enc_add]

lemma cls_opp_enc_iff {i k : ℕ} :
    cls (encMat mat d) (encTr tr d) (d + i) = oppClass (encMat mat d) (encTr tr d) (d + k)
      ↔ cls mat tr i = oppClass mat tr k := by
  rw [Fin.ext_iff, Fin.ext_iff, cls_enc_add, opp_enc_add]

lemma cls_fresh_ne_opp {s : ℕ} (hs : s < d) (k : ℕ) :
    cls (encMat mat d) (encTr tr d) s ≠ oppClass (encMat mat d) (encTr tr d) (d + k) := fun h => by
  have h1 := congrArg Fin.val h
  rw [opp_enc_add] at h1
  have := cls_enc_fresh mat tr hs
  have := (oppClass mat tr k).isLt
  omega

/-- Sums over the earlier uses of the opposite class skip the fresh instructions. -/
lemma sum_enc_opp (k : ℕ) (f : Fin (d + k) → ℝ) :
    ∑ t : Fin (d + k), (if cls (encMat mat d) (encTr tr d) t = oppClass (encMat mat d) (encTr tr d) (d + k)
        then f t else 0)
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then f (Fin.natAdd d t) else 0 := by
  rw [Fin.sum_univ_add, Finset.sum_eq_zero fun i _ => if_neg (cls_fresh_ne_opp mat tr i.isLt k), zero_add]
  exact Finset.sum_congr rfl fun t _ => if_congr (cls_opp_enc_iff mat tr) rfl rfl

/-! ### The limit inputs and the Gaussian parts -/

/-- The limit input x̃^k = σ_k φ_k(θ̊_(<k); Z_(<d+k)) of instruction k. -/
def xV (k : ℕ) (ξ : Fin (d + K) → ℝ) : ℝ :=
  σ k * φ k (fun j : Fin k => momLimV mat tr σ φ ψ μ A K j) fun l : Fin (d + k) => eg (zV mat tr σ φ ψ μ A K ξ) l

/-- φ with the stages from K on replaced by 0. -/
def truncV (φ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (K : ℕ) :
    (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ :=
  fun k => if k < K then φ k else fun _ _ => 0

/-- Ẑ of instruction k: the Gaussian part of G-var d + k of the truncated encoding. -/
abbrev zHatV (k : ℕ) (ξ : Fin (d + K) → ℝ) : ℝ :=
  GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) (d + k) ξ

lemma eg_restrict {a b : ℕ} (h : b ≤ a) (z : Fin a → ℝ) : (fun l : Fin b => eg z l) = fun l => z (Fin.castLE h l) := by
  funext l
  rw [eg, dif_pos (lt_of_lt_of_le l.isLt h)]
  rfl

lemma jointPLV_truncV (hφ : ∀ k < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz
      (fun w : Fin (k + (d + k)) → ℝ => φ k (fun b => w (Fin.castAdd (d + k) b)) fun c => w (Fin.natAdd k c)) L p) :
    JointPLV (truncV φ K) := by
  intro k
  by_cases hk : k < K
  · simpa only [truncV, if_pos hk] using hφ k hk
  · simp only [truncV, if_neg hk]
    exact ⟨0, 0, fun u v => by simp⟩

lemma encPhi_truncV {a : ℕ} (ha : a < d + K) : encPhi μ A (truncV φ K) a = encPhi μ A φ a := by
  funext m u
  simp only [encPhi, truncV]
  split_ifs with h1 h2
  · rfl
  · omega
  · rfl

lemma thetaV_truncV {k : ℕ} (hk : k ≤ d + K) :
    thetaV mat tr σ (truncV φ K) ψ μ A K k = thetaV mat tr σ φ ψ μ A K k :=
  GenX.thetaStarG_congr_at _ _ _ (d + K) k fun a ha _ => ⟨by rw [encPhi_truncV φ μ A K (by omega)], rfl⟩

lemma zG_truncV {k : ℕ} (hk : k ≤ d + K) (θ : GenX.ParG k) :
    GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) k θ
      = GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k θ :=
  GenX.zG_congr_phi _ _ _ θ fun a ha _ => by rw [encPhi_truncV φ μ A K (by omega)]

lemma zV_truncV : zV mat tr σ (truncV φ K) ψ μ A K = zV mat tr σ φ ψ μ A K := by
  funext ξ
  simp only [zV, thetaV_truncV mat tr σ φ ψ μ A K le_rfl, zG_truncV mat tr σ φ μ A K le_rfl]

lemma momLimV_truncV {b : ℕ} (hb : b ≤ K) :
    momLimV mat tr σ (truncV φ K) ψ μ A K b = momLimV mat tr σ φ ψ μ A K b := by
  simp only [momLimV, thetaV_truncV mat tr σ φ ψ μ A K (show d + b ≤ d + K by omega),
    zG_truncV mat tr σ φ μ A K (show d + b ≤ d + K by omega)]

lemma xV_truncV {k : ℕ} (hk : k < K) : xV mat tr σ (truncV φ K) ψ μ A K k = xV mat tr σ φ ψ μ A K k := by
  funext ξ
  have hm : (fun j : Fin k => momLimV mat tr σ (truncV φ K) ψ μ A K j)
      = fun j : Fin k => momLimV mat tr σ φ ψ μ A K j :=
    funext fun j => momLimV_truncV mat tr σ φ ψ μ A K (j.isLt.trans hk).le
  simp only [xV, zV_truncV, hm, truncV, if_pos hk]

/-! ### The encoding's limit objects at the instructions d + k -/

/-- The encoding's limit input of instruction d + k is x̃^k. -/
lemma xStar_enc {k : ℕ} (hk : k ≤ K) :
    GenX.xStar (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ) (φ := encPhi μ A φ) (d + K) (d + k)
      = xV mat tr σ φ ψ μ A K k := by
  funext ξ
  have hdk : d + k ≤ d + K := Nat.add_le_add_left hk d
  have hm : (fun j : Fin k => eg (fun b : Fin (d + k) => GenX.pg (GenX.thetaStarG (encMat mat d) (encTr tr d)
      (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) (d + K)) 4 b b) (d + j))
      = fun j : Fin k => momLimV mat tr σ φ ψ μ A K j := funext fun j => by
    rw [eg, dif_pos (by omega)]
    exact GenX.momStar_eq _ _ _ _ _ (by omega)
  simp only [GenX.xStar, GenX.inpM, dif_pos hdk, encSig_add, encPhi_add, hm, xV, eg_restrict hdk, zV]
  rw [encRow_castLE μ A _ hdk]

/-- With the stages truncated after the horizon, the encoding's input d + k is still x̃^k. -/
lemma xStar_truncV {k : ℕ} (hk : k < K) :
    GenX.xStar (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ) (φ := encPhi μ A (truncV φ K)) (d + K) (d + k)
      = xV mat tr σ φ ψ μ A K k :=
  (xStar_enc mat tr σ (truncV φ K) ψ μ A K hk.le).trans (xV_truncV mat tr σ φ ψ μ A K hk)

lemma gramG_truncV {i j : ℕ} (hi : i < K) (hj : j < K) :
    GenX.gramG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (d + K)
        (GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K)
          (d + K)) (d + i) (d + j)
      = ∫ ξ, xV mat tr σ φ ψ μ A K i ξ * xV mat tr σ φ ψ μ A K j ξ ∂(stdPi (d + K)) := by
  rw [← xStar_truncV mat tr σ φ ψ μ A K hi, ← xStar_truncV mat tr σ φ ψ μ A K hj]
  rfl

/-- The G-var d + k of the truncated encoding is Z's coordinate d + k. -/
lemma zG_truncV_natAdd {k : ℕ} (hk : k < K) (ξ : Fin (d + K) → ℝ) :
    GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (d + K)
        (GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K)
          (d + K)) ξ ⟨d + k, by omega⟩
      = zV mat tr σ φ ψ μ A K ξ (Fin.natAdd d ⟨k, hk⟩) := by
  rw [← zV_truncV mat tr σ φ ψ μ A K]
  simp only [zV, encRow, Fin.val_natAdd, show ¬ d + k < d by omega, ↓reduceDIte, eg, dif_pos (show d + k < d + K by omega)]

/-- The Gaussian part of a fresh instruction l < d is the Gaussian coordinate ξ_l. -/
lemma zHat_fresh {l : ℕ} (hl : l < d) (ξ : Fin (d + K) → ℝ) :
    GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) l ξ = ξ ⟨l, by omega⟩ := by
  have hpiv : GenX.cholK (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) (d + K) l l
      = 1 := by
    rw [GenX.cholK, cholRec_diag, Finset.sum_eq_zero fun (t : Fin l) _ => if_neg (cls_enc_ne mat tr t.isLt hl).1,
      sub_zero]
    have h1 : ∀ e : Fin (d + K) → ℝ, GenX.inpM (encSig σ d) (encPhi μ A φ)
        (GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) (d + K))
        (d + K) l e = 1 := fun e => by
      simp only [GenX.inpM, dif_pos (show l ≤ d + K by omega), encSig, encPhi, if_pos hl,
        if_neg (show ¬ d ≤ l by omega), mul_one]
    simp only [GenX.gramG, h1, mul_one, integral_const, probReal_univ, smul_eq_mul, Real.sqrt_one]
  have hne : ∀ s : Fin (d + K), (s : ℕ) ≠ l → cls (encMat mat d) (encTr tr d) s ≠ cls (encMat mat d) (encTr tr d) l :=
    fun s hs => by
      rcases lt_or_ge (s : ℕ) d with h | h
      · rcases lt_or_gt_of_ne hs with h' | h'
        · exact (cls_enc_ne mat tr h' hl).1
        · exact fun e => (cls_enc_ne mat tr h' h).1 e.symm
      · exact fun e => cls_fresh_ne mat tr hl h e.symm
  unfold GenX.zHat
  rw [Finset.sum_eq_single ⟨l, by omega⟩ (fun s _ hs => by rw [if_neg (hne s fun e => hs (Fin.ext e)), zero_mul])
    (fun h => absurd (Finset.mem_univ _) h)]
  simp [hpiv]

/-- Ẑ_k reads only the Gaussian coordinates s ≥ d. -/
lemma zHatV_congr {ξ ξ' : Fin (d + K) → ℝ} (h : ∀ i : Fin K, ξ (Fin.natAdd d i) = ξ' (Fin.natAdd d i)) (k : ℕ) :
    zHatV mat tr σ φ ψ μ A K k ξ = zHatV mat tr σ φ ψ μ A K k ξ' := by
  unfold zHatV GenX.zHat
  rw [Fin.sum_univ_add, Fin.sum_univ_add]
  congr 1
  · refine Finset.sum_congr rfl fun l _ => ?_
    have hl : ((Fin.castAdd K l : Fin (d + K)) : ℕ) < d := l.isLt
    rw [if_neg (cls_fresh_ne mat tr hl (Nat.le_add_right d k)), zero_mul, zero_mul]
  · exact Finset.sum_congr rfl fun i _ => by rw [h i]

/-- The rows of the encoding's Gaussian parts below d + k: the Gaussian coordinates ξ_(<d), then Ẑ_(<k). -/
lemma zHat_row {k : ℕ} (ξ : Fin (d + K) → ℝ) :
    (fun j : Fin (d + k) => GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K))
        (encPsi μ A ψ) (d + K) j ξ)
      = Fin.append (fun l : Fin d => ξ (Fin.castAdd K l)) fun j : Fin k => zHatV mat tr σ φ ψ μ A K j ξ := by
  funext j
  refine Fin.addCases (fun l => ?_) (fun j => ?_) j
  · rw [Fin.append_left]
    exact zHat_fresh mat tr σ (truncV φ K) ψ μ A K l.isLt ξ
  · rw [Fin.append_right]
    rfl

lemma differentiable_eg {n : ℕ} (s : ℕ) : Differentiable ℝ fun e : Fin n → ℝ => eg e s := by
  by_cases hs : s < n
  · simp only [eg, dif_pos hs]
    exact differentiable_apply _
  · simp only [eg, dif_neg hs]
    exact differentiable_const 0

lemma differentiable_encRow (k : ℕ) : Differentiable ℝ fun e : Fin (d + k) → ℝ => encRow μ A e k := by
  refine differentiable_pi.2 fun c => ?_
  unfold encRow
  by_cases hc : (c : ℕ) < d
  · simp only [dif_pos hc]
    exact (differentiable_const _).add (Differentiable.fun_sum fun l _ => (differentiable_const _).mul (differentiable_eg l))
  · simp only [dif_neg hc]
    exact differentiable_eg c

/-- A direction on the G-var coordinates passes through the encoded row unchanged. -/
lemma fderiv_encRow {k : ℕ} {Φ : (Fin (d + k) → ℝ) → ℝ} (hd : Differentiable ℝ Φ) (e : Fin (d + k) → ℝ) (t : Fin k) :
    fderiv ℝ (fun e => Φ (encRow μ A e k)) e (Pi.single (Fin.natAdd d t) 1)
      = fderiv ℝ Φ (encRow μ A e k) (Pi.single (Fin.natAdd d t) 1) := by
  set v : Fin (d + k) → ℝ := Pi.single (Fin.natAdd d t) 1
  have hv : ∀ l : ℕ, l < d → eg v l = 0 := fun l hl => by
    simp only [v, eg, dif_pos (show l < d + k by omega)]
    exact Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; simp at this; omega) 1
  have hline : ∀ s : ℝ, encRow μ A (e + s • v) k = encRow μ A e k + s • v := fun s => by
    have heg : ∀ l : ℕ, eg (e + s • v) l = eg e l + s * eg v l := fun l => by
      unfold eg
      split_ifs <;> simp
    funext c
    simp only [encRow, Pi.add_apply, Pi.smul_apply, smul_eq_mul, heg]
    by_cases hc : (c : ℕ) < d
    · simp only [dif_pos hc, hv _ (Fin.is_lt _), mul_zero, add_zero]
      have := hv c hc
      simp only [eg, dif_pos c.isLt] at this
      rw [this, mul_zero, add_zero]
    · simp only [dif_neg hc]
      simp only [eg, dif_pos c.isLt]
  have hd' : Differentiable ℝ fun e => Φ (encRow μ A e k) := hd.comp (differentiable_encRow μ A k)
  rw [← DifferentiableAt.lineDeriv_eq_fderiv (hd' e), ← DifferentiableAt.lineDeriv_eq_fderiv (hd _)]
  simp only [lineDeriv, hline]

/-- A linear generalised inverse: A (R (A x)) = A x. -/
lemma exists_ginv {V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W] (B : V →ₗ[ℝ] W) :
    ∃ R : W →ₗ[ℝ] V, ∀ x, B (R (B x)) = B x := by
  obtain ⟨S, hS⟩ := B.rangeRestrict.exists_rightInverse_of_surjective (LinearMap.range_rangeRestrict B)
  obtain ⟨C, hC⟩ := Submodule.exists_isCompl (LinearMap.range B)
  refine ⟨S ∘ₗ Submodule.projectionOnto _ C hC, fun x => ?_⟩
  have h1 : Submodule.projectionOnto _ C hC (B x) = ⟨B x, LinearMap.mem_range_self B x⟩ :=
    Submodule.projectionOnto_apply_left hC ⟨B x, LinearMap.mem_range_self B x⟩
  have h2 := congrArg Subtype.val (LinearMap.congr_fun hS ⟨B x, LinearMap.mem_range_self B x⟩)
  simp only [LinearMap.coe_comp, Function.comp_apply, LinearMap.id_apply] at h2
  rw [LinearMap.comp_apply, h1]
  exact h2

/-- ZMoment at the horizon: θ̊_K = E ψ_K(θ̊_(<K); Z). -/
theorem momLimV_top :
    momLimV mat tr σ φ ψ μ A K K
      = ∫ ξ, ψ K (fun j : Fin K => momLimV mat tr σ φ ψ μ A K j) (zV mat tr σ φ ψ μ A K ξ) ∂(stdPi (d + K)) := by
  rw [momLimV]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  refine (encPsi_add (ψ := ψ) μ A K _ _).trans (congrArg (fun m => ψ K m (zV mat tr σ φ ψ μ A K ξ)) (funext fun j => ?_))
  rw [eg, dif_pos (by omega)]
  exact GenX.momStar_eq _ _ _ _ _ (by omega)

/-! ### TP4 Def 7.3 for the limit with initial vectors -/

variable {φ}

/-- **ZInit.** The initial-vector block of Z is μ + A ξ_(<d), ξ_(<d) ~ N(0, I_d). -/
theorem zV_init_law :
    (stdPi (d + K)).map (fun ξ (i : Fin d) => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i))
      = (stdPi d).map fun e => μ + A *ᵥ e := by
  have h : (fun ξ (i : Fin d) => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i))
      = (fun e => μ + A *ᵥ e) ∘ fun ξ (l : Fin d) => ξ (Fin.castLE (Nat.le_add_right d K) l) := by
    funext ξ i
    rw [zV_init]
    rfl
  rw [h, ← Measure.map_map (measurable_mulVec_add μ A) (measurable_restrict_castLE _), stdPi_map_castLE]

/-- **ZHat, covariance.** Cov(Ẑ_i, Ẑ_j) = [same class] E x̃^i x̃^j. -/
theorem zHatV_cov (hφ : JointPLV (truncV φ K)) {i j : ℕ} (hi : i < K) (hj : j < K) :
    ∫ ξ, zHatV mat tr σ φ ψ μ A K i ξ * zHatV mat tr σ φ ψ μ A K j ξ ∂(stdPi (d + K))
      = if cls mat tr i = cls mat tr j then
          ∫ ξ, xV mat tr σ φ ψ μ A K i ξ * xV mat tr σ φ ψ μ A K j ξ ∂(stdPi (d + K)) else 0 := by
  rw [GenX.zHat_cov (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ) (jointPL_encPhi μ A hφ)
    (show d + i < d + K by omega) (show d + j < d + K by omega), gramG_truncV mat tr σ φ ψ μ A K hi hj]
  exact if_congr (cls_enc_iff mat tr) rfl rfl

/-- **ZHat, independence.** The Ẑ of one class are independent of the initial vectors and of the other classes. -/
theorem zHatV_indep (cc : Fin (2 * M)) :
    IndepFun (fun ξ (j : Fin K) => if cls mat tr j = cc then zHatV mat tr σ φ ψ μ A K j ξ else 0)
      (fun ξ => ((fun i : Fin d => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i)),
        fun j : Fin K => if cls mat tr j = cc then 0 else zHatV mat tr σ φ ψ μ A K j ξ)) (stdPi (d + K)) := by
  set c' : Fin (2 * (M + d)) := ⟨cc, by omega⟩
  have hc : ∀ j : ℕ, cls (encMat mat d) (encTr tr d) (d + j) = c' ↔ cls mat tr j = cc := fun j => by
    rw [Fin.ext_iff, Fin.ext_iff, cls_enc_add]
  have hf : ∀ l : ℕ, l < d → cls (encMat mat d) (encTr tr d) l ≠ c' := fun l hl h => by
    have h1 := congrArg Fin.val h
    have := cls_enc_fresh mat tr hl
    have := cc.isLt
    simp only [c'] at h1
    omega
  have h := GenX.zHat_indep (encMat mat d) (encTr tr d) (encSig σ d) (φ := encPhi μ A (truncV φ K)) (encPsi μ A ψ)
    (d + K) c'
  set F := fun ξ (j : Fin (d + K)) => if cls (encMat mat d) (encTr tr d) j = c' then
    GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) j ξ else 0
  set G := fun ξ (j : Fin (d + K)) => if cls (encMat mat d) (encTr tr d) j = c' then 0 else
    GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) j ξ
  have e1 : (fun ξ (j : Fin K) => if cls mat tr j = cc then zHatV mat tr σ φ ψ μ A K j ξ else 0)
      = (fun g (j : Fin K) => g (Fin.natAdd d j)) ∘ F := by
    funext ξ j
    exact if_congr (hc j).symm rfl rfl
  have e2 : (fun ξ => ((fun i : Fin d => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i)),
        fun j : Fin K => if cls mat tr j = cc then 0 else zHatV mat tr σ φ ψ μ A K j ξ))
      = (fun g => ((fun i : Fin d => μ i + ∑ l : Fin d, A i l * g (Fin.castAdd K l)),
          fun j : Fin K => g (Fin.natAdd d j))) ∘ G := by
    funext ξ
    refine Prod.ext (funext fun i => ?_) (funext fun j => if_congr (hc j).symm rfl rfl)
    simp only [Function.comp_apply, G]
    rw [zV_init]
    refine congrArg _ (Finset.sum_congr rfl fun l _ => ?_)
    rw [if_neg (hf (Fin.castAdd K l) l.isLt),
      zHat_fresh mat tr σ (truncV φ K) ψ μ A K (l := (Fin.castAdd K l : ℕ)) l.isLt]
  rw [e1, e2]
  exact h.comp (by fun_prop) (by fun_prop)

variable (φ) in
/-- Remark F.2's normal equations for instruction k: Σ_(t' opposite) a_t' E x̃^t x̃^t' = E Ẑ_t x̃^k. -/
def NormalEq (k : ℕ) (a : ℕ → ℝ) : Prop :=
  ∀ t < k, cls mat tr t = oppClass mat tr k →
    ∑ t' : Fin k, (if cls mat tr t' = oppClass mat tr k then
        a t' * ∫ ξ, xV mat tr σ φ ψ μ A K t ξ * xV mat tr σ φ ψ μ A K t' ξ ∂(stdPi (d + K)) else 0)
      = ∫ ξ, zHatV mat tr σ φ ψ μ A K t ξ * xV mat tr σ φ ψ μ A K k ξ ∂(stdPi (d + K))

lemma normalEq_enc {k : ℕ} (hk : k < K) (a : ℕ → ℝ) :
    (∀ t < d + k, cls (encMat mat d) (encTr tr d) t = oppClass (encMat mat d) (encTr tr d) (d + k) →
      ∑ t' : Fin (d + k), (if cls (encMat mat d) (encTr tr d) t' = oppClass (encMat mat d) (encTr tr d) (d + k) then
          a t' * GenX.gramG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (d + K)
            (GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ)
              (d + K) (d + K)) t t' else 0)
        = ∫ ξ, GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) t ξ
            * GenX.xStar (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ) (φ := encPhi μ A (truncV φ K))
              (d + K) (d + k) ξ ∂(stdPi (d + K)))
      ↔ NormalEq mat tr σ φ ψ μ A K k fun t => a (d + t) := by
  rw [xStar_truncV mat tr σ φ ψ μ A K hk]
  constructor
  · intro h t ht htc
    refine Eq.trans ?_ ((h (d + t) (by omega) ((cls_opp_enc_iff mat tr).2 htc)).trans rfl)
    rw [sum_enc_opp]
    refine Finset.sum_congr rfl fun t' _ => if_congr Iff.rfl ?_ rfl
    rw [Fin.val_natAdd, gramG_truncV mat tr σ φ ψ μ A K (ht.trans hk) (t'.isLt.trans hk)]
  · intro h t ht htc
    obtain ⟨t, rfl⟩ : ∃ t₀, t = d + t₀ := ⟨t - d, by
      by_contra hn
      exact cls_fresh_ne_opp mat tr (show t < d by omega) k htc⟩
    have htk : t < k := by omega
    refine Eq.trans ?_ ((h t htk ((cls_opp_enc_iff mat tr).1 htc)).trans rfl)
    rw [sum_enc_opp]
    refine Finset.sum_congr rfl fun t' _ => if_congr Iff.rfl ?_ rfl
    rw [Fin.val_natAdd, gramG_truncV mat tr σ φ ψ μ A K (htk.trans hk) (t'.isLt.trans hk)]

/-- Remark F.2's normal equations have a solution. -/
theorem zdotV_normal_exists (hφ : JointPLV (truncV φ K)) {k : ℕ} (hk : k < K) :
    ∃ a : ℕ → ℝ, NormalEq mat tr σ φ ψ μ A K k a := by
  obtain ⟨a, ha⟩ := GenX.zdot_normal_exists (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ)
    (jointPL_encPhi μ A hφ) (show d + k < d + K by omega)
  exact ⟨fun t => a (d + t), (normalEq_enc mat tr σ ψ μ A K hk a).1 ha⟩

/-- **ZDot (Remark F.2).** Every solution a of the normal equations gives Z_(d+k) = Ẑ_k + Σ_(t<k, opposite) a_t x̃^t
    at every row. -/
theorem zV_dot (hφ : JointPLV (truncV φ K)) {k : ℕ} (hk : k < K) (a : ℕ → ℝ) (ha : NormalEq mat tr σ φ ψ μ A K k a)
    (ξ : Fin (d + K) → ℝ) :
    zV mat tr σ φ ψ μ A K ξ (Fin.natAdd d ⟨k, hk⟩) = zHatV mat tr σ φ ψ μ A K k ξ
      + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then a t * xV mat tr σ φ ψ μ A K t ξ else 0 := by
  have hU := ((GenX.zdot_identification (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ)
    (jointPL_encPhi μ A hφ) (d + K)).2.2 (d + k) (by omega)).2.2.1
  have h := hU (fun t => a (t - d))
    ((normalEq_enc (φ := φ) mat tr σ ψ μ A K hk fun t => a (t - d)).2 (by simpa only [Nat.add_sub_cancel_left] using ha)) ξ
  rw [zG_truncV_natAdd mat tr σ φ ψ μ A K hk, sum_enc_opp] at h
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun t _ => if_congr Iff.rfl ?_ rfl
  simp only [Fin.val_natAdd, Nat.add_sub_cancel_left]
  rw [xStar_truncV mat tr σ φ ψ μ A K (t.isLt.trans hk)]

/-- **Adjunction.** E[x̃^t Ż_k] = E[Ẑ_t x̃^k] for the earlier uses t of the opposite class. -/
theorem zV_adjoint (hφ : JointPLV (truncV φ K)) {k : ℕ} (hk : k < K) {t : ℕ} (ht : t < k)
    (htc : cls mat tr t = oppClass mat tr k) :
    ∫ ξ, xV mat tr σ φ ψ μ A K t ξ
        * (zV mat tr σ φ ψ μ A K ξ (Fin.natAdd d ⟨k, hk⟩) - zHatV mat tr σ φ ψ μ A K k ξ) ∂(stdPi (d + K))
      = ∫ ξ, zHatV mat tr σ φ ψ μ A K t ξ * xV mat tr σ φ ψ μ A K k ξ ∂(stdPi (d + K)) := by
  have h := ((GenX.zdot_identification (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ)
    (jointPL_encPhi μ A hφ) (d + K)).2.2 (d + k) (by omega)).2.1 (d + t) (by omega) ((cls_opp_enc_iff mat tr).2 htc)
  rw [xStar_truncV mat tr σ φ ψ μ A K (ht.trans hk), xStar_truncV mat tr σ φ ψ μ A K hk] at h
  simp only [zG_truncV_natAdd mat tr σ φ ψ μ A K hk] at h
  exact h

lemma zHat_unwind_row {k : ℕ} (η : Fin (d + K) → ℝ) :
    encRow μ A (fun j : Fin (d + k) => GenX.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K))
        (encPsi μ A ψ) (d + K) j η) k
      = Fin.append (fun i : Fin d => zV mat tr σ φ ψ μ A K η (Fin.castAdd K i))
          fun j : Fin k => zHatV mat tr σ φ ψ μ A K j η := by
  rw [zHat_row, encRow_append]
  congr 1
  funext i
  rw [zV_init]
  simp only [Pi.add_apply, Matrix.mulVec, dotProduct]

/-- **ZDot (eqn:Zdot).** Every differentiable pseudo-Lipschitz unwinding x̃^k = Φ(Z^v, Ẑ_(<k)) gives
    Z_(d+k) = Ẑ_k + Σ_(t<k, opposite) E[∂Φ/∂Ẑ_t] x̃^t. -/
theorem zV_unwind (hφ : JointPLV (truncV φ K)) {k : ℕ} (hk : k < K) (Φ : (Fin (d + k) → ℝ) → ℝ)
    (hd : Differentiable ℝ Φ) (hpl : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p)
    (hΦ : ∀ ξ, xV mat tr σ φ ψ μ A K k ξ = Φ (Fin.append (fun i : Fin d => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i))
      fun j : Fin k => zHatV mat tr σ φ ψ μ A K j ξ)) (ξ : Fin (d + K) → ℝ) :
    zV mat tr σ φ ψ μ A K ξ (Fin.natAdd d ⟨k, hk⟩) = zHatV mat tr σ φ ψ μ A K k ξ
      + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          (∫ η, fderiv ℝ Φ (Fin.append (fun i : Fin d => zV mat tr σ φ ψ μ A K η (Fin.castAdd K i))
              fun j : Fin k => zHatV mat tr σ φ ψ μ A K j η) (Pi.single (Fin.natAdd d t) 1) ∂(stdPi (d + K)))
            * xV mat tr σ φ ψ μ A K t ξ else 0 := by
  obtain ⟨L, p, hL⟩ := hpl
  have h := ((GenX.zdot_identification (encMat mat d) (encTr tr d) (encSig σ d) (encPsi μ A ψ)
    (jointPL_encPhi μ A hφ) (d + K)).2.2 (d + k) (by omega)).2.2.2.1 (fun e => Φ (encRow μ A e k))
    (hd.comp (differentiable_encRow μ A k)) (pl_test_enc μ A hL)
    (fun η => by rw [xStar_truncV mat tr σ φ ψ μ A K hk, hΦ η, zHat_unwind_row]) ξ
  rw [zG_truncV_natAdd mat tr σ φ ψ μ A K hk, sum_enc_opp] at h
  rw [h]
  congr 1
  refine Finset.sum_congr rfl fun t _ => if_congr Iff.rfl ?_ rfl
  simp only [Fin.val_natAdd]
  rw [xStar_truncV mat tr σ φ ψ μ A K (t.isLt.trans hk)]
  congr 1
  refine integral_congr_ae (Filter.Eventually.of_forall fun η => ?_)
  dsimp only
  rw [fderiv_encRow μ A hd, zHat_unwind_row]

/-- **Unwinding exists** for inputs differentiable in the row: x̃^k = Φ(Z^v, Ẑ_(<k)) with Φ differentiable and
    pseudo-Lipschitz (a generalised inverse of A recovers ξ_(<d) from Z^v up to the kernel of A, which Z ignores). -/
theorem zV_unwind_exists (hφ : JointPLV (truncV φ K)) (hdiff : ∀ k < K, ∀ m, Differentiable ℝ (φ k m)) {k : ℕ}
    (hk : k < K) :
    ∃ Φ : (Fin (d + k) → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) ∧
      ∀ ξ, xV mat tr σ φ ψ μ A K k ξ = Φ (Fin.append (fun i : Fin d => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i))
        fun j : Fin k => zHatV mat tr σ φ ψ μ A K j ξ) := by
  have hdE : ∀ a (u : Fin a → ℝ), Differentiable ℝ (encPhi μ A (truncV φ K) a u) := fun a u => by
    by_cases ha : d ≤ a
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le ha
      have he : encPhi μ A (truncV φ K) (d + j) u
          = fun w => truncV φ K j (fun c => eg u (d + c)) (encRow μ A w j) := funext fun w => encPhi_add _ _ _ _ _ _
      rw [he]
      by_cases hj : j < K
      · simp only [truncV, if_pos hj]
        exact (hdiff j hj _).comp (differentiable_encRow μ A j)
      · simp only [truncV, if_neg hj]
        exact differentiable_const 0
    · have he : encPhi μ A (truncV φ K) a u = fun _ => 1 := funext fun w => by simp only [encPhi, if_neg ha]
      rw [he]
      exact differentiable_const 1
  obtain ⟨Φ', hd', ⟨L, p, hpl'⟩, hΦ'⟩ := ((GenX.zdot_identification (encMat mat d) (encTr tr d) (encSig σ d)
    (encPsi μ A ψ) (jointPL_encPhi μ A hφ) (d + K)).2.2 (d + k) (by omega)).2.2.2.2 hdE
  obtain ⟨R, hR⟩ := exists_ginv (Matrix.mulVecLin A)
  set g : (Fin (d + k) → ℝ) → Fin (d + k) → ℝ := fun w =>
    Fin.append (R fun i => w (Fin.castAdd k i) - μ i) fun j => w (Fin.natAdd d j) with hg
  have hlin : ∀ (u : Fin d → ℝ) (i : Fin d), R u i = ∑ l, R (fun j => if l = j then 1 else 0) i * u l :=
    fun u i => by
      conv_lhs => rw [pi_eq_sum_univ u]
      simp [map_sum, map_smul, mul_comm]
  have hcoord : ∀ c, GenX.Plx fun w => g w c := fun c => by
    refine Fin.addCases (fun i => ?_) (fun j => ?_) c
    · simp only [hg, Fin.append_left]
      refine LocPL.congr (fun _ w => (hlin _ i).symm) ?_
      exact LocPL.finset_sum _ fun l _ => (plx_const _).mul ((plx_coord _).sub (plx_const _))
    · simp only [hg, Fin.append_right]
      exact plx_coord _
  have hgd : Differentiable ℝ g := differentiable_pi.2 fun c => by
    refine Fin.addCases (fun i => ?_) (fun j => ?_) c
    · simp only [hg, Fin.append_left]
      exact (differentiable_apply i).comp ((LinearMap.toContinuousLinearMap R).differentiable.comp
        (show Differentiable ℝ fun w : Fin (d + k) → ℝ => fun i : Fin d => w (Fin.castAdd k i) - μ i by fun_prop))
    · simp only [hg, Fin.append_right]
      exact differentiable_apply _
  refine ⟨fun w => Φ' (g w), hd'.comp hgd, (LocPL.comp_pl hpl' (F := fun c _ w => g w c) hcoord).pl_at,
    fun ξ => ?_⟩
  set ξ₀ : Fin d → ℝ := fun l => ξ (Fin.castAdd K l)
  set ξ' : Fin (d + K) → ℝ := Fin.append (R (A *ᵥ ξ₀)) fun j : Fin K => ξ (Fin.natAdd d j)
  have hA : A *ᵥ (fun l => ξ' (Fin.castAdd K l)) = A *ᵥ ξ₀ := by
    simp only [ξ', Fin.append_left]
    simpa only [Matrix.mulVecLin_apply] using hR ξ₀
  have hZ : zV mat tr σ φ ψ μ A K ξ' = zV mat tr σ φ ψ μ A K ξ :=
    zV_congr mat tr σ φ ψ μ A K ξ' ξ (fun i => by simp only [ξ', Fin.append_right]) hA
  have hxv : xV mat tr σ φ ψ μ A K k ξ' = xV mat tr σ φ ψ μ A K k ξ := by simp only [xV, hZ]
  have hzh : ∀ j, zHatV mat tr σ φ ψ μ A K j ξ' = zHatV mat tr σ φ ψ μ A K j ξ :=
    zHatV_congr mat tr σ φ ψ μ A K fun i => by simp only [ξ', Fin.append_right]
  rw [← hxv, ← xStar_truncV mat tr σ φ ψ μ A K hk, hΦ' ξ', zHat_row]
  congr 1
  funext c
  refine Fin.addCases (fun i => ?_) (fun j => ?_) c
  · have hv : (fun i : Fin d => zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i) - μ i) = A *ᵥ ξ₀ := funext fun l => by
      rw [zV_init]
      simp only [Matrix.mulVec, dotProduct, ξ₀, add_sub_cancel_left]
    simp only [hg, Fin.append_left, ξ', hv]
  · simp only [hg, Fin.append_right, hzh]

/-- The integrand of ZMoment is a pseudo-Lipschitz function of the Gaussian row. -/
lemma pl_moment_integrand (hφ : JointPLV (truncV φ K)) {b : ℕ} (hb : b ≤ K) {f : (Fin (d + b) → ℝ) → ℝ} {L : ℝ}
    {p : ℕ} (hf : PseudoLipschitz f L p) :
    ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun ξ => f fun l : Fin (d + b) => eg (zV mat tr σ φ ψ μ A K ξ) l) L' p' := by
  have hbK : d + b ≤ d + K := by omega
  have hF := LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun l _ z => encRow μ A z K (Fin.castLE hbK l))
    fun l => plx_encRow_self μ A K (Fin.castLE hbK l)
  have h := locPL_comp_zGM (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (jointPL_encPhi μ A hφ)
    (GenX.thetaStarG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) (d + K))
    hF.pl_at.choose_spec.choose_spec
  obtain ⟨L', p', h'⟩ := h.pl_at
  refine ⟨L', p', ?_⟩
  rw [← zV_truncV mat tr σ φ ψ μ A K]
  simpa only [zV, eg_restrict hbK] using h'

/-- **ZMoment.** θ̊_b = E ψ_b(θ̊_(<b); Z_(<d+b)) for every moment b ≤ K, with an integrable integrand. -/
theorem momLimV_moment (hφ : JointPLV (truncV φ K)) {b : ℕ} (hb : b ≤ K)
    (hψ : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (ψ b fun j : Fin b => momLimV mat tr σ φ ψ μ A K j) L p) :
    Integrable (fun ξ => ψ b (fun j : Fin b => momLimV mat tr σ φ ψ μ A K j)
        fun l : Fin (d + b) => eg (zV mat tr σ φ ψ μ A K ξ) l) (stdPi (d + K)) ∧
      momLimV mat tr σ φ ψ μ A K b = ∫ ξ, ψ b (fun j : Fin b => momLimV mat tr σ φ ψ μ A K j)
        (fun l : Fin (d + b) => eg (zV mat tr σ φ ψ μ A K ξ) l) ∂(stdPi (d + K)) := by
  obtain ⟨L, p, hL⟩ := hψ
  obtain ⟨L', p', h'⟩ := pl_moment_integrand mat tr σ ψ μ A K hφ hb hL
  refine ⟨integrable_stdPi_of_growth h'.continuous.aestronglyMeasurable fun ξ => h'.growth ξ, ?_⟩
  rcases hb.lt_or_eq with hb | rfl
  · set m : Fin b → ℝ := fun j => momLimV mat tr σ φ ψ μ A K j
    have hm : ∀ θ : Fin (d + b) → ℝ, (∀ j : Fin b, eg θ (d + j) = m j) →
        ∀ u, encPsi μ A ψ (d + b) θ u = ψ b m (encRow μ A u b) := fun θ hθ u => by
      rw [encPsi_add]
      congr 1
      exact funext hθ
    have hθ : ∀ j : Fin b, eg (fun c : Fin (d + b) => GenX.momStar (encMat mat d) (encTr tr d) (encSig σ d)
        (encPhi μ A (truncV φ K)) (encPsi μ A ψ) (d + K) c) (d + j) = m j := fun j => by
      rw [eg, dif_pos (by omega)]
      exact momLimV_truncV mat tr σ φ ψ μ A K (by omega)
    have hg := GenX.momStar_full (encMat mat d) (encTr tr d) (encSig σ d) (φ := encPhi μ A (truncV φ K))
      (ψ := encPsi μ A ψ) (show d + b < d + K by omega) (by
        simp only [hm _ hθ]
        exact (hL.continuous.comp ((differentiable_encRow μ A b).continuous.comp
          (continuous_zGM _ _ _ (jointPL_encPhi μ A hφ) _))).measurable)
    rw [← momLimV_truncV mat tr σ φ ψ μ A K hb.le]
    have hbK : d + b ≤ d + K := by omega
    refine hg.trans (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
    dsimp only
    rw [hm _ hθ, encRow_castLE μ A _ hbK, ← eg_restrict hbK, ← zV_truncV mat tr σ φ ψ μ A K]
    rfl
  · have hz : ∀ z : Fin (d + b) → ℝ, (fun l : Fin (d + b) => eg z l) = z := fun z => funext fun l => by
      rw [eg, dif_pos l.isLt]
    simp only [hz]
    exact momLimV_top mat tr σ φ ψ μ A b

/-- A matrix-free slot (x̃^k = 0) has Z_(d+k) = 0. -/
theorem zV_null (hφ : JointPLV (truncV φ K)) {k : ℕ} (hk : k < K) (hx : ∀ ξ, xV mat tr σ φ ψ μ A K k ξ = 0)
    (ξ : Fin (d + K) → ℝ) : zV mat tr σ φ ψ μ A K ξ (Fin.natAdd d ⟨k, hk⟩) = 0 := by
  have hpl : GenX.Plx (zHatV mat tr σ φ ψ μ A K k) := by
    unfold zHatV GenX.zHat
    exact LocPL.finset_sum _ fun s _ => (plx_const _).mul (plx_coord s)
  obtain ⟨L, p, hL⟩ := hpl.pl
  have hcov := zHatV_cov mat tr σ ψ μ A K hφ hk hk
  simp only [hx, mul_zero, integral_zero, ite_self] at hcov
  rw [zV_dot mat tr σ ψ μ A K hφ hk 0 (fun t _ _ => by simp [hx]) ξ, eq_zero_of_integral_mul_self hL hcov ξ]
  simp

end IV

end TensorEngine.Programs

namespace TensorEngine.Programs.NoRank.Initial

open Limits (PseudoLipschitz)

variable {M d r K : ℕ}

/-- A jointly pseudo-Lipschitz kernel read at pseudo-Lipschitz scalar and row coordinates. -/
private lemma joint_comp {a b m : ℕ} {f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ} (hf : Joint f)
    {C : (Fin m → ℝ) → Fin a → ℝ} (hC : ∀ i, GenX.Plx fun w => C w i) {U : (Fin m → ℝ) → Fin b → ℝ}
    (hU : ∀ j, GenX.Plx fun w => U w j) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun w => f (C w) (U w)) L p := by
  obtain ⟨L, p, hpl⟩ := hf
  have hc := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0) (F := fun j _ w => Fin.append (C w) (U w) j) fun j => by
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simpa only [GenX.Plx, Fin.append_left] using hC i
    · simpa only [GenX.Plx, Fin.append_right] using hU i
  simpa only [stacked, Fin.append_left, Fin.append_right] using hc.pl_at

/-- **The limit of the master theorems is TP4 Def 7.3's Z and θ̊** (initial vectors and initial scalars). At the
    scalar limit c, Z = `P.limitRow μ S K c` on ξ ~ N(0, I_(d+K)), θ̊ = `P.starMoment μ S K c`, x̃^k the limit input:
    the readout limits are E h(c, θ̊; Z) and θ̊_b (ZNonlin⁺); ZInit; ZMoment; and there is a Gaussian family
    Ẑ_k = Σ_s L_ks ξ_s satisfying ZHat from which Z arises by ZDot (normal equations of Remark F.2, eqn:Zdot for every
    differentiable unwinding, one of which exists for differentiable inputs); a matrix-free slot is 0. -/
theorem master_initial_identification (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)
    (hφ : ∀ k < K, Joint (P.input k)) (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b)) (c : Fin r → ℝ) :
    let Z := P.limitRow μ S K c
    let θ := P.starMoment μ S K c
    let x : ℕ → (Fin (d + K) → ℝ) → ℝ := fun k ξ =>
      P.σ k * P.input k (Fin.append c fun j : Fin k => θ j) fun l : Fin (d + k) => eg (Z ξ) l
    let v : (Fin (d + K) → ℝ) → Fin d → ℝ := fun ξ i => Z ξ (Fin.castAdd K i)
    (∀ h : Test r d K, P.limit μ S (.test h) c
      = ∫ ξ, h (Fin.append c fun b : Fin (K + 1) => θ b) (Z ξ) ∂(stdPi (d + K))) ∧
    (∀ b : Fin (K + 1), P.limit μ S (.moment b) c = θ b) ∧
    (stdPi (d + K)).map v = IV.ivRow μ S ∧
    (∀ b ≤ K, Integrable (fun ξ => P.ψ b (Fin.append c fun j : Fin b => θ j) fun l : Fin (d + b) => eg (Z ξ) l)
        (stdPi (d + K)) ∧
      θ b = ∫ ξ, P.ψ b (Fin.append c fun j : Fin b => θ j) (fun l : Fin (d + b) => eg (Z ξ) l) ∂(stdPi (d + K))) ∧
    ∃ L : ℕ → Fin (d + K) → ℝ,
      let Zh : ℕ → (Fin (d + K) → ℝ) → ℝ := fun k ξ => ∑ s, L k s * ξ s
      (∀ i < K, ∀ j < K, ∫ ξ, Zh i ξ * Zh j ξ ∂(stdPi (d + K))
        = if cls P.matIndex P.tr i = cls P.matIndex P.tr j then ∫ ξ, x i ξ * x j ξ ∂(stdPi (d + K)) else 0) ∧
      (∀ cc : Fin (2 * (M + 1)), IndepFun (fun ξ (j : Fin K) => if cls P.matIndex P.tr j = cc then Zh j ξ else 0)
        (fun ξ => (v ξ, fun j : Fin K => if cls P.matIndex P.tr j = cc then 0 else Zh j ξ)) (stdPi (d + K))) ∧
      ∀ k (hk : k < K),
        (P.mat k = none → ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩) = 0) ∧
        (∀ t < k, cls P.matIndex P.tr t = oppClass P.matIndex P.tr k →
          ∫ ξ, x t ξ * (Z ξ (Fin.natAdd d ⟨k, hk⟩) - Zh k ξ) ∂(stdPi (d + K))
            = ∫ ξ, Zh t ξ * x k ξ ∂(stdPi (d + K))) ∧
        (∃ a : ℕ → ℝ, ∀ t < k, cls P.matIndex P.tr t = oppClass P.matIndex P.tr k →
          ∑ t' : Fin k, (if cls P.matIndex P.tr t' = oppClass P.matIndex P.tr k then
              a t' * ∫ ξ, x t ξ * x t' ξ ∂(stdPi (d + K)) else 0)
            = ∫ ξ, Zh t ξ * x k ξ ∂(stdPi (d + K))) ∧
        (∀ a : ℕ → ℝ, (∀ t < k, cls P.matIndex P.tr t = oppClass P.matIndex P.tr k →
            ∑ t' : Fin k, (if cls P.matIndex P.tr t' = oppClass P.matIndex P.tr k then
                a t' * ∫ ξ, x t ξ * x t' ξ ∂(stdPi (d + K)) else 0)
              = ∫ ξ, Zh t ξ * x k ξ ∂(stdPi (d + K))) →
          ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩)
            = Zh k ξ + ∑ t : Fin k, if cls P.matIndex P.tr t = oppClass P.matIndex P.tr k then a t * x t ξ else 0) ∧
        (∀ Φ : (Fin (d + k) → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) →
          (∀ ξ, x k ξ = Φ (Fin.append (v ξ) fun j : Fin k => Zh j ξ)) →
          ∀ ξ, Z ξ (Fin.natAdd d ⟨k, hk⟩) = Zh k ξ + ∑ t : Fin k,
            if cls P.matIndex P.tr t = oppClass P.matIndex P.tr k then
              (∫ η, fderiv ℝ Φ (Fin.append (v η) fun j : Fin k => Zh j η) (Pi.single (Fin.natAdd d t) 1)
                ∂(stdPi (d + K))) * x t ξ
            else 0) ∧
        ((∀ k' < K, ∀ a, Differentiable ℝ (P.input k' a)) →
          ∃ Φ : (Fin (d + k) → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), PseudoLipschitz Φ L p) ∧
            ∀ ξ, x k ξ = Φ (Fin.append (v ξ) fun j : Fin k => Zh j ξ)) := by
  intro Z θ x v
  have hφ' : IV.JointPLV (IV.truncV (fixed P.input c) K) := IV.jointPLV_truncV _ K fun k hk =>
    joint_comp (hφ k hk) (fun i => by
      refine Fin.addCases (fun i => ?_) (fun i => ?_) i
      · simpa only [Fin.append_left] using GenX.plx_const (c i)
      · simpa only [Fin.append_right] using GenX.plx_coord _) fun j => GenX.plx_coord _
  have hψ' : ∀ b ≤ K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fixed P.ψ c b fun j : Fin b => θ j) L p := fun b hb => by
    rcases hψ b hb with hj | ⟨F, _, heq⟩
    · exact joint_comp (C := fun _ => Fin.append c fun j : Fin b => θ j) (U := id) hj
        (fun _ => GenX.plx_const _) fun j => GenX.plx_coord j
    · exact ⟨0, 0, fun u w => by simp [fixed, heq]⟩
  refine ⟨fun h => rfl, fun b => rfl, ?_, fun b hb => IV.momLimV_moment P.matIndex P.tr P.σ (fixed P.ψ c) μ
    (CFC.sqrt S) K hφ' hb (hψ' b hb),
    fun k s => if cls (IV.encMat P.matIndex d) (IV.encTr P.tr d) s = cls (IV.encMat P.matIndex d) (IV.encTr P.tr d)
      (d + k) then GenX.cholK (IV.encMat P.matIndex d) (IV.encTr P.tr d) (IV.encSig P.σ d)
        (IV.encPhi μ (CFC.sqrt S) (IV.truncV (fixed P.input c) K)) (IV.encPsi μ (CFC.sqrt S) (fixed P.ψ c)) (d + K)
        (d + K) (d + k) s else 0,
    fun i hi j hj => IV.zHatV_cov P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hi hj,
    fun cc => IV.zHatV_indep (φ := fixed P.input c) P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K cc,
    fun k hk => ⟨fun hm ξ => IV.zV_null P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hk (fun ξ => ?_) ξ,
      fun t ht htc => IV.zV_adjoint P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hk ht htc,
      IV.zdotV_normal_exists P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hk,
      fun a ha ξ => IV.zV_dot P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hk a ha ξ,
      fun Φ hd hpl hΦ ξ => IV.zV_unwind P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ' hk Φ hd hpl hΦ ξ,
      fun hdiff => IV.zV_unwind_exists P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K hφ'
        (fun k' hk' m => hdiff k' hk' _) hk⟩⟩
  · rw [IV.ivRow_eq]
    exact IV.zV_init_law (φ := fixed P.input c) P.matIndex P.tr P.σ (fixed P.ψ c) μ (CFC.sqrt S) K
  · simp only [IV.xV, fixed, Program.input, hm, mul_zero]

end TensorEngine.Programs.NoRank.Initial
