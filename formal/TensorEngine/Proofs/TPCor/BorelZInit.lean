/- TP3's NETSOR⊤ Master Theorem and Z with Gaussian initial vectors: thm:NetsorTMasterTheorem
   [N:186-200], defn:Z [N:108-134] with ZInit [N:111]. Setting: d initial vectors with iid N(μ, S) rows
   independent of M matrices with iid N(0, 1) entries (`ivLaw`); g_k = W x_k/√n (W = W_(mat k), transposed when
   tr k), x_k = σ_k φ_k(v, g_(<k)), φ_k Borel polynomially bounded; Z = `zRowV K` ξ, ξ ~ N(0, I_(d+K)). Statements
   and differences from the paper: the claims `netsor_measurable_master_tp3`, `netsor_measurable_zdot_identification`.
   Proof: the initial vectors are G-vars of d fresh matrices on the input 1 (`encMat`);
   `Measurable.netsor_measurable_master_zRow` and `Measurable.zdot_identification` on that encoding, read back
   through v = μ + √S ξ_(<d) (`encRow`). -/
import TensorEngine.Proofs.Programs.Initial.ZDefs
import TensorEngine.Proofs.Programs.Measurable.Identify
import TensorEngine.Proofs.TPCor.Rows

open Finset MeasureTheory ProbabilityTheory
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.Programs.IV

open TensorEngine.Programs
open TensorEngine.Programs.GenX (eg_fin)
open TensorEngine.Programs.Measurable (PolyBounded l2Fun l2B l2B_apply memLp_l2Fun oppIdx)

variable {M d : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
  {φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ} {μ : Fin d → ℝ} {S : Matrix (Fin d) (Fin d) ℝ}

-- The program's Z, Ẑ, x at horizon K, N(0, I_(d+K)), and the encoding's Ẑ, x and classes.
set_option hygiene false in
local notation "𝒁" => zRowV mat tr σ φ μ S K
set_option hygiene false in
local notation "𝑯" => zHatV mat tr σ φ μ S K
set_option hygiene false in
local notation "𝑿" => xRowV mat tr σ φ μ S K
set_option hygiene false in
local notation "𝑮" => stdPi (d + K)
set_option hygiene false in
local notation "𝒉" => Measurable.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K)
set_option hygiene false in
local notation "𝒙" => Measurable.xRow (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K)
set_option hygiene false in
local notation "𝒄" => cls (encMat mat d) (encTr tr d)

/-! ### Classes of the encoding -/

variable (mat tr) in
/-- Two fresh instructions share a class only if they are equal. -/
lemma cls_enc_fresh {s t : ℕ} (hs : s < d) (ht : t < d) (h : 𝒄 s = 𝒄 t) : s = t := by
  have h1 := ((cls_eq_iff _ _).1 h).1
  rw [encMat_lt mat hs, encMat_lt mat ht] at h1
  simpa [Fin.ext_iff] using h1

variable (mat tr) in
/-- G-vars share a class in the encoding exactly when they do in the program. -/
lemma cls_enc_add_iff (s t : ℕ) :
    𝒄 (d + s) = 𝒄 (d + t) ↔ cls mat tr s = cls mat tr t := by
  rw [cls_eq_iff, cls_eq_iff]
  simp only [encMat_ge mat (Nat.le_add_right d _), encTr_ge tr (Nat.le_add_right d _), Nat.add_sub_cancel_left,
    Fin.castAdd_inj]

variable (mat tr) in
/-- The encoding's opposite class of G-var k holds exactly the G-vars of k's opposite class. -/
lemma cls_enc_opp_iff {s k : ℕ} : 𝒄 s = oppClass (encMat mat d) (encTr tr d) (d + k) ↔
    d ≤ s ∧ cls mat tr (s - d) = oppClass mat tr k := by
  rw [cls_eq_opp_iff, cls_eq_opp_iff, encMat_ge mat (Nat.le_add_right d k), encTr_ge tr (Nat.le_add_right d k),
    Nat.add_sub_cancel_left]
  by_cases hs : d ≤ s
  · rw [encMat_ge mat hs, encTr_ge tr hs, Fin.castAdd_inj]
    exact ⟨fun h => ⟨hs, h⟩, fun h => h.2⟩
  · rw [encMat_lt mat (not_le.1 hs)]
    refine ⟨fun h => absurd (congrArg Fin.val h.1) ?_, fun h => absurd h.1 hs⟩
    have := (mat k).isLt
    simp only [Fin.val_natAdd, Fin.val_castAdd]
    omega

variable (mat tr) in
/-- The encoding's class of a user class w: exactly the G-vars of class w. -/
lemma cls_enc_castLE_iff (c : ℕ) (w : Fin (2 * M)) :
    𝒄 c = Fin.castLE (by omega) w ↔ d ≤ c ∧ cls mat tr (c - d) = w := by
  by_cases hc : d ≤ c
  · simp only [Fin.ext_iff, Fin.val_castLE, cls, encMat_ge mat hc, encTr_ge tr hc, Fin.val_castAdd, hc, true_and]
  · have := w.isLt
    simp only [Fin.ext_iff, Fin.val_castLE, cls, encMat_lt mat (not_le.1 hc), encTr_lt tr (not_le.1 hc),
      Fin.val_natAdd, hc, false_and, iff_false]
    simp only [Bool.false_eq_true, ite_false]
    omega

variable (mat tr) in
/-- The earlier opposite-class uses of G-var k are those of the encoded instruction d + k. -/
def oppEquiv (k : ℕ) : oppIdx mat tr k ≃ oppIdx (encMat mat d) (encTr tr d) (d + k) where
  toFun t := ⟨⟨d + t.1, by have := t.1.isLt; omega⟩,
    (cls_enc_opp_iff mat tr).2 ⟨Nat.le_add_right d _, by simpa only [Nat.add_sub_cancel_left] using t.2⟩⟩
  invFun t := ⟨⟨t.1 - d, by have := ((cls_enc_opp_iff mat tr).1 t.2).1; have := t.1.isLt; omega⟩,
    ((cls_enc_opp_iff mat tr).1 t.2).2⟩
  left_inv t := Subtype.ext (Fin.ext (by simp))
  right_inv t := Subtype.ext (Fin.ext (by have := ((cls_enc_opp_iff mat tr).1 t.2).1; simp; omega))

/-! ### The encoding's limit row read back -/

variable (μ S) in
/-- The encoding's nonlinearities are polynomially bounded. -/
lemma encPhiP_polyBounded (hφ : ∀ k, PolyBounded (φ k)) (j : ℕ) : PolyBounded (encPhiP μ (CFC.sqrt S) φ j) :=
  TPCor.encPhiP_polynomial μ (CFC.sqrt S) (k := j + 1) (fun i _ => hφ i) j (by omega)

section Row

variable (hem : ∀ j, Measurable (encPhiP μ (CFC.sqrt S) φ j))
  (hep : ∀ j, PolyBounded (encPhiP μ (CFC.sqrt S) φ j))
include hem

/-- The fresh coordinates of the encoding's Ẑ are the seeds ξ_j. -/
lemma zHat_enc_lt {K j : ℕ} (hj : j < d) (ξ : Fin (d + K) → ℝ) :
    𝒉 j ξ = ξ ⟨j, by omega⟩ := by
  have hne (s : ℕ) (hs : s ≠ j) : 𝒄 s ≠ 𝒄 j := by
    intro h
    by_cases hsd : s < d
    · exact hs (cls_enc_fresh mat tr hsd hj h)
    · exact cls_fresh_ne mat tr hj (not_lt.1 hsd) h.symm
  have hdiag :
      Measurable.cholStar (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K) j j = 1 := by
    rw [Measurable.cholStar, cholRec_diag,
      sum_eq_zero fun (t : Fin j) _ => ite_eq_right (hne t (ne_of_lt t.isLt)),
      Measurable.popGram_eq_integral hem le_rfl (by omega) (by omega)]
    have h1 (ξ : Fin (d + K) → ℝ) : 𝒙 j ξ = 1 := by
      simp [Measurable.xRow, inp, encSig, encPhiP, hj, not_le.2 hj, (by omega : j ≤ d + K)]
    simp [h1]
  rw [Measurable.zHat, sum_eq_single (⟨j, by omega⟩ : Fin (d + K))
    (fun s _ hs => by rw [Measurable.cholStar_of_ne (hne s fun h => hs (Fin.ext h)), zero_mul]) (by simp)]
  simp only [hdiag, one_mul]

include hep in
/-- The fresh coordinates of the encoding's limit row are the seeds ξ_j. -/
lemma zEnc_lt {K j : ℕ} (hj : j < d) (ξ : Fin (d + K) → ℝ) :
    zEnc mat tr σ φ μ S K ξ ⟨j, by omega⟩ = ξ ⟨j, by omega⟩ := by
  obtain ⟨b, hb⟩ := Measurable.zRow_eq_zHat_add (mat := encMat mat d) (tr := encTr tr d) (σ := encSig σ d) (θ := 1)
    hem (Measurable.polyClass hem hep) (⟨j, by omega⟩ : Fin (d + K))
  dsimp only [zEnc]
  rw [hb ξ, sum_eq_zero fun t _ => ?_, add_zero]
  · exact zHat_enc_lt hem hj ξ
  · have h := ((cls_eq_opp_iff _ _).1 t.2).1
    rw [encMat_lt mat (t.1.isLt.trans hj), encMat_lt mat hj] at h
    exact absurd (show ((t : Fin j) : ℕ) = j by simpa [Fin.ext_iff] using h) (ne_of_lt t.1.isLt)

include hep in
/-- ZInit: Z^v = μ + √S ξ_(<d). -/
lemma zRowV_castAdd {K : ℕ} (ξ : Fin (d + K) → ℝ) (i : Fin d) :
    zRowV mat tr σ φ μ S K ξ (Fin.castAdd K i) = μ i + ∑ l, CFC.sqrt S i l * ξ (Fin.castAdd K l) := by
  simp only [zRowV, encRow, Fin.val_castAdd, i.isLt, ↓reduceDIte, Fin.eta]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [eg, dite_eq_left (by omega)]
  exact congrArg _ (zEnc_lt hem hep l.isLt ξ)

end Row

lemma zRowV_natAdd {K : ℕ} (ξ : Fin (d + K) → ℝ) (t : Fin K) :
    zRowV mat tr σ φ μ S K ξ (Fin.natAdd d t) = zEnc mat tr σ φ μ S K ξ (Fin.natAdd d t) := by
  unfold zRowV encRow
  rw [dite_eq_right (not_lt.2 (by simp)), eg, dite_eq_left (Fin.natAdd d t).isLt]

lemma xRowV_eq {K a : ℕ} (ha : a ≤ K) : xRowV mat tr σ φ μ S K a = 𝒙 (d + a) := by
  funext ξ
  rw [xRowV, dite_eq_left ha, Measurable.xRow, inp, dite_eq_left (Nat.add_le_add_left ha d), encSig_add, encPhiP_add,
    encRow_castLE]
  rfl

lemma zHatV_lt {K : ℕ} (ξ : Fin (d + K) → ℝ) (i : Fin d) :
    zHatV mat tr σ φ μ S K i ξ = zRowV mat tr σ φ μ S K ξ (Fin.castAdd K i) := by
  rw [zHatV, ite_eq_left i.isLt, eg_fin _ (by omega)]
  rfl

lemma zHatV_ge {K c : ℕ} (hc : d ≤ c) (ξ : Fin (d + K) → ℝ) :
    zHatV mat tr σ φ μ S K c ξ = 𝒉 c ξ := by
  rw [zHatV, ite_eq_right (not_lt.2 hc)]

/-! ### The theorems -/

/-- **TP3's NETSOR⊤ Master Theorem with initial vectors** [N:186-200]: for a Borel polynomially bounded test ψ of
    (v, g_(<K)), P(|(1/n) Σ_α ψ(v_α, g_α) − E ψ(Z)| ≥ ε) = O(n⁻²), Z = `zRowV K` ξ. -/
theorem master_zRowV (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, PolyBounded (φ k)) {K : ℕ}
    {ψ : (Fin (d + K) → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : PolyBounded ψ) :
    Integrable (fun ξ => ψ (𝒁 ξ)) 𝑮 ∧
    Rate.CvI Rate.InvSqRate (fun n => ivLaw M n μ S)
      (fun n q => (∑ j, ψ (Fin.append (q.1 j) (gvarsV mat tr σ (liftV φ) zeroV n q.1 K q.2 j))) / n)
      (∫ ξ, ψ (𝒁 ξ) ∂𝑮) := by
  obtain ⟨C, hC, hrow⟩ := TPCor.encRow_growth μ (CFC.sqrt S) K
  obtain ⟨hint, hr⟩ := Measurable.netsor_measurable_master_zRow (mat := encMat mat d) (tr := encTr tr d)
    (σ := encSig σ d) (TPCor.encPhiP_measurable μ (CFC.sqrt S) hφm) (encPhiP_polyBounded μ S hφ)
    (hψm.comp (TPCor.measurable_encRow μ (CFC.sqrt S) K))
    (TPCor.polynomial_comp_of_growth (f := ψ) (r := fun u => encRow μ (CFC.sqrt S) u K) hψ hC hrow)
  exact ⟨hint, TPCor.cvI_ivLaw_of_enc mat tr σ hφm hψm μ S hr⟩

/-- **TP3's Z with initial vectors** (defn:Z [N:108-134], ZInit [N:111], ZDot read through eq:ExpectationPartialDer
    [N:222-231]) for Borel polynomially bounded φ, any transposes. -/
theorem zdot_identification_iv (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, PolyBounded (φ k)) (K : ℕ) :
    𝑮.map (fun ξ (i : Fin d) => 𝒁 ξ (Fin.castAdd K i)) = ivRow μ S ∧
    (∀ ξ (i : Fin d), 𝑯 i ξ = 𝒁 ξ (Fin.castAdd K i)) ∧
    (∀ ξ ξ' : Fin (d + K) → ℝ, (∀ c : Fin (d + K), 𝑯 c ξ = 𝑯 c ξ') → 𝒁 ξ = 𝒁 ξ') ∧
    IsGaussian (𝑮.map fun ξ (c : Fin (d + K)) => 𝑯 c ξ) ∧
    (∀ j : Fin K, ∫ ξ, 𝑯 (d + j) ξ ∂𝑮 = 0) ∧
    (∀ s t : Fin K, ∫ ξ, 𝑯 (d + s) ξ * 𝑯 (d + t) ξ ∂𝑮
      = if cls mat tr s = cls mat tr t then ∫ ξ, 𝑿 s ξ * 𝑿 t ξ ∂𝑮 else 0) ∧
    (∀ w : Fin (2 * M),
      IndepFun (fun ξ (c : Fin (d + K)) => if d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w then 𝑯 c ξ else 0)
      (fun ξ (c : Fin (d + K)) => if d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w then 0 else 𝑯 c ξ) 𝑮) ∧
    ∀ k : Fin K,
      (∃ b : oppIdx mat tr k → ℝ, ∀ ξ, 𝒁 ξ (Fin.natAdd d k) = 𝑯 (d + k) ξ + ∑ t, b t * 𝑿 t ξ) ∧
      (∀ t : oppIdx mat tr k, ∫ ξ, 𝑿 t ξ * (𝒁 ξ (Fin.natAdd d k) - 𝑯 (d + k) ξ) ∂𝑮
        = ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮) ∧
      (∀ a : oppIdx mat tr k → ℝ,
        (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, 𝑿 t ξ * 𝑿 t' ξ ∂𝑮) *ᵥ a
          = (fun t : oppIdx mat tr k => ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮) →
        (fun ξ => 𝒁 ξ (Fin.natAdd d k) - 𝑯 (d + k) ξ) =ᵐ[𝑮] fun ξ => ∑ t, a t * 𝑿 t ξ) ∧
      (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, 𝑿 t ξ * 𝑿 t' ξ ∂𝑮) *ᵥ
          (cfc (·⁻¹ : ℝ → ℝ)
            (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, 𝑿 t ξ * 𝑿 t' ξ ∂𝑮) *ᵥ
            fun t : oppIdx mat tr k => ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮)
        = (fun t : oppIdx mat tr k => ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮) ∧
      (fun ξ => 𝒁 ξ (Fin.natAdd d k) - 𝑯 (d + k) ξ) =ᵐ[𝑮] fun ξ =>
        ∑ t, (cfc (·⁻¹ : ℝ → ℝ)
          (Matrix.of fun t t' : oppIdx mat tr k => ∫ ξ, 𝑿 t ξ * 𝑿 t' ξ ∂𝑮) *ᵥ
          fun t : oppIdx mat tr k => ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮) t * 𝑿 t ξ := by
  have hem := TPCor.encPhiP_measurable μ (CFC.sqrt S) hφm
  have hep := encPhiP_polyBounded μ S hφ
  obtain ⟨-, -, -, hcov, hind, hk⟩ := Measurable.zdot_identification (mat := encMat mat d) (tr := encTr tr d)
    (σ := encSig σ d) hem hep (d + K)
  have h0 (ξ : Fin (d + K) → ℝ) (i : Fin d) : 𝑯 i ξ = 𝒁 ξ (Fin.castAdd K i) := zHatV_lt ξ i
  have h3 (k : Fin K) :
      ∃ b : oppIdx mat tr k → ℝ, ∀ ξ, 𝒁 ξ (Fin.natAdd d k) = 𝑯 (d + k) ξ + ∑ t, b t * 𝑿 t ξ := by
    obtain ⟨b, hb⟩ := (hk (Fin.natAdd d k)).1
    refine ⟨b ∘ oppEquiv mat tr k, fun ξ => ?_⟩
    rw [zRowV_natAdd]
    dsimp only [zEnc]
    rw [hb ξ, zHatV_ge (Nat.le_add_right d k)]
    refine congrArg _ (Fintype.sum_equiv (oppEquiv mat tr k) _ _ fun t => ?_).symm
    rw [Function.comp_apply, xRowV_eq (t.1.isLt.trans k.isLt).le]
    rfl
  have h4 (k : Fin K) (t : oppIdx mat tr k) :
      ∫ ξ, 𝑿 t ξ * (𝒁 ξ (Fin.natAdd d k) - 𝑯 (d + k) ξ) ∂𝑮
        = ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮 := by
    have h := (hk (Fin.natAdd d k)).2.1 (oppEquiv mat tr k t)
    simp only [xRowV_eq (t.1.isLt.trans k.isLt).le, xRowV_eq k.isLt.le, zHatV_ge (Nat.le_add_right d _),
      zRowV_natAdd, zEnc]
    exact h
  refine ⟨?_, h0, fun ξ ξ' h => ?_, ?_, fun j => ?_, fun s t => ?_, fun w => ?_, fun k => ?_⟩
  · have e : (fun ξ (i : Fin d) => 𝒁 ξ (Fin.castAdd K i)) =
        (fun v => μ + CFC.sqrt S *ᵥ v) ∘ fun ξ (i : Fin d) => ξ (Fin.castLE (Nat.le_add_right d K) i) := by
      funext ξ i
      rw [zRowV_castAdd hem hep]
      rfl
    rw [e, ← Measure.map_map (measurable_mulVec_add μ _) (measurable_restrict_castLE _), stdPi_map_castLE, ivRow_eq]
  · have key : ∀ c (hc : c < d + K), 𝒁 ξ ⟨c, hc⟩ = 𝒁 ξ' ⟨c, hc⟩ := by
      intro c
      induction c using Nat.strong_induction_on with
      | _ c ih =>
      intro hc
      by_cases hcd : c < d
      · have e1 := h0 ξ ⟨c, hcd⟩
        have e2 := h0 ξ' ⟨c, hcd⟩
        exact e1.symm.trans ((h ⟨c, hc⟩).trans e2)
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.1 hcd)
        obtain ⟨b, hb⟩ := h3 ⟨k, by omega⟩
        change 𝒁 ξ (Fin.natAdd d ⟨k, by omega⟩) = 𝒁 ξ' (Fin.natAdd d ⟨k, by omega⟩)
        rw [hb ξ, hb ξ']
        refine congrArg₂ (· + ·) (h (Fin.natAdd d ⟨k, by omega⟩)) (sum_congr rfl fun t _ => congrArg _ ?_)
        have ht : ((t : Fin k) : ℕ) ≤ K := by have := t.1.isLt; omega
        simp only [xRowV, dite_eq_left ht]
        refine congrArg _ (congrArg _ (funext fun i => ih _ ?_ _))
        have ht' : ((t : Fin k) : ℕ) < k := t.1.isLt
        have := i.isLt
        omega
    funext c
    exact key c c.isLt
  · have : IsGaussian 𝑮 := GaussianCond.isGaussian_pi _
    let L : Matrix (Fin (d + K)) (Fin (d + K)) ℝ := Matrix.of fun c s =>
      if h : (c : ℕ) < d then (if hs : (s : ℕ) < d then CFC.sqrt S ⟨c, h⟩ ⟨s, hs⟩ else 0)
      else Measurable.cholStar (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K) c s
    have e : (fun ξ (c : Fin (d + K)) => 𝑯 c ξ) =
        (fun y => Fin.append μ 0 + y) ∘ (Matrix.mulVecLin L).toContinuousLinearMap := by
      funext ξ c
      refine Fin.addCases (fun i => ?_) (fun t => ?_) c
      · simp only [Fin.val_castAdd, h0, zRowV_castAdd hem hep]
        simp [L, Matrix.mulVec, dotProduct, Fin.sum_univ_add]
      · rw [Fin.val_natAdd, zHatV_ge (Nat.le_add_right d t), Measurable.zHat]
        simp [L, Matrix.mulVec, dotProduct]
    rw [e, ← Measure.map_map (by fun_prop) (ContinuousLinearMap.measurable _)]
    infer_instance
  · rw [funext (zHatV_ge (K := K) (Nat.le_add_right d j))]
    exact Measurable.integral_zHat _ _
  · simp only [zHatV_ge (Nat.le_add_right d _), xRowV_eq s.isLt.le, xRowV_eq t.isLt.le]
    simpa only [Fin.val_natAdd, cls_enc_add_iff] using hcov (Fin.natAdd d s) (Fin.natAdd d t)
  · let f2 : (Fin (d + K) → ℝ) → Fin (d + K) → ℝ := fun y c =>
      if d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w then 0
      else if h : (c : ℕ) < d then μ ⟨c, h⟩ + ∑ l : Fin d, CFC.sqrt S ⟨c, h⟩ l * y (Fin.castAdd K l)
      else y c
    have hf2 : Measurable f2 := measurable_pi_iff.2 fun c => by
      simp only [f2]
      split_ifs <;> fun_prop
    have e1 : (fun ξ (c : Fin (d + K)) => if d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w then 𝑯 c ξ else 0) =
        fun ξ (c : Fin (d + K)) =>
        if 𝒄 c = Fin.castLE (by omega) w then 𝒉 c ξ else 0 := by
      funext ξ c
      simp only [cls_enc_castLE_iff]
      split_ifs with h
      · exact zHatV_ge h.1 ξ
      · rfl
    have e2 : (fun ξ (c : Fin (d + K)) => if d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w then 0 else 𝑯 c ξ) =
        f2 ∘ fun ξ (c : Fin (d + K)) =>
        if 𝒄 c = Fin.castLE (by omega) w then 0 else 𝒉 c ξ := by
      funext ξ c
      simp only [Function.comp_apply, f2, cls_enc_castLE_iff]
      by_cases h1 : d ≤ (c : ℕ) ∧ cls mat tr (c - d) = w
      · rw [ite_eq_left h1, ite_eq_left h1]
      · rw [ite_eq_right h1, ite_eq_right h1]
        by_cases hc : (c : ℕ) < d
        · have hl (l : Fin d) : ¬ (d ≤ ((Fin.castAdd K l : Fin (d + K)) : ℕ) ∧
              cls mat tr ((Fin.castAdd K l : Fin (d + K)) - d) = w) := fun h => absurd h.1 (by simp)
          simp only [dite_eq_left hc, hl, ite_false]
          rw [zHatV, ite_eq_left hc, eg_fin _ c.isLt]
          exact (zRowV_castAdd hem hep ξ ⟨c, hc⟩).trans (congrArg _ (sum_congr rfl fun l _ =>
            by rw [zHat_enc_lt hem (j := (Fin.castAdd K l : ℕ)) l.isLt]))
        · rw [dite_eq_right hc, ite_eq_right h1]
          exact zHatV_ge (not_lt.1 hc) ξ
    rw [e1, e2]
    exact (hind (Fin.castLE (by omega) w)).comp measurable_id hf2
  · obtain ⟨b, hb⟩ := h3 k
    let Xl : oppIdx mat tr k → l2Fun (d + K) := fun t => ⟨𝑿 t, show MemLp _ 2 _ by
      rw [xRowV_eq (t.1.isLt.trans k.isLt).le]
      exact memLp_l2Fun (Measurable.xL (encMat mat d) (encTr tr d) (encSig σ d) 1 hem (Measurable.polyClass hem hep)
        (d + K) (d + t))⟩
    have hD : ((∑ t, b t • Xl t : l2Fun (d + K)) : (Fin (d + K) → ℝ) → ℝ) =
        fun ξ => 𝒁 ξ (Fin.natAdd d k) - 𝑯 (d + k) ξ := by
      funext ξ
      simp only [Xl, Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      rw [hb ξ]
      ring
    have g := Measurable.gram_normal Xl rfl
      (B := fun t : oppIdx mat tr k => ∫ ξ, 𝑯 (d + t) ξ * 𝑿 k ξ ∂𝑮) fun t => by
        rw [l2B_apply, hD]
        exact h4 k t
    refine ⟨h3 k, h4 k, fun a ha => ?_, g.2, ?_⟩
    · rw [← hD]
      exact g.1 a ha
    · rw [← hD]
      exact g.1 _ g.2

/-! ### A live Stein term -/

/-- The witness program's φ_k: its last coordinate (x_0 = v, x_1 = g⁰). -/
abbrev witPhi (k : ℕ) (u : Fin (1 + k) → ℝ) : ℝ := eg u k

-- The witness program's Z, Ẑ and x: v ~ N(0, 1), g⁰ = W v/√n, g¹ = Wᵀg⁰/√n.
local notation "𝒵" => zRowV (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) witPhi 0 1 2
local notation "ℋ" => zHatV (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) witPhi 0 1 2
local notation "𝒳" => xRowV (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) witPhi 0 1 2

/-- **A live Stein term with an initial vector**: for v ~ N(0, 1), g⁰ = W v/√n, g¹ = Wᵀg⁰/√n the hypotheses
    of `zdot_identification_iv` hold and E[Z^v Ż^{g¹}] = 1, so Ż^{g¹} ≠ 0. -/
theorem zdot_witness : (1 : Matrix (Fin 1) (Fin 1) ℝ).PosSemidef ∧ (∀ k, Measurable (witPhi k)) ∧
    (∀ k, PolyBounded (witPhi k)) ∧
    ∫ ξ, 𝒵 ξ (Fin.castAdd 2 0) * (𝒵 ξ (Fin.natAdd 1 1) - ℋ (1 + 1) ξ) ∂stdPi (1 + 2) = 1 := by
  have hm (k : ℕ) : Measurable (witPhi k) := Measurable.measurable_eg _ k
  have hp (k : ℕ) : PolyBounded (witPhi k) := Measurable.polyBounded_eg k
  refine ⟨Matrix.PosSemidef.one, hm, hp, ?_⟩
  obtain ⟨-, -, -, -, -, hcov, -, hk⟩ := zdot_identification_iv (mat := fun _ => (0 : Fin 1))
    (tr := fun k => decide (k = 1)) (σ := fun _ => 1) (μ := 0) (S := 1) hm hp 2
  have hx (a : ℕ) (ha : a ≤ 2) (ξ : Fin (1 + 2) → ℝ) : 𝒳 a ξ = 𝒵 ξ ⟨a, by omega⟩ := by
    rw [xRowV, dite_eq_left ha, one_mul, witPhi, eg_fin _ (by omega)]
    rfl
  have hv (ξ : Fin (1 + 2) → ℝ) : 𝒵 ξ (Fin.castAdd 2 0) = ξ (Fin.castAdd 2 0) := by
    rw [zRowV_castAdd (TPCor.encPhiP_measurable 0 (CFC.sqrt 1) hm) (encPhiP_polyBounded 0 1 hp)]
    simp [CFC.sqrt_one]
  have hx0 (ξ : Fin (1 + 2) → ℝ) : 𝒳 0 ξ = ξ (Fin.castAdd 2 0) := (hx 0 (by omega) ξ).trans (hv ξ)
  have hx1 (ξ : Fin (1 + 2) → ℝ) : 𝒳 1 ξ = ℋ (1 + 0) ξ := by
    obtain ⟨b, hb⟩ := (hk 0).1
    rw [hx 1 (by omega), show (⟨1, _⟩ : Fin (1 + 2)) = Fin.natAdd 1 0 from rfl, hb ξ,
      sum_eq_zero fun t _ => absurd t.1.isLt (by simp), add_zero]
    rfl
  calc _ = ∫ ξ, 𝒳 0 ξ * (𝒵 ξ (Fin.natAdd 1 1) - ℋ (1 + 1) ξ) ∂stdPi (1 + 2) := by simp only [hx0, hv]
    _ = ∫ ξ, ℋ (1 + 0) ξ * 𝒳 1 ξ ∂stdPi (1 + 2) :=
      (hk 1).2.1 ⟨⟨0, by simp⟩, (cls_eq_opp_iff _ _).2 ⟨rfl, by decide⟩⟩
    _ = ∫ ξ, 𝒳 0 ξ * 𝒳 0 ξ ∂stdPi (1 + 2) := by
      simp only [hx1]
      exact (hcov 0 0).trans (ite_eq_left rfl)
    _ = 1 := by simp only [hx0, integral_coord_mul, ite_true]

end TensorEngine.Programs.IV
