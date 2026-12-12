/- Exact resampling for one forward then one transposed use per matrix, as the row-wise GenX law: the only projection is
   onto the partner's direction x̃^s / (√n ‖x̃^s‖_n), which turns the answers into â_k e^k + b̂_k x̃^s. -/
import TensorEngine.Proofs.Programs.General.X.Step
import TensorEngine.Proofs.Programs.General.X.RowWise
import TensorEngine.Proofs.Programs.Transpose.AlgebraT

open Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

variable {n k : ℕ}

private lemma cls_fresh (hFB : FwdThenBwd mat tr (k + 1)) {s : ℕ} (hs : s ≤ k) :
    ∀ t < s, cls mat tr t ≠ cls mat tr s := by
  intro t ht hc
  obtain ⟨hm, he⟩ := (GenX.cls_eq_iff mat tr).mp hc
  obtain ⟨hf, hb⟩ := hFB t s ht (Nat.lt_succ_of_le hs) hm
  simp [hf, hb] at he

private lemma opp_iff_partner (hFB : FwdThenBwd mat tr (k + 1)) (s : Fin k) :
    cls mat tr s = oppClass mat tr k ↔ mat s = mat k := by
  rw [GenX.cls_eq_opp_iff]
  exact and_iff_left_of_imp fun hm => by
    obtain ⟨hf, hb⟩ := hFB s k s.isLt (Nat.lt_succ_self k) hm
    simp [hf, hb]

/-- With one use per orientation the Cholesky row has just its diagonal. -/
private lemma newCoord_single (hFB : FwdThenBwd mat tr (k + 1)) (G : Fin n → Fin k → ℝ)
    (a : ℕ → Fin n → ℝ) :
    GenX.newCoord mat tr (rowX σ φ) G a = aHat σ φ G • GenX.gam mat tr (rowX σ φ) G a k := by
  have hf := cls_fresh mat tr hFB le_rfl
  rw [GenX.newCoord, Fin.sum_univ_castSucc, sum_eq_zero fun s _ => by
    rw [Fin.val_castSucc, cholRec_lt_ne _ _ s.isLt (hf _ s.isLt), zero_smul]]
  rw [zero_add, Fin.val_last, GenX.empGram_eq_ip, ← (gs_chol _ _ k).2,
    gsNrm, gsRes_fresh _ _ hf, xin_rowX, aHat_eq]
  rfl

private lemma dot_scaled (x y z : Fin n → ℝ) (i : Fin n) :
    dot ((Real.sqrt n)⁻¹ • x) y * ((Real.sqrt n)⁻¹ • z) i = ip x y * z i := by
  rw [GenX.dot_smul_left, Pi.smul_apply, smul_eq_mul, mul_mul_mul_comm,
    inv_sqrt_mul_self, ip, div_eq_inv_mul, mul_assoc]
  rfl

/-- The two projected terms combine to the partner coefficient, including at a zero norm. -/
private lemma partner_term (x y a e : Fin n → ℝ) (i : Fin n) :
    let r := Real.sqrt (ip x x)
    let b := Real.sqrt (ip y y)
    let q := (Real.sqrt n)⁻¹ • r⁻¹ • x
    let u := (Real.sqrt n)⁻¹ • b⁻¹ • y
    b * (e i - dot q e * q i + dot a u * q i) =
      (ip (r • a) y - b * ip x e) / ip x x * x i + b * e i := by
  dsimp only
  rw [GenX.dot_comm a, dot_scaled, dot_scaled, ip_smul_left, ip_smul_left, ip_smul_left,
    ip_comm y a, Pi.smul_apply, smul_eq_mul]
  generalize hr : Real.sqrt (ip x x) = r
  generalize hb : Real.sqrt (ip y y) = b
  have hr2 : ip x x = r ^ 2 := by rw [← hr, Real.sq_sqrt (ip_self_nonneg _)]
  rw [hr2]
  by_cases h : r = 0
  · simp [h]
  by_cases h' : b = 0
  · have hy := eq_zero_of_ip_self y ((Real.sqrt_eq_zero (ip_self_nonneg y)).mp (hb.trans h'))
    simp [h', hy, ip_zero_right]
  field_simp
  ring

private lemma newCoord_fb (hFB : FwdThenBwd mat tr (k + 1)) (E : Fin n → Fin (k + 1) → ℝ)
    (G : Fin n → Fin k → ℝ) (hG : GenX.resGen mat tr (rowX σ φ) k (initCol E) = G)
    (hT : G = resT mat tr σ φ n k (initCol E)) (i : Fin n) :
    GenX.newCoord mat tr (rowX σ φ) G (GenX.colOf (GenX.ansS mat tr (rowX σ φ) (k + 1) E)) i =
      bHat mat tr σ φ G (lastCol E) * partIn mat σ φ k (G i) + aHat σ φ G * lastCol E i := by
  let A := GenX.ansS mat tr (rowX σ φ) (k + 1) E
  let q := GenX.qd (cls mat tr) (rowX σ φ) G
  have hq (s : ℕ) (hs : s ≤ k) :
      q s = (Real.sqrt n)⁻¹ • (Real.sqrt (ip (xin σ φ G s) (xin σ φ G s)))⁻¹ • xin σ φ G s := by
    unfold q GenX.qd
    rw [gsDir_fresh _ _ (cls_fresh mat tr hFB hs), xin_rowX]
    rfl
  have hk : GenX.colOf A k = if aHat σ φ G = 0 then 0 else
      GenX.projOut mat tr (rowX σ φ) G (oppClass mat tr k) k (lastCol E) := by
    unfold A
    rw [GenX.ansS_succ, GenX.colOf_snoc_last, hG, GenX.ansStepS,
      gsNrm, gsRes_fresh _ _ (cls_fresh mat tr hFB le_rfl), xin_rowX, aHat_eq]
    rfl
  rw [newCoord_single mat tr σ hFB, Pi.smul_apply, smul_eq_mul, GenX.gam, hk]
  -- A zeroed answer has zero multiplier.
  rw [Pi.add_apply, mul_add, show ∀ v : Fin n → ℝ,
      aHat σ φ G * (if aHat σ φ G = 0 then 0 else v) i = aHat σ φ G * v i by
    intro v
    split_ifs with h
    · simp [h]
    · rfl, ← mul_add]
  simp only [GenX.projOut, opp_iff_partner mat tr hFB]
  by_cases hp : ∃ s < k, mat s = mat k
  · obtain ⟨s, hs, hm⟩ := hp
    obtain ⟨hf, hb⟩ := hFB s k hs (Nat.lt_succ_self k) hm
    let x := xin σ φ G s
    let y := xin σ φ G k
    let r := Real.sqrt (ip x x)
    have hcol : (fun j => partOut mat k (G j)) = r • GenX.colOf A s := by
      have ha : GenX.colOf A s = if r = 0 then 0 else GenX.colOf E s := by
        have hno : ∀ t : Fin s, cls mat tr t ≠ oppClass mat tr s := fun t he =>
          fresh_of_partner mat tr hFB hs hm t t.isLt ((GenX.cls_eq_opp_iff mat tr).mp he).1
        unfold A
        rw [GenX.answer_at mat tr _ hs.le, hG, gsNrm, gsRes_fresh _ _ (cls_fresh mat tr hFB hs.le), xin_rowX]
        simp only [GenX.projOut, hno, ite_false, sum_const_zero, sub_zero]
        rfl
      funext j
      rw [partOut, sum_partner mat tr hFB hs hm (G j), ha, Pi.smul_apply, smul_eq_mul]
      have hg : G j ⟨s, hs⟩ = r * E j ⟨s, Nat.lt_succ_of_lt hs⟩ := by
        unfold r x
        rw [hT]
        exact resT_col_fwd mat tr σ φ k (initCol E) j ⟨s, hs⟩ hf
      rw [hg]
      split_ifs with hr
      · simp [hr]
      · simp [GenX.colOf, Nat.lt_succ_of_lt hs]
    have hpin (u : Fin k → ℝ) : partIn mat σ φ k u = inp σ φ k s u :=
      sum_partner mat tr hFB hs hm (fun t => inp σ φ k t u)
    have hb' : bHat mat tr σ φ G (lastCol E) =
        (ip (r • GenX.colOf A s) y - aHat σ φ G * ip x (lastCol E)) / ip x x := by
      rw [← hcol]
      simp only [bHat, hb, ite_true, hpin, sq]
      rfl
    rw [sum_partner mat tr hFB hs hm (fun t => dot (q t) (lastCol E) • q t),
      sum_partner mat tr hFB hs hm (fun t => dot (GenX.colOf A t) (q k) • q t),
      hb', hpin, aHat_eq]
    simp only [hq s hs.le, hq k le_rfl, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    exact partner_term x y (GenX.colOf A s) (lastCol E) i
  · push Not at hp
    simp only [partIn, sum_no_partner mat hp, sub_zero, Pi.zero_apply, add_zero, mul_zero, zero_add]

/-- In the class `FwdThenBwd` the GenX resampled program is `resT`, pointwise. -/
theorem resGen_fwdThenBwd {n : ℕ} (k : ℕ) (hFB : FwdThenBwd mat tr k) (E : Fin n → Fin k → ℝ) :
    GenX.resGen mat tr (rowX σ φ) k E = resT mat tr σ φ n k E := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have h := ih (fun s t hs ht => hFB s t hs (Nat.lt_succ_of_lt ht)) (initCol E)
    rw [GenX.resGen_succ, resT_succ_eq, h]
    funext i
    congr 1
    exact newCoord_fb mat tr σ hFB E _ h rfl i

end TensorEngine.Programs
