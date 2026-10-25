/- The limit row map of the attention program for whole families of uses of one matrix (any S, d, T):
   * linear forms in the Gaussian coordinates (`ev`), a G-var as such a form once the directions of its opposite
     class are (`Z_ev`), and the Gram / covariance of two such forms;
   * a family whose inputs have a lower-triangular Gram factor `Lt` with nonzero diagonal (W_Q, W_K, W_V on
     orthonormal tokens: `Lt = 1`; W_O on causally averaged values: `Lt = P`): its Cholesky entries are `Lt`
     (`L_tri`), so are those of any later use whose Gram against the family is `v Ltᵀ` (`L_row`), its G-vars are
     `Σ Lt X` (`Z_tri`) and its directions are read off its inputs (`DA_tri`);
   * a family of rank one (inputs c_p R): with k the first index where c is nonzero (k = S if none) its Cholesky
     column is k (`L_one`), its G-vars are c_p U and its only direction is (sign c_k) R (`DA_one`). No pivot
     hypothesis: c = 0 is allowed. -/
import TensorEngine.Proofs.AttentionLimit.Gram

set_option linter.unusedSectionVars false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm

open Heads.Fz RE

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

local notation "XX" => RE.Xc (N := numbering S d T)
local notation "Row" => Fin (nIns (numbering S d T)) → ℝ

/-! ### Linear forms in the coordinates -/

/-- The linear functional F applied to a coefficient vector. -/
def lin (F α : Tag S d T → ℝ) : ℝ := ∑ c, α c * F c

lemma lin_bs (F : Tag S d T → ℝ) (b : Tag S d T) : lin F (bs b) = F b := by
  simp [lin, bs, Pi.single_apply]

lemma lin_add (F α β : Tag S d T → ℝ) : lin F (α + β) = lin F α + lin F β := by
  simp [lin, add_mul, Finset.sum_add_distrib]

lemma lin_sub (F α β : Tag S d T → ℝ) : lin F (α - β) = lin F α - lin F β := by
  simp [lin, sub_mul, Finset.sum_sub_distrib]

lemma lin_smul (F : Tag S d T → ℝ) (r : ℝ) (α : Tag S d T → ℝ) : lin F (r • α) = r * lin F α := by
  simp [lin, Finset.mul_sum, mul_assoc]

lemma lin_sum {ι : Type*} (F : Tag S d T → ℝ) (s : Finset ι) (α : ι → Tag S d T → ℝ) :
    lin F (∑ i ∈ s, α i) = ∑ i ∈ s, lin F (α i) := by
  simp only [lin, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

lemma lin_comm (α β : Tag S d T → ℝ) : lin β α = lin α β := by
  simp only [lin]
  exact Finset.sum_congr rfl fun c _ => mul_comm _ _

/-- The linear form with coefficient vector α in the Gaussian coordinates. -/
def ev (α : Tag S d T → ℝ) (ζ : Row) : ℝ := lin (fun c => XX c ζ) α

lemma bs_apply (a c : Tag S d T) : bs a c = if c = a then 1 else 0 := Pi.single_apply a 1 c

/-- The coefficient of an injective family's member in a combination of that family. -/
lemma sum_fam_apply {ι : Type*} [Fintype ι] (g : ι → Tag S d T) (hg : Function.Injective g) (f : ι → ℝ) (j : ι) :
    (∑ q, f q • bs (g q)) (g j) = f j := by
  simp only [Finset.sum_apply, Pi.smul_apply, bs_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_eq_single j (fun b _ hb => if_neg fun e => hb (hg e).symm) (by simp), if_pos rfl]

lemma sum_fam_apply_ne {ι : Type*} [Fintype ι] (g : ι → Tag S d T) (f : ι → ℝ) (c : Tag S d T)
    (hc : ∀ q, c ≠ g q) : (∑ q, f q • bs (g q)) c = 0 := by
  simp [Finset.sum_apply, bs_apply, hc]

/-- The coefficient of c in a sum of basis forms. -/
lemma sum_bs_apply (s : Finset (Tag S d T)) (f : Tag S d T → ℝ) (c : Tag S d T) :
    (∑ b ∈ s, f b • bs b) c = if c ∈ s then f c else 0 := by
  simp [Finset.sum_apply, bs, Pi.single_apply]

variable (hl : ∀ p, GenX.Lip (dl p))
include hl

/-- The Gram of two G-vars that are linear forms. -/
lemma Gt_ev {a b : Tag S d T} {α β : Tag S d T → ℝ} (ha : ∀ ζ, ZA x η dl a ζ = ev α ζ)
    (hb : ∀ ζ, ZA x η dl b ζ = ev β ζ) : Gt (numbering S d T) (attnSpec x η dl) a b = ∑ c, α c * β c :=
  Gt_lin (hR_A x η dl hl) (hW_A x η dl) ha hb

/-- The covariance of a coordinate with a G-var that is a linear form. -/
lemma Ct_ev {c : Tag S d T} {α : Tag S d T → ℝ} (hc : ∀ ζ, ZA x η dl c ζ = ev α ζ) (b : Tag S d T) :
    ∫ ζ, XX b ζ * ZA x η dl c ζ ∂(stdPi (nIns (numbering S d T))) = α b :=
  Ct_lin (hR_A x η dl hl) (hW_A x η dl) hc

/-! ### Directions -/

/-- The direction of a use with constant part zero that is used again later. -/
lemma DA_use (b : Tag S d T) (hc : (attnSpec x η dl).cst b (mstar (numbering S d T) (attnSpec x η dl)) = 0)
    (hu : usedLater (pMat (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T)) ((numbering S d T).idx b))
    (ζ : Row) :
    DA x η dl b ζ = (LA x η dl b b)⁻¹
      * (∑ c, (attnSpec x η dl).inp b (mstar (numbering S d T) (attnSpec x η dl)) c * ZA x η dl c ζ
        - ∑ v ∈ sameBefore x η dl b, LA x η dl b v * DA x η dl v ζ) := by
  rw [DA_eq x η dl hl b ζ, hc, zero_add]
  congr 1
  rw [GenX.pg_star_lam _ _ _ _ _ (jointPL_phiF (hR_A x η dl hl)) ((numbering S d T).lt_card b), if_pos hu]

/-- A use with a zero pivot has no direction. -/
lemma DA_zero (b : Tag S d T) (h : LA x η dl b b = 0) (ζ : Row) : DA x η dl b ζ = 0 := by
  rw [DA_eq x η dl hl b ζ, GenX.pg_star_lam _ _ _ _ _ (jointPL_phiF (hR_A x η dl hl)) ((numbering S d T).lt_card b)]
  split_ifs
  · have h' : GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0
        ((numbering S d T).idx b) ((numbering S d T).idx b) = 0 := h
    rw [h', _root_.inv_zero, zero_mul]
  · rw [zero_mul]

/-! ### G-vars as linear forms -/

omit hl in
lemma sameBefore_trans {a b c : Tag S d T} (hab : a ∈ sameBefore x η dl b) (hbc : b ∈ sameBefore x η dl c) :
    a ∈ sameBefore x η dl c := by
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and] at hab hbc ⊢
  exact ⟨hab.1.trans hbc.1, hab.2.trans hbc.2⟩

/-- A placeholder's G-var is its own coordinate. -/
lemma Z_ph (a : Tag S d T) (h : attnUse a = none) (ζ : Row) : ZA x η dl a ζ = XX a ζ := by
  have hs : sameBefore x η dl a = ∅ := by
    ext b
    simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
    rintro ⟨hlt, hc⟩
    rcases (cls_idx_eq_iff x η dl a b).1 hc with rfl | ⟨hne, _⟩
    · exact lt_irrefl _ hlt
    · exact hne h
  have ho : oppBefore x η dl a = ∅ := by
    ext b
    simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
    rintro ⟨-, hc⟩
    obtain ⟨w, dir, ha, _⟩ := (cls_idx_opp_iff x η dl a b).1 hc
    rw [h] at ha
    cases ha
  have hd := LA_diag x η dl hl a
  rw [hs, GamA_ph x η dl hl a h] at hd
  simp only [Finset.sum_empty, sub_zero, Real.sqrt_one] at hd
  rw [ZA_decomp x η dl hl a ζ, hs, ho, hd]
  simp

/-- **A G-var is a linear form** once the directions of its opposite class that it reads are. -/
lemma Z_ev (a : Tag S d T) (δ : Tag S d T → Tag S d T → ℝ)
    (hδ : ∀ b ∈ oppBefore x η dl a, cxA x η dl a b ≠ 0 → ∀ ζ, DA x η dl b ζ = ev (δ b) ζ) (ζ : Row) :
    ZA x η dl a ζ = ev (∑ b ∈ sameBefore x η dl a, LA x η dl a b • bs b + LA x η dl a a • bs a
      + ∑ b ∈ oppBefore x η dl a, cxA x η dl a b • δ b) ζ := by
  rw [ZA_decomp x η dl hl a ζ, ev, lin_add, lin_add, lin_sum, lin_sum, lin_smul, lin_bs]
  congr 1
  · congr 1
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [lin_smul, lin_bs]
  · refine Finset.sum_congr rfl fun b hb => ?_
    rw [lin_smul]
    by_cases h : cxA x η dl a b = 0
    · rw [h, zero_mul, zero_mul]
    · rw [hδ b hb h ζ, ev]

/-! ### A family with a lower-triangular Gram factor -/

section Tri

variable (a : Fin S → Tag S d T) (ha : Function.Injective a)
  (hsb : ∀ p b, b ∈ sameBefore x η dl (a p) ↔ ∃ q, q < p ∧ b = a q)

omit hl in
include ha hsb in
lemma sum_fam (p : Fin S) (F : Tag S d T → ℝ) :
    ∑ b ∈ sameBefore x η dl (a p), F b = ∑ q ∈ univ.filter (· < p), F (a q) := by
  have h : sameBefore x η dl (a p) = (univ.filter (· < p)).map ⟨a, ha⟩ := by
    ext b
    simp only [hsb, Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and, Function.Embedding.coeFn_mk]
    exact ⟨fun ⟨q, hq, e⟩ => ⟨q, hq, e.symm⟩, fun ⟨q, hq, e⟩ => ⟨q, hq, e.symm⟩⟩
  rw [h, Finset.sum_map]
  rfl

omit hl in
/-- A sum over positions whose terms vanish after q. -/
lemma sum_split (f : Fin S → ℝ) (q : Fin S) (hf : ∀ r, q < r → f r = 0) :
    ∑ r, f r = ∑ r ∈ univ.filter (· < q), f r + f q := by
  rw [Finset.sum_filter, show f q = ∑ r, (if r = q then f r else 0) by simp, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun r _ => ?_
  rcases lt_trichotomy r q with h | rfl | h
  · rw [if_pos h, if_neg h.ne, add_zero]
  · simp
  · rw [if_neg (not_lt.2 h.le), if_neg h.ne', hf r h, add_zero]

variable (Lt : Fin S → Fin S → ℝ) (hLt : ∀ q r, q < r → Lt q r = 0)
include ha hsb hLt

/-- The Cholesky row of a later use whose Gram against the family is `v Ltᵀ`. -/
theorem L_row (hpos : ∀ q, Lt q q ≠ 0) (b : Tag S d T) (v : Fin S → ℝ)
    (hGb : ∀ q, GamA x η dl b (a q) = ∑ r, v r * Lt q r)
    (hD : ∀ r s, s ≤ r → a r ∈ sameBefore x η dl b → LA x η dl (a r) (a s) = Lt r s) :
    ∀ q, a q ∈ sameBefore x η dl b → LA x η dl b (a q) = v q := by
  suffices h : ∀ n, ∀ q : Fin S, q.val = n → a q ∈ sameBefore x η dl b → LA x η dl b (a q) = v q from
    fun q => h q.val q rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro q hqn hq
  rw [LA_off x η dl hl b (a q) hq, sum_fam x η dl a ha hsb q, hGb q, hD q q le_rfl hq]
  have hs : ∑ r ∈ univ.filter (· < q), LA x η dl (a q) (a r) * LA x η dl b (a r)
      = ∑ r ∈ univ.filter (· < q), v r * Lt q r := by
    refine Finset.sum_congr rfl fun r hr => ?_
    have hr' : r < q := (Finset.mem_filter.1 hr).2
    have hm : a r ∈ sameBefore x η dl (a q) := (hsb q (a r)).2 ⟨r, hr', rfl⟩
    rw [hD q r hr'.le hq, ih r.val (by rw [← hqn]; exact hr') r rfl (sameBefore_trans x η dl hm hq), mul_comm]
  rw [hs, sum_split (fun r => v r * Lt q r) q (fun r h => by rw [hLt q r h, mul_zero]), add_sub_cancel_left,
    mul_div_cancel_right₀ _ (hpos q)]

/-- **The Cholesky factor of the family is `Lt`.** -/
theorem L_tri (hpos : ∀ q, 0 < Lt q q) (hG : ∀ p q, GamA x η dl (a p) (a q) = ∑ r, Lt p r * Lt q r) :
    ∀ p q, q ≤ p → LA x η dl (a p) (a q) = Lt p q := by
  suffices h : ∀ n, ∀ p : Fin S, p.val = n → ∀ q, q ≤ p → LA x η dl (a p) (a q) = Lt p q from
    fun p => h p.val p rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro p hpn
  have hoff : ∀ q, q < p → LA x η dl (a p) (a q) = Lt p q := fun q hq =>
    L_row x η dl hl a ha hsb Lt hLt (fun q => (hpos q).ne') (a p) (Lt p) (hG p)
      (fun r s hsr hr => ih r.val (by
        obtain ⟨r', hr', e⟩ := (hsb p (a r)).1 hr
        rw [ha e, ← hpn]
        exact hr') r rfl s hsr) q ((hsb p (a q)).2 ⟨q, hq, rfl⟩)
  intro q hqp
  rcases hqp.lt_or_eq with h | rfl
  · exact hoff q h
  rw [LA_diag x η dl hl (a q), sum_fam x η dl a ha hsb q, hG q q]
  have hs : ∑ r ∈ univ.filter (· < q), LA x η dl (a q) (a r) ^ 2 = ∑ r ∈ univ.filter (· < q), Lt q r * Lt q r :=
    Finset.sum_congr rfl fun r hr => by rw [hoff r (Finset.mem_filter.1 hr).2, sq]
  rw [hs, sum_split (fun r => Lt q r * Lt q r) q (fun r h => by rw [hLt q r h, mul_zero]), add_sub_cancel_left,
    Real.sqrt_mul_self (hpos q).le]

/-- The G-vars of a family with no opposite uses. -/
theorem Z_tri (hpos : ∀ q, 0 < Lt q q) (hG : ∀ p q, GamA x η dl (a p) (a q) = ∑ r, Lt p r * Lt q r)
    (hob : ∀ p, oppBefore x η dl (a p) = ∅) (p : Fin S) (ζ : Row) :
    ZA x η dl (a p) ζ = ∑ r, Lt p r * XX (a r) ζ := by
  rw [ZA_decomp x η dl hl (a p) ζ, hob, Finset.sum_empty, add_zero, sum_fam x η dl a ha hsb p,
    L_tri x η dl hl a ha hsb Lt hLt hpos hG p p le_rfl,
    sum_split (fun r => Lt p r * XX (a r) ζ) p (fun r h => by rw [hLt p r h, zero_mul])]
  congr 1
  exact Finset.sum_congr rfl fun r hr =>
    by rw [L_tri x η dl hl a ha hsb Lt hLt hpos hG p r (Finset.mem_filter.1 hr).2.le]

/-- The directions of the family: the input of use p is `Σ_r Lt p r W_r` with W read off earlier uses. -/
theorem DA_tri (hpos : ∀ q, 0 < Lt q q) (hG : ∀ p q, GamA x η dl (a p) (a q) = ∑ r, Lt p r * Lt q r)
    (hc : ∀ p, (attnSpec x η dl).cst (a p) (mstar (numbering S d T) (attnSpec x η dl)) = 0)
    (hu : ∀ p, usedLater (pMat (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
      ((numbering S d T).idx (a p)))
    (W : Fin S → Row → ℝ)
    (hin : ∀ p ζ, ∑ c, (attnSpec x η dl).inp (a p) (mstar (numbering S d T) (attnSpec x η dl)) c * ZA x η dl c ζ
      = ∑ r, Lt p r * W r ζ) :
    ∀ p ζ, DA x η dl (a p) ζ = W p ζ := by
  suffices h : ∀ n, ∀ p : Fin S, p.val = n → ∀ ζ, DA x η dl (a p) ζ = W p ζ from fun p => h p.val p rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro p hpn ζ
  rw [DA_use x η dl hl (a p) (hc p) (hu p) ζ, hin, sum_fam x η dl a ha hsb p,
    L_tri x η dl hl a ha hsb Lt hLt hpos hG p p le_rfl,
    sum_split (fun r => Lt p r * W r ζ) p (fun r h => by rw [hLt p r h, zero_mul])]
  have hs : ∑ r ∈ univ.filter (· < p), LA x η dl (a p) (a r) * DA x η dl (a r) ζ
      = ∑ r ∈ univ.filter (· < p), Lt p r * W r ζ := Finset.sum_congr rfl fun r hr => by
    have hr' := (Finset.mem_filter.1 hr).2
    rw [L_tri x η dl hl a ha hsb Lt hLt hpos hG p r hr'.le, ih r.val (by rw [← hpn]; exact hr') r rfl ζ]
  rw [hs, add_sub_cancel_left, inv_mul_cancel_left₀ (hpos p).ne']

end Tri

/-! ### A family of rank one -/

section One

omit hl in
/-- The first index where c is nonzero (S if there is none). -/
lemma exists_pivot (c : Fin S → ℝ) :
    ∃ k : ℕ, (∀ r : Fin S, r.val < k → c r = 0) ∧ (∀ r : Fin S, r.val = k → c r ≠ 0) := by
  classical
  have hex : ∃ k, k = S ∨ ∃ h : k < S, c ⟨k, h⟩ ≠ 0 := ⟨S, Or.inl rfl⟩
  refine ⟨Nat.find hex, fun r hr => ?_, fun r hr => ?_⟩
  · by_contra h
    exact Nat.find_min hex hr (Or.inr ⟨r.isLt, h⟩)
  · rcases Nat.find_spec hex with h | ⟨h, hc⟩
    · exact absurd (hr.trans h) r.isLt.ne
    · convert hc

variable (a : Fin S → Tag S d T) (ha : Function.Injective a)
  (hsb : ∀ p b, b ∈ sameBefore x η dl (a p) ↔ ∃ q, q < p ∧ b = a q)
  (c : Fin S → ℝ) (k : ℕ) (hk0 : ∀ r : Fin S, r.val < k → c r = 0) (hk : ∀ r : Fin S, r.val = k → c r ≠ 0)

/-- The unit coefficient of the family's single revealed coordinate. -/
def uOne (c : Fin S → ℝ) (k : ℕ) (q : Fin S) : ℝ := if q.val = k then c q / |c q| else 0

omit hl ha hsb hk0 in
include hk in
lemma uOne_mul (q : Fin S) (h : q.val = k) : c q * uOne c k q = |c q| := by
  have h0 : |c q| ≠ 0 := abs_ne_zero.2 (hk q h)
  rw [uOne, if_pos h]
  field_simp
  exact (sq_abs _).symm

include ha hsb hk0 hk

/-- **The Cholesky factor of a rank-one family**: column k only. -/
theorem L_one (hG : ∀ p q, GamA x η dl (a p) (a q) = c p * c q) :
    ∀ p q, q ≤ p → LA x η dl (a p) (a q) = c p * uOne c k q := by
  suffices h : ∀ n, ∀ p : Fin S, p.val = n → ∀ q, q ≤ p → LA x η dl (a p) (a q) = c p * uOne c k q from
    fun p => h p.val p rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro p hpn
  have hoff : ∀ q, q < p → LA x η dl (a p) (a q) = c p * uOne c k q := by
    intro q hq
    have ihq := ih q.val (by rw [← hpn]; exact hq) q rfl
    rw [LA_off x η dl hl (a p) (a q) ((hsb p (a q)).2 ⟨q, hq, rfl⟩), sum_fam x η dl a ha hsb q, hG p q,
      ihq q le_rfl]
    by_cases hqk : q.val = k
    · have hs : ∑ r ∈ univ.filter (· < q), LA x η dl (a q) (a r) * LA x η dl (a p) (a r) = 0 :=
        Finset.sum_eq_zero fun r hr => by
          have hr' := (Finset.mem_filter.1 hr).2
          rw [ihq r hr'.le, uOne, if_neg (by rw [← hqk]; exact (Fin.lt_def.1 hr').ne), mul_zero, zero_mul]
      rw [hs, sub_zero, uOne_mul c k hk q hqk]
      have h0 : |c q| ≠ 0 := abs_ne_zero.2 (hk q hqk)
      rw [uOne, if_pos hqk]
      field_simp
    · simp only [uOne, if_neg hqk, mul_zero, div_zero]
  intro q hqp
  rcases hqp.lt_or_eq with h | rfl
  · exact hoff q h
  rw [LA_diag x η dl hl (a q), sum_fam x η dl a ha hsb q, hG q q]
  have hs : ∑ r ∈ univ.filter (· < q), LA x η dl (a q) (a r) ^ 2
      = ∑ r ∈ univ.filter (· < q), (c q * uOne c k r) ^ 2 :=
    Finset.sum_congr rfl fun r hr => by rw [hoff r (Finset.mem_filter.1 hr).2]
  rw [hs]
  rcases lt_trichotomy q.val k with hlt | heq | hgt
  · rw [hk0 q hlt]
    simp
  · have h0 : ∑ r ∈ univ.filter (· < q), (c q * uOne c k r) ^ 2 = 0 :=
      Finset.sum_eq_zero fun r hr => by
        rw [uOne, if_neg (by rw [← heq]; exact (Fin.lt_def.1 (Finset.mem_filter.1 hr).2).ne)]
        simp
    rw [h0, sub_zero, Real.sqrt_mul_self_eq_abs, uOne_mul c k hk q heq]
  · have hkS : k < S := hgt.trans q.isLt
    have h1 : ∑ r ∈ univ.filter (· < q), (c q * uOne c k r) ^ 2 = c q * c q := by
      rw [Finset.sum_eq_single (⟨k, hkS⟩ : Fin S)]
      · have hc := hk ⟨k, hkS⟩ rfl
        have h0 : |c ⟨k, hkS⟩| ≠ 0 := abs_ne_zero.2 hc
        rw [uOne, if_pos rfl, mul_pow, div_pow, sq_abs, div_self (pow_ne_zero 2 hc), mul_one, sq]
      · intro r _ hr
        rw [uOne, if_neg (fun e => hr (Fin.ext e))]
        simp
      · intro h
        have hm : (⟨k, hkS⟩ : Fin S) ∈ univ.filter (· < q) :=
          Finset.mem_filter.2 ⟨Finset.mem_univ _, Fin.lt_def.2 hgt⟩
        exact absurd hm h
    rw [h1, sub_self, Real.sqrt_zero, uOne, if_neg hgt.ne', mul_zero]

/-- The G-vars of a rank-one family whose opposite-class coefficients vanish: Z_p = c_p Σ_q u_q X_q. -/
theorem Z_one (hG : ∀ p q, GamA x η dl (a p) (a q) = c p * c q)
    (hopp : ∀ p, ∀ b ∈ oppBefore x η dl (a p), cxA x η dl (a p) b = 0) (p : Fin S) (ζ : Row) :
    ZA x η dl (a p) ζ = c p * ∑ q, uOne c k q * XX (a q) ζ := by
  rw [ZA_decomp x η dl hl (a p) ζ,
    Finset.sum_eq_zero (s := oppBefore x η dl (a p)) (fun b hb => by rw [hopp p b hb, zero_mul]), add_zero,
    sum_fam x η dl a ha hsb p, Finset.mul_sum,
    sum_split (fun q => c p * (uOne c k q * XX (a q) ζ)) p (fun r h => by
      rw [uOne]
      split_ifs with hr
      · rw [hk0 p (by rw [← hr]; exact Fin.lt_def.1 h), zero_mul]
      · rw [zero_mul, mul_zero])]
  rw [L_one x η dl hl a ha hsb c k hk0 hk hG p p le_rfl, mul_assoc]
  congr 1
  exact Finset.sum_congr rfl fun r hr => by
    rw [L_one x η dl hl a ha hsb c k hk0 hk hG p r (Finset.mem_filter.1 hr).2.le, mul_assoc]

/-- The directions of a rank-one family with inputs c_p R: (sign c_k) R at k, zero elsewhere. -/
theorem DA_one (hG : ∀ p q, GamA x η dl (a p) (a q) = c p * c q)
    (hc : ∀ p, (attnSpec x η dl).cst (a p) (mstar (numbering S d T) (attnSpec x η dl)) = 0)
    (hu : ∀ p, usedLater (pMat (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
      ((numbering S d T).idx (a p)))
    (R : Row → ℝ)
    (hin : ∀ p ζ, ∑ c', (attnSpec x η dl).inp (a p) (mstar (numbering S d T) (attnSpec x η dl)) c' * ZA x η dl c' ζ
      = c p * R ζ) :
    ∀ q ζ, DA x η dl (a q) ζ = uOne c k q * R ζ := by
  suffices h : ∀ n, ∀ q : Fin S, q.val = n → ∀ ζ, DA x η dl (a q) ζ = uOne c k q * R ζ from
    fun q => h q.val q rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro q hqn ζ
  have hL := L_one x η dl hl a ha hsb c k hk0 hk hG
  by_cases hqk : q.val = k
  · rw [DA_use x η dl hl (a q) (hc q) (hu q) ζ, hin, sum_fam x η dl a ha hsb q, hL q q le_rfl,
      uOne_mul c k hk q hqk]
    have hs : ∑ r ∈ univ.filter (· < q), LA x η dl (a q) (a r) * DA x η dl (a r) ζ = 0 :=
      Finset.sum_eq_zero fun r hr => by
        have hr' := (Finset.mem_filter.1 hr).2
        rw [hL q r hr'.le, uOne, if_neg (by rw [← hqk]; exact (Fin.lt_def.1 hr').ne), mul_zero, zero_mul]
    have h0 : |c q| ≠ 0 := abs_ne_zero.2 (hk q hqk)
    rw [hs, sub_zero, uOne, if_pos hqk]
    field_simp
  · rw [DA_zero x η dl hl (a q) (by rw [hL q q le_rfl, uOne, if_neg hqk, mul_zero]), uOne, if_neg hqk, zero_mul]

omit hl ha hsb in
/-- The revealed coordinate has unit weight wherever c is nonzero. -/
lemma uOne_sq (j : Fin S) : c j * ∑ q, uOne c k q ^ 2 = c j := by
  by_cases hkS : k < S
  · rw [Finset.sum_eq_single (⟨k, hkS⟩ : Fin S)]
    · have hc := hk ⟨k, hkS⟩ rfl
      rw [uOne, if_pos rfl, div_pow, sq_abs, div_self (pow_ne_zero 2 hc), mul_one]
    · intro r _ hr
      rw [uOne, if_neg (fun e => hr (Fin.ext e))]
      simp
    · simp
  · rw [hk0 j (by omega), zero_mul]

/-- A later use whose Gram against the family is w c reads w off the revealed coordinate. -/
theorem L_row_one (hG : ∀ p q, GamA x η dl (a p) (a q) = c p * c q) (b : Tag S d T) (w : ℝ)
    (hmem : ∀ q, a q ∈ sameBefore x η dl b) (hGb : ∀ q, GamA x η dl b (a q) = w * c q) (j : Fin S) :
    c j * ∑ q, LA x η dl b (a q) * uOne c k q = c j * w := by
  by_cases hkS : k < S
  · have hL := L_one x η dl hl a ha hsb c k hk0 hk hG
    have hc := hk ⟨k, hkS⟩ rfl
    have h0 : |c ⟨k, hkS⟩| ≠ 0 := abs_ne_zero.2 hc
    rw [Finset.sum_eq_single (⟨k, hkS⟩ : Fin S)]
    · rw [LA_off x η dl hl b (a ⟨k, hkS⟩) (hmem _), sum_fam x η dl a ha hsb _, hGb,
        hL _ _ le_rfl, uOne_mul c k hk _ rfl]
      have hs : ∑ r ∈ univ.filter (· < (⟨k, hkS⟩ : Fin S)), LA x η dl (a ⟨k, hkS⟩) (a r) * LA x η dl b (a r) = 0 :=
        Finset.sum_eq_zero fun r hr => by
          have hr' := (Finset.mem_filter.1 hr).2
          rw [hL _ r hr'.le, uOne, if_neg (Fin.lt_def.1 hr').ne, mul_zero, zero_mul]
      rw [hs, sub_zero, uOne, if_pos rfl]
      congr 1
      field_simp
      rw [sq_abs]
    · intro r _ hr
      rw [uOne, if_neg (fun e => hr (Fin.ext e)), mul_zero]
    · simp
  · rw [hk0 j (by omega), zero_mul, zero_mul]

end One

end TensorEngine.Programs.AttnNet.Gm

end
