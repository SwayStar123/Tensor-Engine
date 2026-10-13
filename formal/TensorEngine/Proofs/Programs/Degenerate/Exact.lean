/- Degenerate NETSOR⊤+ programs, part 2: when the inputs do not read the moments (`MomentFree φ`; general NETSOR⊤),
   a zero limit pivot forces an EXACT linear relation between inputs at every width (`exact_of_momentFree`), so
   the program is rank stable (`rankStableG_of_momentFree`) and the master theorem needs no nondegeneracy hypothesis.

   Proof (strong induction on the use u, all at the fixed horizon K):
   1. the earlier zero-pivot uses are exact (induction hypothesis), so their empirical pivots are 0
      (`pivot_zero_of_span`), hence `PivotsOK K u` and the master theorem holds at stage u (`netsorGenM_master_deg`);
   2. an exact earlier use k has g^k = Σ β_s g^s at every width (linearity of the executed op, same matrix and
      orientation within a class); averaging (g^k − Σ β_s g^s)² (identically 0) and the master theorem give
      E (Z^k − Σ β_s Z^s)² = 0, so the same relation holds for the limit row map at EVERY Gaussian row (continuity,
      the Gaussian charges open sets);
   3. every row of the executed program is a value of the limit row map (`rowmap_surj`): solve for the Gaussian row
      coordinate by coordinate; a nonzero pivot makes coordinate k affine in ξ_k with nonzero slope
      (`zG_update_self`), a zero pivot is exact on both sides by step 2;
   4. a zero limit pivot of u makes the limit input of u a fixed linear combination of the earlier limit inputs of
      its class at every Gaussian row (`limit_span_of_pivot_zero`: Gram-Schmidt in L² with zero pivots, the residual
      is continuous with zero mean square, and the directions are combinations of the inputs);
   5. the inputs of the executed rows are the limit inputs at the rows of step 3 (moment-free inputs), so the
      relation of step 4 holds exactly at every width. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Degenerate.GS
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-! ### The empirical inner product as a bilinear form -/

/-- ⟨a, b⟩_n as a bilinear form. -/
def ipForm (n : ℕ) : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun a b => ip a b)
    (fun a1 a2 b => by unfold ip; rw [← add_div, ← Finset.sum_add_distrib]; congr 1; simp [add_mul])
    (fun r a b => by
      simp only [ip, Pi.smul_apply, smul_eq_mul]
      rw [mul_div_assoc', Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring)
    (fun a b1 b2 => by unfold ip; rw [← add_div, ← Finset.sum_add_distrib]; congr 1; simp [mul_add])
    (fun r a b => by
      simp only [ip, Pi.smul_apply, smul_eq_mul]
      rw [mul_div_assoc', Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring)

lemma ipForm_symm (n : ℕ) (a b : Fin n → ℝ) : ipForm n a b = ipForm n b a := by
  show ip a b = ip b a
  exact ip_comm a b

lemma ipForm_pos (n : ℕ) (a : Fin n → ℝ) : 0 ≤ ipForm n a a := by
  show 0 ≤ ip a a
  unfold ip
  exact div_nonneg (Finset.sum_nonneg fun i _ => mul_self_nonneg _) (Nat.cast_nonneg n)

/-- An input that is exactly a linear combination of the earlier inputs of its class has a zero empirical pivot. -/
lemma empPivot_eq_zero_of_rel (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n u : ℕ}
    (Ws : Idx M n → ℝ) (β : ℕ → ℝ)
    (h : ∀ j, xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) u j
      = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          β s * xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) s j else 0) :
    empPivot mat tr σ φ ψ n u Ws = 0 := by
  set X := xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) with hX
  have hspan : X u = ∑ t : Fin u, if cls mat tr t = cls mat tr u then β t • X t else 0 := by
    funext j
    rw [h j, Finset.sum_apply]
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> simp
  have := pivot_zero_of_span (ipForm n) (cls mat tr) X (ipForm_symm n) (ipForm_pos n) β hspan
  exact this

/-! ### The executed G-vars of an exact use -/

/-- G-var k of the stage-K executed array: the executed op of instruction k on its input. -/
lemma gvarsT_colD (X : InMap) {n k K : ℕ} (hk : k < K) (Ws : Idx M n → ℝ) (j : Fin n) :
    gvarsT mat tr X n K Ws j ⟨k, hk⟩
      = (if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)
          else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)) j := by
  have h := congrFun (congrFun (gvarsT_restrictD mat tr X (Nat.succ_le_of_lt hk) Ws) j) (Fin.last k)
  have hc : (Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k) : Fin K) = ⟨k, hk⟩ := rfl
  rw [hc] at h
  rw [h]
  show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n k Ws j) _ (Fin.last k) = _
  rw [Fin.snoc_last]

/-- The executed ops are linear in their input. -/
lemma linear_sum {n k : ℕ} (W : Fin n → Fin n → ℝ) (c : ℝ) (P : Fin k → Prop) [DecidablePred P]
    (β : Fin k → ℝ) (y : Fin k → Fin n → ℝ) (j : Fin n) :
    Ops.linear c W (fun i => ∑ s, if P s then β s * y s i else 0) j
      = ∑ s, if P s then β s * Ops.linear c W (y s) j else 0 := by
  simp only [Ops.linear_apply]
  have h1 : ∀ i, W j i * (∑ s, if P s then β s * y s i else 0) = ∑ s, if P s then β s * (W j i * y s i) else 0 :=
    fun i => by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by split_ifs <;> ring
  simp_rw [h1, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : P s
  · simp only [hs, if_true]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · simp [hs]

lemma linearT_sum {n k : ℕ} (W : Fin n → Fin n → ℝ) (c : ℝ) (P : Fin k → Prop) [DecidablePred P]
    (β : Fin k → ℝ) (y : Fin k → Fin n → ℝ) (j : Fin n) :
    Ops.linearT c W (fun i => ∑ s, if P s then β s * y s i else 0) j
      = ∑ s, if P s then β s * Ops.linearT c W (y s) j else 0 := by
  simp only [Ops.linearT_apply]
  have h1 : ∀ i, (∑ s, if P s then β s * y s i else 0) * W i j = ∑ s, if P s then β s * (y s i * W i j) else 0 :=
    fun i => by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun s _ => by split_ifs <;> ring
  simp_rw [h1, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : P s
  · simp only [hs, if_true]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · simp [hs]

/-- If the input of k is exactly Σ β_s x^s (earlier uses of its class), then so is its G-var: g^k = Σ β_s g^s. -/
lemma gvar_rel_of_input_rel (X : InMap) {n k K : ℕ} (hk : k < K) (Ws : Idx M n → ℝ) (β : ℕ → ℝ)
    (h : ∀ j, xin X (gvarsT mat tr X n k Ws) k j
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * xin X (gvarsT mat tr X n k Ws) s j else 0)
    (j : Fin n) :
    eg (gvarsT mat tr X n K Ws j) k
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg (gvarsT mat tr X n K Ws j) s else 0 := by
  rw [show eg (gvarsT mat tr X n K Ws j) k = gvarsT mat tr X n K Ws j ⟨k, hk⟩ from eg_of_lt _ ⟨k, hk⟩,
    gvarsT_colD mat tr X hk Ws j]
  have hx : xin X (gvarsT mat tr X n k Ws) k = fun i => ∑ s : Fin k, if cls mat tr s = cls mat tr k then
      β s * xin X (gvarsT mat tr X n k Ws) s i else 0 := funext h
  have hop : (if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (fun i => ∑ s : Fin k,
        if cls mat tr s = cls mat tr k then β s * xin X (gvarsT mat tr X n k Ws) s i else 0)
      else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (fun i => ∑ s : Fin k,
        if cls mat tr s = cls mat tr k then β s * xin X (gvarsT mat tr X n k Ws) s i else 0)) j
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * (if tr k then
          Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) s)
          else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) s)) j else 0 := by
    by_cases htr : tr k
    · simp only [htr, if_true]
      exact linearT_sum _ _ (fun s : Fin k => cls mat tr s = cls mat tr k) (fun s => β s)
        (fun s => xin X (gvarsT mat tr X n k Ws) s) j
    · simp only [htr, Bool.false_eq_true, if_false]
      exact linear_sum _ _ (fun s : Fin k => cls mat tr s = cls mat tr k) (fun s => β s)
        (fun s => xin X (gvarsT mat tr X n k Ws) s) j
  rw [hx, hop]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hc : cls mat tr s = cls mat tr k
  · simp only [hc, if_true]
    have hsK : (s : ℕ) < K := s.isLt.trans hk
    rw [show eg (gvarsT mat tr X n K Ws j) s = gvarsT mat tr X n K Ws j ⟨s, hsK⟩ from eg_of_lt _ ⟨s, hsK⟩,
      gvarsT_colD mat tr X hsK Ws j]
    obtain ⟨hm, ht⟩ := (cls_eq_iff mat tr).1 hc
    rw [xin_gvarsT_stage mat tr X le_rfl s.isLt.le Ws, hm, ht]
  · simp only [hc, if_false]

/-! ### Every executed row is a value of the limit row map -/

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Surjectivity onto the rows satisfying the exact relations: if every zero-pivot coordinate of the row map is a
    fixed linear combination of earlier coordinates of its class (at every Gaussian row), every row g satisfying
    the same relations is a value of the row map. -/
lemma rowmap_surj {u : ℕ} (θ : ParG u) (β : ℕ → ℕ → ℝ)
    (hrel : ∀ k < u, pg θ 0 k k = 0 → ∀ ξ, eg (zG mat tr σ φ u θ ξ) k
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β k s * eg (zG mat tr σ φ u θ ξ) s else 0)
    (g : Fin u → ℝ) (hg : ∀ k < u, pg θ 0 k k = 0 → eg g k
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β k s * eg g s else 0) :
    ∃ ξ, zG mat tr σ φ u θ ξ = g := by
  have key : ∀ m ≤ u, ∃ ξ : Fin u → ℝ, ∀ c : Fin u, (c : ℕ) < m → zG mat tr σ φ u θ ξ c = g c := by
    intro m
    induction m with
    | zero => exact fun _ => ⟨0, fun c hc => absurd hc (Nat.not_lt_zero _)⟩
    | succ m ih =>
      intro hm
      obtain ⟨ξ, hξ⟩ := ih (Nat.le_of_succ_le hm)
      have hmu : m < u := Nat.lt_of_succ_le hm
      set k : Fin u := ⟨m, hmu⟩ with hk
      by_cases h0 : pg θ 0 m m = 0
      · refine ⟨ξ, fun c hc => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hc with hc' | hc'
        · exact hξ c hc'
        · have hck : c = k := Fin.ext hc'
          subst hck
          have h1 := hrel m hmu h0 ξ
          have h2 := hg m hmu h0
          rw [eg_of_lt _ k] at h1
          rw [eg_of_lt _ k] at h2
          rw [h1, h2]
          refine Finset.sum_congr rfl fun s _ => ?_
          split_ifs
          · have hs : (s : ℕ) < u := s.isLt.trans hmu
            rw [eg_of_lt _ ⟨s, hs⟩, eg_of_lt _ ⟨s, hs⟩, hξ ⟨s, hs⟩ s.isLt]
          · rfl
      · set x := ξ k + (g k - zG mat tr σ φ u θ ξ k) / pg θ 0 m m with hx
        refine ⟨Function.update ξ k x, fun c hc => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hc with hc' | hc'
        · have hlt : c < k := hc'
          show stG mat tr σ φ u θ (Function.update ξ k x) c 0 = g c
          rw [stG_update_lt mat tr σ φ θ ξ k x c hlt 0]
          exact hξ c hc'
        · have hck : c = k := Fin.ext hc'
          subst hck
          rw [zG_update_self mat tr σ φ θ ξ k x]
          have : pg θ 0 (k : ℕ) (k : ℕ) = pg θ 0 m m := rfl
          rw [this, hx]
          field_simp
          ring
  obtain ⟨ξ, hξ⟩ := key u le_rfl
  exact ⟨ξ, funext fun c => hξ c c.isLt⟩

end TensorEngine.Programs.GenX
