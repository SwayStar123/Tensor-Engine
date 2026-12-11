-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.PrefixLaw
import TensorEngine.Proofs.RankFree.LipVector

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Operator-norm event for the common normalized matrix draw. -/
def opEvent (M n : ℕ) : Set (Draw M n) :=
  {W | ∀ m : Fin M, Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8}

/-- All gates are jointly Lipschitz on a common parameter cube. -/
def Program.lipCube (ρ C : ℝ) : Prop :=
  ∀ k < K, ∀ u v (a b : Row (count L P.stage k)), ‖a - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ → ‖b - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
    |P.φ k (u, a) - P.φ k (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖)

/-- A moment-free execution with externally supplied deterministic scalars. -/
abbrev Program.fixedRows (a : Row L) (k n : ℕ) (W : Draw M n) :=
  GenX.gvarsT P.mat P.tr (P.atParams a) n k W

lemma lip_common_cube (h : P.gatePL 0) : ∃ ρ > 0, ∃ C > 0, P.lipCube ρ C := by
  have hfinite (J : ℕ) (hJ : J ≤ K) : ∃ ρ > 0, ∃ C > 0,
      ∀ k < J, ∀ u v (a b : Row (count L P.stage k)),
        ‖a - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
        ‖b - (fun l : Fin (count L P.stage k) => P.star k l)‖ ≤ ρ →
        |P.φ k (u, a) - P.φ k (v, b)| ≤ C * (‖u - v‖ + ‖a - b‖) := by
    induction J with
    | zero => exact ⟨1, zero_lt_one, 1, zero_lt_one, fun _ hk => (Nat.not_lt_zero _ hk).elim⟩
    | succ J ih =>
      obtain ⟨ρ, hρ, C, hC, hp⟩ := ih (Nat.le_of_succ_le hJ)
      obtain ⟨_, δ, hδ, D, hD, hg⟩ := h J (Nat.lt_of_succ_le hJ)
      refine ⟨min ρ δ, lt_min hρ hδ, max C (3 * D), hC.trans_le (le_max_left _ _), ?_⟩
      intro k hk u v a b ha hb
      rcases (Nat.le_of_lt_succ hk).lt_or_eq with hk' | rfl
      · exact (hp k hk' u v a b (ha.trans (min_le_left ..)) (hb.trans (min_le_left ..))).trans
          (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity))
      · have hh := hg u v a b (ha.trans (min_le_right ..)) (hb.trans (min_le_right ..))
        simp only [pow_zero] at hh
        refine hh.trans ?_
        rw [show D * (‖u - v‖ + ‖a - b‖) * (1 + 1 + 1) =
            3 * D * (‖u - v‖ + ‖a - b‖) by ring]
        exact mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity)
  exact hfinite K le_rfl

lemma lip_hcont (hφ : P.gatePL 0) : P.gateCont (fun _ => 1) := by
  obtain ⟨ρ, hρ, C, hC, hLip⟩ := lip_common_cube P hφ
  intro k hk
  have hf (a : ℕ) : Measurable (P.frozen k a) ∧ Measurable.PolyBounded (P.frozen k a) := by
    by_cases ha : a < k
    · rw [P.frozen_gate_eq k a ha]
      let c : Row (count L P.stage a) := fun l => P.star a l
      have hb : ‖c - c‖ ≤ ρ := by simpa using hρ.le
      have hma := (hφ a (ha.trans hk)).1
      refine ⟨hma.comp (measurable_id.prodMk measurable_const), |P.φ a (0, c)| + C, 1, fun u => ?_⟩
      have hh := hLip a (ha.trans hk) u 0 c c hb hb
      simp only [sub_zero, sub_self, norm_zero, add_zero] at hh
      have ht := abs_add_le (P.φ a (u, c) - P.φ a (0, c)) (P.φ a (0, c))
      rw [sub_add_cancel] at ht
      simp only [pow_one]
      exact ht.trans (by nlinarith [norm_nonneg u, abs_nonneg (P.φ a (0, c))])
    · rw [P.frozen_gate_outside k a (le_of_not_gt ha)]
      exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
  exact local_pl_hcont (Measurable.polyMoments_limLaw (fun a => (hf a).1) (fun a => (hf a).2) k)
    (hφ k hk)

/-- The terminal cube projects to each local Lipschitz cube by measurable prefix consistency. -/
lemma fixed_lipschitz_on_op {ρ C : ℝ} (hρ : 0 < ρ) (hC : 0 < C) (h : P.lipCube ρ C)
    (hm : P.Mixed Set.univ) :
    ∃ B > 0, ∀ n > 0, ∀ k ≤ K, ∀ a b : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ → ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n, ∀ t < k,
        euclid (GenX.colOf (P.fixedRows a k n W) t) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows a k n V) t) ≤
          B * euclid (W - V) ∧
        euclid (GenX.colOf (P.fixedRows a k n W) t - GenX.colOf (P.fixedRows b k n W) t) ≤
          B * √(n : ℝ) * ‖a - b‖ := by
  let θ : Row L := fun l => P.star K l
  let θk (k : ℕ) : Row (count L P.stage k) := fun l => P.star k l
  let param (a : Row L) (k : ℕ) := read a (count L P.stage k)
  have hp (a : Row L) {k : ℕ} (hk : k ≤ K) (ha : ‖a - θ‖ ≤ ρ) :
      ‖param a k - θk k‖ ≤ ρ := by
    apply (pi_norm_le_iff_of_nonneg hρ.le).2
    intro l
    have hl : (l : ℕ) < L := (P.lt_count_iff.1 l.isLt).1
    let j : Fin L := ⟨l, hl⟩
    have he : param a k l = a j := by
      dsimp only [param, read, eg]
      exact dite_eq_left hl
    rw [Pi.sub_apply, he]
    change ‖a j - P.star k l‖ ≤ ρ
    rw [← P.star_prefix_mixed hm hk le_rfl l.isLt]
    exact (norm_le_pi_norm (a - θ) j).trans ha
  have hpSub (a b : Row L) (k : ℕ) : ‖param a k - param b k‖ ≤ ‖a - b‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
    intro l
    have hl : (l : ℕ) < L := (P.lt_count_iff.1 l.isLt).1
    let j : Fin L := ⟨l, hl⟩
    simpa only [param, read, eg, dite_eq_left hl, Pi.sub_apply] using norm_le_pi_norm (a - b) j
  let g (k n : ℕ) (a : Row L) (W : Draw M n) (t : ℕ) :=
    GenX.colOf (P.fixedRows a k n W) t
  have hcol {k t n : ℕ} (ht : t < k) (a : Row L) (W : Draw M n) :
      g (k + 1) n a W t = g k n a W t := by
    unfold g Program.fixedRows
    exact GenX.colOf_snoc_lt _ _ ht
  have hop {k n : ℕ} (a : Row L) (W : Draw M n) :
      g (k + 1) n a W k = ClipMom.act P.mat P.tr W k
        (fun i => P.φ k (P.fixedRows a k n W i, param a k)) := by
    funext i
    change (if hk : k < k + 1 then P.fixedRows a (k + 1) n W i ⟨k, hk⟩ else 0) = _
    rw [dite_eq_left (Nat.lt_succ_self k)]
    exact congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) (k := k) (P.atParams a) W) i
  have hcolRow (k n : ℕ) (a : Row L) (W : Draw M n) (l : Fin k) :
      g k n a W l = fun i => P.fixedRows a k n W i l := by
    funext i
    change (if hl : (l : ℕ) < k then P.fixedRows a k n W i ⟨l, hl⟩ else 0) =
      P.fixedRows a k n W i l
    exact dite_eq_left l.isLt
  have hJ (J : ℕ) (hJ : J ≤ K) : ∃ B > 0, ∀ n > 0, ∀ a b : Row L,
      ‖a - θ‖ ≤ ρ → ‖b - θ‖ ≤ ρ → ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n, ∀ t < J,
        ClipMom.vn (g J n a W t) ≤ B * √(n : ℝ) ∧
        ClipMom.vn (g J n a W t - g J n a V t) ≤ B * euclid (W - V) ∧
        ClipMom.vn (g J n a W t - g J n b W t) ≤ B * √(n : ℝ) * ‖a - b‖ := by
    induction J with
    | zero => exact ⟨1, zero_lt_one, fun n hn a b ha hb W hW V hV t ht => (Nat.not_lt_zero t ht).elim⟩
    | succ J ih =>
      have hk : J < K := Nat.lt_of_succ_le hJ
      obtain ⟨B, hB, hb⟩ := ih (Nat.le_of_succ_le hJ)
      let A := C * ((J : ℝ) * B + ρ) + |P.φ J (0, θk J)|
      let D := B + 8 * A + (8 * C * (J : ℝ) * B + A) + 8 * C * ((J : ℝ) * B + 1) + 1
      have hA : 0 ≤ A := by dsimp [A]; positivity
      have hD : 0 < D := by dsimp [D]; positivity
      have hD₀' : 0 ≤ 8 * C * (J : ℝ) * B := by positivity
      have hD₁' : 0 ≤ 8 * C * ((J : ℝ) * B + 1) := by positivity
      have hDB : B ≤ D := by
        dsimp [D]
        nlinarith only [hA, hD₀', hD₁']
      refine ⟨D, hD, fun n hn a b ha hba W hW V hV t ht => ?_⟩
      let d := √(n : ℝ)
      have hd : 0 < d := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
      have hD₁ : 8 * A ≤ D := by
        dsimp [D]
        nlinarith only [hA, hB, hD₀', hD₁']
      have hD₂ : 8 * C * (J : ℝ) * B + A ≤ D := by
        dsimp [D]
        nlinarith only [hA, hB, hD₁']
      have hD₃ : 8 * C * ((J : ℝ) * B + 1) ≤ D := by
        dsimp [D]
        nlinarith only [hA, hB, hD₀']
      rcases (Nat.le_of_lt_succ ht).lt_or_eq with ht' | heq
      · simp only [hcol ht']
        have hh := hb n hn a b ha hba W hW V hV t ht'
        exact ⟨hh.1.trans (mul_le_mul_of_nonneg_right hDB hd.le),
          hh.2.1.trans (mul_le_mul_of_nonneg_right hDB (Real.sqrt_nonneg _)),
          hh.2.2.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hDB hd.le) (norm_nonneg _))⟩
      subst t
      let X (a : Row L) (W : Draw M n) : Row n := fun i => P.φ J (P.fixedRows a J n W i, param a J)
      have hsum (b : ℝ) (f : Fin J → ℝ) (hf : ∀ i, f i ≤ b) :
          (∑ i, f i) ≤ (J : ℝ) * b :=
        (Finset.sum_le_sum fun i _ => hf i).trans_eq (by simp [nsmul_eq_mul])
      have hmag (W : Draw M n) (hW : W ∈ opEvent M n) : ClipMom.vn (X a W) ≤ A * d := by
        let e : Row n := fun _ => P.φ J (0, θk J)
        have hvol := vn_le_mul_row_sum (x := X a W - e) (P.fixedRows a J n W) (0 : Fin n → Row J)
          hC.le hρ.le (fun i => by
            have hh := h J hk (P.fixedRows a J n W i) 0 (param a J) (θk J)
              (hp a hk.le ha) (by simpa only [θk, sub_self, norm_zero] using hρ.le)
            exact hh.trans (mul_le_mul_of_nonneg_left (add_le_add_right (hp a hk.le ha) _) hC.le))
        have hsum' : (∑ j : Fin J, ClipMom.vn (fun i => P.fixedRows a J n W i j - (0 : Row J) j))
            ≤ (J : ℝ) * (B * d) := hsum _ _ fun j => by
          simpa only [hcolRow, Pi.zero_apply, sub_zero] using
            (hb n hn a b ha hba W hW W hW j j.isLt).1
        have he : X a W = (X a W - e) + e := (sub_add_cancel _ _).symm
        rw [he]
        calc
          _ ≤ ClipMom.vn (X a W - e) + ClipMom.vn e := ClipMom.vn_add_le _ _
          _ ≤ C * ((J : ℝ) * (B * d) + ρ * d) + |P.φ J (0, θk J)| * d := by
            rw [show ClipMom.vn e = |P.φ J (0, θk J)| * d from ClipMom.vn_const _]
            exact add_le_add_left (hvol.trans (mul_le_mul_of_nonneg_left (add_le_add_left hsum' _) hC.le)) _
          _ = _ := by dsimp [A]; ring
      have hgap (a' : Row L) (ha' : ‖a' - θ‖ ≤ ρ) (W V : Draw M n) (D₀ : ℝ)
          (hcols : ∀ j : Fin J, ClipMom.vn (g J n a W j - g J n a' V j) ≤ D₀) :
          ClipMom.vn (X a W - X a' V) ≤ C * ((J : ℝ) * D₀ + ‖a - a'‖ * d) := by
        have hv := vn_le_mul_row_sum (x := X a W - X a' V) (P.fixedRows a J n W)
          (P.fixedRows a' J n V) hC.le (norm_nonneg (a - a')) (fun i =>
            (h J hk _ _ _ _ (hp a hk.le ha) (hp a' hk.le ha')).trans
              (mul_le_mul_of_nonneg_left (add_le_add_right (hpSub a a' J) _) hC.le))
        refine hv.trans (mul_le_mul_of_nonneg_left (add_le_add_left (hsum _ _ fun j => ?_) _) hC.le)
        have hj := hcols j
        rw [hcolRow, hcolRow] at hj
        exact hj
      rw [hop, hop, hop]
      refine ⟨?_, ?_, ?_⟩
      · exact ((act_vn_le P.mat P.tr (by norm_num : 0 ≤ (8 : ℝ)) hn (hW (P.mat J)) (X a W)).trans
          (mul_le_mul_of_nonneg_left (hmag W hW) (by norm_num))).trans
          (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hD₁ hd.le)
      · have hfirst := hgap a ha W V (B * euclid (W - V)) fun j =>
          (hb n hn a b ha hba W hW V hV j j.isLt).2.1
        simp only [sub_self, norm_zero, zero_mul, add_zero] at hfirst
        refine (ClipMom.vn_sub_le _ (ClipMom.act P.mat P.tr W J (X a V)) _).trans ?_
        have hseed := act_seed_gap P.mat P.tr W V (k := J) hn (X a V)
        have he : (euclid (W - V) / d) * (A * d) = A * euclid (W - V) := by field_simp
        have h₁ := (act_vn_sub_le P.mat P.tr (by norm_num : 0 ≤ (8 : ℝ)) hn (hW (P.mat J)) _ _).trans
          (mul_le_mul_of_nonneg_left hfirst (by norm_num))
        have h₂ := hseed.trans (mul_le_mul_of_nonneg_left (hmag V hV)
          (div_nonneg (Real.sqrt_nonneg _) hd.le))
        rw [he] at h₂
        refine (add_le_add h₁ h₂).trans ?_
        calc
          _ = (8 * C * (J : ℝ) * B + A) * euclid (W - V) := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_right hD₂ (Real.sqrt_nonneg _)
      · have hfirst := hgap b hba W W (B * d * ‖a - b‖) fun j =>
          (hb n hn a b ha hba W hW W hW j j.isLt).2.2
        have hh := (act_vn_sub_le P.mat P.tr (by norm_num : 0 ≤ (8 : ℝ)) hn (hW (P.mat J)) _ _).trans
          (mul_le_mul_of_nonneg_left hfirst (by norm_num))
        exact hh.trans (by
          have hbound := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hD₃ hd.le) (norm_nonneg (a - b))
          convert hbound using 1 <;> ring)
  obtain ⟨B, hB, hfin⟩ := hJ K le_rfl
  refine ⟨B, hB, fun n hn k hk a b ha hb W hW V hV t ht => ?_⟩
  have he (a : Row L) (W : Draw M n) : g K n a W t = g k n a W t := by
    funext i
    simp only [g, GenX.colOf, dite_eq_left ht, dite_eq_left (ht.trans_le hk)]
    exact congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr (P.atParams a) hk W) i) ⟨t, ht⟩
  simpa only [he, ← euclid_eq_vn] using hfin n hn a b ha hb W hW V hV t (ht.trans_le hk)

end TensorEngine.Programs.RankFree
