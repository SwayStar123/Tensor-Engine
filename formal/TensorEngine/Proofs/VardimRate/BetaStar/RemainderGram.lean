import TensorEngine.Proofs.VardimRate.BetaStar.FitQueryIndices
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderControl
import TensorEngine.Proofs.VardimRate.BetaStar.RowGrowth

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The fitted triangular blocks encode the empirical input Gram exactly. -/
theorem fitted_gram_eq (n : C → ℕ) (hn : ∀ c, 0 < n c) (x : P.Sample n)
    (p : ℕ) (R : ℝ) (K : P.Radii R) (B Y : ℝ) (J : P.RawFit n x p K B Y P.T)
    (t r s : Fin P.T) (hr : r ∈ insert t (P.same t)) (hs : s ∈ insert t (P.same t)) :
    (∑ i ∈ insert t (P.same t), (if i ≤ r then J.θ.a r i else 0) *
        (if i ≤ s then J.θ.a s i else 0)) =
      ⟪P.inputs n x.1 r,P.inputs n x.1 s⟫_ℝ / n (P.spec.source (P.spec.mat t)) := by
  let Q := P.queries n
  let h := P.inputs n x.1
  let U := insert t (P.same t)
  have hb (i : Fin P.T) : i ∈ U ↔ i.val ∈ insert t.val (Q.prev t false) := by
    simp only [U,mem_insert,P.same_iff_prev n]
    exact or_congr Fin.val_inj.symm Iff.rfl
  have hmap : U.map Fin.valEmbedding = insert t.val (Q.prev t false) := by
    ext i
    constructor
    · intro hi
      obtain ⟨j,hj,rfl⟩ := mem_map.mp hi
      exact (hb j).mp hj
    · intro hi
      have hlt : i < P.T := by
        rcases mem_insert.mp hi with rfl | hi
        · exact t.isLt
        · exact (Q.mem_prev_same.mp hi).1.trans t.isLt
      exact mem_map.mpr ⟨⟨i,hlt⟩,(hb ⟨i,hlt⟩).mpr hi,rfl⟩
  have hθ (a i : Fin P.T) :
      (if i ≤ a then J.θ.a a i else 0) = Q.entry h a i := by
    have h := J.actual_a a i a.isLt
    rw [h]
    unfold Queries.entry
    by_cases hi : i ≤ a
    · rw [if_pos hi]
      simp only [Q, Fin.val_inj, P.same_iff_prev n] <;> rfl
    · have hi' : a.val < i.val := lt_of_not_ge hi
      have hn : i.val ∉ Q.prev a false := fun H => (lt_asymm hi') (Q.mem_prev_same.mp H).1
      simp only [if_neg hi,if_neg hi'.ne,if_neg hn]
  simp_rw [hθ]
  have hc := Q.query_gram h t r s ((hb r).mp hr) ((hb s).mp hs)
    (hn (P.spec.source (P.spec.mat t)))
  rw [← hmap,sum_map] at hc
  exact hc

/-- The Gram part of the remainder comparison uses only normalized input errors. -/
theorem remainder_gram_compare (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M : ℝ) :
    ∃ A > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (B δ Y : ℝ), 0 < δ → δ ≤ 1 →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q)),
      ∀ t, ∀ r ∈ insert t (P.same t), ∀ s ∈ insert t (P.same t),
      |(∑ i ∈ insert t (P.same t), (if i ≤ r then J.θ.a r i else 0) *
        (if i ≤ s then J.θ.a s i else 0)) -
        P.spec.hatScale (VardimRate.minimumRatios n) t * P.rowMean (P.spec.inputClass t)
          (fun z => P.rowH J.θ z r * P.rowH J.θ z s)| ≤ A*δ := by
  obtain ⟨B₀,hB,hGrowth⟩ := P.row_growth p q hp (K.radius P.T) (K.positive P.T)
  let d := (p+1)^(P.depth/2)
  let e := 2*d
  let L := Real.sqrt (4*B₀^2*|M|)
  let A := 1+|R| *(2*L+2)
  have hL : 0 ≤ L := Real.sqrt_nonneg _
  refine ⟨A,by unfold A; positivity,?_⟩
  intro n hn x B δ Y hδ hδ₁ hgood J t r hr s hs
  let c := P.spec.inputClass t
  let Q (r : Fin P.T) := embed n c (fun i => P.rowH J.θ (P.gaussianRow n x c i) r)
  have hc (j : Fin P.T) (hj : j ∈ insert t (P.same t)) : P.spec.inputClass j = c :=
    P.inputClass_same hj
  have hEnv (z : Fin P.T → ℝ) (r : Fin P.T) :
      P.rowH J.θ z r ^ 2 ≤ (4*B₀^2)*(1+‖z‖^e) := by
    by_cases hr : r.val ∈ P.steps
    · let o := (p+1)^((P.rank r+1)/2)
      have hro := P.rank_lt_depth p q hp hr
      have ho : 2*o ≤ e := by
        unfold o e d
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (Nat.succ_pos p) (by omega))
      have hh := (hGrowth J.θ J.bound z r hr).2
      have h₁ := pow_le_pow_left₀ (abs_nonneg _) hh 2
      rw [sq_abs,mul_pow] at h₁
      refine h₁.trans ?_
      have h₂ : (1+‖z‖^o)^2 ≤ 2*(1+‖z‖^(2*o)) := by
        rw [Nat.mul_comm 2, pow_mul]
        nlinarith [sq_nonneg (‖z‖^o-1)]
      by_cases hz : ‖z‖ ≤ 1
      · have ht : ‖z‖^(2*o) ≤ 1 := pow_le_one₀ (norm_nonneg _) hz
        have hu : (1+‖z‖^o)^2 ≤ 4*(1+‖z‖^e) := by
          nlinarith [pow_nonneg (norm_nonneg z) e]
        exact (mul_le_mul_of_nonneg_left hu (sq_nonneg B₀)).trans_eq (by ring)
      · have hu := pow_le_pow_right₀ (le_of_not_ge hz) ho
        have hz' : (1+‖z‖^o)^2 ≤ 4*(1+‖z‖^e) := h₂.trans
          (by linarith only [hu,pow_nonneg (norm_nonneg z) e])
        exact (mul_le_mul_of_nonneg_left hz' (sq_nonneg B₀)).trans_eq (by ring)
    · rw [P.rowH_padding p q hp J.θ z r hr,zero_pow (by decide : (2:ℕ) ≠ 0)]
      positivity
  have hc₁ : 0 < (n c:ℝ) := by exact_mod_cast hn.pos c
  have hnorm (j : Fin P.T) : ‖Q j‖ / Real.sqrt (n c) ≤ L := by
    have h2 : ‖Q j‖^2 = ∑ i : Fin (n c), P.rowH J.θ (P.gaussianRow n x c i) j^2 := by
      rw [← real_inner_self_eq_norm_sq]
      simp only [Q,inner_embed,sq]
    have h3 : ‖Q j‖^2 / n c ≤ 4*B₀^2*|M| := by
      rw [h2]
      calc
        _ ≤ (∑ i : Fin (n c), (4*B₀^2)*(1+‖P.gaussianRow n x c i‖^e))/(n c : ℝ) :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hEnv _ j) hc₁.le
        _ ≤ _ := by
          rw [← mul_sum,mul_div_assoc]
          have hav : P.rowAverage n x c (fun z => 1+‖z‖^e) ≤ |M| :=
            (hgood.1.gram_envelope c).trans (le_abs_self _)
          exact mul_le_mul_of_nonneg_left hav (by positivity)
    apply Real.le_sqrt_of_sq_le
    simpa only [div_pow,Real.sq_sqrt hc₁.le,L] using h3
  have hErr (j : Fin P.T) (hj : j ∈ insert t (P.same t)) :
      ‖P.inputs n x.1 j-Q j‖/Real.sqrt (n c) ≤ δ := by
    let V (b : C) := embed n b (fun i => P.rowH J.θ (P.gaussianRow n x b i) j)
    have h := J.h_normalized j
    change ‖P.inputs n x.1 j - V (P.spec.inputClass j)‖ /
        Real.sqrt (n (P.spec.inputClass j)) ≤ δ at h
    rw [hc j hj] at h
    exact h
  have hDiff := inner_transfer (P.inputs n x.1 r) (P.inputs n x.1 s) (Q r) (Q s) δ L (n c)
    hc₁ hδ.le (hErr r hr) (hErr s hs) (hnorm r) (hnorm s)
  have hOrd : |P.rowAverage n x c (fun z => P.rowH J.θ z r*P.rowH J.θ z s) -
      P.rowMean c (fun z => P.rowH J.θ z r*P.rowH J.θ z s)| ≤ δ := by
    have hsame {j l : Fin P.T} (hj : j ∈ insert t (P.same t))
        (hl : l ∈ insert t (P.same t)) (hjl : j ≤ l) : j ∈ insert l (P.same l) := by
      rcases lt_or_eq_of_le hjl with h|rfl
      · have hc (u : Fin P.T) (hu : u ∈ insert t (P.same t)) : P.spec.sameClass t u := by
          rcases mem_insert.mp hu with rfl | hu
          · exact ⟨rfl,rfl⟩
          · exact (mem_filter.mp hu).2.2
        exact mem_insert_of_mem (mem_filter.mpr ⟨mem_univ _,h,
          (hc l hl).1.symm.trans (hc j hj).1,(hc l hl).2.symm.trans (hc j hj).2⟩)
      · exact mem_insert_self _ _
    rcases le_total r s with h|h
    · simpa only [hc s hs] using hgood.2.1.gram J.θ J.bound s r (hsame hr hs h)
    · simpa only [hc r hr,mul_comm] using hgood.2.1.gram J.θ J.bound r s (hsame hs hr h)
  let ρ := VardimRate.minimumRatios n
  let f := P.spec.hatScale ρ t
  have hf : f = (n c:ℝ)/n (P.spec.source (P.spec.mat t)) := by
    unfold f ρ Spec.hatScale VardimRate.minimumRatios
    rw [div_div_div_cancel_right₀ ((zero_lt_one.trans_le hn.one_le).ne')]
  have hf0 : 0 ≤ f := by rw [hf]; positivity
  have hfR : f ≤ |R| := by
    rw [hf]
    apply (div_le_iff₀ (by exact_mod_cast hn.pos (P.spec.source (P.spec.mat t)))).mpr
    exact ((hn.upper c).trans (mul_le_mul_of_nonneg_left
      (hn.lower (P.spec.source (P.spec.mat t))) (zero_le_one.trans hn.R_one_le))).trans
      (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity))
  have hG := P.fitted_gram_eq n hn.pos x p R K B Y J.toRawFit t r s hr hs
  rw [hG]
  change |⟪P.inputs n x.1 r,P.inputs n x.1 s⟫_ℝ / n (P.spec.source (P.spec.mat t)) -
     f*P.rowMean c (fun z => P.rowH J.θ z r * P.rowH J.θ z s)| ≤ A*δ
  have hscale (v : ℝ) : v/n (P.spec.source (P.spec.mat t)) = f*(v/n c) := by
    rw [hf]
    field_simp
  rw [hscale,← mul_sub,abs_mul,abs_of_nonneg hf0]
  have hpred : ⟪Q r,Q s⟫_ℝ / n c = P.rowAverage n x c (fun z => P.rowH J.θ z r * P.rowH J.θ z s) := by
    unfold Q
    rw [inner_embed]
    rfl
  rw [← hpred] at hOrd
  have htri (a b c : ℝ) : |a-c| ≤ |a-b| +|b-c| := by
    simpa only [sub_add_sub_cancel] using abs_add_le (a-b) (b-c)
  have err := (htri _ _ _).trans (add_le_add hDiff hOrd)
  refine (mul_le_mul_of_nonneg_left err hf0).trans ?_
  have hδL : δ*(2*L+δ)+δ ≤ δ*(2*L+2) := by nlinarith [mul_le_mul_of_nonneg_left hδ₁ hδ.le]
  have he := mul_le_mul hfR hδL (by positivity) (abs_nonneg R)
  exact he.trans (by unfold A; nlinarith only [hδ.le])

end TensorEngine.VardimReal.BetaStar.Program
