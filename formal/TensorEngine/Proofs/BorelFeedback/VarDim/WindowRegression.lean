import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedData

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical Ring Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

section WindowGeometry

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ}
    {P : Program C M L} {v : Convention}

/-- Gram of two inputs of a single orientation is normalized by its own active width. -/
lemma padded_same_gram (n : PosProfile C) (seed : Fin L → Option ℝ)
    (G : Fin (Width n) → Row k) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hab : cls P.mat P.tr a = cls P.mat P.tr b) :
    GenX.empGram (P.paddedWith v n seed) G a b =
      (n.1 (P.inputClass a) : ℝ) / n.1 (P.normalizer v a) *
        winAvg (n.1 (P.inputClass a)) (fun i =>
          P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G) *
          P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)) := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 hab
  have hIn : P.inputClass a = P.inputClass b := by simp [Program.inputClass,hm,ht]
  have hNorm : P.normalizer v a = P.normalizer v b := by
    cases v <;> simp [Program.normalizer, hm, hIn]
  let N : ℝ := Width n
  let w := n.1 (P.inputClass a)
  let d : ℝ := n.1 (P.normalizer v a)
  let ℓ := √(N/d)
  let f (i : Fin (Width n)) := P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G)
  let g (i : Fin (Width n)) := P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)
  change ip (GenX.xin (P.paddedWith v n seed) G a) (GenX.xin (P.paddedWith v n seed) G b) =
    (w : ℝ) / d * winAvg w (fun i => f i * g i)
  have hf (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G a i =
      if i.val < w then ℓ * f i else 0 := window_xin_eq n seed G ha i
  have hg (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G b i =
      if i.val < w then ℓ * g i else 0 := by
    simpa only [← hIn, ← hNorm, w,d,N,ℓ,g] using window_xin_eq (P := P) (v := v) n seed G hb i
  have hsq : ℓ^2 = N/d := Real.sq_sqrt (by dsimp [N,d]; positivity)
  have hsum : ∑ i : Fin (Width n), (GenX.xin (P.paddedWith v n seed) G a i) *
      (GenX.xin (P.paddedWith v n seed) G b i) =
      ℓ^2 * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [hf i,hg i]
    split_ifs <;> ring
  have hN : N ≠ 0 := by
    dsimp [N]
    exact Nat.cast_ne_zero.2 ((n.2 (P.inputClass a)).trans_le (le_outerWidth n.1 _)).ne'
  have hw : (w : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  have hd : d ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  unfold ip winAvg
  rw [hsum,hsq]
  change (N / d * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0) / N =
    (w : ℝ) / d * ((w : ℝ)⁻¹ * ∑ i : Fin (Width n), if i.val < w then f i * g i else 0)
  field_simp [hN,hw,hd] <;> ring

/-- The two same-orientation Gram entries differ from their seed averages only by
    the explicit deterministic gram scale. -/
lemma padded_same_gram_scaled (n : PosProfile C) (seed : Fin L → Option ℝ) (p : Scales)
    (G : Fin (Width n) → Row k) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hab : cls P.mat P.tr a = cls P.mat P.tr b) (hp : p.σ a ≠ 0) (hσ : p.σ a = p.σ b) :
    GenX.empGram (P.paddedWith v n seed) G a b =
      gramScale P v p n a * winAvg (n.1 (P.inputClass a)) (fun i =>
        windowSeedGate P p a (G i,P.scalarsWith n seed G) *
        windowSeedGate P p b (G i,P.scalarsWith n seed G)) := by
  have hprod (i : Fin (Width n)) :
      windowSeedGate P p a (G i,P.scalarsWith n seed G) *
        windowSeedGate P p b (G i,P.scalarsWith n seed G) =
      (P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G) *
        P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)) * p.σ a^2 := by
    simp only [windowSeedGate,dite_eq_left ha,dite_eq_left hb,← hσ]
    ring
  simp_rw [hprod]
  rw [padded_same_gram n seed G ha hb hab,winAvg_mul_const]
  unfold gramScale
  have hn : (n.1 (P.normalizer v a) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (n.2 _).ne'
  field_simp [hp,hn]

/-- The cross Gram normalizes the earlier output and the current gate in their common window. -/
lemma padded_cross_weighted_seed (n : PosProfile C) (seed : Fin L → Option ℝ) (p : Scales)
    (G : Fin (Width n) → Row k) (Y : Fin (Width n) → ℝ) {b j : ℕ} (hb : b ≤ k)
    (hwin : P.inputClass b = P.inputClass k) (hNorm : P.normalizer v b = P.normalizer v k)
    (hσ : p.σ b = p.σ k) (hσ₀ : p.σ k ≠ 0) (hσ₁ : p.σ j ≠ 0) :
    (√((Width n : ℝ)/n.1 (P.normalizer v j)) / p.σ j) *
        ip Y (GenX.xin (P.paddedWith v n seed) G b) =
      crossWeight P v p n k j * winAvg (n.1 (P.inputClass k)) (fun i =>
        Y i * windowSeedGate P p b (G i,P.scalarsWith n seed G)) := by
  let W : ℝ := Width n
  let I := n.1 (P.inputClass k)
  let a : ℝ := n.1 (P.normalizer v k)
  let b' : ℝ := n.1 (P.normalizer v j)
  let f (i : Fin (Width n)) := P.gate b (GenX.restrRow hb (G i)) (P.scalarsWith n seed G)
  have hW : 0 < W := Nat.cast_pos.2 ((n.2 _).trans_le (le_outerWidth n.1 (P.inputClass k)))
  have ha : 0 < a := Nat.cast_pos.2 (n.2 _)
  have hb' : 0 < b' := Nat.cast_pos.2 (n.2 _)
  have hI : (0 : ℝ) < I := Nat.cast_pos.2 (n.2 _)
  have hX (i : Fin (Width n)) : GenX.xin (P.paddedWith v n seed) G b i =
      if i.val < I then √(W/a) * f i else 0 := by
    simpa only [hwin,hNorm] using window_xin_eq (P := P) (v := v) n seed G hb i
  unfold crossWeight ip winAvg
  simp only [hX,windowSeedGate,dite_eq_left hb,hσ]
  have hs (i : Fin (Width n)) :
      Y i * (if i.val < I then √(W/a)*f i else 0) =
        √(W/a)*(if i.val < I then Y i * f i else 0) := by split_ifs <;> ring
  have hS (i : Fin (Width n)) :
      (if i.val < I then Y i*(p.σ k*f i) else 0) = p.σ k*(if i.val < I then Y i*f i else 0) := by
    split_ifs <;> ring
  change √(W/b') / p.σ j * ((∑ i : Fin (Width n), Y i * (if i.val < I then √(W/a)*f i else 0)) / W) =
    (I : ℝ)/(√a*√b'*p.σ k*p.σ j) *
      ((I : ℝ)⁻¹ * ∑ i : Fin (Width n), if i.val < I then Y i * (p.σ k * f i) else 0)
  simp_rw [hs,hS,← Finset.mul_sum]
  change √(W/b') / p.σ j * (√(W/a) * (∑ i : Fin (Width n), if i.val < I then Y i*f i else 0) / W) =
      (I : ℝ)/(√a*√b'*p.σ k*p.σ j) *
        ((I : ℝ)⁻¹*(p.σ k*(∑ i : Fin (Width n), if i.val < I then Y i*f i else 0)))
  rw [Real.sqrt_div hW.le,Real.sqrt_div hW.le]
  field_simp [(Real.sqrt_pos.2 ha).ne',(Real.sqrt_pos.2 hb').ne',hW.ne',hI.ne',hσ₀,hσ₁]
  rw [Real.sq_sqrt hW.le, mul_comm]

end WindowGeometry

end TensorEngine.BorelFeedback.VarDim
