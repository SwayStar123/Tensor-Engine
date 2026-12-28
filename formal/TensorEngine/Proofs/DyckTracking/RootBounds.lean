/- Simultaneous perturbations of the population innovations. The only size parameter for
   pseudo-Lipschitz gates is the mass of the syntactic trees, not an inverse Gram eigenvalue. -/
import TensorEngine.Proofs.DyckTracking.AllRoots
import TensorEngine.Proofs.DyckTracking.HatChain
import TensorEngine.Proofs.DyckTracking.Size

open MeasureTheory ProbabilityTheory Finset Real Filter
open scoped Matrix Topology

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0}

private lemma continuous_of_polyLip {f : Row k → ℝ} (hf : PolyLip f) : Continuous f := by
  obtain ⟨A, d, -, -, hd⟩ := hf
  refine continuous_iff_continuousAt.mpr fun x => tendsto_iff_norm_sub_tendsto_zero.mpr ?_
  have h : Continuous fun y => A * (1 + ‖y‖ + ‖x‖) ^ d * ‖y - x‖ := by fun_prop
  exact squeeze_zero (fun _ => norm_nonneg _) (fun y => by simpa using hd y x)
    (by simpa using h.tendsto x)

/-- A polynomial size for comparing two innovation vectors at one profile. -/
private abbrev Frame (C : Type) (K : ℕ) := PosProfile C × Row K × Row K

private def scale (U : Usage C M 0) (i : Frame C K) :=
  refocusMass U K i.1 * (1 + ‖i.2.1‖ + ‖i.2.2‖)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma mass_le (i : Frame C K) : refocusMass U K i.1 ≤ scale U i :=
  le_mul_of_one_le_right (zero_le_one.trans one_le_refocusMass)
    (by linarith [norm_nonneg i.2.1, norm_nonneg i.2.2])

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma scale_one (i : Frame C K) : 1 ≤ scale U i := one_le_refocusMass.trans (mass_le i)

private def BoundAt (F w : PosProfile C → Row K → ℝ) (i : Frame C K) (D : ℝ) : Prop :=
  |F i.1 i.2.1| ≤ D ∧ |F i.1 i.2.2| ≤ D ∧
  |F i.1 i.2.1 - F i.1 i.2.2| ≤ D * w i.1 (i.2.1 - i.2.2)

private structure Signal (U : Usage C M 0) (F w : PosProfile C → Row K → ℝ) : Prop where
  cont : ∀ n, Continuous (F n)
  nn : ∀ n v, 0 ≤ w n v
  bound : ∃ (B : ℝ) (p : ℕ), 0 ≤ B ∧ ∀ i, BoundAt F w i (B * scale U i ^ p)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma merge_signals {F w : ℕ → PosProfile C → Row K → ℝ}
    (h : ∀ j < k, Signal U (F j) (w j)) :
    ∃ (B : ℝ) (p : ℕ), 0 ≤ B ∧ ∀ j < k, ∀ i, BoundAt (F j) (w j) i (B * scale U i ^ p) := by
  obtain ⟨B, p, hb, H⟩ := exists_uniform (ρ := scale (K := K) U) scale_one (k := k)
    (P := fun j i D => j < k → BoundAt (F j) (w j) i D)
    (fun j i D D' hD hb hj => ⟨(hb hj).1.trans hD, (hb hj).2.1.trans hD, (hb hj).2.2.trans
      (mul_le_mul_of_nonneg_right hD ((h j hj).nn _ _))⟩)
    (fun j hj => by
      obtain ⟨A, d, ha, hd⟩ := (h j hj).bound
      exact ⟨A, d, ha, fun i _ => hd i⟩)
  exact ⟨B, p, hb, fun j hj i => H j hj i hj⟩

omit [Fintype C] [Nonempty C] [DecidableEq C] in
private lemma of_ctl {F w : PosProfile C → Row K → ℝ} (hc : ∀ n, Continuous (F n)) (hw : ∀ n v, 0 ≤ w n v)
    {q : Frame C K → ℝ} (hq : Ctl (scale U) q) (hb : ∀ i, BoundAt F w i (q i)) : Signal U F w := by
  obtain ⟨B, p, hh, H⟩ := hq
  have he (i) := (le_abs_self _).trans (H i)
  exact ⟨hc, hw, B, p, hh, fun i => ⟨(hb i).1.trans (he i), (hb i).2.1.trans (he i),
    (hb i).2.2.trans (mul_le_mul_of_nonneg_right (he i) (hw _ _))⟩⟩

private abbrev X (U : Usage C M 0) (K j : ℕ) (n : PosProfile C) := xAt U n K j
private abbrev Z (U : Usage C M 0) (K j : ℕ) (n : PosProfile C) (x : Row K) := eg (rowAt U n K x) j

private abbrev Inputs (U : Usage C M 0) (K k : ℕ) :=
  Signal (K := K) U (X U K k) (fun n => inCost U n k)
private abbrev Outputs (U : Usage C M 0) (K k : ℕ) :=
  Signal (K := K) U (Z U K k) (fun n => outCost U n k)

private lemma input_signal (h : FreeReusable U K) (hk : k < K) (hl : PolyLip (gate₀ U k))
    (hz : ∀ j < k, Outputs U K j) : Inputs U K k := by
  let z (n : PosProfile C) (x : Row K) := restrRow hk.le (rowAt U n K x)
  have he (n) (x) : X U K k n x = gate₀ U k (z n x) := inpAt_eq hk.le _
  have he' (n x) (j : Fin k) : z n x j = Z U K j n x := (GenX.eg_fin _ (j.isLt.trans hk)).symm
  have hc (n) : Continuous (X U K k n) := by
    have hc' : Continuous (z n) := continuous_pi fun j => by
      simp_rw [he' _ _ j]
      exact (hz j j.isLt).cont n
    exact (continuous_of_polyLip hl).comp hc' |>.congr fun x => (he n x).symm
  obtain ⟨B, p, hB, hq⟩ := merge_signals hz
  let Q (i : Frame C K) := B * scale U i ^ p
  have h₁ : ∀ i : Frame C K, 1 ≤ scale U i := scale_one
  have hs := Ctl.size (scale (K := K) U) (fun i => zero_le_one.trans (h₁ i))
  have hQ : Ctl (scale U) Q := (Ctl.const _ B).mul h₁ (hs.pow h₁ p)
  obtain ⟨A, d, hA, hg, hd⟩ := hl
  have hQ' := (Ctl.const _ 1).add h₁ hQ
  refine of_ctl hc (fun _ _ => inCost_nonneg _ _) (((Ctl.const _ A).mul h₁
    ((hQ'.add h₁ hQ).pow h₁ d)).mul h₁ hQ') ?_
  rintro ⟨n, x, y⟩
  let D := Q (n,x,y)
  have hD : 0 ≤ D := mul_nonneg hB (pow_nonneg (zero_le_one.trans (h₁ _)) _)
  have hzx : ‖z n x‖ ≤ D := (pi_norm_le_iff_of_nonneg hD).mpr fun j => by
    rw [he', Real.norm_eq_abs]
    exact (hq j j.isLt (n,x,y)).1
  have hzy : ‖z n y‖ ≤ D := (pi_norm_le_iff_of_nonneg hD).mpr fun j => by
    rw [he', Real.norm_eq_abs]
    exact (hq j j.isLt (n,x,y)).2.1
  let u : Row k := fun j => if j.val ∈ U.reads k then z n y j else z n x j
  have hu : gate₀ U k (z n y) = gate₀ U k u := h.reads k hk 0 _ _ fun j hj => by simp [u, hj]
  have hzu : ‖u‖ ≤ D := (pi_norm_le_iff_of_nonneg hD).mpr fun j => by
    dsimp [u]
    split
    · exact (norm_le_pi_norm _ j).trans hzy
    · exact (norm_le_pi_norm _ j).trans hzx
  have hw : 0 ≤ inCost U n k (x - y) := inCost_nonneg _ _
  have hdist : ‖z n x - u‖ ≤ D * inCost U n k (x - y) := by
    refine (pi_norm_le_iff_of_nonneg (mul_nonneg hD hw)).mpr fun j => ?_
    simp only [Pi.sub_apply, u, Real.norm_eq_abs]
    split
    · rename_i hj
      rw [he', he', inCost_eq]
      exact (hq j j.isLt (n,x,y)).2.2.trans (mul_le_mul_of_nonneg_left
        (single_le_sum (f := fun l => outCost U n l (x - y)) (fun _ _ => outCost_nonneg _ _) hj) hD)
    · rw [sub_self, abs_zero]
      exact mul_nonneg hD hw
  change BoundAt _ _ (n,x,y) (A * (1 + D + D) ^ d * (1 + D))
  simp only [BoundAt, he]
  have hb (v : Row k) (hv : ‖v‖ ≤ D) : |gate₀ U k v| ≤ A * (1 + D + D) ^ d * (1 + D) :=
    (hg v).trans ((mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith : 1 + ‖v‖ ≤ 1 + D + D) d) hA).trans
      (le_mul_of_one_le_right (by positivity) (by linarith)))
  refine ⟨hb _ hzx, hb _ hzy, ?_⟩
  rw [hu, mul_assoc (A * _)]
  refine (hd _ _).trans (mul_le_mul ?_ ?_ (norm_nonneg _) (by positivity))
  · gcongr
  · exact hdist.trans (mul_le_mul_of_nonneg_right (by linarith) hw)

/-- Each shift has a solution of all the Yang normal equations bounded by its own tree sums.
The polynomial depends on the program alone. -/
def TreeBound (U : Usage C M 0) (K k : ℕ) : Prop :=
  ∃ (B : ℝ) (p : ℕ), 0 ≤ B ∧ ∀ n : PosProfile C, ∃ b, Normal U n K k b ∧
    ∀ r ∈ U.partners k, |b r| ≤ B * refocusMass U K n ^ p * U.refocusSum n k r

private lemma tree_bound (h : FreeReusable U K) (hk : k < K) (hx : Inputs U K k) : TreeBound U K k := by
  obtain ⟨A, p, hA, ha⟩ := hx.bound
  refine ⟨A * ShiftBox.cost K p, p, mul_nonneg hA (ShiftBox.cost_nonneg _ _), fun n => ?_⟩
  have hm : 0 ≤ refocusMass U K n := zero_le_one.trans one_le_refocusMass
  have hg (x : Row K) : |xAt U n K k x| ≤ A * refocusMass U K n ^ p * (1 + ‖x‖) ^ p := by
    simpa only [X, scale, norm_zero, add_zero, mul_pow, mul_assoc] using (ha (n,x,0)).1
  obtain ⟨b, hb, he⟩ := solve h hk (hx.cont n).measurable ⟨_, p, hg⟩
    (mul_nonneg hA (pow_nonneg hm p)) p fun x y => by
      simpa only [X, scale, mul_pow, mul_assoc] using (ha (n,x,y)).2.2
  exact ⟨b, hb, fun r hr => (he r hr).trans_eq (by ring)⟩

private lemma hat_bound (h : FreeReusable U K) (hk : k < K) (hx : Inputs U K k) :
    Ctl (refocusMass U K) fun n => ∑ j : Fin K, |hatMat U n K ⟨k, hk⟩ j| := by
  obtain ⟨A, p, hA, ha⟩ := hx.bound
  let m := refocusMass U K
  let I := ∫ x : Row K, (1 + ‖x‖) ^ (2*p) ∂stdPi K
  have hI : 0 ≤ I := integral_nonneg fun _ => by positivity
  have h₁ : ∀ n, 1 ≤ m n := fun _ => one_le_refocusMass
  have hs := Ctl.size m (fun n => zero_le_one.trans (h₁ n))
  refine ((Ctl.const m (K : ℝ)).mul h₁ ((Ctl.const m 1).add h₁
    ((((Ctl.const m A).mul h₁ (hs.pow h₁ p)).pow h₁ 2).mul h₁ (Ctl.const m I)))).mono ?_
  intro n
  let i : Fin K := ⟨k, hk⟩
  let L := hatMat U n K
  have hcov : ∑ j, L i j * L i j = ∫ x, xAt U n K k x * xAt U n K k x ∂stdPi K :=
    hatCov_eq (n := n) h le_rfl (i := i) (j := i) rfl
  have hle : ∑ j, L i j * L i j ≤ (A * m n ^ p) ^ 2 * I := by
    unfold I
    rw [hcov, ← integral_const_mul]
    refine integral_mono_of_nonneg (ae_of_all _ fun _ => mul_self_nonneg _)
      ((integrable_one_add_norm_pow_stdPi K _).const_mul _) (ae_of_all _ fun x => ?_)
    have hg : |xAt U n K k x| ≤ A * m n ^ p * (1 + ‖x‖) ^ p := by
      simpa only [X, m, scale, norm_zero, add_zero, mul_pow, mul_assoc] using (ha (n,x,0)).1
    beta_reduce
    rw [← sq, mul_comm 2 p, pow_mul, ← mul_pow]
    exact sq_le_sq.mpr (hg.trans (le_abs_self _))
  rw [abs_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)]
  refine le_trans ?_ (le_abs_self _)
  rw [show (K : ℝ) = ((univ : Finset (Fin K)).card : ℝ) by simp, ← nsmul_eq_mul, ← sum_const]
  refine sum_le_sum fun j _ => ?_
  have hle' : L i j * L i j ≤ (A * m n ^ p) ^ 2 * I :=
    (single_le_sum (f := fun l => L i l * L i l) (fun _ _ => mul_self_nonneg _) (mem_univ j)).trans hle
  change |L i j| ≤ _
  nlinarith [sq_abs (L i j), sq_nonneg (|L i j| - 1)]

set_option maxHeartbeats 600000 in
private lemma output_signal (h : FreeReusable U K) (hk : k < K) (hx : Inputs U K k)
    (hi : ∀ j < k, Inputs U K j) (ht : TreeBound U K k) : Outputs U K k := by
  obtain ⟨A, d, hA, ha⟩ := ht
  obtain ⟨H, e, hH, hh⟩ := hat_bound h hk hx
  obtain ⟨B, p, hB, hq⟩ := merge_signals hi
  let Q (i : Frame C K) := B * scale U i ^ p
  let m := refocusMass U K
  let D (n) := A * m n ^ d
  let L (n) := H * m n ^ e
  have h₁ : ∀ i : Frame C K, 1 ≤ scale U i := scale_one
  have hs := Ctl.size (scale (K := K) U) (fun i => zero_le_one.trans (h₁ i))
  have hm : Ctl (scale (K := K) U) (fun i => m i.1) :=
    hs.mono fun i => by
      have h0 := zero_le_one.trans (one_le_refocusMass (U := U) (k := K) (n := i.1))
      rw [abs_of_nonneg h0, abs_of_nonneg (zero_le_one.trans (h₁ i))]
      exact mass_le i
  have hQ : Ctl (scale U) Q := (Ctl.const _ B).mul h₁ (hs.pow h₁ p)
  have hD : Ctl (scale (K := K) U) (fun i => D i.1) := (Ctl.const _ A).mul h₁ (hm.pow h₁ d)
  have hL : Ctl (scale (K := K) U) (fun i => L i.1) := (Ctl.const _ H).mul h₁ (hm.pow h₁ e)
  let c : ℝ := (U.partners k).card
  have hcont (n : PosProfile C) : Continuous (Z U K k n) := by
    obtain ⟨b, hb, -⟩ := ha n
    have hc : Continuous (hatAt U n K k) := continuous_finsetSum _ fun i _ =>
      continuous_const.mul (continuous_apply i)
    change Continuous (fun x => Z U K k n x)
    simp only [Z, GenX.eg_fin _ hk, hb.row h hk (fun j hj => (hi j hj).cont n)]
    exact hc.add (continuous_finsetSum _ fun r hr => continuous_const.mul ((hi r (U.mem_partners.mp hr).1).cont n))
  refine of_ctl hcont (fun _ _ => outCost_nonneg _ _) ((hL.mul h₁ hs).add h₁
    ((((Ctl.const _ c).mul h₁ hD).mul h₁ hm).mul h₁ hQ) |>.add h₁
      ((Ctl.const _ 1).add h₁ (hD.mul h₁ hQ))) ?_
  rintro ⟨n,x,y⟩
  let i : Frame C K := (n,x,y)
  let G := L n * scale U i + c * D n * m n * Q i
  have hm1 : 1 ≤ m n := one_le_refocusMass
  have hsi := h₁ i
  have hq0 : 0 ≤ Q i := mul_nonneg hB (pow_nonneg (zero_le_one.trans hsi) _)
  have hd0 : 0 ≤ D n := mul_nonneg hA (pow_nonneg (zero_le_one.trans hm1) _)
  have hl0 : 0 ≤ L n := mul_nonneg hH (pow_nonneg (zero_le_one.trans hm1) _)
  have hc : 0 ≤ c := Nat.cast_nonneg _
  have hg0 : 0 ≤ G := by
    unfold G
    positivity
  obtain ⟨b, hb, hbo⟩ := ha n
  have he (v : Row K) : Z U K k n v = hatAt U n K k v + ∑ r ∈ U.partners k, b r * X U K r n v := by
    rw [Z, GenX.eg_fin _ hk, hb.row h hk (fun j hj => (hi j hj).cont n)]
  have hnorm : 1 + ‖x‖ + ‖y‖ ≤ scale U i :=
    le_mul_of_one_le_left (by positivity) hm1
  have hg (v : Row K) (hv : ‖v‖ ≤ scale U i) (hV : ∀ r < k, |X U K r n v| ≤ Q i) :
      |Z U K k n v| ≤ G + (1 + D n * Q i) := by
    rw [he]
    refine le_add_of_le_of_nonneg ((abs_add_le _ _).trans (add_le_add ?_ ?_)) (by positivity)
    · exact (CameronMartin.abs_dot_le (c := hatMat U n K ⟨k,hk⟩)
        ((le_abs_self _).trans (hh n)) v).trans (mul_le_mul_of_nonneg_left hv hl0)
    · refine (abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ r ∈ U.partners k, |b r * X U K r n v| ≤ ∑ _r ∈ U.partners k, D n * m n * Q i := by
              refine sum_le_sum fun r hr => ?_
              have hrk := (U.mem_partners.mp hr).1
              rw [abs_mul]
              exact mul_le_mul ((hbo r hr).trans (mul_le_mul_of_nonneg_left
                (refocusSum_le_mass hk hrk) hd0)) (hV r hrk) (abs_nonneg _) (by positivity)
        _ = _ := by simp only [sum_const, nsmul_eq_mul, c, mul_assoc]
  refine ⟨hg x (by linarith [norm_nonneg y]) (fun r hr => (hq r hr i).1),
    hg y (by linarith [norm_nonneg x]) (fun r hr => (hq r hr i).2.1), ?_⟩
  change |Z U K k n x - Z U K k n y| ≤ (G + (1 + D n * Q i)) * outCost U n k (x - y)
  have heh : hatAt U n K k x - hatAt U n K k y = hatAt U n K k (x - y) :=
    (dotProduct_sub (hatMat U n K ⟨k,hk⟩) x y).symm
  rw [he, he, add_sub_add_comm, heh, ← sum_sub_distrib]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hg0) (outCost_nonneg _ _))
  rw [outCost_eq hk, mul_add]
  refine (abs_add_le _ _).trans (add_le_add (le_mul_of_one_le_left (abs_nonneg _) (by
    linarith [mul_nonneg hd0 hq0])) ?_)
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [mul_sum]
  refine sum_le_sum fun r hr => ?_
  have hnn := refocus_nonneg U n k r
  have hi0 : 0 ≤ inCost U n r (x-y) := inCost_nonneg _ _
  rw [← mul_sub, abs_mul]
  calc _ ≤ (D n * U.refocusSum n k r) * (Q i * inCost U n r (x-y)) :=
          mul_le_mul (hbo r hr) (hq r (U.mem_partners.mp hr).1 i).2.2 (abs_nonneg _) (by positivity)
    _ = D n * Q i * (U.refocusSum n k r * inCost U n r (x-y)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) (by positivity)

/-- Pseudo-Lipschitz gates, arbitrary reuse and any number of zero pivots. A simultaneous
solution on all opposite uses has the original pairwise tree bounds at every profile. -/
theorem tree_bounds (h : FreeReusable U K) (hl : ∀ j < K, PolyLip (gate₀ U j)) :
    ∀ k < K, TreeBound U K k := by
  suffices H : ∀ k < K, Inputs U K k ∧ Outputs U K k ∧ TreeBound U K k from fun k hk => (H k hk).2.2
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    have hx := input_signal h hk (hl k hk) fun j hj => (ih j hj (hj.trans hk)).2.1
    have ht := tree_bound h hk hx
    exact ⟨hx, output_signal h hk hx (fun j hj => (ih j hj (hj.trans hk)).1) ht, ht⟩

end TensorEngine.DyckTracking.AllRoots
