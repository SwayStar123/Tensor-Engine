import TensorEngine.Proofs.BorelFeedback.VarDim.DeadFeedback
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

private abbrev halfProgram := deadFamily (fun x => max x 0)

private lemma half_pivots {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    let P := halfProgram
    let p := P.balanced r
    (∀ k < 3, P.pivot p k = 0 ↔ k = 1) ∧
    P.keep p 1 (cls P.mat P.tr 1) = {0} ∧ RestrictedHyp P p 3 ∧
    P.zeroOsc p (P.classTest 0 (fun x : Row 3 × Row 1 => x.1 0)) := by
  obtain ⟨h0,h1,h2,hs,h⟩ := dead_admission (g := fun x => max x 0) (by fun_prop)
    (max_self _) (fun x y => abs_max_sub_max_le_abs x y 0) hr
  obtain ⟨hi,_,ht⟩ := h Set.univ (Set.mem_univ _)
  refine ⟨?_,hs,⟨⟨fun _ => (by decide : 1 ≤ 3),fun _ => trivial⟩,hi⟩,ht⟩
  intro k hk
  interval_cases k
  · exact iff_of_false h0.ne' (by decide)
  · exact iff_of_true h1 rfl
  · exact iff_of_false h2.ne' (by decide)

/-- Crop both axes of the padded matrix; the first class sees exactly a square Gaussian column. -/
private lemma half_rank (n : PosProfile (Fin 2)) (hn : 2 ≤ n.1 0) :
    matsLaw 2 (Width n) (halfProgram.rankEvent (halfProgram.balanced 1) .source n 3) = 1/2 := by
  let P := halfProgram
  let m := n.1 0
  have hm : m ≤ Width n := le_outerWidth n.1 _
  let κ (a : Idx 2 m) : Idx 2 (Width n) :=
    (a.1, Fin.castLE hm a.2.1, Fin.castLE hm a.2.2)
  have hk : Function.Injective κ := by
    rintro ⟨a,i,j⟩ ⟨b,i',j'⟩ h
    simp only [κ,Prod.mk.injEq] at h ⊢
    exact ⟨h.1,Fin.castLE_injective hm h.2.1,Fin.castLE_injective hm h.2.2⟩
  let crop (W : Draw 2 n) := W ∘ κ
  have hmC : Measurable crop := measurable_pi_iff.2 fun i => measurable_pi_apply (κ i)
  have hlaw : (matsLaw 2 (Width n)).map crop = matsLaw 2 m := stdG_map_comp hk
  let Y (W : Draw 2 n) := gaussianColumn 0 (crop W)
  have hmean : matsLaw 2 (Width n) {W | avg (Y W) ≤ 0} = 1/2 := by
    have hh := gaussianColumn_mean_nonpos (M := 2) (n := m) 0 (n.2 _)
    have hset : MeasurableSet {W : Idx 2 m → ℝ | avg (gaussianColumn 0 W) ≤ 0} :=
      measurableSet_le (measurable_winAvg m (fun i =>
        (measurable_pi_apply i).comp (measurable_gaussianColumn (M := 2) (n := m) 0))) measurable_const
    rw [← hlaw,Measure.map_apply hmC hset] at hh
    exact hh
  have hinj : ∀ᵐ W ∂matsLaw 2 (Width n), Function.Injective (Y W) := by
    apply ae_of_ae_map hmC.aemeasurable (p := fun W => Function.Injective (gaussianColumn 0 W))
    rw [hlaw]
    exact gaussianColumn_injective_ae _
  obtain ⟨hz,hs,_⟩ := half_pivots (r := 1) ⟨fun _ => ⟨le_rfl,by norm_num⟩,0,rfl⟩
  refine (measure_congr ?_).trans hmean
  filter_upwards [hinj] with W hW
  let G := P.run .source n 3 W
  let X : GenX.InMap := P.paddedWith .source n (fun _ => none)
  have hy (i : Fin m) : G (Fin.castLE hm i) 0 = Y W i := by
    have h := congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X
      (by decide : 1 ≤ 3) W) (Fin.castLE hm i)) (Fin.last 0)
    refine h.trans ((window_run_active_last P .source n 0 W i).trans ?_)
    change √((m : ℝ)⁻¹) * (∑ j : Fin m, crop W (0,i,j) * 1) =
      (1 / √(m : ℝ)) * ∑ j : Fin m, crop W (0,i,j)
    simp [Real.sqrt_inv]
  have ht : P.scalarsWith n (fun _ => none) G 0 = avg (Y W) := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) G 0 (by decide : 1 ≤ 3)).trans ?_
    change winAvg m (fun i => G i 0) = winAvg m (Y W)
    rw [winAvg_eq hm,winAvg_self]
    simp only [hy]
  let a := √((Width n : ℝ) / m)
  have ha : a ≠ 0 := (Real.sqrt_pos.2 (div_pos (Nat.cast_pos.2 ((n.2 0).trans_le hm))
    (Nat.cast_pos.2 (n.2 0)))).ne'
  have hx0 (i : Fin (Width n)) : GenX.xin X G 0 i = if i.val < m then a * 1 else 0 :=
    window_xin_eq (P := P) (v := .source) n _ G (by decide : 0 ≤ 3) i
  have hx1 (i : Fin (Width n)) : GenX.xin X G 1 i =
      if i.val < m then a * (1 + max (avg (Y W)) 0 * G i 0) else 0 := by
    rw [← ht]
    exact window_xin_eq (P := P) (v := .source) n _ G (by decide : 1 ≤ 3) i
  change (W ∈ P.rankEvent (P.balanced 1) .source n 3) = (avg (Y W) ≤ 0)
  apply propext
  constructor
  · intro h
    obtain ⟨b,hb⟩ := h 1 (by decide) ((hz 1 (by decide)).2 rfl)
    dsimp only at hb
    rw [hs,Finset.sum_singleton] at hb
    have he (i : Fin m) : 1 + max (avg (Y W)) 0 * Y W i = b 0 := by
      have hh := congrFun hb (Fin.castLE hm i)
      change GenX.xin X G 1 _ = b 0 * GenX.xin X G 0 _ at hh
      have hlt : (Fin.castLE hm i).val < m := i.isLt
      rw [hx1,hx0,ite_eq_left hlt,ite_eq_left hlt,hy,mul_one,mul_comm (b 0)] at hh
      exact mul_left_cancel₀ ha hh
    by_contra! hpos
    let i : Fin m := ⟨0,by
      unfold m
      omega⟩
    let j : Fin m := ⟨1,by
      unfold m
      omega⟩
    have hp : 0 < max (avg (Y W)) 0 := hpos.trans_le (le_max_left _ _)
    have heq := mul_left_cancel₀ hp.ne'
      (add_left_cancel ((he i).trans (he j).symm))
    exact (by decide : (0 : ℕ) ≠ 1) (congrArg Fin.val (hW heq))
  · intro h k hk he
    obtain rfl := (hz k hk).1 he
    refine ⟨fun _ => 1,?_⟩
    dsimp only
    rw [hs,Finset.sum_singleton,one_smul]
    funext i
    rw [hx0,hx1,max_eq_right h,zero_mul,add_zero]

/-- A positive-probability but nonuniversal rank event on an actual feedback program. -/
lemma instance_nontrivial_rank_event :
    ∃ (P : Program (Fin 2) 2 1) (f : Row 3 × Row 1 → ℝ),
      ConstantZeros P 3 2 ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 3 ∧
        P.zeroOsc (P.balanced r) (P.classTest 0 f) ∧ 1 ≤ P.realLimit (P.balanced r) 0 f) ∧
      ∀ n ∈ widthBox 2, 2 ≤ n.1 0 →
        matsLaw 2 (Width n) (P.rankEvent (P.balanced 1) .source n 3) = 1/2 := by
  refine ⟨halfProgram,energyRead 0,?_,?_,fun n _ => half_rank n⟩
  · intro a ha b hb k hk
    exact ((half_pivots ha).1 k hk).trans ((half_pivots hb).1 k hk).symm
  · intro r hr
    obtain ⟨hv,ht⟩ := (half_pivots hr).2.2
    have h : Valid halfProgram (halfProgram.balanced r) .restricted 3 := hv
    exact ⟨hv, energy_osc (i := 0) (valid_reduced_moments h le_rfl) ht, energy_limit h rfl⟩

end TensorEngine.BorelFeedback.VarDim
