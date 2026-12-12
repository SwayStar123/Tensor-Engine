import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCosine
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.Blocks.RectangularTranspose

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}

variable (U : Usage C M)

/-- Linear witness gates read only the specified predecessors and are Borel with polynomial growth. -/
lemma chain_regular (chain : List ℕ) (hchain : chain.IsChain fun a b => a ∈ U.reads b)
    (hnodup : chain.Nodup) :
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    ((∀ j, Measurable (fun u => (chainProgram U chain).gate j u 0)) ∧
      (∀ j, PolyBounded (fun u => (chainProgram U chain).gate j u 0))) := by
  have hz : ∀ (l : List ℕ), l.IsChain (fun a b => a ∈ U.reads b) →
      ∀ e ∈ l.zip l.tail, e.1 ∈ U.reads e.2 := by
    intro l h
    induction l with
    | nil => simp
    | cons a l ih =>
      cases l with
      | nil => simp
      | cons b l =>
        intro e he
        change e ∈ (a, b) :: (b :: l).zip l at he
        rcases List.mem_cons.1 he with rfl | he
        · exact h.rel
        · exact ih h.tail e he
  have select (j : ℕ) :
      (∃ x, ∀ u t, (chainProgram U chain).gate j u t = x) ∨
      ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u t, (chainProgram U chain).gate j u t = u i := by
    let masked := U.skeleton.mask (U.skeleton.inputClass j) (k := j)
    have fold (l : List (ℕ × ℕ)) (hl : ∀ e ∈ l, e.1 ∈ U.reads e.2) (g : Row j → ℝ)
        (hg : (∃ x, ∀ u, g u = x) ∨ ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u, g u = u i) :
        (∃ x, ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = x) ∨
        ∃ i : Fin j, i.val ∈ U.reads j ∧
          ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = u i := by
      induction l generalizing g with
      | nil => exact hg
      | cons e l ih =>
        have ht : ∀ e ∈ l, e.1 ∈ U.reads e.2 := fun a ha => hl _ (List.mem_cons_of_mem _ ha)
        simp only [List.foldl_cons]
        apply ih ht
        by_cases hj : j = e.2
        · have he : e.1 ∈ U.reads j := by rw [hj]; exact hl e (by simp)
          have hc := U.causal j e.1 he
          exact Or.inr ⟨⟨e.1, hc.1⟩, he, fun u => by
            rw [ite_eq_left hj]
            simp [eg, hc.1, masked, Program.mask, hc.2]⟩
        · simpa only [ite_eq_right hj] using hg
    cases chain with
    | nil => exact Or.inl ⟨0, fun _ _ => rfl⟩
    | cons a l =>
      by_cases hj : j = a
      · exact Or.inl ⟨1, fun u t => by
          simp [Program.gate, chainProgram, TensorEngine.BorelFeedback.Program.input, chainGate, hj]⟩
      · obtain h | ⟨i, hi, h⟩ :=
          fold ((a :: l).zip l) (hz _ hchain) (fun _ => 0) (Or.inl ⟨0, fun _ => rfl⟩)
        · obtain ⟨x, hx⟩ := h
          exact Or.inl ⟨x, fun u t => by
            change chainGate (a :: l) j (masked u) = x
            simpa only [chainGate, ite_eq_right hj] using hx u⟩
        · exact Or.inr ⟨i, hi, fun u t => by
            change chainGate (a :: l) j (masked u) = u i
            simpa only [chainGate, ite_eq_right hj] using h u⟩
  refine ⟨?_, ?_, ?_⟩
  · intro j u v t h
    rcases select j with ⟨x, hx⟩ | ⟨i, hi, hx⟩
    · rw [hx, hx]
    · rw [hx, hx, h i hi]
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · simpa only [hx] using (measurable_const : Measurable (fun _ : Row j => x))
    · simpa only [hx] using measurable_pi_apply i
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · exact ⟨|x|, 0, fun u => by simp [hx]⟩
    · refine ⟨1, 1, fun u => ?_⟩
      simpa [hx] using
        (norm_le_pi_norm u i).trans (le_add_of_nonneg_left (zero_le_one (α := ℝ)))

lemma chain_admissible (chain : List ℕ) (k : ℕ)
    (hc : chain.IsChain fun a b => a ∈ U.reads b) (hn : chain.Nodup) :
    ChainAdmissible U chain k := by
  obtain ⟨hreads, hm, hp⟩ := chain_regular U chain hc hn
  exact ⟨hreads, ⟨hm,hp⟩, fun g => moment_free_constant _ _
    (fun j _ => hm j) (fun j _ => hp j) ⟨1,fun _ => one_ne_zero,rfl⟩⟩

/-- Crop the active Gaussian rectangle once for both the mean and the bounded test. -/
private lemma direct_rectangle {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k) (n : PosProfile C) :
    let d := n.1 (U.skeleton.inputClass k)
    let m := n.1 (U.skeleton.outputClass k)
    ∃ A : Draw M n → Fin d → Row m, Measurable A ∧
      (matsLaw M (Width n)).map A = Limits.weightLaw d m ∧
      ∀ W (j : Fin m), (chainProgram U [r,k]).run .input n (k+1) W
        (Fin.castLE (le_outerWidth n.1 (U.skeleton.outputClass k)) j) (Fin.last k) = returnColumn j (A W) := by
  let P := chainProgram U [r,k]
  let N := Width n
  let d := n.1 (P.inputClass k)
  let m := n.1 (P.outputClass k)
  let X : GenX.InMap := P.paddedWith .input n (fun _ => none)
  let g (W : Draw M n) (a : ℕ) (i : Fin N) := P.run .input n (a+1) W i (Fin.last a)
  obtain ⟨hmat, htr⟩ := (cls_eq_opp_iff P.mat P.tr).1
    (show cls P.mat P.tr r = oppClass P.mat P.tr k from hr.2)
  have hri : P.inputClass r = P.outputClass k := by
    cases h₁ : P.tr r <;> cases h₂ : P.tr k <;>
      simp_all [Program.inputClass, Program.outputClass]
  have hro : P.outputClass r = P.inputClass k := (U.causal k r hread).2
  have hd : d ≤ N := le_outerWidth n.1 _
  have hm : m ≤ N := le_outerWidth n.1 _
  have hd₀ : 0 < (d : ℝ) := Nat.cast_pos.2 (n.2 _)
  have hm₀ : 0 < (m : ℝ) := Nat.cast_pos.2 (n.2 _)
  have hN : 0 < (N : ℝ) := hd₀.trans_le (Nat.cast_le.2 hd)
  let ix (a : ℕ) (i j : Fin N) : Idx M N :=
    if P.tr a then (P.mat a, j, i) else (P.mat a, i, j)
  have hswap (i j : Fin N) : ix k j i = ix r i j := by
    cases h₁ : P.tr r <;> cases h₂ : P.tr k <;> simp_all [ix]
  let κ (ij : Fin d × Fin m) := ix r (Fin.castLE hd ij.1) (Fin.castLE hm ij.2)
  have hκ : Function.Injective κ := by
    rintro ⟨i,j⟩ ⟨i',j'⟩ h
    cases ht : P.tr r <;> simp only [κ, ix, ht, Bool.false_eq_true, ite_false, ite_true,
      Prod.mk.injEq, true_and] at h
    · exact Prod.ext (Fin.castLE_injective hd h.1) (Fin.castLE_injective hm h.2)
    · exact Prod.ext (Fin.castLE_injective hd h.2) (Fin.castLE_injective hm h.1)
  let A (W : Draw M n) (i : Fin d) (j : Fin m) : ℝ := W (κ (i,j))
  have hA : Measurable A :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (κ (i,j))
  have hAlaw : (matsLaw M N).map A = Limits.weightLaw d m := by
    let E := MeasurableEquiv.curry (Fin d) (Fin m) ℝ
    let B (W : Draw M n) (ij : Fin d × Fin m) := W (κ ij)
    have hB : Measurable B := measurable_pi_iff.2 fun i => measurable_pi_apply (κ i)
    have hBlaw : (matsLaw M N).map B = stdG (Fin d × Fin m) := stdG_map_comp hκ
    have hc : (stdG (Fin d × Fin m)).map E = Limits.weightLaw d m := by
      unfold stdG Limits.weightLaw
      rw [← Measure.infinitePi_eq_pi]
      simpa only [Measure.infinitePi_eq_pi] using
        Measure.infinitePi_map_curry (fun (_ : Fin d) (_ : Fin m) => ProbabilityTheory.gaussianReal 0 1)
    change (matsLaw M N).map (E ∘ B) = _
    rw [← Measure.map_map E.measurable hB, hBlaw, hc]
  have hgate_r (u : Row r) (t : Row 0) : P.gate r u t = 1 := by
    change chainGate [r,k] r (P.mask (P.inputClass r) u) = 1
    simp [chainGate]
  have hgate_k (u : Row k) (t : Row 0) : P.gate k u t = u ⟨r, hr.1⟩ := by
    have hneq : k ≠ r := hr.1.ne'
    change chainGate [r,k] k (P.mask (P.inputClass k) u) = _
    simp [chainGate, hneq, eg, hr.1, Program.mask, hro]
  have hop (W : Draw M n) (a : ℕ) (i : Fin N) :
      g W a i =
        (∑ j : Fin (n.1 (P.inputClass a)), W (ix a i (Fin.castLE (le_outerWidth n.1 _) j)) *
          P.gate a (P.run .input n a W (Fin.castLE (le_outerWidth n.1 _) j)) 0) /
            √(n.1 (P.inputClass a) : ℝ) := by
    have hl := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X (k := a) W) i
    change g W a i = ClipMom.act P.mat P.tr W a (X a (P.run .input n a W)) i at hl
    have hx (j : Fin N) : X a (P.run .input n a W) j =
        if j.val < n.1 (P.inputClass a) then
          √((N : ℝ) / n.1 (P.inputClass a)) * P.gate a (P.run .input n a W j) 0
        else 0 := by
      have hz : P.scalarsWith n (fun _ => none) (P.run .input n a W) = 0 := Subsingleton.elim _ _
      simp only [X, Program.paddedWith, Program.normalizer, hz] <;> rfl
    have hs : ClipMom.act P.mat P.tr W a (X a (P.run .input n a W)) i =
        (∑ j : Fin N, W (ix a i j) * X a (P.run .input n a W) j) * (1 / √(N : ℝ)) := by
      cases ht : P.tr a <;> simp [ClipMom.act, ht, ix, blk, mul_comm] <;> rfl
    rw [hl, hs]
    simp_rw [hx, mul_ite, mul_zero]
    rw [← Finset.sum_filter, filter_val_lt (le_outerWidth n.1 (P.inputClass a)), Finset.sum_map]
    simp only [Fin.castLEEmb_apply, Real.sqrt_div hN.le]
    have he : √(N : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 hN
    have hj : √(n.1 (P.inputClass a) : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (n.2 _))
    simp_rw [show ∀ W G : ℝ, W * (√(N : ℝ) / √(n.1 (P.inputClass a) : ℝ) * G) =
        (√(N : ℝ) / √(n.1 (P.inputClass a) : ℝ)) * (W * G) from fun _ _ => by ring]
    rw [← Finset.mul_sum]
    field_simp
  let y (W : Draw M n) := Ops.linear (1 / √(m : ℝ)) (A W) (fun _ => 1)
  have hy (W : Draw M n) (i : Fin d) : g W r (Fin.castLE hd i) = y W i := by
    rw [hop]
    simp_rw [hgate_r]
    rw [hri]
    simp [y, A, κ, Ops.linear_apply, div_eq_mul_inv] <;> rfl
  have hread_exec (W : Draw M n) (i : Fin N) :
      (P.run .input n k W i) ⟨r, hr.1⟩ = g W r i := by
    exact congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X hr.1 W) i) (Fin.last r)
  have hlast (W : Draw M n) (j : Fin m) :
      g W k (Fin.castLE hm j) =
        (∑ i : Fin d, A W i j * y W i) / √(d : ℝ) := by
    rw [hop]
    simp_rw [hgate_k, hread_exec, hswap, hy] <;> rfl
  exact ⟨A,hA,hAlaw,hlast⟩

/-- Direct reuse on the same vector gives the exact scaled chi-square law of its class mean. -/
lemma direct_stein_mean {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k) (n : PosProfile C) :
    (matsLaw M (Width n)).map (chainMean U [r,k] k n) =
      (stdPi (n.1 (U.skeleton.inputClass k))).map (fun x =>
        √((n.1 (U.skeleton.inputClass k) : ℝ) / n.1 (U.skeleton.outputClass k)) *
          winAvg (n.1 (U.skeleton.inputClass k)) (fun i => x i ^ 2)) := by
  let P := chainProgram U [r,k]
  let N := Width n
  let d := n.1 (P.inputClass k)
  let m := n.1 (P.outputClass k)
  let g (W : Draw M n) (a : ℕ) (i : Fin N) := P.run .input n (a+1) W i (Fin.last a)
  have hm : m ≤ N := le_outerWidth n.1 _
  have hd₀ : 0 < (d : ℝ) := Nat.cast_pos.2 (n.2 _)
  have hm₀ : 0 < (m : ℝ) := Nat.cast_pos.2 (n.2 _)
  have hrct : ∃ A : Draw M n → Fin d → Fin m → ℝ, Measurable A ∧
      (matsLaw M N).map A = Limits.weightLaw d m ∧
      ∀ W (j : Fin m), g W k (Fin.castLE hm j) = returnColumn j (A W) :=
    direct_rectangle U hr hread n
  obtain ⟨A,hA,hAlaw,hlast⟩ := hrct
  let y (W : Draw M n) := Ops.linear (1 / √(m : ℝ)) (A W) (fun _ => 1)
  have hmEq (W : Draw M n) :
      chainMean U [r,k] k n W =
        √((d : ℝ) / m) * winAvg d (fun i => (y W i)^2) := by
    change winAvg m (fun i => P.mask (P.outputClass k) (P.run .input n (k+1) W i) (Fin.last k)) = _
    have hc : P.outputClass (Fin.last k) = P.outputClass k := rfl
    simp only [Program.mask, hc, ite_true]
    change winAvg m (g W k) = _
    have hscale (j : Fin m) :
        g W k (Fin.castLE hm j) =
          (√(m : ℝ) / √(d : ℝ)) * Blocks.RectangularTranspose.output (A W) j := by
      rw [show g W k (Fin.castLE hm j) = returnColumn j (A W) from hlast W j,returnColumn]
      unfold Blocks.RectangularTranspose.output
      change (∑ i : Fin d, A W i j * y W i) / √(d : ℝ) =
        (√(m : ℝ) / √(d : ℝ)) * Ops.linearT (1 / √(m : ℝ)) (A W) (y W) j
      simp only [Ops.linearT_apply, mul_comm (y W _) (A W _ j)]
      field_simp [Real.sqrt_ne_zero'.2 hm₀]
    have hsq : Ops.meanSquare d (y W) = winAvg d (fun i => (y W i)^2) := by
      simp [Ops.meanSquare_eq, winAvg_self, div_eq_inv_mul]
    rw [winAvg_eq hm]
    simp_rw [hscale, ← Finset.mul_sum]
    calc
      _ = (√(m : ℝ) / √(d : ℝ)) * Blocks.RectangularTranspose.avg (A W) := by
        unfold Blocks.RectangularTranspose.avg
        ring
      _ = _ := by
        have havg : Blocks.RectangularTranspose.avg (A W) =
            (d : ℝ) / m * winAvg d (fun i => (y W i)^2) := by
          rw [← hsq]
          exact Blocks.RectangularTranspose.avg_eq (n.2 (P.inputClass k)) (A W)
        rw [havg, Real.sqrt_div hd₀.le]
        field_simp [hd₀.ne', hm₀.ne', Real.sqrt_ne_zero'.2 hm₀, Real.sqrt_ne_zero'.2 hd₀] <;>
          simp only [Real.sq_sqrt hd₀.le, Real.sq_sqrt hm₀.le] <;> ring
  let Y (a : Fin d → Fin m → ℝ) := Ops.linear (1 / √(m : ℝ)) a (fun _ => 1)
  have hY : Measurable Y := by
    apply measurable_pi_iff.2
    intro i
    simp only [Y, Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _
  have hV : (1 / √(m : ℝ)) ^ 2 * (∑ _ : Fin m, (1 : ℝ) ^ 2) = 1 := by
    simp [Real.sq_sqrt hm₀.le, hm₀.ne']
  have hYlaw : (Limits.weightLaw d m).map Y = stdPi d := by
    have h := Limits.map_linear_gaussian (m := d) (1 / √(m : ℝ)) (fun _ : Fin m => (1 : ℝ))
    rw [hV, Real.toNNReal_one] at h
    exact h
  let M₂ (z : Row d) := √((d : ℝ) / m) * winAvg d (fun i => z i ^ 2)
  have hM₂ : Measurable M₂ := measurable_const.mul
    (measurable_winAvg _ fun i => (measurable_pi_apply i).pow_const 2)
  change (matsLaw M N).map (chainMean U [r,k] k n) = (stdPi d).map M₂
  have heq : chainMean U [r,k] k n = M₂ ∘ Y ∘ A := funext hmEq
  rw [heq, ← Measure.map_map hM₂ (hY.comp hA), ← Measure.map_map hY hA, hAlaw, hYlaw]

/-- Chi-square concentration on a divergent direct edge. -/
lemma direct_stein_divergence {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k)
    (n : ℕ → PosProfile C)
    (h : Tendsto (fun j => ((n j).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop)
    (hm : Tendsto (fun j => minDim (n j).1) atTop atTop) :
    ∀ B : ℝ, Tendsto (fun j => matsLaw M (Width (n j)) {W | chainMean U [r,k] k (n j) W ≤ B}) atTop (𝓝 0) := by
  intro B
  let Q := chainProgram U [r,k]
  let m := fun j => (n j).1 (U.skeleton.inputClass k)
  let γ := fun j => √((m j : ℝ) / (n j).1 (U.skeleton.outputClass k))
  have hγ : Tendsto γ atTop atTop := Real.tendsto_sqrt_atTop.comp h
  have hm' : Tendsto m atTop atTop :=
    tendsto_atTop_mono (fun j => minDim_le (n j).1 _) hm
  have hGate := (chain_regular U [r,k] (List.isChain_pair.2 hread) (by simp [hr.1.ne])).2.1
  have hmean (j : ℕ) : Measurable (chainMean U [r,k] k (n j)) := by
    have hX : GenX.Meas (Q.paddedWith .input (n j) (fun _ => none)) := by
      intro q a
      apply measurable_pi_iff.2
      intro i
      dsimp only [Program.paddedWith]
      split_ifs
      · have h0 : ∀ G : Fin q → Row a, Q.scalarsWith (n j) (fun _ => none) G = 0 :=
          fun _ => Subsingleton.elim _ _
        simp only [h0]
        exact measurable_const.mul ((hGate a).comp (measurable_pi_apply i))
      · exact measurable_const
    have hrun : Measurable (Q.run .input (n j) (k+1)) :=
      ClipMom.measurable_gvarsT (mat := Q.mat) (tr := Q.tr) hX _
    change Measurable (fun W => winAvg ((n j).1 (Q.outputClass k))
      fun i => Q.mask (Q.outputClass k) (Q.run .input (n j) (k+1) W i) (Fin.last k))
    have hc : Q.outputClass (Fin.last k) = Q.outputClass k := rfl
    simp only [Program.mask, hc, ite_true]
    exact measurable_winAvg _ fun i =>
      (measurable_pi_apply (Fin.last k)).comp ((measurable_pi_apply i).comp hrun)
  let ψ := fun x : ℝ => x ^ 2
  have hψ : MemLp ψ 2 (ProbabilityTheory.gaussianReal 0 1) := Limits.memLp_sq_gaussianReal 1
  have hμ : ∫ x, ψ x ∂ProbabilityTheory.gaussianReal 0 1 = 1 := by
    simpa [ψ] using integral_sq_gaussianReal_zero 1
  have hvar : ProbabilityTheory.variance ψ (ProbabilityTheory.gaussianReal 0 1) = 2 := by
    simpa [ψ] using Limits.variance_sq_gaussianReal 1
  have hbound : Tendsto (fun j => ENNReal.ofReal (8 / (m j : ℝ))) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero, Function.comp_apply] using ENNReal.tendsto_ofReal
      ((tendsto_const_div_atTop_nhds_zero_nat 8).comp hm')
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [tendsto_atTop.1 hγ (max 1 (2 * B))] with j hj
  let Y := fun x : Row (m j) => γ j * winAvg (m j) (fun i => ψ (x i))
  have hY : Measurable Y := measurable_const.mul
    (measurable_winAvg _ fun i => (measurable_pi_apply i).pow_const 2)
  have hmap : (matsLaw M (Width (n j))).map (chainMean U [r,k] k (n j)) =
      (stdPi (m j)).map Y := direct_stein_mean U hr hread (n j)
  have hset := congrArg (fun μ : Measure ℝ => μ (Set.Iic B)) hmap
  rw [Measure.map_apply (hmean j) measurableSet_Iic, Measure.map_apply hY measurableSet_Iic] at hset
  change (matsLaw M (Width (n j))) {W | chainMean U [r,k] k (n j) W ≤ B} =
    (stdPi (m j)) {x | γ j * winAvg (m j) (fun i => ψ (x i)) ≤ B} at hset
  rw [hset]
  have hγpos : 0 < γ j := zero_lt_one.trans_le ((le_max_left _ _).trans hj)
  have hB : B ≤ γ j / 2 := by linarith [(le_max_right 1 (2 * B)).trans hj]
  refine (measure_mono (t := {x | (1/2 : ℝ) ≤ |(∑ i, ψ (x i)) / (m j : ℝ) - 1|}) ?_).trans ?_
  · intro x hx
    change γ j * winAvg (m j) (fun i => ψ (x i)) ≤ B at hx
    have hav : winAvg (m j) (fun i => ψ (x i)) ≤ B / γ j :=
      (le_div_iff₀ hγpos).2 (by simpa only [mul_comm] using hx)
    have hhalf : B / γ j ≤ 1/2 := (div_le_iff₀ hγpos).2 (by linarith)
    have ha := hav.trans hhalf
    rw [winAvg_self, ← div_eq_inv_mul] at ha
    change (1/2 : ℝ) ≤ |(∑ i, ψ (x i)) / (m j : ℝ) - 1|
    exact le_abs.mpr (Or.inr (by linarith))
  · have hlln := Limits.lln_pi (ProbabilityTheory.gaussianReal 0 1) hψ
      ((n j).2 (U.skeleton.inputClass k)) (show 0 < (1/2 : ℝ) by norm_num)
    rw [hμ, hvar] at hlln
    refine hlln.trans_eq ?_
    congr 1
    ring

/-- Chi-square phase concentration and projected Gaussian moments give the two bounded-test limits. -/
lemma direct_stein_cos {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k)
    (n : ℕ → PosProfile C)
    (h : Tendsto (fun j => ((n j).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop)
    (hm : Tendsto (fun j => minDim (n j).1) atTop atTop) : CosOscillates U (r := r) (k := k) n := by
  let d (j : ℕ) := (n j).1 (U.skeleton.inputClass k)
  let m (j : ℕ) := (n j).1 (U.skeleton.outputClass k)
  let γ (j : ℕ) := √((d j : ℝ) / m j)
  let F (j : ℕ) := ∫ W, directCos U r k (n j) W ∂matsLaw M (Width (n j))
  have hd : Tendsto d atTop atTop := tendsto_atTop_mono (fun j => minDim_le (n j).1 _) hm
  have hm' : Tendsto m atTop atTop := tendsto_atTop_mono (fun j => minDim_le (n j).1 _) hm
  have herr (j : ℕ) :
      |F j - Real.cos (γ j) * Real.exp (-(1-1/(m j:ℝ))/2)| ≤ √(2/(m j:ℝ)) + √(2/(d j:ℝ)) := by
    obtain ⟨A,hA,hmap,heq⟩ := direct_rectangle U hr hread (n j)
    let g (w : Fin (d j) → Row (m j)) :=
      winAvg (m j) (fun l => Real.cos (returnColumn l w))
    have hg : Measurable g := measurable_winAvg _ (fun l =>
      Real.continuous_cos.measurable.comp (measurable_returnColumn l))
    have hF : F j = ∫ w, g w ∂Limits.weightLaw (d j) (m j) := by
      have hh := integral_map (μ := matsLaw M (Width (n j))) hA.aemeasurable hg.aestronglyMeasurable
      rw [hmap] at hh
      refine Eq.trans ?_ hh.symm
      refine integral_congr_ae (ae_of_all _ fun W => ?_)
      let P := chainProgram U [r,k]
      change winAvg (m j) (fun i => Real.cos (P.mask (P.outputClass k)
        (P.run .input (n j) (k+1) W i) (Fin.last k))) = winAvg (m j) _
      have hc : P.outputClass (Fin.last k) = P.outputClass k := rfl
      have hwidth : m j ≤ Width (n j) := le_outerWidth (n j).1 _
      simp only [Program.mask,hc,ite_true,winAvg_eq hwidth]
      rw [winAvg_self]
      exact congrArg ((m j : ℝ)⁻¹ * ·) (Finset.sum_congr rfl fun l _ =>
        congrArg Real.cos (heq W l))
    rw [hF]
    exact return_cos_error ((n j).2 _) ((n j).2 _)
  have he : Tendsto (fun j => F j - Real.cos (γ j) * Real.exp (-(1-1/(m j:ℝ))/2)) atTop (𝓝 0) := by
    have ht := ((tendsto_const_div_atTop_nhds_zero_nat 2).comp hm').sqrt.add
      ((tendsto_const_div_atTop_nhds_zero_nat 2).comp hd).sqrt
    simp only [Real.sqrt_zero,add_zero] at ht
    exact squeeze_zero_norm (fun j => by simpa only [Real.norm_eq_abs,Function.comp_apply] using herr j) ht
  have ht : Tendsto (fun j => Real.exp (-(1-1/(m j:ℝ))/2)) atTop (𝓝 (Real.exp (-1/2))) := by
    have hdiv := (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ)).comp hm'
    simpa only [sub_zero,Function.comp_apply] using ((hdiv.const_sub 1).neg.div_const 2).rexp
  have hlim (s : ℕ → ℕ) (hs : StrictMono s) (a : ℝ)
      (ha : Tendsto (fun j => Real.cos (γ (s j))) atTop (𝓝 a)) :
      Tendsto (fun j => F (s j)) atTop (𝓝 (a * Real.exp (-1/2))) := by
    simpa only [Function.comp_apply,sub_add_cancel,zero_add] using
      (he.comp hs.tendsto_atTop).add (ha.mul (ht.comp hs.tendsto_atTop))
  intro left right hl hr' _ hleft hright
  exact ⟨by simpa using hlim left hl 1 hleft,by simpa using hlim right hr' (-1) hright⟩

/-- P449 7.1-Nec(1): explicit linear witness with a divergent mean on every divergent direct-edge schedule. -/
theorem vardim_stein_direct_necessity {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k) :
    ChainAdmissible U [r,k] k ∧
    (∀ n : PosProfile C, (matsLaw M (Width n)).map (chainMean U [r,k] k n) =
      (stdPi (n.1 (U.skeleton.inputClass k))).map (fun x =>
        √((n.1 (U.skeleton.inputClass k) : ℝ) / n.1 (U.skeleton.outputClass k)) *
          winAvg (n.1 (U.skeleton.inputClass k)) (fun i => x i ^ 2))) ∧
    (∀ n, Tendsto (fun j => ((n j : PosProfile C).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop →
      Tendsto (fun j => minDim (n j).1) atTop atTop →
      (∀ B : ℝ, Tendsto (fun j => matsLaw M (Width (n j)) {W | chainMean U [r,k] k (n j) W ≤ B}) atTop (𝓝 0)) ∧
      CosOscillates U (r := r) (k := k) n) :=
  ⟨chain_admissible U _ _ (List.isChain_pair.2 hread) (by simp [hr.1.ne]), direct_stein_mean U hr hread, fun n h hm =>
    ⟨direct_stein_divergence U hr hread n h hm, direct_stein_cos U hr hread n h hm⟩⟩

#print axioms vardim_stein_direct_necessity

end TensorEngine.BorelFeedback.VarDim
