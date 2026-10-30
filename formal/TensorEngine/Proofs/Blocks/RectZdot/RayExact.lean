/- Dimension-class programs as masked square programs, and exactness at sizes n_c = m d_c. The class program at class
   sizes n ≤ N is the top-left part of the executed NETSOR⊤ program on N × N matrices whose input map masks the
   coordinates beyond the input class and rescales by √(N / n_(colC w)) (`cX`, `gvarsT_cX`): this is the form the square
   stability theorems consume (two such programs on the same matrices). At exact sizes n_c = m d_c the class program is
   the dense block program of `toBlock` (`cvars_eq_bvars`), so the class averages are the block averages and the block
   master theorem gives the limit (`cAvg_tendsto_blockLimit`). -/
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Blocks.RectZdot.Ray

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable (P : CSpec)

/-! ### J1: the class weights are the top-left part of the square weights -/

/-- The class program at sizes n ≤ N inside N × N square matrices (one per matrix w, top-left block). -/
def cRestrict (n : Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, n c ≤ N) (Ws : Programs.Idx P.M N → ℝ) :
    CIdx P n → ℝ := fun x => Ws (x.1, Fin.castLE (hn _) x.2.1, Fin.castLE (hn _) x.2.2)

lemma cRestrict_inj (n : Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, n c ≤ N) :
    Function.Injective (fun x : CIdx P n => ((x.1, Fin.castLE (hn _) x.2.1, Fin.castLE (hn _) x.2.2) :
      Programs.Idx P.M N)) := by
  rintro ⟨w, p, q⟩ ⟨w', p', q'⟩ h
  simp only [Prod.mk.injEq] at h
  obtain ⟨hw, hp, hq⟩ := h
  subst hw
  rw [Fin.castLE_injective _ hp, Fin.castLE_injective _ hq]

lemma cLaw_restrict (n : Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, n c ≤ N) :
    (Programs.matsLaw P.M N).map (cRestrict P n hn) = cLaw P n :=
  pi_map_comp_inj _ (cRestrict_inj P n hn)

/-! ### J2: the masked square program -/

/-- The input map of the masked square realisation, class sizes `nf N` at square width N: row j < n_(inC a) is
    √(N / n_(colC w)) σ_a φ_a(row j of the vectors of the input class), the other rows are 0. -/
def cX (nf : ℕ → Fin P.C → ℕ) : InMap := fun {N} a G j =>
  if (j : ℕ) < nf N (P.inC a) then
    Real.sqrt ((N : ℝ) / nf N (P.colC (P.mat a))) *
      (P.σ a * P.φ a (fun t : Fin a => if P.outC t = P.inC a then G j t else 0))
  else 0

lemma meas_cX (hφ : ∀ k, Measurable (P.φ k)) (nf : ℕ → Fin P.C → ℕ) : Meas (cX P nf) := by
  intro N a
  refine measurable_pi_iff.2 fun j => ?_
  unfold cX
  by_cases h : (j : ℕ) < nf N (P.inC a)
  · simp only [h, ite_true]
    refine measurable_const.mul (measurable_const.mul ((hφ a).comp (measurable_pi_iff.2 fun t => ?_)))
    by_cases ht : P.outC t = P.inC a
    · simp only [ht, ite_true]
      exact (measurable_pi_apply _).comp (measurable_pi_apply j)
    · simp only [ht, ite_false]
      exact measurable_const
  · simp only [h, ite_false]
    exact measurable_const

lemma sum_fin_lt {N n : ℕ} (hn : n ≤ N) (g : Fin N → ℝ) :
    ∑ j : Fin N, (if (j : ℕ) < n then g j else 0) = ∑ q : Fin n, g (Fin.castLE hn q) := by
  rw [← Finset.sum_filter]
  symm
  refine Finset.sum_bij (fun q _ => Fin.castLE hn q) ?_ ?_ ?_ ?_
  · intro q _
    simp
  · intro q _ q' _ h
    exact Fin.castLE_injective hn h
  · intro j hj
    exact ⟨⟨j, (Finset.mem_filter.1 hj).2⟩, Finset.mem_univ _, rfl⟩
  · intro q _
    rfl

section Masked

variable (nf : ℕ → Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, nf N c ≤ N) (Ws : Programs.Idx P.M N → ℝ)

/-- The input vector of instruction k of the masked program, given that its earlier vectors are the class vectors. -/
lemma xin_cX (k : ℕ)
    (hG : ∀ (t : Fin k) (i : ℕ) (hi : i < nf N (P.outC t)),
      gvarsT P.mat P.tr (cX P nf) N k Ws ⟨i, lt_of_lt_of_le hi (hn _)⟩ t
        = cvars P (nf N) (cRestrict P (nf N) hn Ws) k t i) (j : Fin N) :
    GenX.xin (cX P nf) (gvarsT P.mat P.tr (cX P nf) N k Ws) k j
      = if (j : ℕ) < nf N (P.inC k) then
          Real.sqrt ((N : ℝ) / nf N (P.colC (P.mat k))) * cInp P (cvars P (nf N) (cRestrict P (nf N) hn Ws) k) j
        else 0 := by
  unfold GenX.xin cX cInp
  rw [dif_pos le_rfl]
  by_cases h : (j : ℕ) < nf N (P.inC k)
  · simp only [h, ite_true]
    congr 3
    funext t
    by_cases ht : P.outC t = P.inC k
    · simp only [ht, ite_true]
      have := hG t j (by rw [ht]; exact h)
      exact this
    · simp only [ht, ite_false]
  · simp only [h, ite_false]

lemma sqrt_scale {N n : ℕ} (hn : n ≤ N) (hpos : 0 < n) :
    Real.sqrt ((N : ℝ) / n) * (1 / Real.sqrt N) = 1 / Real.sqrt n := by
  have hN : (0 : ℝ) < N := by exact_mod_cast lt_of_lt_of_le hpos hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hpos
  rw [Real.sqrt_div hN.le]
  have := Real.sqrt_pos.2 hN
  have := Real.sqrt_pos.2 hn'
  field_simp

/-- A masked sum: the scaled square sum over the first n coordinates is the class sum. -/
lemma scaled_sum {N n n' : ℕ} (hnN : n ≤ N) (hpos : 0 < n) (c w : Fin n' → ℝ) :
    (∑ q, Real.sqrt ((N : ℝ) / n) * c q * w q) * (1 / Real.sqrt N) = (∑ q, c q * w q) * (1 / Real.sqrt n) := by
  have h : ∑ q, Real.sqrt ((N : ℝ) / n) * c q * w q = Real.sqrt ((N : ℝ) / n) * ∑ q, c q * w q := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun q _ => by ring
  rw [h, ← sqrt_scale hnN hpos]
  ring

lemma scaled_sum' {N n n' : ℕ} (hnN : n ≤ N) (hpos : 0 < n) (c w : Fin n' → ℝ) :
    (∑ q, w q * (Real.sqrt ((N : ℝ) / n) * c q)) * (1 / Real.sqrt N) = (∑ q, w q * c q) * (1 / Real.sqrt n) := by
  simpa only [mul_comm, mul_left_comm] using scaled_sum hnN hpos c w

end Masked

/-- **J2: the class program is the masked square program.** For class sizes `nf N` at square width N (all ≤ N), the
    G-var of the square program with input map `cX` on the matrices `Ws`, at row i < n_(outC t) and column t, is the
    class program at the restricted weights. -/
theorem gvarsT_cX (nf : ℕ → Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, nf N c ≤ N) (Ws : Programs.Idx P.M N → ℝ) :
    ∀ (k : ℕ) (t : Fin k) (i : ℕ) (hi : i < nf N (P.outC t)),
      gvarsT P.mat P.tr (cX P nf) N k Ws ⟨i, lt_of_lt_of_le hi (hn _)⟩ t
        = cvars P (nf N) (cRestrict P (nf N) hn Ws) k t i := by
  intro k
  induction k with
  | zero => intro t; exact t.elim0
  | succ k ih =>
    intro t
    refine Fin.lastCases ?_ (fun t' => ?_) t
    · intro i hi
      have hx := xin_cX P nf hn Ws k ih
      simp only [GenX.gvarsT, cvars, Fin.snoc_last]
      unfold cNext
      by_cases htr : P.tr k = true
      · simp only [CSpec.outC, htr, ite_true, Fin.val_last] at hi ⊢
        rw [dif_pos hi]
        simp only [Ops.linearT_apply, hx]
        have hin : P.inC k = P.rowC (P.mat k) := by simp [CSpec.inC, htr]
        simp only [hin, ite_mul, zero_mul]
        rw [sum_fin_lt (hn _) (fun p => Real.sqrt ((N : ℝ) / nf N (P.colC (P.mat k)))
          * cInp P (cvars P (nf N) (cRestrict P (nf N) hn Ws) k) p * blk Ws (P.mat k) p ⟨i, lt_of_lt_of_le hi (hn _)⟩)]
        exact scaled_sum (hn _) (lt_of_le_of_lt (Nat.zero_le i) hi) _ _
      · simp only [CSpec.outC, htr, Bool.false_eq_true, ite_false, Fin.val_last] at hi ⊢
        rw [dif_pos hi]
        simp only [Ops.linear_apply, hx]
        have hin : P.inC k = P.colC (P.mat k) := by simp [CSpec.inC, htr]
        simp only [hin, mul_ite, mul_zero]
        rw [sum_fin_lt (hn _) (fun j => blk Ws (P.mat k) ⟨i, lt_of_lt_of_le hi (hn _)⟩ j
          * (Real.sqrt ((N : ℝ) / nf N (P.colC (P.mat k))) * cInp P (cvars P (nf N) (cRestrict P (nf N) hn Ws) k) j))]
        by_cases hpos : 0 < nf N (P.colC (P.mat k))
        · exact scaled_sum' (hn _) hpos _ _
        · have : IsEmpty (Fin (nf N (P.colC (P.mat k)))) := ⟨fun q => hpos (lt_of_le_of_lt (Nat.zero_le _) q.2)⟩
          simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_mul]
    · intro i hi
      simp only [GenX.gvarsT, cvars, Fin.snoc_castSucc]
      exact ih t' i (by simpa using hi)

/-- The class-c average of the masked square program's first n_c rows is `cAvg` at the restricted weights. -/
lemma cAvg_eq_gvarsT (nf : ℕ → Fin P.C → ℕ) {N : ℕ} (hn : ∀ c, nf N c ≤ N) (Ws : Programs.Idx P.M N → ℝ) (K : ℕ)
    (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) :
    cAvg P (nf N) (cRestrict P (nf N) hn Ws) K c f
      = (∑ i : Fin (nf N c), f (fun t : Fin K => if P.outC t = c then
          gvarsT P.mat P.tr (cX P nf) N K Ws ⟨i, lt_of_lt_of_le i.2 (hn _)⟩ t else 0)) / nf N c := by
  unfold cAvg
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  funext t
  by_cases ht : P.outC t = c
  · simp only [ht, ite_true]
    exact (gvarsT_cX P nf hn Ws K t i (by rw [ht]; exact i.2)).symm
  · simp only [ht, ite_false]

/-! ### J3: exact sizes n_c = m d_c are the block program -/

section Exact

variable {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

/-- The weights of the class program at exact sizes are the dense weights of the block program (the same type). -/
lemma cLaw_eq_denseLaw (m : ℕ) : cLaw P (fun c => m * d c) = denseLaw (toBlock P d hD hdD) m := rfl

/-- The flattened block input is the class input. -/
lemma flatIn_binp (m k : ℕ) (dd : ℕ) (hdd : dd = d (P.inC k)) (G : Fin m → Fin k → Fin D → ℝ)
    (Gc : Fin k → ℕ → ℝ)
    (hG : ∀ (t : Fin k) (j : Fin m) (a : Fin D), (a : ℕ) < d (P.outC t) →
      Gc t (a + d (P.outC t) * j) = G j t a) (q : Fin (m * dd)) :
    flatIn m dd (binp (toBlock P d hD hdD) m G) q = cInp P Gc q := by
  obtain ⟨⟨j, b⟩, rfl⟩ := finProdFinEquiv.surjective q
  have hb : (b : ℕ) < D := lt_of_lt_of_le (hdd ▸ b.2) (hdd ▸ hdD _)
  simp only [flatIn, Equiv.symm_apply_apply, dif_pos hb, binp, cInp]
  show P.σ k * P.φ k _ = P.σ k * P.φ k _
  congr 2
  funext t
  by_cases ht : P.outC t = P.inC k
  · simp only [ht, ite_true]
    have h := hG t j ⟨b, hb⟩ (by rw [ht, ← hdd]; exact b.2)
    rw [ht, ← hdd] at h
    exact h.symm
  · simp only [ht, ite_false]

/-- **J3: exact sizes.** At class sizes n_c = m d_c, coordinate a + d_c j of the class vector t is channel a of block j
    of the block program `toBlock`, under the weight correspondence `CIdx P (m d) = DIdx (toBlock …) m`. -/
theorem cvars_eq_bvars (m : ℕ) (W : CIdx P (fun c => m * d c) → ℝ) :
    ∀ (k : ℕ) (t : Fin k) (j : Fin m) (a : Fin D), (a : ℕ) < d (P.outC t) →
      cvars P (fun c => m * d c) W k t (a + d (P.outC t) * j) = bvars (toBlock P d hD hdD) m W k j t a := by
  intro k
  induction k with
  | zero => intro t; exact t.elim0
  | succ k ih =>
    intro t
    refine Fin.lastCases ?_ (fun t' => ?_) t
    · intro j a ha
      simp only [bvars, cvars, Fin.snoc_last]
      unfold cNext bnext
      have hx : ∀ (dd : ℕ) (hdd : dd = d (P.inC k)) (q : Fin (m * dd)),
          flatIn m dd (binp (toBlock P d hD hdD) m (bvars (toBlock P d hD hdD) m W k)) q
            = cInp P (cvars P (fun c => m * d c) W k) q :=
        fun dd hdd q => flatIn_binp P d hD hdD m k dd hdd _ _ ih q
      by_cases htr : P.tr k = true
      · simp only [CSpec.outC, htr, ite_true, Fin.val_last] at ha ⊢
        have hidx : (a : ℕ) + d (P.colC (P.mat k)) * j < m * d (P.colC (P.mat k)) :=
          (finProdFinEquiv (j, (⟨a, ha⟩ : Fin (d (P.colC (P.mat k)))))).isLt
        rw [dif_pos hidx]
        unfold readOut
        rw [dif_pos ha, funext (hx (d (P.rowC (P.mat k))) (by simp [CSpec.inC, htr]))]
        rfl
      · simp only [CSpec.outC, htr, Bool.false_eq_true, ite_false, Fin.val_last] at ha ⊢
        have hidx : (a : ℕ) + d (P.rowC (P.mat k)) * j < m * d (P.rowC (P.mat k)) :=
          (finProdFinEquiv (j, (⟨a, ha⟩ : Fin (d (P.rowC (P.mat k)))))).isLt
        rw [dif_pos hidx]
        unfold readOut
        rw [dif_pos ha, funext (hx (d (P.colC (P.mat k))) (by simp [CSpec.inC, htr]))]
        rfl
    · intro j a ha
      simp only [bvars, cvars, Fin.snoc_castSucc]
      exact ih t' j a (by simpa using ha)

/-- At exact sizes the class average is the block average of the class test: `cAvg = (1/m) Σ_j classTest (row j)`. -/
theorem cAvg_eq_blockAvg (m : ℕ) (W : CIdx P (fun c => m * d c) → ℝ) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) :
    cAvg P (fun c => m * d c) W K c f
      = (∑ j : Fin m, classTest P d hdD c f (bvars (toBlock P d hD hdD) m W K j)) / m := by
  unfold cAvg classTest
  rw [sum_flat m (d c), ← Finset.sum_div, div_div, Nat.cast_mul, mul_comm (m : ℝ)]
  congr 2
  funext j
  refine Finset.sum_congr rfl fun a _ => ?_
  congr 1
  funext t
  by_cases ht : P.outC t = c
  · simp only [ht, ite_true]
    have h := cvars_eq_bvars P d hD hdD m W K t j (Fin.castLE (hdD c) a) (by rw [ht]; exact a.2)
    rw [ht] at h
    exact h
  · simp only [ht, ite_false]

/-- Selecting coordinates (0 where `g` is `none`) does not increase the sup norm. -/
lemma norm_sel_le {K D' : ℕ} (g : Fin K → Option (Fin D')) (v : Fin D' → ℝ) :
    ‖fun t => (g t).elim 0 v‖ ≤ ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => ?_
  rcases hg : g t with _ | i
  · simp
  · simpa [hg] using norm_le_pi_norm v i

lemma pl_sel {K D' : ℕ} (g : Fin K → Option (Fin D')) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) :
    PseudoLipschitz (fun v : Fin D' → ℝ => f (fun t => (g t).elim 0 v)) |L| 1 := by
  intro v v'
  have hsub : ((fun t => (g t).elim 0 v) - fun t => (g t).elim 0 v') = fun t => (g t).elim 0 (v - v') := by
    funext t
    rcases hg : g t with _ | i <;> simp [hg]
  have h1 := hf (fun t => (g t).elim 0 v) (fun t => (g t).elim 0 v')
  rw [hsub] at h1
  have n1 := norm_sel_le g v
  have n2 := norm_sel_le g v'
  have n3 := norm_sel_le g (v - v')
  refine h1.trans ?_
  simp only [pow_one]
  have hb : 0 ≤ 1 + ‖fun t => (g t).elim 0 v‖ + ‖fun t => (g t).elim 0 v'‖ := by positivity
  have h2 : L * (1 + ‖fun t => (g t).elim 0 v‖ + ‖fun t => (g t).elim 0 v'‖) ≤ |L| * (1 + ‖v‖ + ‖v'‖) :=
    (mul_le_mul_of_nonneg_right (le_abs_self L) hb).trans
      (mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg L))
  exact mul_le_mul h2 n3 (norm_nonneg _) (by positivity)

/-- The class test of a pseudo-Lipschitz (degree 1) function is pseudo-Lipschitz in the flat block coordinates. -/
lemma pl_classTest {K : ℕ} (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) :
    ∃ (L' : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (classTest P d hdD c f)) L' p := by
  have hterm : ∀ a : Fin (d c), PLx (fun v : Fin (K * D) → ℝ =>
      f (fun t : Fin K => if P.outC t = c then v (finProdFinEquiv (t, Fin.castLE (hdD c) a)) else 0)) := by
    intro a
    have e : ∀ v : Fin (K * D) → ℝ, (fun t : Fin K => if P.outC t = c then v (finProdFinEquiv (t, Fin.castLE (hdD c) a)) else 0)
        = fun t => ((fun t : Fin K => if P.outC t = c then some (finProdFinEquiv (t, Fin.castLE (hdD c) a)) else none) t).elim 0 v := by
      intro v
      funext t
      by_cases ht : P.outC t = c <;> simp [ht]
    simp only [e]
    exact ⟨_, _, pl_sel _ f L hf⟩
  have := (PLx.sum Finset.univ (fun a _ => hterm a)).mul_const ((d c : ℝ))⁻¹
  have e : blockFlat (classTest P d hdD c f) = fun v => (∑ a : Fin (d c), f (fun t : Fin K =>
      if P.outC t = c then v (finProdFinEquiv (t, Fin.castLE (hdD c) a)) else 0)) * ((d c : ℝ))⁻¹ := by
    funext v
    simp only [blockFlat, classTest, div_eq_mul_inv]
  rw [e]
  exact this

/-- The block program of a class program with Lipschitz nonlinearities is pseudo-Lipschitz. -/
lemma toBlock_blockPL (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) : BlockPL (toBlock P d hD hdD) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  obtain ⟨L, hL⟩ := hφ k
  show PLx (fun v : Fin (k + k * D) → ℝ => P.φ k (fun t : Fin k => if P.outC t = P.inC k then viewB v t b else 0))
  refine PLx.comp_lip (g := P.φ k) (L : ℝ) (fun u u' => ?_) (fun t => ?_)
  · have := hL.dist_le_mul u u'
    simpa only [Real.dist_eq, dist_eq_norm, Real.norm_eq_abs] using this
  · by_cases ht : P.outC t = P.inC k
    · simp only [ht, ite_true]
      exact PLx.coord _
    · simp only [ht, ite_false]
      exact PLx.const _

lemma toBlock_momentFree : BlockMomentFree (toBlock P d hD hdD) := fun _ _ _ _ _ => rfl

/-- **Exact sizes n_c = d_c m: the class averages converge to the block limit.** The block master theorem
    (`block_master_free`) for `toBlock` with Lipschitz nonlinearities, applied to the class test. -/
theorem cAvg_tendsto_blockLimit (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => cLaw P (fun c => m * d c)
      {W | ε ≤ |cAvg P (fun c => m * d c) W K c f
        - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|}) atTop (𝓝 0) := by
  have h := block_master_free (toBlock P d hD hdD) (toBlock_blockPL P d hD hdD hφ) (toBlock_momentFree P d hD hdD) K
    (classTest P d hdD c f) (pl_classTest P d hdD c f L hf) ε hε
  simp only [cLaw_eq_denseLaw P d hD hdD, cAvg_eq_blockAvg P d hD hdD]
  exact h

end Exact

end TensorEngine.Blocks
