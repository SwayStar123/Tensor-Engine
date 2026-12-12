/- The VarDim program as a design of the measurable induction (gaps G5a, G9; target (a) of the non-PL VarDim problem).

   At a positive profile n the executed program with the transposes tr of S below T is the cropped square program of
   width N = max n (`resampled_law`), whose input of instruction a is √N/√n_s times its row input on the first n_w
   rows (s the source of a's matrix, w its input class; `paddedInput`). Class c of the square program (a matrix and an
   orientation) has the window w(c) (`classWin`: the source for forward uses, the target for transposed ones) and the
   weight ω(c) = √N/(√n_s σ_c) for a per-class scale σ_c, so the input is ω times σ_c times the row input
   (`vardimDesign`, whose weight limits along a filter F of profiles are hypotheses). For a forward program every class
   is a forward class, κ ≡ 1 and there are no opposite-class uses (`allPositiveLimits`), so every class-c average of a
   Borel test of the class converges at rate (min n)⁻ˢ, every s, to its mean under the regression law μ_T
   (`borel_class_rate`). -/
import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.VardimRate.Forward

open MeasureTheory Finset Filter
open scoped ENNReal NNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ}

/-- The matrix of a class of the square program. -/
def classMat (c : Fin (2 * S.M)) : Fin S.M := ⟨c / 2, by omega⟩

/-- The window of a class: the target of its matrix for the transposed class, else the source. -/
def classWin (c : Fin (2 * S.M)) : C := if (c : ℕ) % 2 = 1 then S.target (classMat S c) else S.source (classMat S c)

/-- The weight √N/(√n_s σ_c) of class c at profile n (s the source of c's matrix). -/
def padScale (σc : Fin (2 * S.M) → ℝ) (n : C → ℕ) (c : Fin (2 * S.M)) : ℝ :=
  √(outerWidth n : ℝ) / (√(n (S.source (classMat S c)) : ℝ) * σc c)

lemma classMat_cls (tr : ℕ → Bool) (a : ℕ) : classMat S (cls S.mat tr a) = S.mat a :=
  Fin.ext (by simp only [classMat, cls]; split <;> omega)

lemma classMat_opp (tr : ℕ → Bool) (a : ℕ) : classMat S (oppClass S.mat tr a) = S.mat a := by
  unfold oppClass
  split <;> exact Fin.ext (by simp only [classMat, fClass, bClass]; omega)

lemma classWin_cls (tr : ℕ → Bool) (a : ℕ) :
    classWin S (cls S.mat tr a) = if tr a then S.target (S.mat a) else S.source (S.mat a) := by
  rw [classWin, classMat_cls]
  cases h : tr a <;> simp [cls, h, Nat.add_mod]

lemma classWin_opp (tr : ℕ → Bool) (a : ℕ) :
    classWin S (oppClass S.mat tr a) = if tr a then S.source (S.mat a) else S.target (S.mat a) := by
  rw [classWin, classMat_opp]
  cases h : tr a <;> simp [oppClass, fClass, bClass, h, Nat.add_mod]

variable {S} {tr : ℕ → Bool}

lemma classWin_cls_of_lt (htr : ∀ k < T, tr k = S.tr k) {a : ℕ} (ha : a < T) :
    classWin S (cls S.mat tr a) = S.inputClass a := by
  rw [classWin_cls, htr a ha]
  rfl

lemma classWin_opp_of_lt (htr : ∀ k < T, tr k = S.tr k) {a : ℕ} (ha : a < T) :
    classWin S (oppClass S.mat tr a) = S.outputClass a := by
  rw [classWin_opp, htr a ha]
  rfl

lemma padScale_mul {σc : Fin (2 * S.M) → ℝ} (hσ : ∀ c, σc c ≠ 0) (n : C → ℕ) (c : Fin (2 * S.M)) :
    padScale S σc n c * σc c = √(outerWidth n : ℝ) / √(n (S.source (classMat S c)) : ℝ) := by
  rw [padScale, div_mul_eq_mul_div, mul_div_mul_right _ _ (hσ c)]

/-- ω(c) ω(c') n_w / N = n_w/(n_s σ_c σ_c') for two classes of one matrix. -/
lemma padScale_mul_div {σc : Fin (2 * S.M) → ℝ} (hσ : ∀ c, σc c ≠ 0) {n : C → ℕ} (hn : ∀ c, 0 < n c)
    {c c' : Fin (2 * S.M)} (h : classMat S c = classMat S c') (w : C) :
    padScale S σc n c * padScale S σc n c' * n w / outerWidth n
      = n w / (n (S.source (classMat S c)) * (σc c * σc c')) := by
  have hN : (0 : ℝ) < outerWidth n := Nat.cast_pos.2 ((hn w).trans_le (le_sup (mem_univ w)))
  have hs : (0 : ℝ) < n (S.source (classMat S c)) := Nat.cast_pos.2 (hn _)
  have := hσ c
  have := hσ c'
  rw [padScale, padScale, ← h, div_mul_div_comm, Real.mul_self_sqrt hN.le,
    show √(n (S.source (classMat S c)) : ℝ) * σc c * (√(n (S.source (classMat S c)) : ℝ) * σc c')
      = √(n (S.source (classMat S c)) : ℝ) * √(n (S.source (classMat S c)) : ℝ) * (σc c * σc c') by ring,
    Real.mul_self_sqrt hs.le]
  field_simp

omit [DecidableEq C] in
lemma le_outerWidth (n : C → ℕ) (c : C) : n c ≤ outerWidth n := le_sup (mem_univ c)

variable [Nonempty C]

omit [DecidableEq C] in
lemma minDim_pos {n : C → ℕ} (hn : ∀ c, 0 < n c) : 0 < minDim n :=
  (lt_inf'_iff _).2 fun c _ => hn c

omit [DecidableEq C] in
lemma minDim_le (n : C → ℕ) (c : C) : minDim n ≤ n c := inf'_le _ (mem_univ c)

variable (C) in
/-- The positive profiles. -/
abbrev PosProfile := {n : C → ℕ // ∀ c, 0 < n c}

variable (S tr) in
/-- The weight limits of a VarDim design along a filter F of profiles: κ_a → 1, and, after an earlier opposite use,
    ω_k ω_U n_in/N → θ_k and N = O(n_out). -/
structure WeightLimits (σc : Fin (2 * S.M) → ℝ) (θ : ℕ → ℝ) (F : Filter (PosProfile C)) : Prop where
  gram : ∀ a, Tendsto (fun z : PosProfile C => padScale S σc z.1 (cls S.mat tr a) ^ 2 *
    z.1 (classWin S (cls S.mat tr a)) / outerWidth z.1) F (𝓝 1)
  dscale : ∀ k, (∃ j < k, cls S.mat tr j = oppClass S.mat tr k) → Tendsto (fun z : PosProfile C =>
    padScale S σc z.1 (cls S.mat tr k) * padScale S σc z.1 (oppClass S.mat tr k) *
      z.1 (classWin S (cls S.mat tr k)) / outerWidth z.1) F (𝓝 (θ k))
  width : ∀ k, (∃ j < k, cls S.mat tr j = oppClass S.mat tr k) →
    ∃ K : ℝ, ∀ᶠ z in F, (outerWidth z.1 : ℝ) ≤ K * z.1 (classWin S (oppClass S.mat tr k))

/-- **The VarDim design** of the padded program with transposes tr: positive profiles along a filter F, width max n,
    class windows n_(w(c)), rate width min n, scales σ_a = σ_c of a's class, weights ω(c) = √N/(√n_s σ_c). -/
def vardimDesign (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T) {σc : Fin (2 * S.M) → ℝ}
    (hσ : ∀ c, σc c ≠ 0) {θ : ℕ → ℝ} {F : Filter (PosProfile C)} (hL : WeightLimits S tr σc θ F) :
    Design S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ where
  ι := PosProfile C
  O := C
  F := F
  N z := outerWidth z.1
  m z := minDim z.1
  r z o := z.1 o
  win := classWin S
  ω z := padScale S σc z.1
  X z := paddedInput S T z.1
  meas z := P.measurable_paddedInput z.1
  weighted z k G a i := by
    unfold GenX.xin inp
    by_cases ha : a ≤ k
    · simp only [ha, ↓reduceDIte]
      rw [paddedInput_momentFree S P.momentFree]
      by_cases haT : a < T
      · rw [classWin_cls_of_lt htr haT, ← mul_assoc]
        split_ifs
        · rw [padScale_mul hσ, classMat_cls]
        · simp
      · simp [rowGate, haT]
    · simp [ha]
  reads a u v h := by
    unfold rowGate Spec.rowInput
    split_ifs with haT
    · refine congrArg (fun w => S.σ a * S.φ a 0 w) (funext fun t => ?_)
      split_ifs with ht hc
      · exact h ⟨t, ht⟩ ((classWin_opp_of_lt htr (ht.trans haT)).trans
          (hc.trans (classWin_cls_of_lt htr haT).symm))
      · rfl
      · rfl
    · rfl
  gram := hL.gram
  dscale := hL.dscale
  width := hL.width
  m_pos z := minDim_pos z.2
  m_le z o := minDim_le z.1 o
  r_le z o := le_outerWidth z.1 o

/-- A class-c test reads the window c. -/
lemma adm_classTest (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T) {σc : Fin (2 * S.M) → ℝ}
    (hσ : ∀ c, σc c ≠ 0) {θ : ℕ → ℝ} {F : Filter (PosProfile C)} (hL : WeightLimits S tr σc θ F) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) : (vardimDesign htr P hσ hL).Adm c (classTest S c ψ) := fun u v h =>
  congrArg ψ (funext fun t => by
    split_ifs with ht
    exacts [h t ((classWin_opp_of_lt htr t.2).trans ht), rfl])

variable (S)

omit [Nonempty C] in
/-- On the class-c rows the cropped history is the masked padded row. -/
lemma empiricalAverage_crop (n : C → ℕ) {k : ℕ} (G : Seeds n k) (c : C) (ψ : (Fin k → ℝ) → ℝ) :
    empiricalAverage S n (cropHistory S n G) c ψ = winAvg (n c) fun i => classTest S c ψ (G i) := by
  rw [winAvg_eq (le_outerWidth n c), empiricalAverage, div_eq_inv_mul]
  refine congrArg _ (sum_congr rfl fun i _ => congrArg ψ (funext fun t => ?_))
  by_cases ht : S.outputClass t = c
  · simp only [history, ht, ↓reduceIte, cropHistory, Fin.is_lt, ↓reduceDIte]
    exact congrArg (fun r => G r t) (Fin.ext rfl)
  · simp only [history, ht, ↓reduceIte]

omit [Fintype C] [Nonempty C] in
lemma measurable_classTest {k : ℕ} (c : C) {ψ : (Fin k → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable (classTest S c ψ) :=
  hψ.comp (measurable_pi_iff.2 fun t => by
    split_ifs
    exacts [measurable_pi_apply t, measurable_const])

omit [Nonempty C] [DecidableEq C] in
lemma prefixRows_self (n : C → ℕ) (E : Seeds n T) : prefixRows T E = E :=
  funext fun i => funext fun t => eg_of_lt (E i) t

variable {S}

/-- Finite-width law transport works for any deterministic centre and tolerance. -/
lemma executed_tail_eq_resampled (P : MeasProgram S T) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (htr : ∀ k < T, tr k = S.tr k)
    (n : C → ℕ) (hn : ∀ b, 0 < n b) (a ε : ℝ) :
    law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|} =
      Limits.weightLaw (outerWidth n) T {E | ε ≤ |winAvg (n c) (fun j =>
        classTest S c ψ (GenX.resGen S.mat tr (paddedInput S T n) T E j)) - a|} := by
  let B : Set (Fin T → ℕ → ℝ) := {H | ε ≤ |empiricalAverage S n H c ψ - a|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((measurable_empiricalAverage_history S n c hψm).sub_const a).abs
  change law S n ((fun W => execute S n W T) ⁻¹' B) = _
  have hX := P.measurable_paddedInput n
  rw [← Measure.map_apply (measurable_execute S hX hn le_rfl) hB, resampled_law S hX htr le_rfl hn,
    Measure.map_apply (measurable_cropped_resampled S hX tr) hB]
  congr 1
  ext E
  simp only [B, Set.mem_preimage, Set.mem_ofPred_eq, empiricalAverage_crop, resampled, prefixRows_self]

/-- **The class rate of a VarDim design**: for a test class containing the class-c test, the class-c average is
    within ε of its limit-law mean except with probability ≤ K (min n)⁻ˢ, eventually along the design's filter. -/
theorem vardimDesign_rate (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T) {σc : Fin (2 * S.M) → ℝ}
    (hσ : ∀ c, σc c ≠ 0) {θ : ℕ → ℝ} {F : Filter (PosProfile C)} (hL : WeightLimits S tr σc θ F)
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ Tc) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Tc T (classTest S c ψ)) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0∞, K ≠ ∞ ∧ ∀ᶠ z in F, law S z.1 {W | ε ≤ |empiricalAverage S z.1 (execute S z.1 W T) c ψ -
      ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ T|}
        ≤ K / (minDim z.1 : ℝ≥0∞) ^ s := by
  set D := vardimDesign htr P hσ hL
  set a := ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ T
  obtain ⟨K, hK, h⟩ := (prefixInvariant_all D (measurable_rowGate S P) hT T).rate _
    (measurable_classTest S c hψm) hψ c (adm_classTest htr P hσ hL c ψ) ε hε s
  refine ⟨K, hK, h.mono fun ⟨n, hn⟩ hz => le_of_eq_of_le ?_ hz⟩
  exact executed_tail_eq_resampled P c hψm htr n hn a ε

variable (S)

omit [Nonempty C] in
/-- In forward mode all Gram width factors are one and no opposite block is active. -/
lemma allPositiveLimits :
    WeightLimits S (fun _ => false) (fun _ => 1) (fun _ => 1) ⊤ :=
    ⟨fun a => tendsto_const_nhds.congr fun z => by
      rw [sq, padScale_mul_div (fun _ => one_ne_zero) z.2 rfl, classWin_cls, classMat_cls,
        ite_eq_right Bool.false_ne_true]
      field_simp [(Nat.cast_pos.2 (z.2 (S.source (S.mat a)))).ne'],
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false S.mat k j),
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false S.mat k j)⟩

/-- **The class rate on the regression law**: for a forward moment-free program with Borel inputs and a test class
    containing the inputs, every class-c average of a Borel test in the class is within ε of its regression-law mean
    except with probability ≤ K (min n)⁻ˢ, for every s and at every positive profile (`vardimDesign_rate` with unit
    scales along all profiles: every class is a forward class, κ ≡ 1, no opposite-class uses). -/
theorem borel_class_rate (P : MeasProgram S T) (hf : S.Forward T) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 Tc) (c : C) {ψ : (Fin T → ℝ) → ℝ}
    (hψm : Measurable ψ) (hψ : Tc T (classTest S c ψ)) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ -
      ∫ u, classTest S c ψ u ∂limLaw S.mat (fun _ => false) (fun _ => 1) (rowGate S T) 1 T|} := by
  obtain ⟨K, hK, h⟩ := vardimDesign_rate (tr := fun _ => false) (fun k hk => (hf k hk).symm) P
    (σc := fun _ => 1) (fun _ => one_ne_zero) (F := ⊤)
    (allPositiveLimits S) hT c hψm hψ hε s
  refine ⟨K.toNNReal, fun n hn => ?_⟩
  rw [ENNReal.coe_toNNReal hK, ← ENNReal.inv_pow, ← div_eq_mul_inv]
  exact eventually_top.1 h ⟨n, hn⟩

end TensorEngine.VardimReal.Forward
