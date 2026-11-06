/- Moment bounds of products of factors at step t (`Kinds/StepProduct.lean`):
    `E ms(Σ_k a_k b_k) ≤ T Σ_k √E ms4(a_k) √E ms4(b_k)` (Cauchy–Schwarz over the terms, the entries and
    the draw), each factor's fourth moment from the declared update, the init weights, an input's order-4 change
    certificate or its `m4e`, the bound against the output's channels, and the short convolution's windows and taps
    (`shortconvWindowExec`'s layout). -/
import TensorEngine.AbsInt.Kinds.StepProductRule
import TensorEngine.AbsInt.StepLocal
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Pre.StepProduct
import TensorEngine.Proofs.RuleCheck.Concrete

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-! ### Products of factors -/

section analysis

/-- Cauchy–Schwarz over `T` terms: `ms(Σ_k f_k) ≤ T Σ_k ms(f_k)`. -/
theorem ms_sum_le {ι : Type*} (s : Finset ι) (d : ℕ) (f : ι → ℕ → ℝ) :
    ms d (fun i => ∑ k ∈ s, f k i) ≤ s.card * ∑ k ∈ s, ms d (f k) := by
  simp only [ms, ← Finset.sum_div]
  rw [Finset.sum_comm, ← mul_div_assoc, Finset.mul_sum]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => sq_sum_le_card_mul_sum_sq) (Nat.cast_nonneg _)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A factor at one `N`: a draw-dependent vector of `d` entries, a.e.-measurable, with `ms4` integrable of
    expectation at most `F`. -/
def Fac (μ : Measure Ω) (d : ℕ) (a : Ω → ℕ → ℝ) (F : ℝ) : Prop :=
  (∀ i < d, AEStronglyMeasurable (fun ω => a ω i) μ) ∧ Integrable (fun ω => ms4 d (a ω)) μ ∧
    ∫ ω, ms4 d (a ω) ∂μ ≤ F

theorem aesm_sum_div {d : ℕ} {f : Ω → ℕ → ℝ} (h : ∀ i < d, AEStronglyMeasurable (fun ω => f ω i) μ) :
    AEStronglyMeasurable (fun ω => (∑ i ∈ Finset.range d, f ω i) / d) μ := by
  simp only [div_eq_mul_inv]
  exact (Finset.aestronglyMeasurable_fun_sum _ fun i hi => h i (Finset.mem_range.mp hi)).mul_const _

/-- **The product terms' bound.** A sum of `T` products of factors has
    `E ms(Σ_k a_k b_k) ≤ T Σ_k √F_ak √F_bk` (`ms_sum_le`, `ms_mul_le`, `integral_sqrt_mul_le`), integrable. -/
theorem terms_bound {ι : Type*} (s : Finset ι) {d : ℕ} {a b : ι → Ω → ℕ → ℝ} {Fa Fb : ι → ℝ}
    (h : ∀ k ∈ s, Fac μ d (a k) (Fa k) ∧ Fac μ d (b k) (Fb k)) :
    Integrable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ ∧
      ∫ ω, ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i) ∂μ ≤ s.card * ∑ k ∈ s, √(Fa k) * √(Fb k) :=
          by
  have hc := fun k (hk : k ∈ s) => integral_sqrt_mul_le (fun ω => ms4_nonneg d (a k ω))
    (fun ω => ms4_nonneg d (b k ω)) (h k hk).1.2.1 (h k hk).2.2.1
  have hR : Integrable (fun ω => s.card * ∑ k ∈ s, √(ms4 d (a k ω)) * √(ms4 d (b k ω))) μ :=
    (integrable_finsetSum _ fun k hk => (hc k hk).1).const_mul _
  have hle : ∀ ω, ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i) ≤
      s.card * ∑ k ∈ s, √(ms4 d (a k ω)) * √(ms4 d (b k ω)) := fun ω =>
    (ms_sum_le s d fun k i => a k ω i * b k ω i).trans
      (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => ms_mul_le d _ _) (Nat.cast_nonneg _))
  have hm : AEStronglyMeasurable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ :=
    aesm_sum_div fun i hi => (Finset.aestronglyMeasurable_fun_sum _ fun k hk =>
      ((h k hk).1.1 i hi).mul ((h k hk).2.1 i hi)).pow 2
  have hI : Integrable (fun ω => ms d (fun i => ∑ k ∈ s, a k ω i * b k ω i)) μ :=
    hR.mono' hm (ae_of_all _ fun ω => by rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _ _)]; exact hle ω)
  refine ⟨hI, (integral_mono hI hR hle).trans ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun k hk => (hc k hk).1]
  refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k hk => (hc k hk).2.trans ?_) (Nat.cast_nonneg _)
  exact mul_le_mul (Real.sqrt_le_sqrt (h k hk).1.2.2) (Real.sqrt_le_sqrt (h k hk).2.2.2) (Real.sqrt_nonneg _)
    (Real.sqrt_nonneg _)

/-- A factor whose `ms4` is at most another's, entrywise a.e.-measurable. -/
theorem Fac.of_le {d d' : ℕ} {a b : Ω → ℕ → ℝ} {F : ℝ} (hb : Fac μ d' b F)
    (ha : ∀ i < d, AEStronglyMeasurable (fun ω => a ω i) μ) (hle : ∀ ω, ms4 d (a ω) ≤ ms4 d' (b ω)) :
    Fac μ d a F := by
  have hI : Integrable (fun ω => ms4 d (a ω)) μ := hb.2.1.mono' (aesm_sum_div fun i hi => (ha i hi).pow 4)
    (ae_of_all _ fun ω => by rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]; exact hle ω)
  exact ⟨ha, hI, (integral_mono hI hb.2.1 hle).trans hb.2.2⟩

omit [MeasurableSpace Ω] in
theorem ms4_neg (d : ℕ) (v : ℕ → ℝ) : ms4 d (fun i => -v i) = ms4 d v := by
  simp only [ms4, Even.neg_pow (by decide : Even 4)]

theorem Fac.neg {d : ℕ} {a : Ω → ℕ → ℝ} {F : ℝ} (h : Fac μ d a F) : Fac μ d (fun ω i => -a ω i) F :=
  ⟨fun i hi => (h.1 i hi).neg, by simpa only [ms4_neg] using h.2.1, by simpa only [ms4_neg] using h.2.2⟩

/-- Deterministic weights with every `w_j² ≤ c` (`0 ≤ c`) as a factor of bound `c²`. -/
theorem fac_det [IsProbabilityMeasure μ] {d : ℕ} {w : ℕ → ℝ} {c : ℝ} (hw : ∀ j < d, w j ^ 2 ≤ c)
    (hc : 0 ≤ c) :
    Fac μ d (fun _ => w) (c ^ 2) := by
  have hs : ∑ j ∈ Finset.range d, w j ^ 4 ≤ d * c ^ 2 := by
    calc ∑ j ∈ Finset.range d, w j ^ 4 ≤ ∑ _j ∈ Finset.range d, c ^ 2 := Finset.sum_le_sum fun j hj => by
          have h := hw j (Finset.mem_range.mp hj)
          nlinarith [sq_nonneg (w j)]
      _ = d * c ^ 2 := by simp
  have h : ms4 d w ≤ c ^ 2 := by
    rcases Nat.eq_zero_or_pos d with rfl | hd
    · simp only [ms4, Nat.cast_zero, div_zero]
      positivity
    · exact (div_le_iff₀ (Nat.cast_pos.mpr hd)).mpr (by linarith)
  refine ⟨fun _ _ => aestronglyMeasurable_const, integrable_const _, ?_⟩
  simpa using h

omit [MeasurableSpace Ω] in
/-- Weights of `m` entries broadcast over `P` copies keep their `ms4` (at most). -/
theorem ms4_bcast_le (P m : ℕ) (w : ℕ → ℝ) : ms4 (P * m) (fun i => w (i % m)) ≤ ms4 m w := by
  have key : ∑ i ∈ Finset.range (P * m), w (i % m) ^ 4 = P * ∑ l ∈ Finset.range m, w l ^ 4 := by
    rw [sum_range_mul, show (P : ℝ) * ∑ l ∈ Finset.range m, w l ^ 4 =
      ∑ _q ∈ Finset.range P, ∑ l ∈ Finset.range m, w l ^ 4 by simp]
    refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun l hl => ?_
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (Finset.mem_range.mp hl)]
  rcases Nat.eq_zero_or_pos P with rfl | hP
  · simpa [ms4] using ms4_nonneg m w
  rw [ms4, key, Nat.cast_mul, mul_div_mul_left _ _ (by positivity)]
  rfl

variable {A : Finset String} {r : String → ℝ} {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω}

/-- An input's init value as a factor: its certificate's effective entry fourth moment `M N^(4ξ)`. -/
theorem fac_init {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {c : Cert} (h : ConcF A r asm S μ d v c)
    (hasm : ∀ s ∈ c.stated, asm s) {M : ℝ} (hM : c.m4e = some M) {N : ℝ} (hN : 1 ≤ N) (hN0 : c.N0 ≤ N) :
    Fac μ (d N) (v N) (M * N ^ (4 * val A r c.exp)) := by
  obtain ⟨hint, hhold⟩ := h.1 hasm
  obtain ⟨hlaw, -, hmeas⟩ := h.2 hasm
  obtain ⟨hI, hle⟩ := (m4e_sound hint hhold hlaw).1 M hM N hN hN0
  exact ⟨fun i hi => ((measurable_pi_apply (⟨i, hi⟩ : Fin (d N))).comp (hmeas N hN)).aestronglyMeasurable, hI,
      hle⟩

omit [MeasurableSpace Ω] in
theorem dmom_four (t : Tensor Ω) (N : ℝ) (ω : Ω) : dmom 4 t N ω = ms4 (t.dim N)
    (fun i => t.vt N ω i - t.v0 N ω i) := by
  simp only [dmom, ms4, Even.pow_abs (by decide : Even 4)]

/-- An input's change as a factor: its change certificate at order 4 (`hi_Δ Σ_c N^(4 e_c)`), or zero beyond its
    threshold if unchanged. -/
theorem fac_change {t : Tensor Ω} {c : DCert} (h : DConc A r asm μ t c) (hord : c.changed → c.order = 4)
    (hasm : ∀ s ∈ c.stated, asm s) {N : ℝ}
        (hm : ∀ i < t.dim N, AEStronglyMeasurable (fun ω => t.vt N ω i) μ ∧
      AEStronglyMeasurable (fun ω => t.v0 N ω i) μ) (hN : 1 ≤ N) (hN0 : c.N0 ≤ N) :
    Fac μ (t.dim N) (fun ω i => t.vt N ω i - t.v0 N ω i)
      (c.hi * ((chanList c).map fun e => N ^ (4 * val A r e)).sum) := by
  obtain ⟨hint, -, hh⟩ := h hasm
  refine ⟨fun i hi => (hm i hi).1.sub (hm i hi).2, ?_⟩
  simp only [← dmom_four]
  cases hch : c.changed
  · have hle := (hh N hN hN0).1
    rw [chanSum_unchanged hch, mul_zero] at hle
    have h0 : dmom c.order t N =ᵐ[μ] 0 :=
      (integral_eq_zero_iff_of_nonneg (fun ω => dmom_nonneg _ _ _ ω) (hint N hN hN0)).mp
        (le_antisymm hle (integral_nonneg fun ω => dmom_nonneg _ _ _ ω))
    have h4 : dmom 4 t N =ᵐ[μ] 0 := by
      filter_upwards [h0] with ω hω using dmom_eq_zero hω four_pos
    have hnil : chanList c = [] := by
      rcases c with ⟨⟨a, b, c', e⟩, _, _, _, _, _⟩
      rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
        simp_all [DCert.changed, chanList]
    refine ⟨(integrable_zero _ _ μ).congr h4.symm, ?_⟩
    simp [integral_congr_ae h4, hnil]
  · have h4 := hord hch
    have hcs : chanSum A r c N = ((chanList c).map fun e => N ^ (4 * val A r e)).sum := by
      simp [chanSum, chanList, h4]
    rw [h4] at hint hh
    exact ⟨hint N hN hN0, hcs ▸ (hh N hN hN0).1⟩

/-- The square root of a sum of squares of nonnegative terms is at most their sum. -/
theorem sqrt_sum_sq_le : ∀ (L : List ℝ), (∀ x ∈ L, 0 ≤ x) → √((L.map (· ^ 2)).sum) ≤ L.sum
  | [], _ => by simp
  | x :: L, h => by
    have hx := h x (List.mem_cons_self ..)
    have hL : ∀ y ∈ L, 0 ≤ y := fun y hy => h y (List.mem_cons_of_mem _ hy)
    have hS : 0 ≤ L.sum := List.sum_nonneg hL
    have ih := (Real.sqrt_le_left hS).mp (sqrt_sum_sq_le L hL)
    simp only [List.map_cons, List.sum_cons]
    refine Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩

theorem rpow_four_eq {N : ℝ} (hN : 0 < N) (v : ℝ) : N ^ (4 * v) = (N ^ (2 * v)) ^ 2 := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
  ring_nf

/-- A factor of bound `C N^(4s)` times a change of bound `h Σ_e N^(4 e)`: `√·√· ≤ n √(C h) G` when every
    `N^(2(s + e)) ≤ G` (`n` the number of channels). -/
theorem sqrt_chan_le {C h s N G : ℝ} {L : List Exp} (hN : 1 ≤ N) (hC : 0 ≤ C)
    (hG : ∀ e ∈ L, N ^ (2 * (s + val A r e)) ≤ G) :
    √(C * N ^ (4 * s)) * √(h * (L.map fun e => N ^ (4 * val A r e)).sum) ≤ L.length * √(C * h) * G := by
  have hNp : 0 < N := by linarith
  have hsq : (L.map fun e => N ^ (4 * val A r e)) = (L.map fun e => N ^ (2 * val A r e)).map (· ^ 2) := by
    simp [Function.comp_def, rpow_four_eq hNp]
  have hs := sqrt_sum_sq_le (L.map fun e => N ^ (2 * val A r e)) fun x hx => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
    positivity
  have hsum : (L.map fun e => N ^ (2 * val A r e)).sum * N ^ (2 * s) ≤ L.length * G := by
    rw [← List.sum_map_mul_right]
    refine (List.sum_le_length_nsmul _ G fun x hx => ?_).trans (by simp)
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
    rw [← Real.rpow_add hNp]
    exact (le_of_eq (by ring_nf)).trans (hG e he)
  rw [hsq, Real.sqrt_mul' _ (List.sum_nonneg fun x hx => by
    obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
    positivity), rpow_four_eq hNp, Real.sqrt_mul hC, Real.sqrt_sq (by positivity), Real.sqrt_mul hC]
  calc √C * N ^ (2 * s) * (√h * √(((L.map fun e => N ^ (2 * val A r e)).map (· ^ 2)).sum))
      ≤ √C * N ^ (2 * s) * (√h * (L.map fun e => N ^ (2 * val A r e)).sum) := by gcongr
    _ = √C * √h * ((L.map fun e => N ^ (2 * val A r e)).sum * N ^ (2 * s)) := by ring
    _ ≤ √C * √h * (L.length * G) := by gcongr
    _ = _ := by ring

/-- Two factors of bounds `C N^(4s)`, `C' N^(4s')`: `√·√· ≤ √(C C') G` when `N^(2(s + s')) ≤ G`. -/
theorem sqrt_single_le {C C' s s' N G : ℝ} (hN : 1 ≤ N) (hC : 0 ≤ C) (hG : N ^ (2 * (s + s')) ≤ G) :
    √(C * N ^ (4 * s)) * √(C' * N ^ (4 * s')) ≤ √(C * C') * G := by
  have hNp : 0 < N := by linarith
  rw [rpow_four_eq hNp, rpow_four_eq hNp, Real.sqrt_mul hC, Real.sqrt_mul' _ (by positivity),
    Real.sqrt_sq (by positivity), Real.sqrt_sq (by positivity), Real.sqrt_mul hC]
  calc √C * N ^ (2 * s) * (√C' * N ^ (2 * s')) = √C * √C' * N ^ (2 * (s + s')) := by
        rw [mul_add, Real.rpow_add hNp]
        ring
    _ ≤ _ := by gcongr

theorem le_chanSum {c : DCert} {e : Exp} (he : e ∈ chanList c) {N : ℝ} (hN : 0 ≤ N) :
    N ^ ((c.order : ℝ) * val A r e) ≤ chanSum A r c N :=
  List.single_le_sum (fun x hx => by
    obtain ⟨e', -, rfl⟩ := List.mem_map.mp hx
    positivity) _ (List.mem_map_of_mem he)

/-- A term `y` of the change rule's channels has `N^(2y)` at most the order-2 certificate's channels' scale. -/
theorem rpow_le_chanSum_out (hr : ∀ a, 0 ≤ r a) {tS tL tP tG : List Exp} {y : Exp} (hy : y ∈ tS ++ tL ++ tP ++ tG)
    {N : ℝ} (hN : 1 ≤ N) (hi : ℝ) (lo : Option ℝ) (N0 : ℝ) (st : List String) :
    N ^ (2 * val A r y) ≤ chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N :=
        by
  have key : ∀ t : List Exp, y ∈ t → (∀ mx, maxList t = some mx → mx ∈ chanList
      ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩) →
      N ^ (2 * val A r y) ≤ chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N :=
    fun t ht hmem => by
      obtain ⟨mx, hmx⟩ : ∃ mx, maxList t = some mx := by
        cases t with
        | nil => simp at ht
        | cons _ _ => exact ⟨_, rfl⟩
      refine (Real.rpow_le_rpow_of_exponent_le hN ?_).trans (by simpa using le_chanSum (hmem mx hmx) (by linarith))
      linarith [val_le_maxList A r hr hmx y ht]
  simp only [List.mem_append] at hy
  rcases hy with ((hy | hy) | hy) | hy <;> refine key _ hy fun mx hmx => ?_ <;> simp [chanList, hmx]

theorem Dom.le (hr : ∀ a, 0 ≤ r a) {tS tL tP tG : List Exp} {s : ℝ} {z : Exp}
    (hd : Dom A r (tS ++ tL ++ tP ++ tG) s z)
    {N : ℝ} (hN : 1 ≤ N) (hi : ℝ) (lo : Option ℝ) (N0 : ℝ) (st : List String) :
    N ^ (2 * (s + val A r z)) ≤
      chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, lo, N0, st⟩ N :=
  let ⟨_, hy, hle⟩ := hd
  (Real.rpow_le_rpow_of_exponent_le hN (by linarith)).trans (rpow_le_chanSum_out hr hy hN hi lo N0 st)

/-- The update's entries as a factor: their declared fourth moment `C4 N^(4m)`. -/
theorem fac_update {d : UpdateDecl} {U : Update Ω} (hU : d.MomentSat A r μ U) {p : String} {m : Exp} {C4 : ℝ}
    (hd4 : d.moment p 4 = some (m, C4)) {N : ℝ} (hN : 1 ≤ N)
    (hm : ∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ) :
    Fac μ (U.size p N) (U.val p N) (C4 * N ^ (4 * val A r m)) := by
  obtain ⟨hI, hle⟩ := hU p 4 m C4 hd4 N hN
  simp only [Even.pow_abs (by decide : Even 4), Nat.cast_ofNat] at hI hle
  exact ⟨fun j _ => hm j, hI, hle⟩

omit [MeasurableSpace Ω] in
/-- With no moment missing, a live parameter's update is declared at order `needs` with the engine's exponent. -/
theorem moment_of_missing {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} {p : String} {m : Exp}
    (hm : n.missing d cs = none) (hlive : n.live = some p) (hmu : n.op.p.bind (·.mu) = some m) :
    ∃ C, d.moment p n.needs = some (m, C) := by
  unfold StepNode.missing at hm
  obtain ⟨-, hm⟩ := Option.or_eq_none_iff.mp hm
  split_ifs at hm
  rw [hlive] at hm
  simp only [Option.bind_some] at hm
  split at hm
  · rename_i e C he
    split_ifs at hm with h
    exact ⟨C, by rw [he, ← Option.some.inj (hmu.symm.trans h)]⟩
  · simp at hm

/-- An upper-only order-2 change certificate at the rule's channels, from the bound beyond its threshold. -/
theorem dconc_upper {t : Tensor Ω} {tS tL tP tG : List Exp} {hi N0 : ℝ} {st : List String}
    (h : (∀ s ∈ st, asm s) → ∀ N : ℝ, 1 ≤ N → N0 ≤ N → Integrable (dmom 2 t N) μ ∧
      ∫ ω, dmom 2 t N ω ∂μ ≤
        hi * chanSum A r ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, none, N0, st⟩ N) :
    DConc A r asm μ t ⟨(maxList tS, maxList tL, maxList tP, maxList tG), 2, hi, none, N0, st⟩ := fun hasm =>
  ⟨fun N hN hN0 => (h hasm N hN hN0).1, fun _ hl => by simp at hl, fun N hN hN0 =>
    ⟨(h hasm N hN hN0).2, fun _ hl => by simp at hl⟩⟩

omit [MeasurableSpace Ω] in
theorem dmom_two (t : Tensor Ω) (N : ℝ) (ω : Ω) : dmom 2 t N ω = ms (t.dim N)
    (fun i => t.vt N ω i - t.v0 N ω i) := by
  simp only [dmom, ms, sq_abs]

/-- A factor's bound constant `C` in `C N^x` is nonnegative. -/
theorem Fac.const_nonneg {d : ℕ} {a : Ω → ℕ → ℝ} {C x N : ℝ} (h : Fac μ d a (C * N ^ x))
    (hN : 0 < N) : 0 ≤ C :=
  nonneg_of_mul_nonneg_left ((integral_nonneg fun ω => ms4_nonneg d (a ω)).trans h.2.2) (Real.rpow_pos_of_pos hN _)

/-- Cauchy–Schwarz over `K` taps: `Σ_j √a_j ≤ K √F` when `Σ_j a_j ≤ K F`. -/
theorem sum_sqrt_le {K : ℕ} {a : ℕ → ℝ} (h0 : ∀ j, 0 ≤ a j) {F : ℝ}
    (hs : ∑ j ∈ Finset.range K, a j ≤ K * F) : ∑ j ∈ Finset.range K, √(a j) ≤ K * √F := by
  have hcs := sq_sum_le_card_mul_sum_sq (s := Finset.range K) (f := fun j => √(a j))
  simp only [Finset.card_range, Real.sq_sqrt (h0 _)] at hcs
  calc ∑ j ∈ Finset.range K, √(a j) ≤ √(K * ∑ j ∈ Finset.range K, a j) :=
        Real.le_sqrt_of_sq_le hcs
    _ ≤ √(K * K * F) := Real.sqrt_le_sqrt
        (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left hs (Nat.cast_nonneg _))
    _ = K * √F := by rw [Real.sqrt_mul (by positivity), Real.sqrt_mul_self (Nat.cast_nonneg _)]

end analysis

/-! ### The short convolution's windows and taps (`shortconvWindowExec`'s layout) -/

section window

variable {B T Ch d : ℝ → ℕ} (ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)) (N : ℝ)

/-- A sum over the first `d N` entries read through the layout `ix` is the sum over the layout's index set. -/
theorem sum_range_layout (f : (Fin (B N) × Fin (T N)) × Fin (Ch N) → ℝ) :
    ∑ i ∈ Finset.range (d N), (if h : i < d N then f ((ix N).symm ⟨i, h⟩) else 0) = ∑ q, f q := by
  rw [Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta]
  exact (ix N).symm.sum_comp f

/-- Tap `j`'s weights `w (c K + j)` broadcast over the positions: the taps' `ms4`s sum to at most `K ms4(w)`. -/
theorem sum_ms4_taps_ix (K : ℕ) (w : ℕ → ℝ) :
    ∑ j ∈ Finset.range K, ms4 (d N) (fun i => if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j) else 0) ≤
      K * ms4 (Ch N * K) w := by
  have hd : d N = B N * T N * Ch N := by simpa [Fintype.card_prod] using (Fintype.card_congr (ix N)).symm
  have key : ∀ j, ∑ i ∈ Finset.range (d N),
      (if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j) else 0) ^ 4 =
      (B N * T N : ℕ) * ∑ c ∈ Finset.range (Ch N), w (c * K + j) ^ 4 := fun j => by
    have := sum_range_layout ix N fun q => w (q.2 * K + j) ^ 4
    simp only [apply_dite (· ^ 4), ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this ⊢
    rw [this, Fintype.sum_prod_type]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul,
      Fin.sum_univ_eq_sum_range (fun c => w (c * K + j) ^ 4)]
  have tot : ∑ j ∈ Finset.range K, ∑ c ∈ Finset.range (Ch N), w (c * K + j) ^ 4 =
      ∑ q ∈ Finset.range (Ch N * K), w q ^ 4 := by rw [Finset.sum_comm, sum_range_mul]
  have hL : ∑ j ∈ Finset.range K, ms4 (d N) (fun i => if h : i < d N then w (((ix N).symm ⟨i, h⟩).2 * K + j)
      else 0) = (B N * T N : ℕ) * (∑ q ∈ Finset.range (Ch N * K), w q ^ 4) / d N := by
    simp only [ms4, ← Finset.sum_div, key, ← Finset.mul_sum, tot]
  have h0 : 0 ≤ K * ms4 (Ch N * K) w := mul_nonneg (Nat.cast_nonneg _) (ms4_nonneg _ _)
  rw [hL, hd]
  rcases Nat.eq_zero_or_pos (B N * T N) with hBT | hBT
  · simpa [hBT] using h0
  rcases Nat.eq_zero_or_pos (Ch N) with hC | hC
  · simp [hC, ms4]
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  apply le_of_eq
  have hBT' : (B N : ℝ) * T N ≠ 0 := by exact_mod_cast hBT.ne'
  have hK' : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  rw [ms4, Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, mul_div_mul_left _ _ hBT', mul_div_assoc',
    Nat.cast_mul, mul_comm (Ch N : ℝ), mul_div_mul_left _ _ hK']

/-- Tap `j`'s zero-padded window of `x` has `ms4` at most `x`'s (each position reads a distinct earlier one). -/
theorem ms4_window_le (j : ℕ) (x : ℕ → ℝ) :
    ms4 (d N) (fun i => if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1
        ((ix N).symm ⟨i, h⟩).2 j
      else 0) ≤ ms4 (d N) x := by
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  have hx : ∑ l ∈ Finset.range (d N), x l ^ 4 =
      ∑ i ∈ Finset.range (d N), (if h : i < d N then x (ix N ((ix N).symm ⟨i, h⟩)) ^ 4 else 0) :=
    Finset.sum_congr rfl fun i hi => by simp [Finset.mem_range.mp hi]
  have hpow : ∀ i, (if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 j
      else 0) ^ 4 = if h : i < d N then shortconvWindow ix N x ((ix N).symm ⟨i, h⟩).1
          ((ix N).symm ⟨i, h⟩).2 j ^ 4
      else 0 := fun i => by split_ifs <;> simp
  simp only [hpow]
  rw [hx, sum_range_layout ix N (fun q => shortconvWindow ix N x q.1 q.2 j ^ 4),
    sum_range_layout ix N (fun q => x (ix N q) ^ 4)]
  set φ : (Fin (B N) × Fin (T N)) × Fin (Ch N) → (Fin (B N) × Fin (T N)) × Fin (Ch N) := fun q =>
    ((q.1.1, ⟨q.1.2 - j, lt_of_le_of_lt (Nat.sub_le _ _) q.1.2.2⟩), q.2)
  have hw : ∀ q, shortconvWindow ix N x q.1 q.2 j ^ 4 = if j ≤ (q.1.2 : ℕ) then x (ix N (φ q)) ^ 4 else 0 :=
      fun q => by
    simp only [shortconvWindow, φ]
    split_ifs <;> simp
  simp only [hw]
  rw [← Finset.sum_filter]
  calc _ = ∑ q ∈ (Finset.univ.filter
          fun q : (Fin (B N) × Fin (T N)) × Fin (Ch N) => j ≤ (q.1.2 : ℕ)).image φ,
        x (ix N q) ^ 4 := (Finset.sum_image (f := fun q => x (ix N q) ^ 4) fun q hq q' hq' h => by
          simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hq hq'
          simp only [φ, Prod.mk.injEq, Fin.mk.injEq] at h
          obtain ⟨⟨h1, h2⟩, h3⟩ := h
          exact Prod.ext (Prod.ext h1 (Fin.ext (by omega))) h3).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun q _ _ => by positivity

end window

end TensorEngine.AbsInt
