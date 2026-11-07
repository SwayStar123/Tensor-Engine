/- Exact mean-square memory of the executed erasing delta-rule scan with isotropic unit keys and random gates
   (gpt-6-pro p26, Lemma 3 second moment and Thm 4, with gates): one step maps E‖S‖_F² to
   a² (1 − (2 E[β] r² − E[β²] r⁴)/n) E‖S‖_F² + m E[β²] r² ν², which is `DeltaRule.predict`'s
   `sigma_t = E[α²] ψ sigma_(t−1) + E[β²] k² v²` (`erasure_predict_sigma`), and the step's mean is predict's carry
   `E[α] φ` (`erase_step_mean`). Isotropy E[u uᵀ] = I/n of the unit key directions is a hypothesis: the witness
   (`ErasureWitness`) uses one isotropic law, uniform on {e₀, e₁}; the uniform sphere is not formalised here. -/
import Mathlib.Probability.Independence.Integration
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Algebra.Ring.GeomSum
import TensorEngine.Proofs.DeltaMemory.Step

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DeltaMemory

open TensorEngine.Ops

/-- A coordinate of a unit vector is at most 1 in absolute value. -/
lemma abs_le_one_of_unit {n : ℕ} {u : Fin n → ℝ} (hu : ∑ i, u i ^ 2 = 1) (a : Fin n) : |u a| ≤ 1 := by
  have h : u a ^ 2 ≤ 1 := hu ▸ Finset.single_le_sum (fun i _ => sq_nonneg (u i)) (Finset.mem_univ a)
  exact (sq_le_one_iff_abs_le_one _).1 h

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω}

/-- Lemma 3's second moment from isotropy: for a.e. unit-bounded `u` with `E[u_a u_b] = δ_ab / n` and
    square-integrable `Z`, the pairwise products `Z_a Z_b` independent of `u_a u_b`, `E (uᵀZ)² = E‖Z‖² / n`. -/
theorem iso_quad {n : ℕ} {Z u : Fin n → Ω → ℝ}
    (hind : ∀ a b, IndepFun (fun ω => Z a ω * Z b ω) (fun ω => u a ω * u b ω) P)
    (hZ : ∀ a, MemLp (Z a) 2 P) (hu : ∀ a, AEStronglyMeasurable (u a) P) (hb : ∀ a, ∀ᵐ ω ∂P, |u a ω| ≤ 1)
    (hiso : ∀ a b, ∫ ω, u a ω * u b ω ∂P = if a = b then 1 / (n : ℝ) else 0) :
    ∫ ω, (∑ a, u a ω * Z a ω) ^ 2 ∂P = 1 / (n : ℝ) * ∑ a, ∫ ω, Z a ω ^ 2 ∂P := by
  have hpt : ∀ ω, (∑ a, u a ω * Z a ω) ^ 2 = ∑ a, ∑ b, (Z a ω * Z b ω) * (u a ω * u b ω) := by
    intro ω
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  have hint : ∀ a b, Integrable (fun ω => (Z a ω * Z b ω) * (u a ω * u b ω)) P := fun a b =>
    ((hZ a).integrable_mul (hZ b)).mul_bdd ((hu a).mul (hu b)) (c := 1) (by
      filter_upwards [hb a, hb b] with ω ha hb'
      rw [Real.norm_eq_abs, abs_mul]
      simpa using mul_le_mul ha hb' (abs_nonneg _) zero_le_one)
  have hsplit : ∀ a b, ∫ ω, (Z a ω * Z b ω) * (u a ω * u b ω) ∂P
      = (∫ ω, Z a ω * Z b ω ∂P) * if a = b then 1 / (n : ℝ) else 0 := fun a b => by
    rw [← hiso a b]
    exact (hind a b).integral_fun_mul_eq_mul_integral
      ((hZ a).aestronglyMeasurable.mul (hZ b).aestronglyMeasurable) ((hu a).mul (hu b))
  simp_rw [hpt]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => hint a b, Finset.sum_congr rfl fun b _ => hsplit a b]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true, ← sq]
  ring

/-- Linearity of the integral on the four terms of the step's column energy. -/
lemma integral_four {f₁ f₂ f₃ f₄ : Ω → ℝ} (h₁ : Integrable f₁ P) (h₂ : Integrable f₂ P) (h₃ : Integrable f₃ P)
    (h₄ : Integrable f₄ P) (a b c e : ℝ) :
    ∫ ω, a * f₁ ω - b * f₂ ω + c * f₃ ω + e * f₄ ω ∂P
      = a * ∫ ω, f₁ ω ∂P - b * ∫ ω, f₂ ω ∂P + c * ∫ ω, f₃ ω ∂P + e * ∫ ω, f₄ ω ∂P := by
  rw [integral_add, integral_add, integral_sub, integral_const_mul, integral_const_mul, integral_const_mul,
    integral_const_mul]
  exacts [h₁.const_mul a, h₂.const_mul b, (h₁.const_mul a).sub (h₂.const_mul b), h₃.const_mul c,
    ((h₁.const_mul a).sub (h₂.const_mul b)).add (h₃.const_mul c), h₄.const_mul e]

/-- The four random inputs of a scan position. -/
inductive Slot
  | key
  | value
  | beta
  | decay
  deriving DecidableEq

variable {T n m : ℕ}

/-- The σ-algebra of each position's key direction, value, beta and channel decay. -/
abbrev stepσ (U : Fin T → Ω → Fin n → ℝ) (V : Fin T → Ω → Fin m → ℝ) (B : Fin T → Ω → ℝ)
    (A : Fin T → Ω → Fin n → ℝ) : Fin T × Slot → MeasurableSpace Ω
  | (p, .key) => MeasurableSpace.comap (U p) inferInstance
  | (p, .value) => MeasurableSpace.comap (V p) inferInstance
  | (p, .beta) => MeasurableSpace.comap (B p) inferInstance
  | (p, .decay) => MeasurableSpace.comap (A p) inferInstance

/-- The σ-algebra of a group of inputs. -/
abbrev groupσ (U : Fin T → Ω → Fin n → ℝ) (V : Fin T → Ω → Fin m → ℝ) (B : Fin T → Ω → ℝ)
    (A : Fin T → Ω → Fin n → ℝ) (S : Set (Fin T × Slot)) : MeasurableSpace Ω :=
  ⨆ i ∈ S, stepσ U V B A i

/-- The inputs of the positions before `s`. -/
def past (T s : ℕ) : Set (Fin T × Slot) := {i | i.1.val < s}

variable {U : Fin T → Ω → Fin n → ℝ} {V : Fin T → Ω → Fin m → ℝ} {B : Fin T → Ω → ℝ} {A : Fin T → Ω → Fin n → ℝ}

lemma stepσ_le (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p)) (hB : ∀ p, Measurable (B p))
    (hA : ∀ p, Measurable (A p)) : ∀ i, stepσ U V B A i ≤ mΩ
  | (p, .key) => (hU p).comap_le
  | (p, .value) => (hV p).comap_le
  | (p, .beta) => (hB p).comap_le
  | (p, .decay) => (hA p).comap_le

omit mΩ in
lemma groupσ_mono {S S' : Set (Fin T × Slot)} (h : S ⊆ S') : groupσ U V B A S ≤ groupσ U V B A S' :=
  iSup₂_mono' fun i hi => ⟨i, h hi, le_rfl⟩

omit mΩ in
lemma le_groupσ {S : Set (Fin T × Slot)} {i : Fin T × Slot} (hi : i ∈ S) : stepσ U V B A i ≤ groupσ U V B A S :=
  le_iSup₂ (f := fun i (_ : i ∈ S) => stepσ U V B A i) i hi

omit mΩ in
lemma measurable_key {S : Set (Fin T × Slot)} {p : Fin T} (hp : (p, Slot.key) ∈ S) (a : Fin n) :
    Measurable[groupσ U V B A S] (fun ω => U p ω a) :=
  ((measurable_pi_apply a).comp (comap_measurable (U p))).mono (le_groupσ hp) le_rfl

omit mΩ in
lemma measurable_value {S : Set (Fin T × Slot)} {p : Fin T} (hp : (p, Slot.value) ∈ S) (j : Fin m) :
    Measurable[groupσ U V B A S] (fun ω => V p ω j) :=
  ((measurable_pi_apply j).comp (comap_measurable (V p))).mono (le_groupσ hp) le_rfl

omit mΩ in
lemma measurable_beta {S : Set (Fin T × Slot)} {p : Fin T} (hp : (p, Slot.beta) ∈ S) :
    Measurable[groupσ U V B A S] (B p) :=
  (comap_measurable (B p)).mono (le_groupσ hp) le_rfl

omit mΩ in
lemma measurable_decay {S : Set (Fin T × Slot)} {p : Fin T} (hp : (p, Slot.decay) ∈ S) (a : Fin n) :
    Measurable[groupσ U V B A S] (fun ω => A p ω a) :=
  ((measurable_pi_apply a).comp (comap_measurable (A p))).mono (le_groupσ hp) le_rfl

/-- Functions of disjoint groups of inputs are independent. -/
lemma indepFun_of_disjoint (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p)) (hB : ∀ p, Measurable (B p))
    (hA : ∀ p, Measurable (A p)) (hind : iIndep (stepσ U V B A) P) {S S' : Set (Fin T × Slot)}
    (hS : Disjoint S S') {f g : Ω → ℝ} (hf : Measurable[groupσ U V B A S] f)
    (hg : Measurable[groupσ U V B A S'] g) : IndepFun f g P := by
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le_right
    (indep_of_indep_of_le_left (indep_iSup_of_disjoint (stepσ_le hU hV hB hA) hind hS) hf.comap_le) hg.comap_le

lemma past_mono {s t : ℕ} (h : s ≤ t) : past T s ⊆ past T t := fun _ hi => lt_of_lt_of_le hi h

/-- The executed erasing scan's state on keys `r U_p`, values `V_p`, betas `B_p`, channel decays `A_p`, from `S0`. -/
def eraseState (U : Fin T → Ω → Fin n → ℝ) (V : Fin T → Ω → Fin m → ℝ) (B : Fin T → Ω → ℝ)
    (A : Fin T → Ω → Fin n → ℝ) (r : ℝ) (S0 : Fin n → Fin m → ℝ) (s : ℕ) (ω : Ω) : Fin n → Fin m → ℝ :=
  deltaRuleState true (fun p => r • U p ω) (fun p => V p ω) (fun p => A p ω) (fun p => B p ω) S0 s

omit mΩ in
lemma eraseState_succ (r : ℝ) (S0 : Fin n → Fin m → ℝ) (p : Fin T) (ω : Ω) (i : Fin n) (j : Fin m) :
    eraseState U V B A r S0 (p.val + 1) ω i j
      = A p ω i * eraseState U V B A r S0 p.val ω i j + U p ω i * (-(B p ω * r ^ 2) *
          ∑ c, U p ω c * (A p ω c * eraseState U V B A r S0 p.val ω c j) + B p ω * r * V p ω j) := by
  simp only [eraseState, deltaRuleState_succ_fin, erase_step_apply]

lemma key_top (hU : ∀ p, Measurable (U p)) (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1) (p : Fin T)
    (a : Fin n) : MemLp (fun ω => U p ω a) ⊤ P :=
  memLp_top_of_bound ((measurable_pi_apply a).comp (hU p)).aestronglyMeasurable 1
    ((hunit p).mono fun ω h => by rw [Real.norm_eq_abs]; exact abs_le_one_of_unit h a)

lemma memLp_top_mul {f g : Ω → ℝ} (hf : MemLp f ⊤ P) (hg : MemLp g ⊤ P) : MemLp (fun ω => f ω * g ω) ⊤ P :=
  hf.fun_mul hg

lemma memLp_top_mul_two {f g : Ω → ℝ} (hf : MemLp f ⊤ P) (hg : MemLp g 2 P) : MemLp (fun ω => f ω * g ω) 2 P :=
  hf.fun_mul hg

/-- The erasing scan's state entries are functions of the past inputs, and square-integrable. -/
lemma state_good [IsProbabilityMeasure P] (hU : ∀ p, Measurable (U p))
    (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1) (hV2 : ∀ p j, MemLp (fun ω => V p ω j) 2 P)
    (hBtop : ∀ p, MemLp (B p) ⊤ P) (hAtop : ∀ p i, MemLp (fun ω => A p ω i) ⊤ P) (r : ℝ)
    (S0 : Fin n → Fin m → ℝ) :
    ∀ s ≤ T, ∀ i j, Measurable[groupσ U V B A (past T s)] (fun ω => eraseState U V B A r S0 s ω i j) ∧
      MemLp (fun ω => eraseState U V B A r S0 s ω i j) 2 P := by
  intro s
  induction s with
  | zero => intro _ i j; simp [eraseState, measurable_const, memLp_const]
  | succ s ih =>
    intro hs i j
    have ih := ih (by omega)
    set p : Fin T := ⟨s, hs⟩
    have e := fun ω i => eraseState_succ (U := U) (V := V) (B := B) (A := A) r S0 p ω i j
    simp only [p] at e
    simp only [e]
    have mem : ∀ k, (p, k) ∈ past T (s + 1) := fun k => by simp [past, p]
    have hZ : ∀ c, Measurable[groupσ U V B A (past T (s + 1))] (fun ω => eraseState U V B A r S0 s ω c j) :=
      fun c => (ih c j).1.mono (groupσ_mono (past_mono (Nat.le_succ s))) le_rfl
    refine ⟨?_, ?_⟩
    · exact ((measurable_decay (mem _) i).mul (hZ i)).add ((measurable_key (mem _) i).mul
        ((((measurable_beta (mem _)).mul_const _).neg.mul (Finset.measurable_sum _ fun c _ =>
          (measurable_key (mem _) c).mul ((measurable_decay (mem _) c).mul (hZ c)))).add
          (((measurable_beta (mem _)).mul_const _).mul (measurable_value (mem _) j))))
    · have hsum : MemLp (fun ω => ∑ c, U p ω c * (A p ω c * eraseState U V B A r S0 s ω c j)) 2 P :=
        memLp_finsetSum _ fun c _ => memLp_top_mul_two (key_top hU hunit p c) (memLp_top_mul_two (hAtop p c) (ih c j).2)
      have hin : MemLp (fun ω => -(B p ω * r ^ 2) * ∑ c, U p ω c * (A p ω c * eraseState U V B A r S0 s ω c j)
          + B p ω * r * V p ω j) 2 P :=
        (((hBtop p).mul_const _).neg.fun_mul hsum).add (((hBtop p).mul_const _).fun_mul (hV2 p j))
      exact ((hAtop p i).fun_mul (ih i j).2).add ((key_top hU hunit p i).fun_mul hin)

/-- **p26 Thm 4 with random gates, one step.** The executed erasing scan with keys `r U_p` (`‖U_p‖ = 1` a.e.,
    `E[U_p U_pᵀ] = I/n`), essentially bounded betas `B_p` (`E B = μ`, `E B² = μ₂`) and channel decays `A_p`
    (`E A_{p,i}² = a²` for every channel), centred values (`E V_j² = ν²`), all inputs of all positions mutually
    independent: `E‖S_{p+1}‖_F² = a² (1 − (2μ r² − μ₂ r⁴)/n) E‖S_p‖_F² + m μ₂ r² ν²`. -/
theorem erasure_step_energy [IsProbabilityMeasure P] (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p))
    (hB : ∀ p, Measurable (B p)) (hA : ∀ p, Measurable (A p)) (hind : iIndep (stepσ U V B A) P)
    (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1)
    (hiso : ∀ p a b, ∫ ω, U p ω a * U p ω b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hV2 : ∀ p j, MemLp (fun ω => V p ω j) 2 P) (hVmean : ∀ p j, ∫ ω, V p ω j ∂P = 0) (ν : ℝ)
    (hVvar : ∀ p j, ∫ ω, V p ω j ^ 2 ∂P = ν ^ 2)
    (hBtop : ∀ p, MemLp (B p) ⊤ P) (μ μ₂ : ℝ) (hBmean : ∀ p, ∫ ω, B p ω ∂P = μ)
    (hBsq : ∀ p, ∫ ω, B p ω ^ 2 ∂P = μ₂)
    (hAtop : ∀ p i, MemLp (fun ω => A p ω i) ⊤ P) (a : ℝ) (hAsq : ∀ p i, ∫ ω, A p ω i ^ 2 ∂P = a ^ 2)
    (r : ℝ) (S0 : Fin n → Fin m → ℝ) (p : Fin T) :
    ∫ ω, ∑ i, ∑ j, eraseState U V B A r S0 (p.val + 1) ω i j ^ 2 ∂P =
      a ^ 2 * (1 - (2 * μ * r ^ 2 - μ₂ * r ^ 4) / n) * ∫ ω, ∑ i, ∑ j, eraseState U V B A r S0 p.val ω i j ^ 2 ∂P
        + m * μ₂ * r ^ 2 * ν ^ 2 := by
  have hgood := state_good (P := P) hU hunit hV2 hBtop hAtop r S0
  have hBsq' : ∫ ω, B p ω * B p ω ∂P = μ₂ := by simp_rw [← sq]; exact hBsq p
  set S := eraseState U V B A r S0 with hS
  have henergy : ∀ s ≤ T, ∫ ω, ∑ i, ∑ j, S s ω i j ^ 2 ∂P = ∑ j, ∑ i, ∫ ω, S s ω i j ^ 2 ∂P := fun s hs => by
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hgood s hs i j).2.integrable_sq,
      Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun j _ => (hgood s hs i j).2.integrable_sq]
    exact Finset.sum_comm
  have indep : ∀ {S S' : Set (Fin T × Slot)}, Disjoint S S' → ∀ {f g : Ω → ℝ},
      Measurable[groupσ U V B A S] f → Measurable[groupσ U V B A S'] g → IndepFun f g P :=
    fun h _ _ hf hg => indepFun_of_disjoint hU hV hB hA hind h hf hg
  have hZ : ∀ i j, MemLp (fun ω => S p.val ω i j) 2 P := fun i j => (hgood p.val p.isLt.le i j).2
  have hZm : ∀ i j, Measurable[groupσ U V B A (past T p.val)] (fun ω => S p.val ω i j) := fun i j =>
    (hgood p.val p.isLt.le i j).1
  have hZm' : ∀ (X : Set (Fin T × Slot)) i j,
      Measurable[groupσ U V B A (past T p.val ∪ X)] (fun ω => S p.val ω i j) := fun X i j =>
    (hZm i j).mono (groupσ_mono Set.subset_union_left) le_rfl
  have hnot : ∀ k, (p, k) ∉ past T p.val := fun k => by simp [past]
  have hint1 : ∀ (k : Slot) (X : Set (Fin T × Slot)), (p, k) ∉ X → Disjoint (past T p.val ∪ X) {(p, k)} :=
    fun k X h => Set.disjoint_singleton_right.2 fun h' => h'.elim (hnot k) h
  -- y = A ⊙ S[:, j], w = uᵀ y
  have hY : ∀ c j, MemLp (fun ω => A p ω c * S p.val ω c j) 2 P := fun c j => (hAtop p c).fun_mul (hZ c j)
  have hW : ∀ j, MemLp (fun ω => ∑ c, U p ω c * (A p ω c * S p.val ω c j)) 2 P := fun j =>
    memLp_finsetSum _ fun c _ => (key_top hU hunit p c).fun_mul (hY c j)
  have hYsq : ∀ c j, ∫ ω, (A p ω c * S p.val ω c j) ^ 2 ∂P = a ^ 2 * ∫ ω, S p.val ω c j ^ 2 ∂P := fun c j => by
    simp_rw [mul_pow]
    rw [← hAsq p c]
    exact (indep (hint1 .decay ∅ (by simp)).symm ((measurable_decay (by simp) c).pow_const 2)
      ((hZm' ∅ c j).pow_const 2)).integral_fun_mul_eq_mul_integral
      ((hAtop p c).aestronglyMeasurable.pow 2) ((hZ c j).aestronglyMeasurable.pow 2)
  have hWm : ∀ (X : Set (Fin T × Slot)), (p, .key) ∈ X → (p, .decay) ∈ X → ∀ j,
      Measurable[groupσ U V B A (past T p.val ∪ X)] (fun ω => ∑ c, U p ω c * (A p ω c * S p.val ω c j)) :=
    fun X hk hd j => Finset.measurable_sum _ fun c _ => (measurable_key (Or.inr hk) c).mul
      ((measurable_decay (Or.inr hd) c).mul (hZm' _ c j))
  have hcol : ∀ j, ∑ i, ∫ ω, S (p.val + 1) ω i j ^ 2 ∂P
      = a ^ 2 * (1 - (2 * μ * r ^ 2 - μ₂ * r ^ 4) / n) * ∑ i, ∫ ω, S p.val ω i j ^ 2 ∂P
        + μ₂ * r ^ 2 * ν ^ 2 := by
    intro j
    have hpt : ∀ᵐ ω ∂P, ∑ i, S (p.val + 1) ω i j ^ 2
        = 1 * ∑ i, (A p ω i * S p.val ω i j) ^ 2
          - r ^ 2 * (B p ω * (2 - B p ω * r ^ 2) * (∑ c, U p ω c * (A p ω c * S p.val ω c j)) ^ 2)
          + 2 * r * (B p ω * (1 - B p ω * r ^ 2) * ((∑ c, U p ω c * (A p ω c * S p.val ω c j)) * V p ω j))
          + r ^ 2 * (B p ω * B p ω * V p ω j ^ 2) := by
      filter_upwards [hunit p] with ω hu
      simp only [hS, eraseState, deltaRuleState_succ_fin]
      rw [erase_step_col_sq r _ _ hu]
      ring
    have hφ2 : MemLp (fun ω => B p ω * (2 - B p ω * r ^ 2)) ⊤ P :=
      (hBtop p).fun_mul ((memLp_const 2).sub ((hBtop p).mul_const _))
    have hφ1 : MemLp (fun ω => B p ω * (1 - B p ω * r ^ 2)) ⊤ P :=
      (hBtop p).fun_mul ((memLp_const 1).sub ((hBtop p).mul_const _))
    have hbb : MemLp (fun ω => B p ω * B p ω) ⊤ P := (hBtop p).fun_mul (hBtop p)
    have i1 : Integrable (fun ω => ∑ i, (A p ω i * S p.val ω i j) ^ 2) P :=
      integrable_finsetSum _ fun i _ => (hY i j).integrable_sq
    have i2 : Integrable (fun ω => B p ω * (2 - B p ω * r ^ 2) * (∑ c, U p ω c * (A p ω c * S p.val ω c j)) ^ 2) P :=
      (hW j).integrable_sq.mul_of_top_right hφ2
    have i3 : Integrable
        (fun ω => B p ω * (1 - B p ω * r ^ 2) * ((∑ c, U p ω c * (A p ω c * S p.val ω c j)) * V p ω j)) P :=
      ((hW j).integrable_mul (hV2 p j)).mul_of_top_right hφ1
    have i4 : Integrable (fun ω => B p ω * B p ω * V p ω j ^ 2) P := (hV2 p j).integrable_sq.mul_of_top_right hbb
    -- the four expectations
    have e1 : ∫ ω, ∑ i, (A p ω i * S p.val ω i j) ^ 2 ∂P = a ^ 2 * ∑ i, ∫ ω, S p.val ω i j ^ 2 ∂P := by
      rw [integral_finsetSum _ fun i _ => (hY i j).integrable_sq, Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => hYsq c j
    have hw2 : ∫ ω, (∑ c, U p ω c * (A p ω c * S p.val ω c j)) ^ 2 ∂P
        = 1 / (n : ℝ) * (a ^ 2 * ∑ i, ∫ ω, S p.val ω i j ^ 2 ∂P) := by
      rw [iso_quad (Z := fun c ω => A p ω c * S p.val ω c j) (u := fun c ω => U p ω c)
          (fun a b => indep (hint1 .key {(p, .decay)} (by simp)) ((((measurable_decay (by simp) a).mul
            (hZm' _ a j)).mul ((measurable_decay (by simp) b).mul (hZm' _ b j))))
            ((measurable_key (by simp) a).mul (measurable_key (by simp) b)))
          (fun c => hY c j) (fun c => ((measurable_pi_apply c).comp (hU p)).aestronglyMeasurable)
          (fun c => (hunit p).mono fun ω h => abs_le_one_of_unit h c) (hiso p)]
      rw [Finset.mul_sum (a := a ^ 2)]
      exact congrArg _ (Finset.sum_congr rfl fun c _ => hYsq c j)
    have hb2 : ∫ ω, B p ω * (2 - B p ω * r ^ 2) ∂P = 2 * μ - r ^ 2 * μ₂ := by
      have h : ∀ ω, B p ω * (2 - B p ω * r ^ 2) = 2 * B p ω - r ^ 2 * (B p ω * B p ω) := fun ω => by ring
      simp_rw [h]
      rw [integral_sub (((hBtop p).integrable le_top).const_mul _) ((hbb.integrable le_top).const_mul _),
        integral_const_mul, integral_const_mul, hBmean, hBsq']
    have hbm : ∀ (X : Set (Fin T × Slot)), (p, .beta) ∈ X → ∀ c : ℝ,
        Measurable[groupσ U V B A X] (fun ω => B p ω * (c - B p ω * r ^ 2)) := fun X h c =>
      (measurable_beta h).mul (measurable_const.sub ((measurable_beta h).mul_const _))
    have e2 : ∫ ω, B p ω * (2 - B p ω * r ^ 2) * (∑ c, U p ω c * (A p ω c * S p.val ω c j)) ^ 2 ∂P
        = (2 * μ - r ^ 2 * μ₂) * (1 / (n : ℝ) * (a ^ 2 * ∑ i, ∫ ω, S p.val ω i j ^ 2 ∂P)) := by
      rw [← hb2, ← hw2]
      exact (indep (hint1 .beta {(p, .key), (p, .decay)} (by simp)).symm (hbm _ (Set.mem_singleton _) 2)
        ((hWm _ (by simp) (by simp) j).pow_const 2)).integral_fun_mul_eq_mul_integral hφ2.aestronglyMeasurable
        ((hW j).aestronglyMeasurable.pow 2)
    have e3 : ∫ ω, B p ω * (1 - B p ω * r ^ 2) * ((∑ c, U p ω c * (A p ω c * S p.val ω c j)) * V p ω j) ∂P = 0 := by
      have h : ∀ ω, B p ω * (1 - B p ω * r ^ 2) * ((∑ c, U p ω c * (A p ω c * S p.val ω c j)) * V p ω j)
          = (B p ω * (1 - B p ω * r ^ 2) * (∑ c, U p ω c * (A p ω c * S p.val ω c j))) * V p ω j := fun ω => by ring
      simp_rw [h]
      have hm1 : Measurable[groupσ U V B A (past T p.val ∪ {(p, .key), (p, .decay), (p, .beta)})]
          (fun ω => B p ω * (1 - B p ω * r ^ 2)) := hbm _ (Or.inr (by simp)) 1
      have hm2 : Measurable[groupσ U V B A (past T p.val ∪ {(p, .key), (p, .decay), (p, .beta)})]
          (fun ω => ∑ c, U p ω c * (A p ω c * S p.val ω c j)) := hWm _ (by simp) (by simp) j
      have hd : Disjoint (past T p.val ∪ {(p, .key), (p, .decay), (p, .beta)}) {(p, .value)} :=
        hint1 .value _ (by simp)
      have hi : IndepFun (fun ω => B p ω * (1 - B p ω * r ^ 2) * ∑ c, U p ω c * (A p ω c * S p.val ω c j))
          (fun ω => V p ω j) P := indep hd (hm1.mul hm2) (measurable_value (Set.mem_singleton _) j)
      rw [hi.integral_fun_mul_eq_mul_integral (hφ1.aestronglyMeasurable.mul (hW j).aestronglyMeasurable)
        (hV2 p j).aestronglyMeasurable, hVmean, mul_zero]
    have e4 : ∫ ω, B p ω * B p ω * V p ω j ^ 2 ∂P = μ₂ * ν ^ 2 := by
      have hd : Disjoint ({(p, .beta)} : Set (Fin T × Slot)) {(p, .value)} := by simp
      have hi : IndepFun (fun ω => B p ω * B p ω) (fun ω => V p ω j ^ 2) P :=
        indep hd ((measurable_beta (Set.mem_singleton _)).mul (measurable_beta (Set.mem_singleton _)))
          ((measurable_value (Set.mem_singleton _) j).pow_const 2)
      rw [hi.integral_fun_mul_eq_mul_integral hbb.aestronglyMeasurable ((hV2 p j).aestronglyMeasurable.pow 2),
        hVvar, hBsq']
    rw [← integral_finsetSum _ fun i _ => (hgood (p.val + 1) p.isLt i j).2.integrable_sq, integral_congr_ae hpt,
      integral_four i1 i2 i3 i4, e1, e2, e3, e4]
    ring
  rw [henergy _ p.isLt, henergy _ p.isLt.le, Finset.sum_congr rfl fun j _ => hcol j, Finset.sum_add_distrib,
    ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- **p26 Thm 4 with random gates, closed form** (same hypotheses as `erasure_step_energy`):
    `E‖S_s‖_F² = ρ^s ‖S0‖_F² + m μ₂ r² ν² Σ_{l<s} ρ^l`, `ρ = a² (1 − (2μ r² − μ₂ r⁴)/n)`. With `V = 0`, `A = 1`,
    `B = β` it is the propagation `E‖P_s S0‖_F² = (1 − θ(2−θ)/n)^s ‖S0‖_F²`, `θ = β r²`. -/
theorem erasure_state_energy [IsProbabilityMeasure P] (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p))
    (hB : ∀ p, Measurable (B p)) (hA : ∀ p, Measurable (A p)) (hind : iIndep (stepσ U V B A) P)
    (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1)
    (hiso : ∀ p a b, ∫ ω, U p ω a * U p ω b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hV2 : ∀ p j, MemLp (fun ω => V p ω j) 2 P) (hVmean : ∀ p j, ∫ ω, V p ω j ∂P = 0) (ν : ℝ)
    (hVvar : ∀ p j, ∫ ω, V p ω j ^ 2 ∂P = ν ^ 2)
    (hBtop : ∀ p, MemLp (B p) ⊤ P) (μ μ₂ : ℝ) (hBmean : ∀ p, ∫ ω, B p ω ∂P = μ)
    (hBsq : ∀ p, ∫ ω, B p ω ^ 2 ∂P = μ₂)
    (hAtop : ∀ p i, MemLp (fun ω => A p ω i) ⊤ P) (a : ℝ) (hAsq : ∀ p i, ∫ ω, A p ω i ^ 2 ∂P = a ^ 2)
    (r : ℝ) (S0 : Fin n → Fin m → ℝ) {s : ℕ} (hs : s ≤ T) :
    ∫ ω, ∑ i, ∑ j,
        deltaRuleState true (fun p => r • U p ω) (fun p => V p ω) (fun p => A p ω) (fun p => B p ω) S0 s i j ^ 2
          ∂P =
      (a ^ 2 * (1 - (2 * μ * r ^ 2 - μ₂ * r ^ 4) / n)) ^ s * ∑ i, ∑ j, S0 i j ^ 2
        + m * μ₂ * r ^ 2 * ν ^ 2 * ∑ l ∈ range s, (a ^ 2 * (1 - (2 * μ * r ^ 2 - μ₂ * r ^ 4) / n)) ^ l := by
  show ∫ ω, ∑ i, ∑ j, eraseState U V B A r S0 s ω i j ^ 2 ∂P = _
  induction s with
  | zero => simp [eraseState]
  | succ s ih =>
    have h := erasure_step_energy hU hV hB hA hind hunit hiso hV2 hVmean ν hVvar hBtop μ μ₂ hBmean hBsq hAtop a hAsq
      r S0 ⟨s, hs⟩
    simp only at h
    rw [h, ih (by omega), geom_sum_succ]
    ring

/-- **`DeltaRule.predict`'s state recursion, literally.** With key entry RMS `k` (`r² = n k²`) and the per-entry
    state variance `σ_s = E‖S_s‖_F² / (n m)`: `σ_{p+1} = a² ψ σ_p + μ₂ k² ν²` with predict's
    `ψ = 1 − 2 E[β] k² + E[β²] dk k⁴` (`dk = n`), i.e. `growth = E[α²] ψ`. -/
theorem erasure_predict_sigma [IsProbabilityMeasure P] (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p))
    (hB : ∀ p, Measurable (B p)) (hA : ∀ p, Measurable (A p)) (hind : iIndep (stepσ U V B A) P)
    (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1)
    (hiso : ∀ p a b, ∫ ω, U p ω a * U p ω b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hV2 : ∀ p j, MemLp (fun ω => V p ω j) 2 P) (hVmean : ∀ p j, ∫ ω, V p ω j ∂P = 0) (ν : ℝ)
    (hVvar : ∀ p j, ∫ ω, V p ω j ^ 2 ∂P = ν ^ 2)
    (hBtop : ∀ p, MemLp (B p) ⊤ P) (μ μ₂ : ℝ) (hBmean : ∀ p, ∫ ω, B p ω ∂P = μ)
    (hBsq : ∀ p, ∫ ω, B p ω ^ 2 ∂P = μ₂)
    (hAtop : ∀ p i, MemLp (fun ω => A p ω i) ⊤ P) (a : ℝ) (hAsq : ∀ p i, ∫ ω, A p ω i ^ 2 ∂P = a ^ 2)
    (k r : ℝ) (hr : r ^ 2 = n * k ^ 2) (hn : n ≠ 0) (hm : m ≠ 0) (S0 : Fin n → Fin m → ℝ) (p : Fin T) :
    (∫ ω, ∑ i, ∑ j, eraseState U V B A r S0 (p.val + 1) ω i j ^ 2 ∂P) / (n * m) =
      a ^ 2 * (1 - 2 * μ * k ^ 2 + μ₂ * n * k ^ 4) * ((∫ ω, ∑ i, ∑ j, eraseState U V B A r S0 p.val ω i j ^ 2 ∂P)
        / (n * m)) + μ₂ * k ^ 2 * ν ^ 2 := by
  rw [erasure_step_energy hU hV hB hA hind hunit hiso hV2 hVmean ν hVvar hBtop μ μ₂ hBmean hBsq hAtop a hAsq r S0 p,
    show r ^ 4 = (r ^ 2) ^ 2 by ring, hr]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hm
  field_simp
  ring

/-- **`DeltaRule.predict`'s carry, one step.** For a deterministic state, the executed erasing step's mean is
    `E S'_ij = (1 − μ r²/n) E[A_i] S_ij`: with `r² = n k²` this is predict's `E[α] φ`, `φ = 1 − E[β] k²`
    (`E B = (1 − E[β] r²/n) I` for the transition `B = I − β r² u uᵀ`). -/
theorem erase_step_mean [IsProbabilityMeasure P] (hU : ∀ p, Measurable (U p)) (hV : ∀ p, Measurable (V p))
    (hB : ∀ p, Measurable (B p)) (hA : ∀ p, Measurable (A p)) (hind : iIndep (stepσ U V B A) P)
    (hunit : ∀ p, ∀ᵐ ω ∂P, ∑ i, U p ω i ^ 2 = 1)
    (hiso : ∀ p a b, ∫ ω, U p ω a * U p ω b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hV2 : ∀ p j, MemLp (fun ω => V p ω j) 2 P) (hVmean : ∀ p j, ∫ ω, V p ω j ∂P = 0)
    (hBtop : ∀ p, MemLp (B p) ⊤ P) (μ : ℝ) (hBmean : ∀ p, ∫ ω, B p ω ∂P = μ)
    (hAtop : ∀ p i, MemLp (fun ω => A p ω i) ⊤ P) (r : ℝ) (S : Fin n → Fin m → ℝ) (p : Fin T) (i : Fin n)
    (j : Fin m) :
    ∫ ω, deltaRuleStep true (r • U p ω) (V p ω) (A p ω) (B p ω) S i j ∂P
      = (1 - μ * r ^ 2 / n) * (∫ ω, A p ω i ∂P) * S i j := by
  have indep : ∀ {S S' : Set (Fin T × Slot)}, Disjoint S S' → ∀ {f g : Ω → ℝ},
      Measurable[groupσ U V B A S] f → Measurable[groupσ U V B A S'] g → IndepFun f g P :=
    fun h _ _ hf hg => indepFun_of_disjoint hU hV hB hA hind h hf hg
  have hu := key_top hU hunit p
  have hpt : ∀ ω, deltaRuleStep true (r • U p ω) (V p ω) (A p ω) (B p ω) S i j
      = S i j * A p ω i - r ^ 2 * ∑ c, S c j * (B p ω * (U p ω i * U p ω c * A p ω c))
        + r * (U p ω i * B p ω * V p ω j) := fun ω => by
    have hs : ∑ c, S c j * (B p ω * (U p ω i * U p ω c * A p ω c))
        = B p ω * U p ω i * ∑ c, U p ω c * (A p ω c * S c j) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => by ring
    rw [erase_step_apply, hs]
    ring
  have hbuua : ∀ c, MemLp (fun ω => B p ω * (U p ω i * U p ω c * A p ω c)) ⊤ P := fun c =>
    memLp_top_mul (hBtop p) (memLp_top_mul (memLp_top_mul (hu i) (hu c)) (hAtop p c))
  have i2 : Integrable (fun ω => ∑ c, S c j * (B p ω * (U p ω i * U p ω c * A p ω c))) P :=
    integrable_finsetSum _ fun c _ => ((hbuua c).integrable le_top).const_mul _
  have hubv : Integrable (fun ω => U p ω i * B p ω * V p ω j) P :=
    ((hV2 p j).integrable one_le_two).mul_of_top_right (memLp_top_mul (hu i) (hBtop p))
  have e2 : ∀ c, ∫ ω, B p ω * (U p ω i * U p ω c * A p ω c) ∂P
      = μ * ((if i = c then 1 / (n : ℝ) else 0) * ∫ ω, A p ω c ∂P) := fun c => by
    have d1 : Disjoint ({(p, .beta)} : Set (Fin T × Slot)) {(p, .key), (p, .decay)} := by simp
    have d2 : Disjoint ({(p, .key)} : Set (Fin T × Slot)) {(p, .decay)} := by simp
    have h1 : IndepFun (B p) (fun ω => U p ω i * U p ω c * A p ω c) P :=
      indep d1 (measurable_beta (Set.mem_singleton _))
        (((measurable_key (by simp) i).mul (measurable_key (by simp) c)).mul (measurable_decay (by simp) c))
    have h2 : IndepFun (fun ω => U p ω i * U p ω c) (fun ω => A p ω c) P :=
      indep d2 ((measurable_key (Set.mem_singleton _) i).mul (measurable_key (Set.mem_singleton _) c))
        (measurable_decay (Set.mem_singleton _) c)
    rw [h1.integral_fun_mul_eq_mul_integral (hBtop p).aestronglyMeasurable
        (memLp_top_mul (memLp_top_mul (hu i) (hu c)) (hAtop p c)).aestronglyMeasurable, hBmean,
      h2.integral_fun_mul_eq_mul_integral (memLp_top_mul (hu i) (hu c)).aestronglyMeasurable
        (hAtop p c).aestronglyMeasurable, hiso]
  have e3 : ∫ ω, U p ω i * B p ω * V p ω j ∂P = 0 := by
    have d : Disjoint ({(p, .key), (p, .beta)} : Set (Fin T × Slot)) {(p, .value)} := by simp
    have h : IndepFun (fun ω => U p ω i * B p ω) (fun ω => V p ω j) P :=
      indep d ((measurable_key (by simp) i).mul (measurable_beta (by simp))) (measurable_value (Set.mem_singleton _) j)
    rw [h.integral_fun_mul_eq_mul_integral (memLp_top_mul (hu i) (hBtop p)).aestronglyMeasurable
      (hV2 p j).aestronglyMeasurable, hVmean, mul_zero]
  have j1 : Integrable (fun ω => S i j * A p ω i) P := ((hAtop p i).integrable le_top).const_mul _
  have j2 : Integrable (fun ω => r ^ 2 * ∑ c, S c j * (B p ω * (U p ω i * U p ω c * A p ω c))) P := i2.const_mul _
  have j12 : Integrable (fun ω => S i j * A p ω i - r ^ 2 * ∑ c, S c j * (B p ω * (U p ω i * U p ω c * A p ω c)))
    P := j1.sub j2
  simp_rw [hpt]
  rw [integral_add j12 (hubv.const_mul _), integral_sub j1 j2, integral_const_mul, integral_const_mul,
    integral_const_mul, e3, integral_finsetSum _ fun c _ => ((hbuua c).integrable le_top).const_mul _]
  simp only [integral_const_mul, e2, mul_ite, ite_mul, mul_zero, zero_mul, Finset.sum_ite_eq, Finset.mem_univ,
    ite_true]
  ring

end TensorEngine.DeltaMemory
