/- The rank-one erasure's averaged horizon (`defn.chain.factor`'s erasure horizon, `Core.Memory`'s `horizon key`): on
   the executed erasing scan without decay, with key directions isotropic (E[u uᵀ] = I / n) and fresh (their products
   independent of every earlier input, so of the state) and θ = β ‖k‖² in [lo, hi] ⊂ (0, 2), one value column's mean
   energy is a chain of ratio 1 − c / n, c = min(lo, 2 − hi), forced by the write energy W / c, and at least
   (1 − 2 / n) times the previous energy plus W / 2 (`erasure_step`): Θ(min(T, n)) writes for comparable write
   energies (`erasure_chain`). `erasure_holds` checks the ratio meets `Core.Memory.Holds (.horizon key)` (an averaged,
   energy-unit ratio: no norm chain of the state is claimed). The current value and strength may depend on the current
   key and the past. -/
import TensorEngine.Proofs.Core.Memory
import TensorEngine.Proofs.Recurrence.ErasureWitness

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DeltaMemory.Averaged

open TensorEngine.Ops TensorEngine.Chain

/-- Along the key, a carry of magnitude at most 1 − c plus a write: both sides of the one-step energy change. -/
private theorem along_key {b c : ℝ} (hc : 0 < c) (hb : |b| ≤ 1 - c) (x d : ℝ) :
    d ^ 2 / 2 - x ^ 2 ≤ (b * x + d) ^ 2 ∧ (b * x + d) ^ 2 ≤ (1 - c) * x ^ 2 + d ^ 2 / c := by
  have hc1 : c ≤ 1 := by linarith [abs_nonneg b]
  have hb2 : b ^ 2 ≤ 1 := by
    rw [← sq_abs]
    nlinarith [abs_nonneg b]
  constructor
  · nlinarith [sq_nonneg (b * x + 2 * d), mul_le_mul_of_nonneg_right hb2 (sq_nonneg x),
      sq_nonneg (2 * (b * x + d) - d)]
  · have hbx : |b * x| ≤ (1 - c) * |x| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right hb (abs_nonneg _)
    have h1 : (b * x + d) ^ 2 ≤ ((1 - c) * |x| + |d|) ^ 2 := by
      rw [← sq_abs (b * x + d)]
      exact pow_le_pow_left₀ (abs_nonneg _) ((abs_add_le _ _).trans (add_le_add hbx le_rfl)) _
    have h2 : ((1 - c) * |x| + |d|) ^ 2 ≤ (1 - c) * x ^ 2 + d ^ 2 / c := by
      rw [← sq_abs x, ← sq_abs d, ← sub_nonneg]
      have e : (1 - c) * |x| ^ 2 + |d| ^ 2 / c - ((1 - c) * |x| + |d|) ^ 2 =
          (1 - c) * (c * |x| - |d|) ^ 2 / c := by
        field_simp
        ring
      rw [e]
      have := sq_nonneg (c * |x| - |d|)
      positivity
    exact h1.trans h2

/-- A key's direction `x / ‖x‖` (0 for x = 0). -/
def dir {n : ℕ} (x : Fin n → ℝ) : Fin n → ℝ := fun a => x a / Real.sqrt (∑ l, x l ^ 2)

lemma abs_le_norm {n : ℕ} (x : Fin n → ℝ) (a : Fin n) : |x a| ≤ Real.sqrt (∑ l, x l ^ 2) :=
  Real.abs_le_sqrt (Finset.single_le_sum (fun l _ => sq_nonneg (x l)) (Finset.mem_univ a))

lemma abs_dir_le {n : ℕ} (x : Fin n → ℝ) (a : Fin n) : |dir x a| ≤ 1 := by
  unfold dir
  rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact div_le_one_of_le₀ (abs_le_norm x a) (Real.sqrt_nonneg _)

lemma dir_unit {n : ℕ} {x : Fin n → ℝ} (h : ∑ l, x l ^ 2 ≠ 0) : ∑ a, dir x a ^ 2 = 1 := by
  have hs : Real.sqrt (∑ l, x l ^ 2) ^ 2 = ∑ l, x l ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun l _ => sq_nonneg _)
  simp only [dir, div_pow, ← Finset.sum_div, hs]
  exact div_self h

lemma smul_dir {n : ℕ} (x : Fin n → ℝ) : x = Real.sqrt (∑ l, x l ^ 2) • dir x := by
  funext a
  simp only [Pi.smul_apply, smul_eq_mul, dir]
  by_cases h : Real.sqrt (∑ l, x l ^ 2) = 0
  · have hx : x a = 0 := abs_nonpos_iff.1 (h ▸ abs_le_norm x a)
    simp [h, hx]
  · field_simp

lemma measurable_dir {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω} {f : Ω → Fin n → ℝ}
    (hf : ∀ a, Measurable fun ω => f ω a) (a : Fin n) : Measurable fun ω => dir (f ω) a :=
  (hf a).div (Finset.measurable_sum _ fun l _ => (hf l).pow_const 2).sqrt

/-- One erasing step without decay on a column: with `R = ‖k‖`, `θ = β R²`, `x = (k / R)ᵀ S[:, j]`, the column energy
    is `‖S[:, j]‖² − x² + ((1 − θ) x + β R v_j)²`, for every key (k = 0 included). -/
theorem step_energy {n m : ℕ} (k : Fin n → ℝ) (v : Fin m → ℝ) (β : ℝ) (S : Fin n → Fin m → ℝ) (j : Fin m) :
    ∑ i, (deltaRuleStep true k v (fun _ => 1) β S i j) ^ 2 =
      ∑ i, S i j ^ 2 - (∑ a, dir k a * S a j) ^ 2 +
        ((1 - β * ∑ l, k l ^ 2) * ∑ a, dir k a * S a j + β * Real.sqrt (∑ l, k l ^ 2) * v j) ^ 2 := by
  set R := Real.sqrt (∑ l, k l ^ 2)
  have hR : R ^ 2 = ∑ l, k l ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun l _ => sq_nonneg _)
  by_cases h0 : ∑ l, k l ^ 2 = 0
  · have hk : ∀ a, k a = 0 := fun a => abs_nonpos_iff.1 (by
      simpa [R, h0] using abs_le_norm k a)
    have hR0 : R = 0 := by simp [R, h0]
    simp [deltaRuleStep_apply, hk, hR0, dir]
  · have h := erase_step_col_sq R β (dir k) (dir_unit h0) v (fun _ => 1) S j
    rw [← smul_dir k] at h
    simp only [one_mul] at h
    rw [h, ← hR]
    ring

variable {T n m : ℕ} {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω}

/-- No decay. -/
abbrev one (T n : ℕ) (Ω : Type*) : Fin T → Ω → Fin n → ℝ := fun _ _ _ => 1

variable (k : Fin T → Ω → Fin n → ℝ) (v : Fin T → Ω → Fin m → ℝ) (β : Fin T → Ω → ℝ)

/-- Column `j` of the executed erasing scan's state without decay, after `s` positions from zero. -/
def col (j : Fin m) (s : ℕ) (ω : Ω) (i : Fin n) : ℝ :=
  deltaRuleState true (fun p => k p ω) (fun p => v p ω) (fun _ _ => 1) (fun p => β p ω) (fun _ _ => 0) s i j

/-- Its mean energy. -/
def energy (P : Measure Ω) (j : Fin m) (s : ℕ) : ℝ := ∫ ω, ∑ i, col k v β j s ω i ^ 2 ∂P

/-- The mean energy of position `p`'s write `β_p k_p v_p[j]`. -/
def writeSq (P : Measure Ω) (j : Fin m) (p : Fin T) : ℝ := ∫ ω, ∑ i, (β p ω * k p ω i * v p ω j) ^ 2 ∂P

/-- Fresh key directions: each position's direction products are independent of every function of the earlier
    positions' keys, values and strengths. -/
def Fresh (P : Measure Ω) : Prop :=
  ∀ (p : Fin T) (a b : Fin n) (f : Ω → ℝ), Measurable[groupσ k v β (one T n Ω) (past T p.val)] f →
    IndepFun f (fun ω => dir (k p ω) a * dir (k p ω) b) P

variable {k v β}

omit mΩ in
lemma col_succ (j : Fin m) (p : Fin T) (ω : Ω) (i : Fin n) :
    col k v β j (p.val + 1) ω i = col k v β j p.val ω i -
      ∑ l, β p ω * k p ω i * k p ω l * col k v β j p.val ω l + β p ω * k p ω i * v p ω j := by
  simp only [col, deltaRuleState_succ_fin, deltaRuleStep_apply, ↓reduceIte, one_mul, Finset.mul_sum]
  congr 2
  exact Finset.sum_congr rfl fun l _ => by ring

lemma theta_bound {lo hi : ℝ} (hlo : 0 < lo) {x : Fin n → ℝ} {b : ℝ} (h : lo ≤ b * ∑ l, x l ^ 2 ∧ b * ∑ l, x l ^ 2 ≤ hi)
    (i l : Fin n) : |b * x i * x l| ≤ hi := by
  have hs : 0 ≤ ∑ l, x l ^ 2 := Finset.sum_nonneg fun l _ => sq_nonneg _
  have hb : 0 ≤ b := by
    by_contra hb
    nlinarith [mul_nonpos_of_nonpos_of_nonneg (le_of_lt (not_le.1 hb)) hs]
  have hxx : |x i * x l| ≤ ∑ l, x l ^ 2 := by
    rw [abs_mul, ← Real.mul_self_sqrt hs]
    exact mul_le_mul (abs_le_norm x i) (abs_le_norm x l) (abs_nonneg _) (Real.sqrt_nonneg _)
  rw [mul_assoc, abs_mul, abs_of_nonneg hb]
  exact (mul_le_mul_of_nonneg_left hxx hb).trans h.2

/-- The state's entries are functions of the earlier inputs, and square-integrable. -/
lemma col_good (hk : ∀ p a, Measurable fun ω => k p ω a) (hβ : ∀ p, Measurable (β p)) {lo hi : ℝ} (hlo : 0 < lo)
    (hband : ∀ p, ∀ᵐ ω ∂P, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi)
    (hw : ∀ p i, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 P) :
    ∀ s ≤ T, ∀ i, Measurable[groupσ k v β (one T n Ω) (past T s)] (fun ω => col k v β j s ω i) ∧
      MemLp (fun ω => col k v β j s ω i) 2 P := by
  intro s
  induction s with
  | zero => intro _ i; simp [col, measurable_const]
  | succ s ih =>
    intro hs i
    have ih := ih (by omega)
    set p : Fin T := ⟨s, hs⟩
    have e := fun ω i => col_succ (k := k) (v := v) (β := β) j p ω i
    simp only [p] at e
    simp only [e]
    have mem : ∀ q, (p, q) ∈ past T (s + 1) := fun q => by simp [past, p]
    have hZ : ∀ l, Measurable[groupσ k v β (one T n Ω) (past T (s + 1))] (fun ω => col k v β j s ω l) :=
      fun l => (ih l).1.mono (groupσ_mono (past_mono (Nat.le_succ s))) le_rfl
    refine ⟨?_, ?_⟩
    · exact ((hZ i).sub (Finset.measurable_sum _ fun l _ =>
        (((measurable_beta (mem _)).mul (measurable_key (mem _) i)).mul (measurable_key (mem _) l)).mul (hZ l))).add
        (((measurable_beta (mem _)).mul (measurable_key (mem _) i)).mul (measurable_value (mem _) j))
    · have htop : ∀ l, MemLp (fun ω => β p ω * k p ω i * k p ω l) ⊤ P := fun l =>
        memLp_top_of_bound (((hβ p).mul (hk p i)).mul (hk p l)).aestronglyMeasurable hi
          ((hband p).mono fun ω h => by rw [Real.norm_eq_abs]; exact theta_bound hlo h i l)
      exact ((ih i).2.sub (memLp_finsetSum _ fun l _ => (htop l).fun_mul (ih l).2)).add (hw p i)

/-- **One step, both sides.** With isotropic fresh key directions and `θ = β ‖k‖² ∈ [lo, hi]`, `|1 − θ| ≤ 1 − c`:
    `(1 − 2/n) E_p + W_p / 2 ≤ E_{p+1} ≤ (1 − c/n) E_p + W_p / c`; the current value and strength are unrestricted. -/
theorem erasure_step (hk : ∀ p a, Measurable fun ω => k p ω a) (hβ : ∀ p, Measurable (β p))
    (hiso : ∀ p a b, ∫ ω, dir (k p ω) a * dir (k p ω) b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hfresh : Fresh k v β P) {lo hi c : ℝ} (hlo : 0 < lo) (hc : 0 < c)
    (hband : ∀ p, ∀ᵐ ω ∂P, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi)
    (hgap : ∀ p, ∀ᵐ ω ∂P, |1 - β p ω * ∑ l, k p ω l ^ 2| ≤ 1 - c)
    (j : Fin m) (hw : ∀ p i, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 P) (p : Fin T) :
    (1 - 2 / (n : ℝ)) * energy k v β P j p.val + writeSq k v β P j p / 2 ≤ energy k v β P j (p.val + 1) ∧
    energy k v β P j (p.val + 1) ≤ (1 - c / n) * energy k v β P j p.val + writeSq k v β P j p / c := by
  have good := col_good hk hβ hlo hband hw
  let Z := fun i ω => col k v β j p.val ω i
  let f := fun s ω => ∑ i, col k v β j s ω i ^ 2
  let x := fun ω => ∑ a, dir (k p ω) a * Z a ω
  let w := fun ω => ∑ i, (β p ω * k p ω i * v p ω j) ^ 2
  have iz : ∀ i, MemLp (Z i) 2 P := fun i => (good p.val p.isLt.le i).2
  have hu : ∀ a, Measurable fun ω => dir (k p ω) a := measurable_dir (hk p)
  have ix : MemLp x 2 P := memLp_finsetSum _ fun a _ =>
    (memLp_top_of_bound (hu a).aestronglyMeasurable 1 (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs]; exact abs_dir_le _ a)).fun_mul (iz a)
  have iw : Integrable w P := integrable_finsetSum _ fun i _ => (hw p i).integrable_sq
  have iF : ∀ s, s ≤ T → Integrable (f s) P := fun s hs =>
    integrable_finsetSum _ fun i _ => (good s hs i).2.integrable_sq
  have ex : ∫ ω, x ω ^ 2 ∂P = 1 / (n : ℝ) * ∫ ω, f p.val ω ∂P := by
    have h := iso_quad (Z := Z) (u := fun a ω => dir (k p ω) a)
      (fun a b => hfresh p a b _ ((good p.val p.isLt.le a).1.mul (good p.val p.isLt.le b).1))
      iz (fun a => (hu a).aestronglyMeasurable) (fun a => ae_of_all _ fun ω => abs_dir_le _ a) (hiso p)
    rw [← integral_finsetSum _ fun i _ => (iz i).integrable_sq] at h
    exact h
  have pt : ∀ᵐ ω ∂P, f p.val ω - 2 * x ω ^ 2 + w ω / 2 ≤ f (p.val + 1) ω ∧
      f (p.val + 1) ω ≤ f p.val ω - c * x ω ^ 2 + w ω / c := by
    filter_upwards [hgap p] with ω hb
    have hd : w ω = (β p ω * Real.sqrt (∑ l, k p ω l ^ 2) * v p ω j) ^ 2 := by
      have hs : Real.sqrt (∑ l, k p ω l ^ 2) ^ 2 = ∑ l, k p ω l ^ 2 :=
        Real.sq_sqrt (Finset.sum_nonneg fun l _ => sq_nonneg _)
      simp only [w, mul_pow, ← Finset.sum_mul, ← Finset.mul_sum, hs]
    have e : f (p.val + 1) ω = f p.val ω - x ω ^ 2 + ((1 - β p ω * ∑ l, k p ω l ^ 2) * x ω +
        β p ω * Real.sqrt (∑ l, k p ω l ^ 2) * v p ω j) ^ 2 := by
      simp only [f, x, Z, col, deltaRuleState_succ_fin]
      exact step_energy _ _ _ _ j
    obtain ⟨hl, hh⟩ := along_key hc hb (x ω) (β p ω * Real.sqrt (∑ l, k p ω l ^ 2) * v p ω j)
    rw [e, hd]
    exact ⟨by linarith only [hl], by linarith only [hh]⟩
  have i₀ := iF p.val p.isLt.le
  have i₁ := iF (p.val + 1) p.isLt
  have lin : ∀ a : ℝ, Integrable (fun ω => a * x ω ^ 2) P → ∀ b : ℝ,
      ∫ ω, f p.val ω - a * x ω ^ 2 + w ω / b ∂P = ∫ ω, f p.val ω ∂P - a * ∫ ω, x ω ^ 2 ∂P + (∫ ω, w ω ∂P) / b :=
    fun a ha b => by
      rw [integral_add (f := fun ω => f p.val ω - a * x ω ^ 2) (i₀.sub ha) (iw.div_const b),
        integral_sub (f := f p.val) (g := fun ω => a * x ω ^ 2) i₀ ha, integral_const_mul, integral_div]
  have lo' : ∫ ω, f p.val ω - 2 * x ω ^ 2 + w ω / 2 ∂P ≤ ∫ ω, f (p.val + 1) ω ∂P :=
    integral_mono_ae ((i₀.sub (ix.integrable_sq.const_mul 2)).add (iw.div_const 2)) i₁ (pt.mono fun _ h => h.1)
  have hi' : ∫ ω, f (p.val + 1) ω ∂P ≤ ∫ ω, f p.val ω - c * x ω ^ 2 + w ω / c ∂P :=
    integral_mono_ae i₁ ((i₀.sub (ix.integrable_sq.const_mul c)).add (iw.div_const c)) (pt.mono fun _ h => h.2)
  rw [lin 2 (ix.integrable_sq.const_mul 2), ex] at lo'
  rw [lin c (ix.integrable_sq.const_mul c), ex] at hi'
  refine ⟨le_trans (le_of_eq ?_) lo', hi'.trans (le_of_eq ?_)⟩
  · simp only [energy, writeSq, f, w]
    ring
  · simp only [energy, writeSq, f, w]
    ring

private theorem ratio {c : ℝ} (hn : 0 < n) (hc : 0 < c) (hc1 : c ≤ 1) :
    0 ≤ 1 - c / (n : ℝ) ∧ 1 - c / (n : ℝ) < 1 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  exact ⟨sub_nonneg.mpr ((div_le_one hn0).mpr (hc1.trans hn')), sub_lt_self _ (div_pos hc hn0)⟩

/-- The averaged chain's response: at most `A` times min(count, n / c) (marginal and contractive regimes). -/
theorem response_cap {c A : ℝ} (hn : 0 < n) (hc : 0 < c) (hc1 : c ≤ 1) (hA : 0 ≤ A) (s : ℕ) :
    response (fun _ => 1 - c / (n : ℝ)) (fun _ => A) s ≤ min (A * ((s : ℝ) + 1)) (A * ((n : ℝ) / c)) := by
  obtain ⟨h0, h1⟩ := ratio hn hc hc1
  apply le_min
  · have h := marginal (ρ := fun _ => 1 - c / (n : ℝ)) (a := fun _ => A) (T := s) (fun _ => ⟨h0, h1.le⟩)
      (fun _ => hA)
    simpa [mul_comm] using h
  · have h := contractive (ρ := fun _ => 1 - c / (n : ℝ)) (a := fun _ => A) (T := s) (A := A)
      (fun _ => ⟨h0, le_rfl⟩) h1 (fun _ => ⟨hA, le_rfl⟩)
    rw [sub_sub_cancel] at h
    exact h.trans_eq (by rw [div_div_eq_mul_div, mul_div_assoc])

open TensorEngine.Rules in
/-- The engine's erasure factor `horizon key` holds (`Core.Memory.Holds`) for the averaged ratio 1 − c / n wherever
    n ≤ K λ^key, with constant K / c. -/
theorem erasure_holds {c K lam : ℝ} {A : Finset String} {rates : String → ℝ} {key : Exp}
    (hn : 0 < n) (hc : 0 < c) (hc1 : c ≤ 1) (hK : 0 < K) (hsize : (n : ℝ) ≤ K * lam ^ Exp.val A rates key) :
    0 < K / c ∧ Core.Memory.Holds A rates lam (K / c) (fun _ => 1 - c / (n : ℝ)) (.horizon key) := by
  obtain ⟨h0, h1⟩ := ratio hn hc hc1
  refine ⟨div_pos hK hc, fun _ => ⟨h0, h1.le⟩, fun s => ?_⟩
  have h := (response_cap hn hc hc1 zero_le_one s).trans (min_le_right _ _)
  rw [one_mul] at h
  exact h.trans ((div_le_div_of_nonneg_right hsize hc.le).trans_eq (by ring))

open TensorEngine.Rules in
/-- `Core.Memory.memory_sound` on the erasure factor alone: the averaged chain's response is at most the forcing
    bound times the decided scale. -/
theorem erasure_memory_sound {c K lam C D : ℝ} {A : Finset String} {rates : String → ℝ} {key count : Exp}
    {s : Core.Scale} {S : ℕ} (hd : Core.Memory.memory count [.horizon key] = .ok s)
    (hn : 0 < n) (hc : 0 < c) (hc1 : c ≤ 1) (hK : 0 < K) (hsize : (n : ℝ) ≤ K * lam ^ Exp.val A rates key)
    (hlam : 1 ≤ lam) (hC : 0 ≤ C) (hD : 0 ≤ D) (hS : (S : ℝ) + 1 ≤ C * lam ^ Exp.val A rates count) :
    response (fun _ => 1 - c / (n : ℝ)) (fun _ => D) S ≤
      D * (C + (K / c + 1 / (K / c))) * lam ^ Core.Scale.sval A rates s := by
  let xs : List ((ℕ → ℝ) × ℝ × Core.Memory.Factor) := [(fun _ => 1 - c / (n : ℝ), K / c, .horizon key)]
  have hxs : ∀ x ∈ xs, 0 < x.2.1 ∧ Core.Memory.Holds A rates lam x.2.1 x.1 x.2.2 := by
    intro x hx
    simp only [xs, List.mem_singleton] at hx
    subst x
    exact erasure_holds hn hc hc1 hK hsize
  have h := Core.Memory.memory_sound (A := A) (r := rates) (xs := xs) (count := count) (s := s)
    (ρ := fun _ => 1 - c / (n : ℝ)) (a := fun _ => D) (B := D) (T := S) (C := C) hd hlam hxs
    (fun _ => ⟨(ratio hn hc hc1).1, by simp [xs]⟩) (fun _ => ⟨hD, le_rfl⟩) hC hS
  simpa [xs] using h

private theorem ramp {e : ℕ → ℝ} {L : ℝ} (hn : 2 ≤ n) (hL : 0 ≤ L) (h0 : e 0 = 0)
    (hs : ∀ s, s < T → (1 - 2 / (n : ℝ)) * e s + L / 2 ≤ e (s + 1)) :
    ∀ s, s ≤ T → L / 6 * min (s : ℝ) (n : ℝ) ≤ e s := by
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hr : 0 ≤ 1 - 2 / (n : ℝ) := sub_nonneg.mpr ((div_le_one hn0).mpr hn')
  intro s
  induction s with
  | zero =>
    intro _
    simp [h0]
  | succ s ih =>
    intro h
    set M := min (s : ℝ) (n : ℝ) with hM'
    have hm : min ((s : ℝ) + 1) (n : ℝ) ≤ M + 1 := by
      rcases le_total (s : ℝ) (n : ℝ) with hsn | hns
      · rw [hM', min_eq_left hsn]
        exact min_le_left _ _
      · rw [hM', min_eq_right hns]
        exact (min_le_right _ _).trans (by linarith)
    have hM : 2 / (n : ℝ) * M ≤ 2 := by
      rw [div_mul_eq_mul_div, div_le_iff₀ hn0]
      exact mul_le_mul_of_nonneg_left (min_le_right _ _) (by norm_num)
    have hb : min ((s : ℝ) + 1) (n : ℝ) ≤ (1 - 2 / (n : ℝ)) * M + 3 := by
      nlinarith only [hm, hM]
    rw [Nat.cast_succ]
    calc
      _ ≤ L / 6 * ((1 - 2 / (n : ℝ)) * M + 3) := mul_le_mul_of_nonneg_left hb (by positivity)
      _ = (1 - 2 / (n : ℝ)) * (L / 6 * M) + L / 2 := by ring
      _ ≤ (1 - 2 / (n : ℝ)) * e s + L / 2 := add_le_add (mul_le_mul_of_nonneg_left (ih (by omega)) hr) le_rfl
      _ ≤ e (s + 1) := hs s h

private lemma band_c {lo hi : ℝ} (hlo : 0 < lo) (hle : lo ≤ hi) (hhi : hi < 2) :
    0 < min lo (2 - hi) ∧ min lo (2 - hi) ≤ 1 := by
  have := min_le_left lo (2 - hi)
  have := min_le_right lo (2 - hi)
  exact ⟨lt_min hlo (by linarith), by linarith⟩

/-- `erasure_step` with `θ ∈ [lo, hi] ⊂ (0, 2)`, `c = min(lo, 2 − hi)` and write energies in `[L, H]`. -/
theorem erasure_chain_step (hk : ∀ p a, Measurable fun ω => k p ω a) (hβ : ∀ p, Measurable (β p))
    (hiso : ∀ p a b, ∫ ω, dir (k p ω) a * dir (k p ω) b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hfresh : Fresh k v β P) {lo hi L H : ℝ} (hlo : 0 < lo) (hle : lo ≤ hi) (hhi : hi < 2)
    (hband : ∀ p, ∀ᵐ ω ∂P, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi)
    (j : Fin m) (hw : ∀ p i, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 P)
    (hW : ∀ p, L ≤ writeSq k v β P j p ∧ writeSq k v β P j p ≤ H) (p : Fin T) :
    (1 - 2 / (n : ℝ)) * energy k v β P j p.val + L / 2 ≤ energy k v β P j (p.val + 1) ∧
    energy k v β P j (p.val + 1) ≤
      (1 - min lo (2 - hi) / n) * energy k v β P j p.val + H / min lo (2 - hi) := by
  obtain ⟨hc, -⟩ := band_c hlo hle hhi
  have hgap : ∀ p, ∀ᵐ ω ∂P, |1 - β p ω * ∑ l, k p ω l ^ 2| ≤ 1 - min lo (2 - hi) := fun p => by
    filter_upwards [hband p] with ω h
    exact abs_le.mpr ⟨by linarith [h.2, min_le_right lo (2 - hi)], by linarith [h.1, min_le_left lo (2 - hi)]⟩
  obtain ⟨hl, hu⟩ := erasure_step hk hβ hiso hfresh hlo hc hband hgap j hw p
  exact ⟨(add_le_add le_rfl (div_le_div_of_nonneg_right (hW p).1 (by norm_num))).trans hl,
    hu.trans (add_le_add le_rfl (div_le_div_of_nonneg_right (hW p).2 hc.le))⟩

/-- **The averaged erasure chain.** Under `erasure_chain_step`'s hypotheses, after `p + 1` writes the column energy
    is at most the chain response of ratio `1 − c/n` and forcing `H / c`, itself at most `(H/c) min(p + 1, n / c)`,
    and at least `(L/6) min(p + 1, n)` for n ≥ 2: memory Θ(min(T, n)) for `H / L` fixed. -/
theorem erasure_chain (hn : 0 < n) (hk : ∀ p a, Measurable fun ω => k p ω a) (hβ : ∀ p, Measurable (β p))
    (hiso : ∀ p a b, ∫ ω, dir (k p ω) a * dir (k p ω) b ∂P = if a = b then 1 / (n : ℝ) else 0)
    (hfresh : Fresh k v β P) {lo hi L H : ℝ} (hlo : 0 < lo) (hle : lo ≤ hi) (hhi : hi < 2)
    (hband : ∀ p, ∀ᵐ ω ∂P, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi)
    (j : Fin m) (hw : ∀ p i, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 P) (hL : 0 ≤ L)
    (hW : ∀ p, L ≤ writeSq k v β P j p ∧ writeSq k v β P j p ≤ H) (p : Fin T) :
    (2 ≤ n → L / 6 * min ((p.val : ℝ) + 1) (n : ℝ) ≤ energy k v β P j (p.val + 1)) ∧
    energy k v β P j (p.val + 1) ≤
      response (fun _ => 1 - min lo (2 - hi) / (n : ℝ)) (fun _ => H / min lo (2 - hi)) p.val ∧
    response (fun _ => 1 - min lo (2 - hi) / (n : ℝ)) (fun _ => H / min lo (2 - hi)) p.val ≤
      min (H / min lo (2 - hi) * ((p.val : ℝ) + 1)) (H / min lo (2 - hi) * ((n : ℝ) / min lo (2 - hi))) := by
  obtain ⟨hc, hc1⟩ := band_c hlo hle hhi
  set c := min lo (2 - hi)
  set e := energy k v β P j
  have h0 : e 0 = 0 := by simp [e, energy, col]
  have hH := hL.trans ((hW p).1.trans (hW p).2)
  have step : ∀ s, s < T → (1 - 2 / (n : ℝ)) * e s + L / 2 ≤ e (s + 1) ∧ e (s + 1) ≤ (1 - c / n) * e s + H / c :=
    fun s hs => erasure_chain_step hk hβ hiso hfresh hlo hle hhi hband j hw hW ⟨s, hs⟩
  refine ⟨fun hn2 => ?_, ?_, response_cap hn hc hc1 (div_nonneg hH hc.le) p.val⟩
  · have h := ramp hn2 hL h0 (T := T) (fun s hs => (step s hs).1) (p.val + 1) p.isLt
    simpa only [Nat.cast_add, Nat.cast_one] using h
  · have hr := (ratio hn hc hc1).1
    have upper : ∀ s, (hs : s < T) → e (s + 1) ≤ response (fun _ => 1 - c / (n : ℝ)) (fun _ => H / c) s := by
      intro s
      induction s with
      | zero =>
        intro hs
        rw [response_zero]
        simpa only [h0, mul_zero, zero_add] using (step 0 hs).2
      | succ s ih =>
        intro hs
        rw [response_succ]
        exact (step _ hs).2.trans (add_le_add (mul_le_mul_of_nonneg_left (ih (by omega)) hr) le_rfl)
    exact upper p.val p.isLt

omit mΩ in
/-- The state's column energy is the executed scan's read energy over one-hot queries. -/
lemma scan_energy (j : Fin m) (t : Fin T) (ω : Ω) :
    ∑ i, (deltaRuleScan true (fun _ l => if l = i then 1 else 0) (fun s => k s ω) (fun s => v s ω)
      (fun _ _ => 1) (fun s => β s ω) t j) ^ 2 = ∑ i, col k v β j (t.val + 1) ω i ^ 2 := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [deltaRuleScan_eq_state]
  simp [col]

omit mΩ in
/-- Freshness against the vector of the earlier positions' inputs gives `Fresh`. -/
lemma fresh_of_past {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    (h : ∀ (p : Fin T) (a b : Fin n), IndepFun (fun ω (s : Fin T) => if s < p then (k s ω, v s ω, β s ω) else 0)
      (fun ω => dir (k p ω) a * dir (k p ω) b) P) : Fresh k v β P := by
  intro p a b f hf
  set X := fun ω (s : Fin T) => if s < p then (k s ω, v s ω, β s ω) else 0
  have hle : groupσ k v β (one T n Ω) (past T p.val) ≤ MeasurableSpace.comap X inferInstance := by
    refine iSup₂_le fun q hq => ?_
    have hs : q.1 < p := hq
    have proj : ∀ {Y : Type} [MeasurableSpace Y] (g : (Fin n → ℝ) × (Fin m → ℝ) × ℝ → Y), Measurable g →
        MeasurableSpace.comap (fun ω => g (k q.1 ω, v q.1 ω, β q.1 ω)) inferInstance ≤
          MeasurableSpace.comap X inferInstance := fun g hg => by
      have e : (fun ω => g (k q.1 ω, v q.1 ω, β q.1 ω)) = (fun x => g (x q.1)) ∘ X := by
        funext ω
        simp [X, hs]
      rw [e, ← MeasurableSpace.comap_comp]
      exact MeasurableSpace.comap_mono (hg.comp (measurable_pi_apply q.1)).comap_le
    rcases q with ⟨q, _ | _ | _ | _⟩
    · exact proj Prod.fst measurable_fst
    · exact proj (fun x => x.2.1) measurable_snd.fst
    · exact proj (fun x => x.2.2) measurable_snd.snd
    · exact (measurable_const : Measurable[MeasurableSpace.comap X inferInstance] (one T n Ω q)).comap_le
  have h' := h p a b
  rw [IndepFun_iff_Indep] at h' ⊢
  exact indep_of_indep_of_le_left h' ((hf.mono hle le_rfl).comap_le)

/-- **The averaged erasure horizon on the executed scan** (the claim `delta_rule_erasure_horizon`): `E j s` the read
    energy of column `j` over one-hot queries after `s` writes, i.e. state column `j`'s energy. -/
theorem erasure_horizon_scan {Ω : Type*} [MeasureSpace Ω] (k : Fin T → Ω → Fin n → ℝ) (v : Fin T → Ω → Fin m → ℝ)
    (β : Fin T → Ω → ℝ) (lo hi L H : ℝ) (E : Fin m → ℕ → ℝ) (hn : 0 < n) (hk : ∀ p a, Measurable fun ω => k p ω a)
    (hβ : ∀ p, Measurable (β p)) (hw : ∀ p i j, MemLp (fun ω => β p ω * k p ω i * v p ω j) 2 volume)
    (hiso : ∀ p a b, ∫ ω, k p ω a / Real.sqrt (∑ l, k p ω l ^ 2) * (k p ω b / Real.sqrt (∑ l, k p ω l ^ 2)) =
      if a = b then 1 / (n : ℝ) else 0)
    (hfresh : ∀ (p : Fin T) (a b : Fin n), IndepFun (fun ω (s : Fin T) => if s < p then (k s ω, v s ω, β s ω) else 0)
      (fun ω => k p ω a / Real.sqrt (∑ l, k p ω l ^ 2) * (k p ω b / Real.sqrt (∑ l, k p ω l ^ 2))) volume)
    (hlo : 0 < lo) (hle : lo ≤ hi) (hhi : hi < 2)
    (hband : ∀ p, ∀ᵐ ω, lo ≤ β p ω * ∑ l, k p ω l ^ 2 ∧ β p ω * ∑ l, k p ω l ^ 2 ≤ hi) (hL : 0 ≤ L)
    (hW : ∀ p j, L ≤ ∫ ω, ∑ i, (β p ω * k p ω i * v p ω j) ^ 2 ∧ ∫ ω, ∑ i, (β p ω * k p ω i * v p ω j) ^ 2 ≤ H)
    (hE0 : ∀ j, E j 0 = 0)
    (hE : ∀ (t : Fin T) j, E j (t.val + 1) = ∫ ω, ∑ i, (deltaRuleScan true (fun _ l => if l = i then 1 else 0)
      (fun s => k s ω) (fun s => v s ω) (fun _ _ => 1) (fun s => β s ω) t j) ^ 2) (j : Fin m) (t : Fin T) :
    ((1 - 2 / (n : ℝ)) * E j t.val + L / 2 ≤ E j (t.val + 1) ∧
      E j (t.val + 1) ≤ (1 - min lo (2 - hi) / n) * E j t.val + H / min lo (2 - hi)) ∧
    E j (t.val + 1) ≤ H / min lo (2 - hi) * min ((t.val : ℝ) + 1) (n / min lo (2 - hi)) ∧
    ∀ (_ : 2 ≤ n), L / 6 * min ((t.val : ℝ) + 1) n ≤ E j (t.val + 1) := by
  have hsucc : ∀ t : Fin T, E j (t.val + 1) = energy k v β volume j (t.val + 1) := fun t => by
    rw [hE, energy]
    exact integral_congr_ae (ae_of_all _ fun ω => scan_energy j t ω)
  have hcur : E j t.val = energy k v β volume j t.val := by
    rcases ht : t.val with _ | s
    · rw [hE0]
      simp [energy, col]
    · have h := hsucc ⟨s, by omega⟩
      simpa using h
  have hf := fresh_of_past (k := k) (v := v) (β := β) hfresh
  have ch := erasure_chain hn hk hβ hiso hf hlo hle hhi hband j (hw · · j) hL (hW · j) t
  refine ⟨?_, ?_, fun hn2 => ?_⟩
  · rw [hcur, hsucc]
    exact erasure_chain_step hk hβ hiso hf hlo hle hhi hband j (hw · · j) (hW · j) t
  · rw [hsucc, mul_min_of_nonneg _ _ (div_nonneg (hL.trans ((hW t j).1.trans (hW t j).2))
      (band_c hlo hle hhi).1.le)]
    exact ch.2.1.trans ch.2.2
  · rw [hsucc]
    exact ch.1 hn2

/-- Witness: two positions, two key and value channels; independent fair coins pick each key from {e₀, e₁}, each
    value from ±(1, 1) and each strength from {1, 1/2} (θ ∈ [1/2, 1], c = 1/2, W = 5/8): the chain's bounds hold. -/
theorem erasure_chain_witness (p : Fin 2) (j : Fin 2) :
    5 / 8 / 6 * min ((p.val : ℝ) + 1) 2 ≤ energy coinU coinV coinB (coins 2) j (p.val + 1) ∧
    energy coinU coinV coinB (coins 2) j (p.val + 1) ≤ response (fun _ => 3 / 4) (fun _ => 5 / 4) p.val := by
  have hunit : ∀ b : Bool, dir (coinKey b) = coinKey b := fun b => by
    funext a
    cases b <;> fin_cases a <;> simp [dir, coinKey, Fin.sum_univ_two]
  have hind : iIndep (stepσ coinU coinV coinB (one 2 2 (Coins 2))) (coins 2) := by
    refine iIndep_of_iIndep_of_le (coins_iIndep 2) fun i => ?_
    rcases i with ⟨s, _ | _ | _ | _⟩
    · exact le_rfl
    · exact le_rfl
    · exact le_rfl
    · exact (show Measurable[stepσ coinU coinV coinB coinA (s, .decay)] (one 2 2 (Coins 2) s) from
        measurable_const).comap_le
  have hk : ∀ p a, Measurable fun ω => coinU p ω a := fun p a =>
    (measurable_pi_apply a).comp (coins_measurable .key coinKey p)
  have hf : Fresh coinU coinV coinB (coins 2) := by
    intro s a b f hf
    have hg : Measurable[groupσ coinU coinV coinB (one 2 2 (Coins 2)) {(s, .key)}]
        (fun ω => dir (coinU s ω) a * dir (coinU s ω) b) :=
      (measurable_dir (fun l => measurable_key (by simp) l) a).mul (measurable_dir (fun l => measurable_key (by simp) l) b)
    exact indepFun_of_disjoint (coins_measurable .key coinKey) (coins_measurable .value coinVal)
      (coins_measurable .beta coinGate) (fun _ => measurable_const) hind
      (Set.disjoint_singleton_right.2 (by simp [past])) hf hg
  have hw : ∀ p i, MemLp (fun ω => coinB p ω * coinU p ω i * coinV p ω j) 2 (coins 2) := fun p i =>
    MemLp.of_bound ((((coins_measurable .beta coinGate p).mul (hk p i)).mul
      ((measurable_pi_apply j).comp (coins_measurable .value coinVal p)))).aestronglyMeasurable 1
      (ae_of_all _ fun ω => by
        cases h1 : ω (p, .beta) <;> cases h2 : ω (p, .key) <;> cases h3 : ω (p, .value) <;>
          fin_cases i <;> norm_num [coinGate, coinKey, coinVal, h1, h2, h3])
  have hW : ∀ p, writeSq coinU coinV coinB (coins 2) j p = 5 / 8 := fun p => by
    refine (integral_congr_ae (ae_of_all _ fun ω => ?_)).trans (coinGate_sq .beta p)
    cases h1 : ω (p, .beta) <;> cases h2 : ω (p, .key) <;> cases h3 : ω (p, .value) <;>
      simp [coinGate, coinKey, coinVal, Fin.sum_univ_two, h1, h2, h3]
  have hb : ∀ p, ∀ᵐ ω ∂coins 2, 1 / 2 ≤ coinB p ω * ∑ l, coinU p ω l ^ 2 ∧ coinB p ω * ∑ l, coinU p ω l ^ 2 ≤ 1 :=
    fun p => ae_of_all _ fun ω => by
      cases h1 : ω (p, .beta) <;> cases h2 : ω (p, .key) <;> norm_num [coinGate, coinKey, Fin.sum_univ_two, h1, h2]
  have h := erasure_chain (L := 5 / 8) (H := 5 / 8) (by norm_num) hk (coins_measurable .beta coinGate)
    (fun p a b => by simpa only [hunit] using coinKey_iso p a b) hf (by norm_num) (by norm_num) (by norm_num) hb j hw
    (by norm_num) (fun p => ⟨(hW p).ge, (hW p).le⟩) p
  have hc : min (1 / 2 : ℝ) (2 - 1) = 1 / 2 := by norm_num
  rw [hc] at h
  refine ⟨h.1 le_rfl, h.2.1.trans_eq ?_⟩
  norm_num

end TensorEngine.DeltaMemory.Averaged
