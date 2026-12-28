/- NE⊗OR⊤ programs, the clipping defect for outer nonlinearities (the defect term of `mean_square_col_gap`). A functional of the G-var
   array is `MomDom` when it is at most A · momA m G; sums, products and powers of dominated functionals are dominated
   (power means), and so are the row moments of every line (`momDom_row`). The defect of the registers under
   clipping is a V-statistic of the kernel defect, so ((1/n) Σ_α (x̃^a − x̃^{a,K})_α²)² ≤ C K^-s momA m G for every s
   (`defect_le`). Both hold for width-indexed kernels ψ_n with constants uniform in n (`KernPLU`). -/
import TensorEngine.Proofs.Programs.Outer.Clip
import TensorEngine.Proofs.Programs.Outer.ClipReg
import TensorEngine.Proofs.Programs.Outer.Moments

open Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open ClipMom (vn vn_nonneg)
open Limits (PLn)

variable {r : ℕ → ℕ} {ψ : Kern r} {n a : ℕ}

section MomA

lemma one_le_momA (hn : 1 ≤ n) (m : ℕ) (G : Fin n → Fin a → ℝ) : 1 ≤ momA m G := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  unfold momA
  rw [le_div_iff₀ hn0]
  calc 1 * (n : ℝ) = ∑ _i : Fin n, (1 : ℝ) := by simp
    _ ≤ ∑ i, (1 + ‖G i‖) ^ m := sum_le_sum fun i _ => one_le_pow₀ (by linarith [norm_nonneg (G i)])

lemma momA_mono {m m' : ℕ} (h : m ≤ m') (G : Fin n → Fin a → ℝ) : momA m G ≤ momA m' G :=
  div_le_div_of_nonneg_right (sum_le_sum fun i _ => pow_le_pow_right₀ (by linarith [norm_nonneg (G i)]) h)
    (Nat.cast_nonneg n)

/-- Power means: (momA m)^e ≤ momA (m e). -/
lemma momA_pow_le (hn : 1 ≤ n) (m e : ℕ) (G : Fin n → Fin a → ℝ) : momA m G ^ e ≤ momA (m * e) G := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h := Real.pow_arith_mean_le_arith_mean_pow univ (fun _ : Fin n => 1 / (n : ℝ))
    (fun i => (1 + ‖G i‖) ^ m) (fun _ _ => by positivity) (by simp [hn0.ne'])
    (fun i _ => by positivity) e
  simp only [← mul_sum, ← pow_mul] at h
  unfold momA
  rw [div_eq_inv_mul, div_eq_inv_mul, ← one_div]
  exact h

end MomA

/-- A functional of stage-a arrays dominated by a moment average of the G-vars. -/
def MomDom (F : ∀ n : ℕ, (Fin n → Fin a → ℝ) → ℝ) : Prop :=
  ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ, F n G ≤ A * momA m G

section MomDom

variable {F F' : ∀ n : ℕ, (Fin n → Fin a → ℝ) → ℝ}

lemma momDom_momA (m : ℕ) : MomDom fun n (G : Fin n → Fin a → ℝ) => momA m G :=
  ⟨1, m, zero_le_one, fun _ _ _ => by rw [one_mul]⟩

lemma momDom_const (c : ℝ) : MomDom fun n (_ : Fin n → Fin a → ℝ) => c :=
  ⟨|c|, 0, abs_nonneg c, fun _ hn G => (le_abs_self c).trans (le_mul_of_one_le_right (abs_nonneg c)
    (one_le_momA hn 0 G))⟩

lemma MomDom.mono (hF' : MomDom F') (h : ∀ n, 1 ≤ n → ∀ G, F n G ≤ F' n G) : MomDom F := by
  obtain ⟨A, m, hA, hB⟩ := hF'
  exact ⟨A, m, hA, fun n hn G => (h n hn G).trans (hB n hn G)⟩

lemma MomDom.add (hF : MomDom F) (hF' : MomDom F') : MomDom fun n G => F n G + F' n G := by
  obtain ⟨A, m, hA, hB⟩ := hF
  obtain ⟨A', m', hA', hB'⟩ := hF'
  refine ⟨A + A', max m m', by positivity, fun n hn G => ?_⟩
  have h1 := mul_le_mul_of_nonneg_left (momA_mono (le_max_left m m') G) hA
  have h2 := mul_le_mul_of_nonneg_left (momA_mono (le_max_right m m') G) hA'
  linarith [hB n hn G, hB' n hn G]

lemma MomDom.const_mul (hF : MomDom F) {c : ℝ} (hc : 0 ≤ c) : MomDom fun n G => c * F n G := by
  obtain ⟨A, m, hA, hB⟩ := hF
  exact ⟨c * A, m, by positivity, fun n hn G => by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (hB n hn G) hc⟩

lemma MomDom.mul (hF : MomDom F) (hF' : MomDom F') (h0' : ∀ n G, 0 ≤ F' n G) :
    MomDom fun n G => F n G * F' n G := by
  obtain ⟨A, m, hA, hB⟩ := hF
  obtain ⟨A', m', hA', hB'⟩ := hF'
  refine ⟨A * A', max m m' * 2, by positivity, fun n hn G => ?_⟩
  have h1 := (hB n hn G).trans (mul_le_mul_of_nonneg_left (momA_mono (le_max_left m m') G) hA)
  have h2 := (hB' n hn G).trans (mul_le_mul_of_nonneg_left (momA_mono (le_max_right m m') G) hA')
  have h3 := momA_pow_le hn (max m m') 2 G
  calc F n G * F' n G ≤ A * momA (max m m') G * (A' * momA (max m m') G) :=
        mul_le_mul h1 h2 (h0' n G) (by have := momA_nonneg (max m m') G; positivity)
    _ = A * A' * momA (max m m') G ^ 2 := by ring
    _ ≤ A * A' * momA (max m m' * 2) G := mul_le_mul_of_nonneg_left h3 (by positivity)

lemma MomDom.pow (hF : MomDom F) (h0 : ∀ n G, 0 ≤ F n G) (e : ℕ) : MomDom fun n G => F n G ^ e := by
  obtain ⟨A, m, hA, hB⟩ := hF
  refine ⟨A ^ e, m * e, by positivity, fun n hn G => ?_⟩
  calc F n G ^ e ≤ (A * momA m G) ^ e := pow_le_pow_left₀ (h0 n G) (hB n hn G) e
    _ = A ^ e * momA m G ^ e := mul_pow _ _ _
    _ ≤ A ^ e * momA (m * e) G := mul_le_mul_of_nonneg_left (momA_pow_le hn m e G) (by positivity)

lemma momDom_sum {ι : Type*} (s : Finset ι) {F : ι → ∀ n : ℕ, (Fin n → Fin a → ℝ) → ℝ}
    (h : ∀ i ∈ s, MomDom (F i)) : MomDom fun n G => ∑ i ∈ s, F i n G := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using momDom_const (a := a) 0
  | insert j s hj ih =>
      simp_rw [sum_insert hj]
      exact (h j (mem_insert_self j s)).add (ih fun i hi => h i (mem_insert_of_mem hi))

end MomDom

/-- Width-indexed kernels, pseudo-Lipschitz with the value at zero and the constants uniform over the width. -/
def KernPLU (r : ℕ → ℕ) (ψ : ℕ → Kern r) : Prop :=
  ∀ b, ∃ (A L : ℝ) (p : ℕ), ∀ n, |ψ n b 0 0| ≤ A ∧
    PLn (fun q : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) => ψ n b q.1 q.2) L p

/-- A fixed pseudo-Lipschitz kernel is a uniform constant family. -/
lemma KernPL.unif (hψ : KernPL r ψ) : KernPLU r fun _ => ψ := fun b =>
  let ⟨L, p, h⟩ := hψ b
  ⟨|ψ b 0 0|, L, p, fun _ => ⟨le_rfl, h⟩⟩

/-- Every member of a uniform family is pseudo-Lipschitz. -/
lemma KernPLU.kernPL {ψ : ℕ → Kern r} (hψ : KernPLU r ψ) (n : ℕ) : KernPL r (ψ n) := fun b =>
  let ⟨_, L, p, h⟩ := hψ b
  ⟨L, p, (h n).2⟩

/-- The kernel defect of ψ^K at the rows, a V-statistic, is dominated by the row moments. -/
lemma kgap_clip_le {b : ℕ} {L : ℝ} {p : ℕ}
    (hc : PLn (fun q : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) => ψ b q.1 q.2) L p)
    {K : ℝ} (hK : 1 ≤ K) (s : ℕ) (G : Fin n → Fin a → ℝ) (h : b ≤ a) (α : Fin n) :
    kgap ψ (clipK K ψ) G b h α ≤ |L| * 2 ^ (p + 1 + s) / K ^ s * (1 + ‖row r ψ G b h α‖) ^ (p + 1 + s) *
      momA (p + 1 + s) (row r ψ G b h) ^ r b := by
  set t := p + 1 + s
  set u := row r ψ G b h α
  have hK0 : 0 < K := by linarith
  refine (le_abs_self _).trans (vstat_abs_le (g := fun z => (1 + ‖z‖) ^ t) (fun w => ?_) _)
  rw [abs_abs]
  refine (clipK_defect hc hK s (u, w)).trans ?_
  have h1 : 1 + 2 * ‖(u, w)‖ ≤ 2 * ((1 + ‖u‖) * ∏ l, (1 + ‖w l‖)) := by
    have := (one_add_norm_prod_le u w).trans (mul_le_mul_of_nonneg_left (one_add_norm_pi_le w)
      (by positivity))
    linarith [norm_nonneg (u, w)]
  calc |L| * (1 + 2 * ‖(u, w)‖) ^ t / K ^ s ≤ |L| * (2 * ((1 + ‖u‖) * ∏ l, (1 + ‖w l‖))) ^ t / K ^ s := by
        gcongr
    _ = |L| * 2 ^ t / K ^ s * (1 + ‖u‖) ^ t * ∏ l, (1 + ‖w l‖) ^ t := by
        rw [mul_pow, mul_pow, prod_pow]
        ring

/-- The kernel defect, in mean square: (1/n) ‖kgap‖² ≤ (|L| 2^t / K^s)² momA(2t) (momA t)^(2r). -/
lemma vn_kgap_sq_le {b : ℕ} {L : ℝ} {p : ℕ}
    (hc : PLn (fun q : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) => ψ b q.1 q.2) L p)
    {K : ℝ} (hK : 1 ≤ K) (s : ℕ) (G : Fin n → Fin a → ℝ) (h : b ≤ a) :
    vn (kgap ψ (clipK K ψ) G b h) ^ 2 / n ≤ (|L| * 2 ^ (p + 1 + s) / K ^ s) ^ 2 *
      (momA (2 * (p + 1 + s)) (row r ψ G b h) * momA (p + 1 + s) (row r ψ G b h) ^ (2 * r b)) := by
  set t := p + 1 + s
  set c := |L| * 2 ^ t / K ^ s
  have hK0 : 0 < K := by linarith
  have hc0 : 0 ≤ c := by positivity
  set R := row r ψ G b h
  have hM := momA_nonneg t R
  have hpt : ∀ α, kgap ψ (clipK K ψ) G b h α ^ 2 ≤ (c * momA t R ^ r b) ^ 2 * (1 + ‖R α‖) ^ (2 * t) := fun α => by
    have h0 : 0 ≤ kgap ψ (clipK K ψ) G b h α :=
      div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)
    have h1 := kgap_clip_le hc hK s G h α
    calc kgap ψ (clipK K ψ) G b h α ^ 2 ≤ (c * (1 + ‖R α‖) ^ t * momA t R ^ r b) ^ 2 :=
          pow_le_pow_left₀ h0 h1 2
      _ = (c * momA t R ^ r b) ^ 2 * (1 + ‖R α‖) ^ (2 * t) := by ring
  rw [ClipMom.vn_sq]
  calc (∑ α, kgap ψ (clipK K ψ) G b h α ^ 2) / n ≤ (∑ α, (c * momA t R ^ r b) ^ 2 * (1 + ‖R α‖) ^ (2 * t)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun α _ => hpt α) (Nat.cast_nonneg n)
    _ = c ^ 2 * (momA (2 * t) R * momA t R ^ (2 * r b)) := by
        rw [← mul_sum, mul_div_assoc]
        unfold momA
        ring

/-- **Row moments are dominated** by moments of the G-vars, every line and every order. -/
theorem momDom_row {ψ : ℕ → Kern r} (hψ : KernPLU r ψ) {a : ℕ} :
    ∀ c (h : c ≤ a) (t : ℕ), MomDom fun n (G : Fin n → Fin a → ℝ) => momA t (row r (ψ n) G c h) := by
  intro c
  induction c with
  | zero =>
      intro h t
      refine (momDom_const 1).mono fun n _ G => ?_
      have e : ∀ α, ‖row r (ψ n) G 0 h α‖ = 0 := fun α => by
        rw [norm_eq_zero]
        funext i
        exact i.elim0
      simp only [momA, e, add_zero, one_pow]
      exact avg_const_le zero_le_one
  | succ c ih =>
      intro h t
      obtain ⟨A, L, p, hc⟩ := hψ c
      have hC : 0 ≤ A + |L| := add_nonneg ((abs_nonneg _).trans (hc 0).1) (abs_nonneg L)
      have hX := ((ih (Nat.le_of_succ_le h) (p + 1)).pow (fun _ _ => momA_nonneg _ _) (r c)).const_mul hC
      refine ((((momDom_const 1).add hX).pow (fun n G => add_nonneg zero_le_one (mul_nonneg hC
          (pow_nonneg (momA_nonneg _ _) _))) t).mul ((momDom_momA (2 * t)).add
          (ih (Nat.le_of_succ_le h) (2 * t * (p + 1)))) fun n G => add_nonneg (momA_nonneg _ _)
          (momA_nonneg _ _)).mono fun n _ G => ?_
      -- The kernel value at zero varies with the width; its uniform bound A replaces it.
      refine (momA_row_succ_le (hc n).2 G h t).trans (mul_le_mul_of_nonneg_right ?_
        (add_nonneg (momA_nonneg _ _) (momA_nonneg _ _)))
      have := momA_nonneg (p + 1) (row r (ψ n) G c (Nat.le_of_succ_le h))
      gcongr
      exact (hc n).1

/-- **The register defect under clipping**: ((1/n) Σ_α (x̃^a − x̃^{a,K})_α²)² ≤ C K^-s momA m G for every s. -/
theorem defect_le {ψ : ℕ → Kern r} (hψ : KernPLU r ψ) (σ : ℕ → ℝ) (a s : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ K : ℝ, 1 ≤ K → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      ((∑ j, (xO r (ψ n) σ a G j - xO r (clipK K (ψ n)) σ a G j) ^ 2) / n) ^ 2 ≤ C / K ^ s * momA m G := by
  have hψ' := hψ
  choose _A L p hc using hψ'
  set Ls := ∑ b ∈ range (a + 1), |L b|
  set ps := ∑ b ∈ range (a + 1), p b
  set ρ := ∑ b ∈ range (a + 1), r b
  have hmem : ∀ b ≤ a, b ∈ range (a + 1) := fun b hb => mem_range.2 (Nat.lt_succ_of_le hb)
  have hr : ∀ b ≤ a, r b ≤ ρ := fun b hb => single_le_sum (f := r) (fun _ _ => Nat.zero_le _) (hmem b hb)
  have hLs : ∀ b ≤ a, |L b| ≤ Ls := fun b hb =>
    single_le_sum (f := fun b => |L b|) (fun _ _ => abs_nonneg _) (hmem b hb)
  have hps : ∀ b ≤ a, p b ≤ ps := fun b hb => single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (hmem b hb)
  have hLs0 : 0 ≤ Ls := sum_nonneg fun _ _ => abs_nonneg _
  set s' := s + a * ps
  set t : ℕ → ℕ := fun b => p b + 1 + s'
  set N : Fin (a + 1) → ∀ n : ℕ, (Fin n → Fin a → ℝ) → ℝ := fun b n G =>
    L b ^ 2 * 4 ^ t b * (momA (2 * t b) (row r (ψ n) G b (Nat.lt_succ_iff.1 b.isLt)) *
      momA (t b) (row r (ψ n) G b (Nat.lt_succ_iff.1 b.isLt)) ^ (2 * r b))
  have hN0 : ∀ b n G, 0 ≤ N b n G := fun b n G => by
    have := momA_nonneg (2 * t b) (row r (ψ n) G b (Nat.lt_succ_iff.1 b.isLt))
    have := momA_nonneg (t b) (row r (ψ n) G b (Nat.lt_succ_iff.1 b.isLt))
    positivity
  have hNd : ∀ b : Fin (a + 1), MomDom (N b) := fun b =>
    ((momDom_row hψ b (Nat.lt_succ_iff.1 b.isLt) (2 * t b)).mul
      ((momDom_row hψ b (Nat.lt_succ_iff.1 b.isLt) (t b)).pow (fun _ _ => momA_nonneg _ _) _)
      fun _ _ => pow_nonneg (momA_nonneg _ _) _).const_mul (by positivity)
  obtain ⟨A, m, hA, hdom⟩ := (momDom_sum (F := N) univ fun b _ => hNd b).pow
    (fun n G => sum_nonneg fun b _ => hN0 b n G) 2
  set c₁ := (1 + Ls * 3 ^ ps * (1 + ρ)) ^ (4 * a)
  refine ⟨σ a ^ 4 * c₁ * (a + 1) ^ 2 * A, m, by positivity, fun K hK n hn G => ?_⟩
  have hK0 : 0 < K := by linarith
  set ℓ := Ls * (1 + 2 * K) ^ ps
  have hℓ : 0 ≤ ℓ := by positivity
  have hL : ∀ b ≤ a, ∀ x y : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ),
      |clipK K (ψ n) b x.1 x.2 - clipK K (ψ n) b y.1 y.2| ≤ ℓ * ‖x - y‖ := fun b hb x y => by
    refine (clipK_lip (hc b n).2 hK0.le x y).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
    exact mul_le_mul (hLs b hb) (pow_le_pow_right₀ (by linarith) (hps b hb)) (by positivity) hLs0
  set Δ := reg r (ψ n) G a - reg r (clipK K (ψ n)) G a
  set S := ∑ b : Fin (a + 1), vn (kgap (ψ n) (clipK K (ψ n)) G b (Nat.lt_succ_iff.1 b.isLt))
  have hS0 : 0 ≤ S := sum_nonneg fun _ _ => vn_nonneg _
  set Λ' := 1 + ℓ * (1 + ρ)
  have hΛ' : 1 ≤ Λ' := by
    have : 0 ≤ ℓ * (1 + ρ) := by positivity
    linarith
  have hΔ : vn Δ ≤ S * Λ' ^ a := by
    have h := vn_reg_sub_le (ψ := ψ n) hℓ hr hL G G
    have h0 : ∀ c : Fin a, vn (fun i => G i c - G i c) = 0 := fun c => by
      simp only [sub_self]
      rw [ClipMom.vn_const, abs_zero, zero_mul]
    simpa only [h0, sum_const_zero, mul_zero, zero_add] using h
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hS : S ^ 2 ≤ (a + 1) * (n / K ^ (2 * s') * ∑ b, N b n G) := by
    have h1 : S ^ 2 ≤
        (a + 1) * ∑ b : Fin (a + 1), vn (kgap (ψ n) (clipK K (ψ n)) G b (Nat.lt_succ_iff.1 b.isLt)) ^ 2 := by
      have := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin (a + 1) => (1 : ℝ))
        fun b => vn (kgap (ψ n) (clipK K (ψ n)) G b (Nat.lt_succ_iff.1 b.isLt))
      simpa using this
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    rw [mul_sum]
    refine sum_le_sum fun b _ => ?_
    have h2 := vn_kgap_sq_le (hc b n).2 hK s' G (Nat.lt_succ_iff.1 b.isLt)
    rw [div_le_iff₀ hn0] at h2
    refine h2.trans (le_of_eq ?_)
    simp only [N, t]
    have e1 : ((2 : ℝ) ^ (p b + 1 + s')) ^ 2 = 4 ^ (p b + 1 + s') := by
      rw [← pow_mul, mul_comm, pow_mul]
      norm_num
    have e2 : (K ^ s') ^ 2 = K ^ (2 * s') := by rw [← pow_mul, mul_comm]
    rw [div_pow, mul_pow, sq_abs, e1, e2]
    field_simp
  have hx : ∑ j, (xO r (ψ n) σ a G j - xO r (clipK K (ψ n)) σ a G j) ^ 2 = σ a ^ 2 * vn Δ ^ 2 := by
    rw [ClipMom.vn_sq, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    simp only [xO, Δ, Pi.sub_apply]
    ring
  have hΛ'K : Λ' ^ (4 * a) ≤ c₁ * K ^ (ps * (4 * a)) := by
    have hKp : 1 ≤ K ^ ps := one_le_pow₀ hK
    have h3 : (1 + 2 * K) ^ ps ≤ 3 ^ ps * K ^ ps := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by linarith) ps
    have h4 : Λ' ≤ (1 + Ls * 3 ^ ps * (1 + ρ)) * K ^ ps := by
      have := mul_le_mul_of_nonneg_left h3 hLs0
      have hρ : (0 : ℝ) ≤ 1 + ρ := by positivity
      have := mul_le_mul_of_nonneg_right this hρ
      simp only [Λ', ℓ]
      nlinarith
    calc Λ' ^ (4 * a) ≤ ((1 + Ls * 3 ^ ps * (1 + ρ)) * K ^ ps) ^ (4 * a) :=
          pow_le_pow_left₀ (by linarith) h4 _
      _ = c₁ * K ^ (ps * (4 * a)) := by rw [mul_pow, ← pow_mul]
  have hY : σ a ^ 2 * vn Δ ^ 2 / n ≤ σ a ^ 2 * Λ' ^ (2 * a) * (a + 1) / K ^ (2 * s') * ∑ b, N b n G := by
    have h5 : vn Δ ^ 2 ≤ S ^ 2 * Λ' ^ (2 * a) := by
      calc vn Δ ^ 2 ≤ (S * Λ' ^ a) ^ 2 := pow_le_pow_left₀ (vn_nonneg _) hΔ 2
        _ = S ^ 2 * Λ' ^ (2 * a) := by rw [mul_pow, ← pow_mul, mul_comm a 2]
    rw [div_le_iff₀ hn0]
    calc σ a ^ 2 * vn Δ ^ 2 ≤ σ a ^ 2 * (S ^ 2 * Λ' ^ (2 * a)) := by gcongr
      _ ≤ σ a ^ 2 * ((a + 1) * (n / K ^ (2 * s') * ∑ b, N b n G) * Λ' ^ (2 * a)) := by gcongr
      _ = _ := by
          field_simp
  rw [hx]
  have hsum0 : 0 ≤ ∑ b, N b n G := sum_nonneg fun b _ => hN0 b n G
  have hY0 : 0 ≤ σ a ^ 2 * vn Δ ^ 2 / n := by positivity
  calc (σ a ^ 2 * vn Δ ^ 2 / n) ^ 2
      ≤ (σ a ^ 2 * Λ' ^ (2 * a) * (a + 1) / K ^ (2 * s') * ∑ b, N b n G) ^ 2 := pow_le_pow_left₀ hY0 hY 2
    _ = (σ a ^ 2) ^ 2 * Λ' ^ (4 * a) * (a + 1) ^ 2 / K ^ (4 * s') * (∑ b, N b n G) ^ 2 := by
        ring
    _ ≤ (σ a ^ 2) ^ 2 * (c₁ * K ^ (ps * (4 * a))) * (a + 1) ^ 2 / K ^ (4 * s') * (A * momA m G) :=
        mul_le_mul (by gcongr) (hdom n hn G) (by positivity) (by positivity)
    _ = σ a ^ 4 * c₁ * (a + 1) ^ 2 * A / K ^ (4 * s) * momA m G := by
        have e : K ^ (4 * s') = K ^ (4 * s) * K ^ (ps * (4 * a)) := by
          rw [← pow_add]
          congr 1
          simp only [s']
          ring
        rw [e]
        field_simp
    _ ≤ σ a ^ 4 * c₁ * (a + 1) ^ 2 * A / K ^ s * momA m G := by
        have := momA_nonneg m G
        gcongr
        omega

end TensorEngine.Programs.Outer
