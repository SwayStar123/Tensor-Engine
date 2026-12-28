/- NE⊗OR⊤ programs: bounded moments and the master theorem with no rank, orientation or moment hypothesis (the
   clipped moment tables for outer nonlinearities). The input map x̃^a = σ_a h^a is clippable (`clippable_xO`): the K-clipped
   kernels give bounded registers, Lipschitz in the G-vars with constants polynomial in K (`vn_reg_sub_le`), with a
   defect O(K^-s) for every s bounded by G-var moments (`defect_le`); the kernels may vary with the width under
   uniform constants (`KernPLU`). So every G-var has bounded moments of every order (`momBdd_xO`), whatever the
   orientations and reuse of the matrices, and `master_of_momBdd` applies (`master_xO`). -/
import TensorEngine.Proofs.Programs.ClipMom.Moments
import TensorEngine.Proofs.Programs.Outer.ClipDefect
import TensorEngine.Proofs.Programs.Outer.Master

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open ClipMom (vn vn_nonneg)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {r : ℕ → ℕ} {ψ : Kern r}

/-- A pseudo-Lipschitz kernel is measurable. -/
lemma KernPL.meas (hψ : KernPL r ψ) : KernMeas r ψ := fun b =>
  (hψ b).choose_spec.choose_spec.continuous.measurable

/-- The clipped kernels of a pseudo-Lipschitz kernel are measurable. -/
lemma KernPL.meas_clip (hψ : KernPL r ψ) (K : ℝ) : KernMeas r (clipK K ψ) := fun b => by
  obtain ⟨L, p, hc⟩ := hψ b
  have hcl : Continuous (clipJ K : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) → _) :=
    (LipschitzWith.of_dist_le_mul (K := 1) fun x y => by
      rw [NNReal.coe_one, one_mul, dist_eq_norm, dist_eq_norm]
      exact norm_clipJ_sub x y).continuous
  exact (hc.continuous.comp hcl).measurable

/-- The input map of an outer program is row-equivariant, any kernel. -/
lemma xO_equiv (ψ' : Kern r) (σ : ℕ → ℝ) : ClipMom.Equivariant (xO r ψ' σ) := fun n a π G => by
  funext i
  simp only [xO, reg_perm ψ' π G a]

lemma kgap_self (ψ' : Kern r) {n a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) (h : b ≤ a) : kgap ψ' ψ' G b h = 0 := by
  funext α
  simp [kgap, vstat]

/-- Moment averages of the rows by column moments: momA m G ≤ 2^(m+1) (1 + Σ_b (1/n) Σ_i |G_ib|^(2(m+1))). -/
lemma momA_le_cols {n a : ℕ} (hn : 1 ≤ n) (m : ℕ) (G : Fin n → Fin a → ℝ) :
    momA m G ≤ 2 ^ (m + 1) * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (m + 1))) / n) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 := NoRank.avg_norm_pow_le G m
  have hS : 0 ≤ ∑ b, (∑ i, |G i b| ^ (2 * (m + 1))) / n := sum_nonneg fun _ _ => by positivity
  unfold momA
  calc (∑ i, (1 + ‖G i‖) ^ m) / n ≤ (∑ i, 2 ^ m * (1 + ‖G i‖ ^ m)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => by simpa only [abs_norm] using Limits.one_add_pow_le _ (norm_nonneg _) m)
          hn0.le
    _ = 2 ^ m * (1 + (∑ i, ‖G i‖ ^ m) / n) := by
        rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
          mul_div_assoc, add_div, div_self hn0.ne']
    _ ≤ 2 ^ m * (2 + ∑ b, (∑ i, |G i b| ^ (2 * (m + 1))) / n) := by
        have h2 : (∑ i, ‖G i‖ ^ m) / n ≤ 1 + ∑ b, (∑ i, |G i b| ^ (2 * (m + 1))) / n := by
          simpa [StableDeg.mom] using h1
        exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ ≤ 2 ^ (m + 1) * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (m + 1))) / n) := by
        rw [pow_succ]
        nlinarith [pow_pos (two_pos (α := ℝ)) m]

/-- **The outer input map is clippable** (constants uniform over the lines before T). -/
theorem clippable_xO {ψ : ℕ → Kern r} (hψ : KernPLU r ψ) (σ : ℕ → ℝ) (T : ℕ) :
    ∃ (Λ : ℝ) (P : ℕ), ClipMom.Clippable (fun {n} => xO r (ψ n) σ (n := n))
      (fun K {n} => xO r (clipK K (ψ n)) σ (n := n)) T Λ P := by
  have hψ' := hψ
  choose A L p hc using hψ'
  set Ls := ∑ b ∈ range T, |L b|
  set ps := ∑ b ∈ range T, p b
  set ρ := ∑ b ∈ range T, r b
  set σs := ∑ b ∈ range T, |σ b|
  set Bs := ∑ b ∈ range T, (|A b| + |L b|)
  set c := Ls * 3 ^ ps * (1 + ρ)
  have hLs0 : 0 ≤ Ls := sum_nonneg fun _ _ => abs_nonneg _
  have hσs0 : 0 ≤ σs := sum_nonneg fun _ _ => abs_nonneg _
  have hBs0 : 0 ≤ Bs := sum_nonneg fun _ _ => by positivity
  have hc0 : 0 ≤ c := by positivity
  have hσ : ∀ a < T, |σ a| ≤ σs := fun a ha =>
    single_le_sum (f := fun b => |σ b|) (fun _ _ => abs_nonneg _) (mem_range.2 ha)
  set Λ := σs * c * (1 + c) ^ T + σs * Bs * 2 ^ (ps + 1)
  have hΛ0 : 0 ≤ Λ := by positivity
  set P := (ps + 1) * (T + 1)
  refine ⟨Λ, P, fun K hK => ⟨by positivity, by positivity, fun n a ha G G' => ?_, fun n a ha G j => ?_,
    fun n => xO_equiv _ σ n, fun n => meas_xO σ ((hψ.kernPL n).meas_clip K) n⟩,
    fun n => meas_xO σ (hψ.kernPL n).meas n, fun s => ?_⟩
  · -- Lipschitz
    have hK0 : 0 < K := by linarith
    set ℓ := Ls * (1 + 2 * K) ^ ps
    have hℓ : 0 ≤ ℓ := by positivity
    have hr : ∀ b ≤ a, r b ≤ ρ := fun b hb =>
      single_le_sum (f := r) (fun _ _ => Nat.zero_le _) (mem_range.2 (lt_of_le_of_lt hb ha))
    have hL : ∀ b ≤ a, ∀ x y : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ),
        |clipK K (ψ n) b x.1 x.2 - clipK K (ψ n) b y.1 y.2| ≤ ℓ * ‖x - y‖ := fun b hb x y => by
      have hbT := mem_range.2 (lt_of_le_of_lt hb ha)
      refine (clipK_lip (hc b n).2 hK0.le x y).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
      exact mul_le_mul (single_le_sum (f := fun b => |L b|) (fun _ _ => abs_nonneg _) hbT)
        (pow_le_pow_right₀ (by linarith) (single_le_sum (f := p) (fun _ _ => Nat.zero_le _) hbT))
        (by positivity) hLs0
    have h1 := vn_reg_sub_le (ψ := clipK K (ψ n)) hℓ hr hL G G'
    simp only [kgap_self, ClipMom.vn_zero, sum_const_zero, add_zero] at h1
    have e : xO r (clipK K (ψ n)) σ a G - xO r (clipK K (ψ n)) σ a G' =
        σ a • (reg r (clipK K (ψ n)) G a - reg r (clipK K (ψ n)) G' a) := by
      funext i
      simp only [xO, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mul_sub]
    set SG := ∑ c, vn fun i => G i c - G' i c
    have hSG : 0 ≤ SG := sum_nonneg fun _ _ => vn_nonneg _
    have h3 : (1 + 2 * K) ^ ps ≤ 3 ^ ps * K ^ ps := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by linarith) ps
    have h4 : ℓ * (1 + ρ) ≤ c * K ^ ps := by
      have := mul_le_mul_of_nonneg_left h3 hLs0
      have hρ : (0 : ℝ) ≤ 1 + ρ := by positivity
      have := mul_le_mul_of_nonneg_right this hρ
      simp only [ℓ, c]
      nlinarith
    have hKps : 1 ≤ K ^ ps := one_le_pow₀ hK
    have h5 : (1 + ℓ * (1 + ρ)) ^ a ≤ (1 + c) ^ T * K ^ (ps * T) := by
      calc (1 + ℓ * (1 + ρ)) ^ a ≤ ((1 + c) * K ^ ps) ^ a :=
            pow_le_pow_left₀ (by positivity) (by nlinarith) a
        _ ≤ ((1 + c) * K ^ ps) ^ T := pow_le_pow_right₀ (one_le_mul_of_one_le_of_one_le (by linarith) hKps) ha.le
        _ = (1 + c) ^ T * K ^ (ps * T) := by rw [mul_pow, ← pow_mul]
    rw [e, ClipMom.vn_smul]
    calc |σ a| * vn (reg r (clipK K (ψ n)) G a - reg r (clipK K (ψ n)) G' a)
        ≤ σs * (ℓ * (1 + ρ) * SG * (1 + ℓ * (1 + ρ)) ^ a) :=
          mul_le_mul (hσ a ha) h1 (vn_nonneg _) hσs0
      _ ≤ σs * (c * K ^ ps * SG * ((1 + c) ^ T * K ^ (ps * T))) := by gcongr
      _ = σs * c * (1 + c) ^ T * K ^ (ps * (T + 1)) * SG := by ring
      _ ≤ Λ * K ^ P * SG := by
          gcongr
          · simp only [Λ]
            nlinarith [mul_nonneg (mul_nonneg hσs0 hBs0) (pow_nonneg (two_pos (α := ℝ)).le (ps + 1))]
          · exact Nat.mul_le_mul_right _ (Nat.le_succ ps)
  · -- bounded
    have hK0 : 0 < K := by linarith
    have hab := mem_range.2 ha
    have hB : ∀ x : (Fin (a + a) → ℝ) × (Fin (r a) → Fin (a + a) → ℝ),
        |clipK K (ψ n) a x.1 x.2| ≤ (|ψ n a 0 0| + |L a|) * (1 + K) ^ (p a + 1) :=
      fun x => clipK_abs_le (hc a n).2 hK0.le x
    have h1 := abs_reg_le le_rfl hB G j
    have hBa : |ψ n a 0 0| + |L a| ≤ Bs := (add_le_add ((hc a n).1.trans (le_abs_self _)) le_rfl).trans
      (single_le_sum (f := fun b => |A b| + |L b|) (fun _ _ => by positivity) hab)
    have hpa : p a + 1 ≤ ps + 1 := Nat.succ_le_succ (single_le_sum (f := p) (fun _ _ => Nat.zero_le _) hab)
    have h2 : (1 + K) ^ (p a + 1) ≤ 2 ^ (ps + 1) * K ^ P := by
      calc (1 + K) ^ (p a + 1) ≤ (2 * K) ^ (ps + 1) :=
            (pow_le_pow_left₀ (by positivity) (by linarith) _).trans
              (pow_le_pow_right₀ (by linarith) hpa)
        _ = 2 ^ (ps + 1) * K ^ (ps + 1) := mul_pow _ _ _
        _ ≤ 2 ^ (ps + 1) * K ^ P := by
            gcongr
            exact Nat.le_mul_of_pos_right _ T.succ_pos
    show |σ a * reg r (clipK K (ψ n)) G a j| ≤ Λ * K ^ P
    rw [abs_mul]
    calc |σ a| * |reg r (clipK K (ψ n)) G a j| ≤ σs * (Bs * (2 ^ (ps + 1) * K ^ P)) :=
          mul_le_mul (hσ a ha) (h1.trans (mul_le_mul hBa h2 (by positivity) hBs0)) (abs_nonneg _) hσs0
      _ = σs * Bs * 2 ^ (ps + 1) * K ^ P := by ring
      _ ≤ Λ * K ^ P := by
          gcongr
          simp only [Λ]
          nlinarith [mul_nonneg (mul_nonneg hσs0 hc0) (pow_nonneg (by linarith : (0 : ℝ) ≤ 1 + c) T)]
  · -- defect
    choose C m hC hd using fun a => defect_le hψ σ a s
    set Cs := ∑ a ∈ range T, C a
    set Ms := ∑ a ∈ range T, m a
    have hCs : 0 ≤ Cs := sum_nonneg fun a _ => hC a
    refine ⟨Cs * 2 ^ (Ms + 1), 2 * (Ms + 1), by positivity, fun K hK n a ha G => ?_⟩
    have hK0 : 0 < K := by linarith
    have hS : 0 ≤ ∑ b, (∑ i, |G i b| ^ (2 * (Ms + 1))) / n := sum_nonneg fun _ _ => by positivity
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp only [Fin.sum_univ_zero, CharP.cast_eq_zero, div_zero, ne_eq, OfNat.ofNat_ne_zero,
        not_false_eq_true, zero_pow]
      positivity
    have hab := mem_range.2 ha
    have hCa : C a ≤ Cs := single_le_sum (f := C) (fun a _ => hC a) hab
    have hma : m a ≤ Ms := single_le_sum (f := m) (fun _ _ => Nat.zero_le _) hab
    refine (hd a K hK n hn G).trans ?_
    calc C a / K ^ s * momA (m a) G ≤ Cs / K ^ s * momA Ms G := by
          have := momA_nonneg (m a) G
          gcongr
          exact momA_mono hma G
      _ ≤ Cs / K ^ s * (2 ^ (Ms + 1) * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (Ms + 1))) / n)) := by
          gcongr
          exact momA_le_cols hn Ms G
      _ = Cs * 2 ^ (Ms + 1) / K ^ s * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (Ms + 1))) / n) := by ring

/-- **Bounded moments of NE⊗OR⊤ programs** (the clipped moment tables for outer nonlinearities): every G-var has bounded empirical
    moments of every order in probability, for pseudo-Lipschitz kernels, any orientations and reuse of the matrices,
    no rank hypothesis. -/
theorem momBdd_xO {ψ : ℕ → Kern r} (hψ : KernPLU r ψ) (K : ℕ) :
    NoRank.MomBdd fun n Ws => GenX.gvarsT mat tr (fun {m} => xO r (ψ m) σ (n := m)) n K Ws := by
  obtain ⟨Λ, P, h⟩ := clippable_xO hψ σ K
  exact ClipMom.momBdd_of_clippable h

/-- **NE⊗OR⊤ master theorem** (TP IVb Thm 2.6.10, Gaussian setup, in probability, every degree): no rank, moment or
    orientation hypothesis. The G-vars and registers stay close in mean square to the frozen program, and every
    pseudo-Lipschitz average of the ket rows (g_α, h_α) converges to its expectation under the limit ket. -/
theorem master_xO (hψ : KernPL r ψ) (K : ℕ) :
    (∀ s : Fin K, Stab.MsToZero fun n Ws α => frG mat tr σ r ψ K n K Ws α s - exG mat tr σ r ψ n K Ws α s) ∧
    (∀ c < K, Stab.MsToZero fun n Ws α => frz mat tr σ r ψ K c (frG mat tr σ r ψ K n c Ws α)
      - reg r ψ (exG mat tr σ r ψ n c Ws) c α) ∧
    GenX.Good (exRows mat tr σ r ψ K) (ket mat tr σ r ψ K K) :=
  master_of_momBdd hψ (momBdd_xO hψ.unif K)

end TensorEngine.Programs.Outer
