import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open Finset

noncomputable section

namespace TensorEngine.Programs.OuterAS

open ProgramsAS (l2)
open Limits (PLn PseudoLipschitz)

variable {d j r : ℕ}

/-- Evaluate one outer instruction on matching empirical row indices, including diagonals. -/
abbrev outerColumn (F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ)
    {n : ℕ} (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ) (i : Fin n) : ℝ :=
  Outer.vstat (fun w => F (c, X i, w)) X

variable {F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ} {L : ℝ} {p : ℕ}

/-- P73 (5) on bounded rows, in the unnormalized Euclidean norm of the output column. -/
theorem outerColumn_l2_on_ball (hF : PLn F L p) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {n : ℕ}, 1 ≤ n → ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ)
      (R : ℝ), 1 ≤ R → ‖c‖ ≤ R → ‖c'‖ ≤ R → (∀ i, ‖X i‖ ≤ R) → (∀ i, ‖Y i‖ ≤ R) →
      l2 (outerColumn F c' Y - outerColumn F c X) ≤ C * R ^ p *
        (√n * ‖c' - c‖ + l2 (fun i => ‖Y i - X i‖)) := by
  sorry

/-- Clipping all sampled rows costs arbitrarily little in mean square under one higher moment. -/
theorem outerColumn_clip_ms (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ T ≥ (1 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ), ‖c‖ ≤ B → Outer.momA q X ≤ B →
      Stab.ms (outerColumn F c X - outerColumn F c (fun i => StableDeg.clip T (X i))) < ε := by
  sorry

/-- P73 (5), (27) give a width-independent mean-square modulus on moment-bounded rows. -/
theorem outerColumn_ms_of_moments (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ), ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q X ≤ B → Outer.momA q Y ≤ B →
      ‖c' - c‖ < δ → Stab.ms (fun i => ‖Y i - X i‖) < δ →
      Stab.ms (outerColumn F c' Y - outerColumn F c X) < ε := by
  sorry

variable {M : ℕ} (P : ScalarProgram M d)

/-- P68 (9), R1, tracks every earlier register and G-var in the full row difference. -/
theorem rows_l2_near_reference (K : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      l2 (fun i => ‖P.rows K c' n V i - P.rows K c n W i‖) ≤ C * R ^ D := by
  sorry

/-- P68 (19) supplies the small-neighbourhood estimate used for Gaussian concentration. -/
theorem avg_near_reference (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      |P.avg f c' n V - P.avg f c n W| ≤ C * R ^ D / √n := by
  sorry

private lemma forall_row_snoc {n k : ℕ} (order : ℕ → ℕ) (ψ : (Fin d → ℝ) → Outer.Kern order)
    (G : (Fin d → ℝ) → Fin n → Fin k → ℝ) (z : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n)
    (Q : ((Fin d → ℝ) → ℝ) → Prop) :
    (∀ b, Q (fun a => Outer.row order (ψ a)
      (fun j => Fin.snoc (α := fun _ => ℝ) (G a j) (z a j)) (k + 1) le_rfl i b)) ↔
    (∀ b, Q (fun a => Outer.row order (ψ a) (G a) k le_rfl i b)) ∧
      Q (fun a => z a i) ∧ Q (fun a => Outer.reg order (ψ a) (G a) k i) := by
  -- Even the newest register reads only the G-vars before the appended column.
  have hreg (a : Fin d → ℝ) (b : Fin (k + 1)) :
      Outer.reg order (ψ a) (fun j => Fin.snoc (α := fun _ => ℝ) (G a j) (z a j)) b i =
        Outer.reg order (ψ a) (G a) b i :=
    congrFun (Outer.reg_snoc (r := order) (ψ := ψ a) (G a) (z a) b (Nat.lt_succ_iff.mp b.isLt)) i
  -- Split each half of the row into its last coordinate and its prefix.
  rw [Fin.forall_fin_add (m := k + 1) (n := k + 1), Fin.forall_fin_add (m := k) (n := k)]
  simp only [Outer.row, Fin.append_left, Fin.append_right, Fin.castLE_rfl, id_eq, hreg]
  simp only [Fin.forall_iff_castSucc, Fin.snoc_last, Fin.snoc_castSucc, Fin.val_last, Fin.val_castSucc]
  exact ⟨fun ⟨⟨hz, hg⟩, hh, hr⟩ => ⟨⟨hg, hr⟩, hz, hh⟩,
    fun ⟨⟨hg, hr⟩, hz, hh⟩ => ⟨⟨hz, hg⟩, hh, hr⟩⟩

/-- Compare two executions on exactly the same matrices, for arbitrarily slowly varying scalars. -/
theorem rows_ms_of_close_scalars (K : ℕ) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      Stab.ms (fun i => ‖P.rows K c' n W i - P.rows K c n W i‖) < ε := by
  classical
  induction K with
  | zero =>
    refine ⟨0, fun B _ ε hε => ⟨1, zero_lt_one, ?_⟩⟩
    intro n _ W c c' _ _ _ _ _ _
    have he (i : Fin n) : P.rows 0 c' n W i = P.rows 0 c n W i := by
      funext b
      exact Fin.elim0 b
    simpa only [he, sub_self, norm_zero, zero_pow (by norm_num : 2 ≠ 0), sum_const_zero,
      Stab.ms, zero_div] using hε
  | succ k ih =>
    obtain ⟨q₀, hprefix⟩ := ih
    let F := fun x : (Fin d → ℝ) × Slots k (P.order k) => P.kernel x.1 k x.2.1 x.2.2
    obtain ⟨Lk, pk, hF⟩ := P.regular k
    obtain ⟨q₁, hcolumn⟩ := outerColumn_ms_of_moments (F := F) hF
    -- Choose a single moment order before choosing either modulus.
    refine ⟨max q₀ q₁, ?_⟩
    intro B hB ε hε
    let gain : ℝ := 1 + 8 ^ 2 * P.scale k ^ 2
    have hgain : 0 < gain := by
      dsimp only [gain]
      positivity
    have hhalf : 0 < ε / 2 := half_pos hε
    obtain ⟨ρ, hρ, hregister⟩ := hcolumn B hB ((ε / 2) / gain) (div_pos hhalf hgain)
    obtain ⟨δ, hδ, hstage⟩ := hprefix B hB (min ρ (ε / 2)) (lt_min hρ hhalf)
    refine ⟨min ρ δ, lt_min hρ hδ, ?_⟩
    intro n hn W c c' hW hc hc' hR hR' hcc
    let G (a : Fin d → ℝ) := Outer.exG P.mat P.tr P.scale P.order (P.kernel a) n k W
    let H (a : Fin d → ℝ) := Outer.reg P.order (P.kernel a) (G a) k
    let x (a : Fin d → ℝ) := GenX.xin (Outer.xO P.order (P.kernel a) P.scale) (G a) k
    let z (a : Fin d → ℝ) := ClipMom.act P.mat P.tr W k (x a)
    have hsplit (i : Fin n) (Q : ((Fin d → ℝ) → ℝ) → Prop) :
        (∀ b, Q (fun a => P.rows (k + 1) a n W i b)) ↔
        (∀ b, Q (fun a => P.rows k a n W i b)) ∧ Q (fun a => z a i) ∧ Q (fun a => H a i) :=
      forall_row_snoc P.order P.kernel G z i Q
    -- Restricting to the prefix can only decrease the row norm and its moment.
    have hm (a : Fin d → ℝ) (q : ℕ) (hq : q ≤ max q₀ q₁) :
        Outer.momA q (P.rows k a n W) ≤ Outer.momA (max q₀ q₁) (P.rows (k + 1) a n W) := by
      refine (Outer.momA_mono hq (P.rows k a n W)).trans ?_
      unfold Outer.momA
      refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      refine pow_le_pow_left₀ (by positivity) (add_le_add le_rfl ?_) _
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
      exact ((hsplit i (fun f => ‖f a‖ ≤ ‖P.rows (k + 1) a n W i‖)).mp
        (norm_le_pi_norm (P.rows (k + 1) a n W i))).1
    let e (i : Fin n) := ‖P.rows k c' n W i - P.rows k c n W i‖
    have hold : Stab.ms e < min ρ (ε / 2) :=
      hstage hn W c c' hW hc hc' ((hm c _ (le_max_left _ _)).trans hR)
        ((hm c' _ (le_max_left _ _)).trans hR') (hcc.trans_le (min_le_right _ _))
    -- The register is the outer column of the prefix, including its diagonal terms.
    have hH (a : Fin d → ℝ) : H a = outerColumn F a (P.rows k a n W) :=
      funext fun i => Outer.reg_of_le P.order (P.kernel a) (G a) le_rfl i
    have hh : Stab.ms (H c' - H c) < (ε / 2) / gain := by
      rw [hH c', hH c]
      exact hregister hn c c' _ _ hc hc' ((hm c _ (le_max_right _ _)).trans hR)
        ((hm c' _ (le_max_right _ _)).trans hR') (hcc.trans_le (min_le_left _ _))
        (hold.trans_le (min_le_left _ _))
    -- Both matrix orientations cost at most 8² in mean square, after scaling the input.
    have hx (a : Fin d → ℝ) : x a = fun i => P.scale k * H a i :=
      Outer.xin_xO P.scale (G a) le_rfl
    have hz : Stab.ms (z c' - z c) ≤ 8 ^ 2 * (P.scale k ^ 2 * Stab.ms (H c' - H c)) := by
      refine (Stab.ms_op_sub_le (P.tr k) (blk W (P.mat k)) (x c') (x c) (NoRank.opOk hW (P.mat k))).trans_eq ?_
      rw [hx c', hx c]
      exact congrArg (fun t : ℝ => 8 ^ 2 * t) (Outer.ms_smul_sub (P.scale k) (H c') (H c))
    -- The squared sup norm is bounded by the sum of the three squared errors.
    let S (i : Fin n) := e i ^ 2 + (z c' i - z c i) ^ 2 + (H c' i - H c i) ^ 2
    have hsq (i : Fin n) : ‖P.rows (k + 1) c' n W i - P.rows (k + 1) c n W i‖ ^ 2 ≤ S i := by
      have he2 := sq_nonneg (e i)
      have hz2 := sq_nonneg (z c' i - z c i)
      have hh2 := sq_nonneg (H c' i - H c i)
      have hS : 0 ≤ S i := add_nonneg (add_nonneg he2 hz2) hh2
      apply (Real.le_sqrt (norm_nonneg _) hS).mp
      apply (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2
      apply (hsplit i (fun f => ‖f c' - f c‖ ≤ √(S i))).2
      refine ⟨fun b => (norm_le_pi_norm (P.rows k c' n W i - P.rows k c n W i) b).trans ?_, ?_, ?_⟩
      · have h : e i ^ 2 ≤ S i :=
          (le_add_of_nonneg_right hz2).trans (le_add_of_nonneg_right hh2)
        exact Real.le_sqrt_of_sq_le h
      · rw [Real.norm_eq_abs]
        exact Real.abs_le_sqrt ((le_add_of_nonneg_left he2).trans (le_add_of_nonneg_right hh2))
      · rw [Real.norm_eq_abs]
        exact Real.abs_le_sqrt (le_add_of_nonneg_left (add_nonneg he2 hz2))
    calc
      Stab.ms (fun i => ‖P.rows (k + 1) c' n W i - P.rows (k + 1) c n W i‖) ≤ (∑ i, S i) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hsq i) (Nat.cast_nonneg n)
      _ = Stab.ms e + Stab.ms (z c' - z c) + Stab.ms (H c' - H c) := by
        simp only [S, Stab.ms, Pi.sub_apply, sum_add_distrib, add_div]
      _ ≤ Stab.ms e + 8 ^ 2 * (P.scale k ^ 2 * Stab.ms (H c' - H c)) + Stab.ms (H c' - H c) :=
        add_le_add (add_le_add le_rfl hz) le_rfl
      _ = Stab.ms e + Stab.ms (H c' - H c) * gain := by
        dsimp only [gain]
        ring
      _ < ε := by
        linarith only [hold.trans_le (min_le_right _ _), (lt_div_iff₀ hgain).mp hh]

theorem avg_of_close_scalars (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      |P.avg f c' n W - P.avg f c n W| < ε := by
  sorry

end TensorEngine.Programs.OuterAS
