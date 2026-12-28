/- Uniform column moments on balanced profiles by adaptive clipping. -/
import TensorEngine.Proofs.Programs.ClipMom.Gap
import TensorEngine.Proofs.Programs.ClipMom.ProfileLip
import TensorEngine.Proofs.StableDegree.Moments.GVar
import TensorEngine.Proofs.VardimPL.LayerCake

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

section Lemma8

variable {C : Type} {S : Spec C} {N : C → ℕ} {R ν : ℝ}

/-- The empirical mean square of a column is at most its squared Euclidean norm over the balance floor. -/
theorem mom_two_le (hB : Balanced N R ν) (c : C) (x : Fin (N c) → ℝ) : StableDeg.mom 2 x ≤ vn x ^ 2 / ν := by
  have hν : 0 < ν := lt_of_lt_of_le zero_lt_one hB.one_le
  simp only [StableDeg.mom, sq_abs, ← vn_sq]
  exact div_le_div_of_nonneg_left (sq_nonneg _) hν (hB.lower c)

/-- The operator-norm `L^{2a}` bound (`VardimReal/UniformMoments.lean`) as a moment: `E (1 + V)^{4(k+2)} ≤ (1 + K_* + 2√(4(k+2)))^{4(k+2)}`. -/
theorem lintegral_opNormMax_pow_le (hB : Balanced N R ν) {J : ℝ} (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) (k : ℕ) :
    ∫⁻ W, ENNReal.ofReal ((1 + opNormMax S N W) ^ (4 * (k + 2))) ∂law S N ≤
      ENNReal.ofReal ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2))) := by
  have h := eLpNorm_add_opNormMax_le S N hB hJ hJ1 (a := 2 * (k + 2)) (by omega) zero_le_one
  have h2 := lintegral_enorm_pow_le (measurable_const.add (measurable_opNormMax S N))
    (by omega : 2 * (2 * (k + 2)) ≠ 0) h
  have := Kstar_nonneg R J
  rw [← ENNReal.ofReal_pow (by positivity)] at h2
  rw [show 4 * (k + 2) = 2 * (2 * (k + 2)) by ring]
  refine (lintegral_congr fun W => ?_).trans_le h2
  rw [Pi.add_apply, Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _),
    abs_of_nonneg (by linarith [opNormMax_nonneg S N W])]

/-- Clipping gap: `GapRec` at every seed and `E t² Σ τ⁴ ≤ Q` give the column gap a mean square `O(1/t)`. -/
theorem ProfileRun.Executes.mean_square_gap_le {F Y : ProfileRun S N} {T : ℕ} (hx : F.Executes T)
    (hy : Y.Executes T) (hB : Balanced N R ν) {J : ℝ} (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T)
    {ℓ t Q : ℝ} (hℓ : 0 ≤ ℓ) (ht : 0 < t) (hQ0 : 0 ≤ Q) {τ g : (WIdx S N → ℝ) → ℕ → ℝ}
    (h : ∀ W, F.GapRec Y W ν ℓ (τ W) (g W) k)
    (hQ : ∫⁻ W, ENNReal.ofReal (t ^ 2 * ∑ j ∈ range (k + 1), τ W j ^ 4) ∂law S N ≤ ENNReal.ofReal Q) :
    ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 (F.col W k - Y.col W k)) ∂law S N ≤
      ENNReal.ofReal ((1 + ℓ) ^ (2 * (k + 1)) / (2 * t) *
        ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) + ((k : ℝ) + 1) ^ 3 * Q)) := by
  let c := (1 + ℓ) ^ (2 * (k + 1)) / (2 * t)
  let Z (W : WIdx S N → ℝ) := ((k : ℝ) + 1) ^ 3 * (t ^ 2 * ∑ j ∈ range (k + 1), τ W j ^ 4)
  have hν : 0 < ν := lt_of_lt_of_le zero_lt_one hB.one_le
  have hc : 0 ≤ c := by positivity
  have := Kstar_nonneg R J
  have hZ (W : WIdx S N → ℝ) : 0 ≤ Z W := by positivity
  -- Square the solved recursion and split it by AM–GM at weight t.
  have hpt (W : WIdx S N → ℝ) : StableDeg.mom 2 (F.col W k - Y.col W k) ≤
      c * (1 + opNormMax S N W) ^ (4 * (k + 2)) + c * Z W := by
    let A := (1 + opNormMax S N W) ^ (k + 2)
    let s := ∑ j ∈ range (k + 1), τ W j
    have hs : 0 ≤ s := sum_nonneg fun j _ => (h W).τ_nonneg j
    have h4 : s ^ 4 ≤ ((k : ℝ) + 1) ^ 3 * ∑ j ∈ range (k + 1), τ W j ^ 4 := by
      simpa only [card_range, Nat.cast_add, Nat.cast_one] using
        sum_pow_le (range (k + 1)) (fun j _ => (h W).τ_nonneg j) 3
    have hamgm : 2 * t * (A ^ 2 * s ^ 2) ≤ A ^ 4 + t ^ 2 * s ^ 4 := by
      nlinarith only [sq_nonneg (A ^ 2 - t * s ^ 2)]
    calc StableDeg.mom 2 (F.col W k - Y.col W k) ≤ (vn (F.col W k - Y.col W k) / Real.sqrt ν) ^ 2 := by
          rw [div_pow, Real.sq_sqrt hν.le]
          exact mom_two_le hB _ _
      _ ≤ (A * (1 + ℓ) ^ (k + 1) * s) ^ 2 :=
          pow_le_pow_left₀ (div_nonneg (vn_nonneg _) (Real.sqrt_nonneg _)) (hx.col_gap_le hy hk hℓ (h W)) 2
      _ = (1 + ℓ) ^ (2 * (k + 1)) * (A ^ 2 * s ^ 2) := by ring
      _ ≤ (1 + ℓ) ^ (2 * (k + 1)) * ((A ^ 4 + t ^ 2 * s ^ 4) / (2 * t)) := by
          gcongr
          rw [le_div_iff₀ (by positivity)]
          linarith
      _ ≤ (1 + ℓ) ^ (2 * (k + 1)) * ((A ^ 4 + Z W) / (2 * t)) := by
          gcongr
          exact (mul_le_mul_of_nonneg_left h4 (sq_nonneg t)).trans_eq (by ring)
      _ = _ := by
          simp only [c, A, ← pow_mul]
          ring
  have hmeas : Measurable fun W => c * (1 + opNormMax S N W) ^ (4 * (k + 2)) :=
    ((measurable_const.add (measurable_opNormMax S N)).pow_const _).const_mul c
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (hpt W)).trans ((lintegral_ofReal_add_le hmeas
    (fun W => mul_nonneg hc (pow_nonneg (by linarith [opNormMax_nonneg S N W]) _)) (fun W => mul_nonneg hc (hZ W))
    (mul_nonneg hc (by positivity)) (by positivity)
    (lintegral_ofReal_mul_le hc (lintegral_opNormMax_pow_le hB hJ hJ1 k))
    (lintegral_ofReal_mul_le hc (lintegral_ofReal_mul_le (by positivity) hQ))).trans_eq ?_)
  rw [← mul_add]

end Lemma8

variable {I : Type*} {C : Type} {S : I → Spec C} {N : I → C → ℕ} {ν : I → ℝ}
  {F : (t : I) → ProfileRun (S t) (N t)} {Fc : (t : I) → ℝ → ProfileRun (S t) (N t)}
  {T J P : ℕ} {R Λ : ℝ} {D : ℕ → ℝ} {m : ℕ → ℕ}

/-- A single moment table for all profiles and all orders strictly before the current instruction. -/
def PrefixBounds (F : (t : I) → ProfileRun (S t) (N t)) (k : ℕ) (M : ℕ → ℕ → ℝ) : Prop :=
  ∀ t b, b < k → ∀ q, ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W b)) ∂law (S t) (N t) ≤
    ENNReal.ofReal (M b q)

/-- The coefficient of the inverse clipping power after integration over a balanced profile. -/
def profileGapBound (R : ℝ) (J : ℕ) (Λ : ℝ) (P : ℕ) (D : ℕ → ℝ) (m : ℕ → ℕ)
    (M : ℕ → ℕ → ℝ) (k e : ℕ) : ℝ :=
  let s := 2 * (P * (2 * (k + 1)) + e)
  (1 + Λ) ^ (2 * (k + 1)) / 2 * ((1 + Kstar R (J + 1) + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) +
    ((k : ℝ) + 1) ^ 4 * R ^ 2 * |D s| * (1 + ∑ b : Fin k, |M b (m s)|))

variable (hB : ∀ t, Balanced (N t) R (ν t)) (hJ : ∀ t, (S t).M ≤ J)

include hB hJ

section Clipped

variable (hlip : ∀ t (K : ℝ), 1 ≤ K → (Fc t K).BoundedLip T (Λ * K ^ P))
include hlip

/-- Clipped coordinate norm with the operator-event complement integrated under the Gaussian law. -/
theorem clipped_coordinate_norm {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K → ∀ i : Fin (N t ((S t).outputClass k)),
      eLpNorm (fun W => (Fc t K).col W k i) (2 * a : ℕ) (law (S t) (N t)) ≤
        ENNReal.ofReal (B * K ^ (P * (k + 1))) := by
  let H := Kstar R (J + 1)
  let B := lipMAt H Λ (Real.sqrt R * Λ) k a
  refine ⟨max B 0, le_max_right _ _, fun t K hK i => ?_⟩
  have hΛ : 0 ≤ Λ := by simpa using (hlip t 1 le_rfl).nonneg
  have hpow : 1 ≤ K ^ P := one_le_pow₀ hK
  have hs := lipMAt_mul_le (Kstar_nonneg R (J + 1)) hΛ (mul_nonneg (Real.sqrt_nonneg R) hΛ) hpow k a
  refine ((hlip t K hK).clipped_coordinate_norm_le (hB t) (hJ t) hk ha i).trans (ENNReal.ofReal_le_ofReal ?_)
  calc lipMAt H (Λ * K ^ P) (Real.sqrt R * (Λ * K ^ P)) k a ≤ B * K ^ (P * (k + 1)) := by
        simpa only [B, H, mul_assoc, pow_mul] using hs
    _ ≤ max B 0 * K ^ (P * (k + 1)) :=
      mul_le_mul_of_nonneg_right (le_max_left _ _) (pow_nonneg (zero_le_one.trans hK) _)

/-- Averaging the clipped coordinate estimate preserves its uniform constant. -/
theorem clipped_col_moment {k : ℕ} (hk : k < T) {q : ℕ} (hq : 1 ≤ q) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom (4 * q) ((Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (B * K ^ (4 * q * (P * (k + 1)))) := by
  -- Choose the coordinate constant at order 4q before fixing the profile or clipping level.
  obtain ⟨A, hA, hcoord⟩ := clipped_coordinate_norm hB hJ hlip hk (a := 2 * q) (by omega)
  rw [show 2 * (2 * q) = 4 * q by omega] at hcoord
  refine ⟨A ^ (4 * q), pow_nonneg hA _, fun t K hK => ?_⟩
  let n := N t ((S t).outputClass k)
  let c := A * K ^ (P * (k + 1))
  have hc : 0 ≤ c := mul_nonneg hA (pow_nonneg (zero_le_one.trans hK) _)
  have hn : 0 < n := (hB t).pos _
  have hnℝ : (0 : ℝ) < n := by exact_mod_cast hn
  have hn' : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  have hm := (hlip t K hK).meas k hk
  -- Express the empirical moment as a sum of nonnegative powers divided by the width.
  have hpt (W : WIdx (S t) (N t) → ℝ) :
      ENNReal.ofReal (StableDeg.mom (4 * q) ((Fc t K).col W k)) =
        (∑ i : Fin n, ‖(Fc t K).col W k i‖ₑ ^ (4 * q)) * (n : ℝ≥0∞)⁻¹ := by
    let x : Fin n → ℝ := (Fc t K).col W k
    change ENNReal.ofReal ((∑ i : Fin n, |x i| ^ (4 * q)) / (n : ℝ)) =
      (∑ i : Fin n, ‖x i‖ₑ ^ (4 * q)) * (n : ℝ≥0∞)⁻¹
    rw [ENNReal.ofReal_div_of_pos hnℝ, ENNReal.ofReal_natCast n, div_eq_mul_inv,
      ENNReal.ofReal_sum_of_nonneg (fun i _ => pow_nonneg (abs_nonneg (x i)) (4 * q))]
    -- Both sums have the same width factor, so it suffices to identify each coordinate power.
    apply congrArg (fun z : ℝ≥0∞ => z * (n : ℝ≥0∞)⁻¹)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_pow (abs_nonneg (x i))]
  -- Integrate the finite sum and apply the coordinate moment bound termwise.
  simp_rw [hpt]
  rw [lintegral_mul_const' _ _ (ENNReal.inv_ne_top.2 hn'),
    lintegral_finsetSum _ fun i _ => (hm i).enorm.pow_const _]
  calc
    _ ≤ (∑ _i : Fin n, ENNReal.ofReal c ^ (4 * q)) * (n : ℝ≥0∞)⁻¹ := by
      gcongr with i _
      exact lintegral_enorm_pow_le (hm i) (by omega) (hcoord t K hK i)
    -- All n summands have the same bound, so the positive width cancels.
    _ = ENNReal.ofReal (c ^ (4 * q)) := by
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm, ← mul_assoc,
        ENNReal.inv_mul_cancel hn' (ENNReal.natCast_ne_top n), one_mul, ENNReal.ofReal_pow hc]
    _ = _ := by
      dsimp only [c]
      rw [mul_pow, ← pow_mul, Nat.mul_comm (P * (k + 1)) (4 * q)]

end Clipped

variable (hc : ∀ t, (F t).Clipping (Fc t) T Λ P D m)
include hc

/-- The clipping gap with the operator and predecessor moment contributions explicit. -/
theorem mean_square_col_gap_le {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (e : ℕ) :
    ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (profileGapBound R J Λ P D m M k e / K ^ e) := by
  let u := P * (2 * (k + 1)) + e
  let s := 2 * u
  let q := m s
  let d := |D s|
  intro t K hK
  have hK₀ : 0 < K := lt_of_lt_of_le zero_lt_one hK
  have hR := zero_le_one.trans (hB t).R_one_le
  have hν : 0 < Real.sqrt (ν t) := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one (hB t).one_le)
  have hΛ : 0 ≤ Λ := by simpa using ((hc t).clipped 1 le_rfl).nonneg
  have hY := (hc t).clipped K hK
  let moment := fun (b : ℕ) (W : WIdx (S t) (N t) → ℝ) => StableDeg.mom q ((F t).col W b)
  -- The local defect is the clipped input's error on the original prefix; no scalar is read separately.
  let τ (W : WIdx (S t) (N t) → ℝ) (j : ℕ) := rowNorm (N t) ((S t).inputClass j)
    ((F t).input j ((F t).paddedHistory W j) - (Fc t K).input j ((F t).paddedHistory W j)) / Real.sqrt (ν t)
  have hτ (W : WIdx (S t) (N t) → ℝ) (j : ℕ) : 0 ≤ τ W j := div_nonneg (norm_nonneg _) hν.le
  have hrec (W : WIdx (S t) (N t) → ℝ) : (F t).GapRec (Fc t K) W (ν t) (Λ * K ^ P) (τ W) (fun _ => 0) k := by
    refine ⟨hτ W, fun _ => le_rfl, fun j hj => ?_, fun j _ => add_nonneg (hτ W j)
      (mul_nonneg hY.nonneg (sum_nonneg fun l _ => add_nonneg (div_nonneg (vn_nonneg _) hν.le) le_rfl))⟩
    let x := (F t).input j ((F t).paddedHistory W j)
    let z := (Fc t K).input j ((F t).paddedHistory W j)
    let y := (Fc t K).input j ((Fc t K).paddedHistory W j)
    let gap (l : ℕ) := vn ((F t).col W l - (Fc t K).col W l)
    -- Restricting a padded history to its own class recovers that column exactly.
    have hhist (b : Fin j) : rowNorm (N t) ((S t).outputClass b)
        ((F t).paddedHistory W j b - (Fc t K).paddedHistory W j b) = gap b := by
      change vn (fun i : Fin (N t ((S t).outputClass b)) => eg ((F t).col W b) i - eg ((Fc t K).col W b) i) =
        vn ((F t).col W b - (Fc t K).col W b)
      apply congrArg vn
      funext i
      simp only [eg, dite_eq_left i.isLt, Pi.sub_apply]
    have hlip : rowNorm (N t) ((S t).inputClass j) (z - y) ≤ Λ * K ^ P * ∑ l ∈ range j, gap l := by
      rw [← Fin.sum_univ_eq_sum_range gap]
      simpa only [hhist] using hY.lip j (hj.trans_lt hk) ((F t).paddedHistory W j) ((Fc t K).paddedHistory W j)
    have hsplit : rowNorm (N t) ((S t).inputClass j) (x - y) ≤
        rowNorm (N t) ((S t).inputClass j) (x - z) + rowNorm (N t) ((S t).inputClass j) (z - y) :=
      vn_sub_le (fun i : Fin (N t ((S t).inputClass j)) => x i) (fun i => z i) (fun i => y i)
    calc _ ≤ (rowNorm (N t) ((S t).inputClass j) (x - z) + Λ * K ^ P * ∑ l ∈ range j, gap l) /
          Real.sqrt (ν t) :=
          div_le_div_of_nonneg_right (hsplit.trans (add_le_add le_rfl hlip)) hν.le
      _ = _ := by
          rw [add_div, mul_div_assoc, sum_div]
          simp only [τ, gap, add_zero]
          rfl
  -- Each defect costs `R²` in the floor's normalisation and reads only a subprefix of the table's columns.
  have hdef (W : WIdx (S t) (N t) → ℝ) : (K ^ u) ^ 2 * ∑ j ∈ range (k + 1), τ W j ^ 4 ≤
      (((k : ℝ) + 1) * R ^ 2 * d) * 1 + ∑ b : Fin k, (((k : ℝ) + 1) * R ^ 2 * d) * moment b W := by
    have hterm (j : ℕ) (hj : j ∈ range (k + 1)) :
        (K ^ u) ^ 2 * τ W j ^ 4 ≤ R ^ 2 * d * (1 + ∑ b : Fin k, moment b W) := by
      have hjk : j ≤ k := Nat.lt_succ_iff.mp (mem_range.mp hj)
      have hprefix : (∑ b : Fin j, moment b W) ≤ ∑ b : Fin k, moment b W := by
        rw [Fin.sum_univ_eq_sum_range (fun b => moment b W) j, Fin.sum_univ_eq_sum_range (fun b => moment b W) k]
        exact sum_le_sum_of_subset_of_nonneg (range_mono hjk) fun _ _ _ => StableDeg.mom_nonneg _ _
      let c := (S t).inputClass j
      have hn : 0 < Real.sqrt (N t c) := Real.sqrt_pos.2 (by exact_mod_cast (hB t).pos c)
      -- The input width is at most `R ν`, so the floor normalisation costs `√R` against the RMS.
      let rms := rowSize (N t) c
        ((F t).input j ((F t).paddedHistory W j) - (Fc t K).input j ((F t).paddedHistory W j))
      have hs : Real.sqrt (N t c) / Real.sqrt (ν t) ≤ Real.sqrt R := by
        rw [div_le_iff₀ hν, ← Real.sqrt_mul hR]
        exact Real.sqrt_le_sqrt ((hB t).upper c)
      have hwidth : τ W j ≤ rms * Real.sqrt R := calc
        τ W j = rms * (Real.sqrt (N t c) / Real.sqrt (ν t)) := by
          simp only [τ, rms, rowSize]
          field_simp
          rfl
        _ ≤ _ := mul_le_mul_of_nonneg_left hs (div_nonneg (norm_nonneg _) hn.le)
      have hx := (hc t).defect s K hK j (hjk.trans_lt hk) W
      have hR4 : Real.sqrt R ^ 4 = R ^ 2 := by rw [show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt hR]
      have h4 : τ W j ^ 4 ≤ R ^ 2 * rms ^ 4 :=
        (pow_le_pow_left₀ (hτ W j) hwidth 4).trans_eq (by rw [mul_pow, hR4, mul_comm])
      have hKs : (K ^ u) ^ 2 = K ^ s := by rw [← pow_mul, Nat.mul_comm]
      calc (K ^ u) ^ 2 * τ W j ^ 4 ≤ K ^ s * (R ^ 2 * (D s / K ^ s * (1 + ∑ b : Fin j, moment b W))) := by
            rw [hKs]
            exact mul_le_mul_of_nonneg_left (h4.trans (mul_le_mul_of_nonneg_left hx (sq_nonneg R)))
              (pow_nonneg hK₀.le s)
        _ = R ^ 2 * D s * (1 + ∑ b : Fin j, moment b W) := by
            field_simp
        _ ≤ R ^ 2 * d * (1 + ∑ b : Fin k, moment b W) :=
            mul_le_mul (mul_le_mul_of_nonneg_left (le_abs_self _) (sq_nonneg R)) (add_le_add le_rfl hprefix)
              (add_nonneg zero_le_one (sum_nonneg fun _ _ => StableDeg.mom_nonneg _ _)) (by positivity)
    calc (K ^ u) ^ 2 * ∑ j ∈ range (k + 1), τ W j ^ 4 = ∑ j ∈ range (k + 1), (K ^ u) ^ 2 * τ W j ^ 4 :=
          mul_sum _ _ _
      _ ≤ ∑ _j ∈ range (k + 1), R ^ 2 * d * (1 + ∑ b : Fin k, moment b W) := sum_le_sum hterm
      _ = _ := by
        rw [sum_const, card_range, nsmul_eq_mul, ← mul_sum]
        push_cast
        ring
  have hQ := lintegral_ofReal_le (ι := Fin k) (μ := law (S t) (N t)) univ
    (g₀ := fun _ => 1) (g := fun b => moment b.val) (c := fun _ => ((k : ℝ) + 1) * R ^ 2 * d)
    (b₀ := 1) (b := fun b => |M b.val q|) (by positivity) zero_le_one (fun _ => by positivity)
    (fun _ => abs_nonneg _) measurable_const
    (fun b => StableDeg.measurable_mom q (measurable_pi_iff.2 ((hc t).meas b (b.isLt.trans hk))))
    (fun _ => zero_le_one) (fun _ _ => StableDeg.mom_nonneg _ _) hdef
    (by simp)
    (fun b _ => (hM t b b.isLt q).trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
  have hJ' : ((S t).M : ℝ) ≤ (J : ℝ) + 1 :=
    (show ((S t).M : ℝ) ≤ (J : ℝ) by exact_mod_cast hJ t).trans (by linarith)
  have hJ₁ : (1 : ℝ) ≤ J + 1 := by linarith [Nat.cast_nonneg (α := ℝ) J]
  have h8 := (hc t).toExecutes.mean_square_gap_le hY.toExecutes (hB t) hJ' hJ₁ hk
    (mul_nonneg hΛ (pow_nonneg hK₀.le P)) (pow_pos hK₀ u) (by positivity) hrec hQ
  refine h8.trans (ENNReal.ofReal_le_ofReal ?_)
  -- Move the clipped Lipschitz constant's `K^P` per instruction into the weight `K^u`, leaving `K^(-e)`.
  have hbase : 1 + Λ * K ^ P ≤ (1 + Λ) * K ^ P := by nlinarith only [one_le_pow₀ hK (n := P), hΛ]
  have hpow : (1 + Λ * K ^ P) ^ (2 * (k + 1)) ≤ (1 + Λ) ^ (2 * (k + 1)) * K ^ (P * (2 * (k + 1))) := by
    rw [pow_mul K P, ← mul_pow]
    exact pow_le_pow_left₀ (by positivity) hbase _
  have := Kstar_nonneg R ((J : ℝ) + 1)
  calc _ ≤ (1 + Λ) ^ (2 * (k + 1)) * K ^ (P * (2 * (k + 1))) / (2 * K ^ u) *
        ((1 + Kstar R ((J : ℝ) + 1) + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) +
          ((k : ℝ) + 1) ^ 3 * (((k : ℝ) + 1) * R ^ 2 * d * 1 +
            ∑ b : Fin k, ((k : ℝ) + 1) * R ^ 2 * d * |M b q|)) := by
        gcongr
    _ = _ := by
        simp only [profileGapBound, u, pow_add, ← mul_sum]
        field_simp
        ring

/-- The clipping gap with arbitrary inverse powers of the level and constants uniform over the family. -/
theorem mean_square_col_gap {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (e : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (B / K ^ e) := by
  let B := profileGapBound R J Λ P D m M k e
  refine ⟨max B 0, le_max_right _ _, fun t K hK => ?_⟩
  exact (mean_square_col_gap_le hB hJ hc hk hM e t K hK).trans (ENNReal.ofReal_le_ofReal
    (div_le_div_of_nonneg_right (le_max_left B 0) (pow_nonneg (zero_le_one.trans hK) e)))

/-- The column moment bound at one instruction, including the zeroth moment. -/
theorem profile_moment_step {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (q : ℕ) :
    ∃ B : ℝ, ∀ t, ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W k)) ∂law (S t) (N t) ≤
      ENNReal.ofReal B := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · refine ⟨1, fun t => ?_⟩
    have hn : (N t ((S t).outputClass k) : ℝ) ≠ 0 := by exact_mod_cast ((hB t).pos _).ne'
    simp only [StableDeg.mom, pow_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      div_self hn, lintegral_const, measure_univ, le_refl]
  let a := P * (k + 1) + 1
  obtain ⟨B, hB₀, hclip⟩ := clipped_col_moment hB hJ (fun t => (hc t).clipped) hk hq
  obtain ⟨E, hE, hgap⟩ := mean_square_col_gap hB hJ hc hk hM (2 * a * (q + 1))
  refine ⟨1 + 2 ^ (4 * q) * B + 4 * q / 3 * E, fun t => ?_⟩
  let n := N t ((S t).outputClass k)
  have : Nonempty (Fin n) := ⟨⟨0, (hB t).pos _⟩⟩
  have h := adaptive_clipping_closes_moments (μ := law (S t) (N t)) (ι := Fin n)
    (a := a) (P := P * (k + 1)) hq (Nat.succ_pos _) (Nat.le_succ _) hB₀ hE
    (y := fun i W => (F t).col W k i) (z := fun K i W => (Fc t (max K 1)).col W k i)
    ((hc t).meas k hk) (fun K => ((hc t).clipped (max K 1) (le_max_right K 1)).meas k hk)
    (fun K hK => by simpa only [max_eq_left hK, Fintype.card_fin, StableDeg.mom] using hclip t K hK)
    (fun K hK => by
      simpa only [max_eq_left hK, Fintype.card_fin, StableDeg.mom, Pi.sub_apply, sq_abs] using hgap t K hK)
  simpa only [StableDeg.mom, Fintype.card_fin] using h

/-- One column moment table for the whole family of balanced profiles. -/
theorem profile_moment_tables : ∀ k < T, ∀ q, ∃ B : ℝ, ∀ t,
    ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W k)) ∂law (S t) (N t) ≤ ENNReal.ofReal B := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! M hM using fun b (hb : b < k) => ih b hb (hb.trans hk)
    exact profile_moment_step hB hJ hc hk (M := M) fun t b hb q => hM b hb q t

#print axioms mean_square_col_gap_le
#print axioms profile_moment_tables

end TensorEngine.Programs.ClipMom
