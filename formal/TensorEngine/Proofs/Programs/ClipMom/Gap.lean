/- Clipping moments, the clipping gap (P71 Lemma 8): an input map is `Clippable` when a family of bounded Lipschitz
   maps (`BLip`, constants polynomial in the level K) approximates it with a defect O(K^-s) for every s, bounded by
   the moments of the earlier G-vars. The gap between the program and its clipped version obeys a causal recursion
   driven by the defects on the original G-vars (`gap_sq_le`), so its mean square is O(K^-e) for every e once the
   earlier G-vars have width-uniform moments (`lintegral_gap_le`). -/
import TensorEngine.Proofs.Programs.ClipMom.Lip

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

/-- X is approximated by the bounded Lipschitz maps Xc K (K ≥ 1) on the inputs before T: constants Λ K^P, defect
    O(K^-s) for every s, bounded by the moments of the earlier G-vars. -/
structure Clippable (X : GenX.InMap) (Xc : ℝ → GenX.InMap) (T : ℕ) (Λ : ℝ) (P : ℕ) : Prop where
  clipped : ∀ K : ℝ, 1 ≤ K → BLip (Xc K) T (Λ * K ^ P) (Λ * K ^ P)
  meas : GenX.Meas X
  defect : ∀ s : ℕ, ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ K : ℝ, 1 ≤ K → ∀ n a, a < T → ∀ G : Fin n → Fin a → ℝ,
    ((∑ j, (X a G j - Xc K a G j) ^ 2) / n) ^ 2 ≤ C / K ^ s * (1 + ∑ b, (∑ i, |G i b| ^ m) / n)

/-- Integrating a pointwise bound c₀ g₀ + Σ c_i g_i term by term. -/
lemma lintegral_ofReal_le {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g₀ : Ω → ℝ} {g : ι → Ω → ℝ}
    (s : Finset ι) {c₀ b₀ : ℝ} {c b : ι → ℝ} (hc₀ : 0 ≤ c₀) (hb₀ : 0 ≤ b₀) (hc : ∀ i, 0 ≤ c i)
    (hb : ∀ i, 0 ≤ b i) (hg₀ : Measurable g₀) (hg : ∀ i, Measurable (g i)) (h0 : ∀ ω, 0 ≤ g₀ ω)
    (hpos : ∀ i ω, 0 ≤ g i ω) (hf : ∀ ω, f ω ≤ c₀ * g₀ ω + ∑ i ∈ s, c i * g i ω)
    (hI₀ : ∫⁻ ω, ENNReal.ofReal (g₀ ω) ∂μ ≤ ENNReal.ofReal b₀)
    (hI : ∀ i ∈ s, ∫⁻ ω, ENNReal.ofReal (g i ω) ∂μ ≤ ENNReal.ofReal (b i)) :
    ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal (c₀ * b₀ + ∑ i ∈ s, c i * b i) := by
  have hpt : ∀ ω, ENNReal.ofReal (f ω) ≤
      ENNReal.ofReal c₀ * ENNReal.ofReal (g₀ ω) + ∑ i ∈ s, ENNReal.ofReal (c i) * ENNReal.ofReal (g i ω) :=
    fun ω => by
      refine (ENNReal.ofReal_le_ofReal (hf ω)).trans_eq ?_
      rw [ENNReal.ofReal_add (mul_nonneg hc₀ (h0 ω)) (sum_nonneg fun i _ => mul_nonneg (hc i) (hpos i ω)),
        ENNReal.ofReal_mul hc₀, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (hc i) (hpos i ω)]
      simp only [ENNReal.ofReal_mul (hc _)]
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_left (hg₀.ennreal_ofReal.const_mul _),
    lintegral_finsetSum _ fun i _ => ((hg i).ennreal_ofReal.const_mul _), lintegral_const_mul _ hg₀.ennreal_ofReal]
  simp only [lintegral_const_mul _ (hg _).ennreal_ofReal]
  rw [ENNReal.ofReal_add (mul_nonneg hc₀ hb₀) (sum_nonneg fun i _ => mul_nonneg (hc i) (hb i)),
    ENNReal.ofReal_mul hc₀, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (hc i) (hb i)]
  simp only [ENNReal.ofReal_mul (hc _)]
  gcongr with i hi
  exact hI i hi

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {X Y : GenX.InMap} {T : ℕ} {ℓ β : ℝ}

/-- The defect of input l on the program's own G-vars, in Euclidean norm. -/
def defect (mat : ℕ → Fin M) (tr : ℕ → Bool) (X Y : GenX.InMap) {n : ℕ} (W : Seed mat tr n) (l : ℕ) : ℝ :=
  vn (X l (GenX.gvarsT mat tr X n l (mats mat tr W)) - Y l (GenX.gvarsT mat tr X n l (mats mat tr W)))

/-- **P71 Lemma 8, pathwise**: the mean-square gap of G-var k is at most the defects of the inputs up to k, times
    a power of the operator norm and of the Lipschitz constant. -/
lemma gap_sq_le (hY : BLip Y T ℓ β) {n : ℕ} (W : Seed mat tr n) {k : ℕ} (hk : k < T) :
    (∑ i, (col mat tr X n W k i - col mat tr Y n W k i) ^ 2) / n ≤
      (k + 1) * (1 + ℓ) ^ (2 * k) *
        ∑ l ∈ range (k + 1), (1 + opMax mat tr W) ^ (2 * (k + 1)) * (defect mat tr X Y W l ^ 2 / n) := by
  set V := opMax mat tr W
  have hV : 0 ≤ V := opNormMax_nonneg _ _ W
  have hℓ := hY.ℓ_nonneg
  set A := V * ∑ l ∈ range (k + 1), defect mat tr X Y W l
  have hδ : ∀ l, 0 ≤ defect mat tr X Y W l := fun l => vn_nonneg _
  have hrec : vn (col mat tr X n W k - col mat tr Y n W k) ≤ A * (1 + V * ℓ) ^ k := by
    refine rec_bound (e := fun j => vn (col mat tr X n W j - col mat tr Y n W j)) (mul_nonneg hV hℓ)
      fun j hj => ?_
    have hjT : j < T := lt_of_le_of_lt hj hk
    show vn (col mat tr X n W j - col mat tr Y n W j) ≤ _
    rw [col_eq, col_eq, act_sub]
    refine (vn_act_le W j _).trans ?_
    have h1 := vn_sub_le (X j (GenX.gvarsT mat tr X n j (mats mat tr W)))
      (Y j (GenX.gvarsT mat tr X n j (mats mat tr W))) (Y j (GenX.gvarsT mat tr Y n j (mats mat tr W)))
    have h2 := hY.lip n j hjT (GenX.gvarsT mat tr X n j (mats mat tr W)) (GenX.gvarsT mat tr Y n j (mats mat tr W))
    rw [sum_stage_gap] at h2
    have h3 : defect mat tr X Y W j ≤ ∑ l ∈ range (k + 1), defect mat tr X Y W l :=
      single_le_sum (fun l _ => hδ l) (mem_range.2 (Nat.lt_succ_of_le hj))
    have h4 := mul_le_mul_of_nonneg_left (h1.trans (add_le_add h3 h2)) hV
    unfold defect at h3
    calc V * vn (X j (GenX.gvarsT mat tr X n j (mats mat tr W)) - Y j (GenX.gvarsT mat tr Y n j (mats mat tr W)))
        ≤ V * (∑ l ∈ range (k + 1), defect mat tr X Y W l +
            ℓ * ∑ l ∈ range j, vn (col mat tr X n W l - col mat tr Y n W l)) := h4
      _ = A + V * ℓ * ∑ l ∈ range j, vn (col mat tr X n W l - col mat tr Y n W l) := by ring
  have hS : (∑ l ∈ range (k + 1), defect mat tr X Y W l) ^ 2 ≤
      (k + 1) * ∑ l ∈ range (k + 1), defect mat tr X Y W l ^ 2 := by
    have := sum_mul_sq_le_sq_mul_sq (range (k + 1)) (fun _ => (1 : ℝ)) fun l => defect mat tr X Y W l
    simpa using this
  have hVℓ : V ^ 2 * (1 + V * ℓ) ^ (2 * k) ≤ (1 + V) ^ (2 * (k + 1)) * (1 + ℓ) ^ (2 * k) := by
    have e1 : V ^ 2 ≤ (1 + V) ^ 2 := pow_le_pow_left₀ hV (by linarith) 2
    have e2 : (1 + V * ℓ) ^ (2 * k) ≤ ((1 + V) * (1 + ℓ)) ^ (2 * k) :=
      pow_le_pow_left₀ (by positivity) (by nlinarith) _
    calc V ^ 2 * (1 + V * ℓ) ^ (2 * k) ≤ (1 + V) ^ 2 * ((1 + V) * (1 + ℓ)) ^ (2 * k) :=
          mul_le_mul e1 e2 (by positivity) (by positivity)
      _ = (1 + V) ^ (2 * (k + 1)) * (1 + ℓ) ^ (2 * k) := by
        rw [mul_pow]
        ring
  have e : (∑ i, (col mat tr X n W k i - col mat tr Y n W k i) ^ 2) =
      vn (col mat tr X n W k - col mat tr Y n W k) ^ 2 := (vn_sq _).symm
  rw [e]
  have hsq : vn (col mat tr X n W k - col mat tr Y n W k) ^ 2 ≤ (A * (1 + V * ℓ) ^ k) ^ 2 :=
    pow_le_pow_left₀ (vn_nonneg _) hrec 2
  have key : vn (col mat tr X n W k - col mat tr Y n W k) ^ 2 ≤
      (k + 1) * (1 + ℓ) ^ (2 * k) * ((1 + V) ^ (2 * (k + 1)) * ∑ l ∈ range (k + 1), defect mat tr X Y W l ^ 2) := by
    refine hsq.trans ?_
    calc (A * (1 + V * ℓ) ^ k) ^ 2
        = V ^ 2 * (1 + V * ℓ) ^ (2 * k) * (∑ l ∈ range (k + 1), defect mat tr X Y W l) ^ 2 := by
          simp only [A]
          ring
      _ ≤ (1 + V) ^ (2 * (k + 1)) * (1 + ℓ) ^ (2 * k) *
            ((k + 1) * ∑ l ∈ range (k + 1), defect mat tr X Y W l ^ 2) :=
          mul_le_mul hVℓ hS (by positivity) (by positivity)
      _ = _ := by ring
  have hn := Nat.cast_nonneg (α := ℝ) n
  calc vn (col mat tr X n W k - col mat tr Y n W k) ^ 2 / n
      ≤ (k + 1) * (1 + ℓ) ^ (2 * k) * ((1 + V) ^ (2 * (k + 1)) *
          ∑ l ∈ range (k + 1), defect mat tr X Y W l ^ 2) / n := div_le_div_of_nonneg_right key hn
    _ = _ := by
        rw [mul_sum, mul_sum, mul_sum, sum_div]
        refine sum_congr rfl fun l _ => ?_
        ring

/-- The column moments of a stage-l array are G-var moments. -/
lemma stage_mom_le {n l k : ℕ} (hl : l ≤ k) (W : Seed mat tr n) (m : ℕ) :
    ∑ b : Fin l, (∑ i, |GenX.gvarsT mat tr X n l (mats mat tr W) i b| ^ m) / n ≤
      ∑ b ∈ range k, (∑ i, |col mat tr X n W b i| ^ m) / n := by
  have e : ∑ b : Fin l, (∑ i, |GenX.gvarsT mat tr X n l (mats mat tr W) i b| ^ m) / n =
      ∑ b ∈ range l, (∑ i, |col mat tr X n W b i| ^ m) / n := by
    rw [← Fin.sum_univ_eq_sum_range (fun b => (∑ i, |col mat tr X n W b i| ^ m) / n)]
    simp only [stage_col]
  rw [e]
  exact sum_le_sum_of_subset_of_nonneg (range_mono hl) fun _ _ _ => by positivity

/-- AM–GM with weight t: x y ≤ t x² / 2 + y² / (2 t). -/
lemma mul_le_amgm {x y t : ℝ} (ht : 0 < t) : x * y ≤ t / 2 * x ^ 2 + y ^ 2 / (2 * t) := by
  have e : t / 2 * x ^ 2 + y ^ 2 / (2 * t) - x * y = (t * x - y) ^ 2 / (2 * t) := by
    field_simp
    ring
  have : 0 ≤ (t * x - y) ^ 2 / (2 * t) := by positivity
  linarith

variable {Xc : ℝ → GenX.InMap} {Λ : ℝ} {P : ℕ}

/-- The pathwise gap bound with the defects bounded by the earlier moments (level K, defect order 2s). -/
lemma gap_pt_le (h : Clippable X Xc T Λ P) {C : ℝ} {m s : ℕ} (hC : 0 ≤ C)
    (hdef : ∀ K : ℝ, 1 ≤ K → ∀ n a, a < T → ∀ G : Fin n → Fin a → ℝ,
      ((∑ j, (X a G j - Xc K a G j) ^ 2) / n) ^ 2 ≤ C / K ^ (2 * s) * (1 + ∑ b, (∑ i, |G i b| ^ m) / n))
    {K : ℝ} (hK : 1 ≤ K) {n : ℕ} (W : Seed mat tr n) {k : ℕ} (hk : k < T) :
    (∑ i, (col mat tr X n W k i - col mat tr (Xc K) n W k i) ^ 2) / n ≤
      (k + 1) ^ 2 * (1 + Λ * K ^ P) ^ (2 * k) / (2 * K ^ s) *
        ((1 + C) * (1 + opMax mat tr W) ^ (4 * (k + 1)) +
          C * ∑ b ∈ range k, (∑ i, |col mat tr X n W b i| ^ m) / n) := by
  have hY := h.clipped K hK
  have hKs : 0 < K ^ s := pow_pos (by linarith) s
  set V := opMax mat tr W
  have hV : 0 ≤ V := opNormMax_nonneg _ _ W
  set F := ∑ b ∈ range k, (∑ i, |col mat tr X n W b i| ^ m) / n
  have hF : 0 ≤ F := sum_nonneg fun _ _ => by positivity
  have hV1 : 1 ≤ (1 + V) ^ (4 * (k + 1)) := one_le_pow₀ (by linarith)
  have hterm : ∀ l ∈ range (k + 1), (1 + V) ^ (2 * (k + 1)) * (defect mat tr X (Xc K) W l ^ 2 / n) ≤
      1 / (2 * K ^ s) * ((1 + V) ^ (4 * (k + 1)) + C * (1 + F)) := fun l hl => by
    have hlk : l ≤ k := Nat.lt_succ_iff.1 (mem_range.1 hl)
    have hd : (defect mat tr X (Xc K) W l ^ 2 / n) ^ 2 ≤ C / K ^ (2 * s) * (1 + F) := by
      have h1 := hdef K hK n l (lt_of_le_of_lt hlk hk) (GenX.gvarsT mat tr X n l (mats mat tr W))
      unfold defect
      rw [vn_sq]
      refine h1.trans (mul_le_mul_of_nonneg_left (add_le_add_right (stage_mom_le hlk W m) 1) (by positivity))
    refine (mul_le_amgm (one_div_pos.2 hKs)).trans ?_
    calc 1 / K ^ s / 2 * ((1 + V) ^ (2 * (k + 1))) ^ 2 + (defect mat tr X (Xc K) W l ^ 2 / n) ^ 2 / (2 * (1 / K ^ s))
        ≤ 1 / K ^ s / 2 * ((1 + V) ^ (2 * (k + 1))) ^ 2 + C / K ^ (2 * s) * (1 + F) / (2 * (1 / K ^ s)) := by
          gcongr
      _ = 1 / (2 * K ^ s) * ((1 + V) ^ (4 * (k + 1)) + C * (1 + F)) := by
          rw [← pow_mul, pow_mul K 2 s]
          field_simp
          ring_nf
  refine (gap_sq_le hY W hk).trans ?_
  calc (k + 1) * (1 + Λ * K ^ P) ^ (2 * k) *
        ∑ l ∈ range (k + 1), (1 + V) ^ (2 * (k + 1)) * (defect mat tr X (Xc K) W l ^ 2 / n)
      ≤ (k + 1) * (1 + Λ * K ^ P) ^ (2 * k) *
        ∑ _l ∈ range (k + 1), 1 / (2 * K ^ s) * ((1 + V) ^ (4 * (k + 1)) + C * (1 + F)) := by
        have := hY.ℓ_nonneg
        exact mul_le_mul_of_nonneg_left (sum_le_sum hterm) (by positivity)
    _ = (k + 1) ^ 2 * (1 + Λ * K ^ P) ^ (2 * k) / (2 * K ^ s) * ((1 + V) ^ (4 * (k + 1)) + C + C * F) := by
        rw [sum_const, card_range, nsmul_eq_mul]
        push_cast
        field_simp
        ring
    _ ≤ _ := by
        have := hY.ℓ_nonneg
        gcongr
        nlinarith

variable (mat tr) in
/-- The operator norm has width-uniform moments. -/
lemma lintegral_opMax_pow_le {n : ℕ} (hn : 1 ≤ n) (k : ℕ) :
    ∫⁻ W, ENNReal.ofReal ((1 + opMax mat tr W) ^ (4 * (k + 1))) ∂sLaw mat tr n ≤
      ENNReal.ofReal ((1 + Kstar 1 (M + 1) + 2 * Real.sqrt (2 * (2 * (k + 1) : ℕ))) ^ (4 * (k + 1))) := by
  have hB : Balanced (ProgramsModes.wd n) 1 n := Balanced.const hn
  have hJ : ((S0 mat tr).M : ℝ) ≤ M + 1 := by
    show (M : ℝ) ≤ M + 1
    linarith
  have hJ1 : (1 : ℝ) ≤ M + 1 := by linarith [Nat.cast_nonneg (α := ℝ) M]
  have h := eLpNorm_add_opNormMax_le (S0 mat tr) (ProgramsModes.wd n) hB hJ hJ1 (a := 2 * (k + 1)) (by omega)
    zero_le_one
  have h2 := lintegral_enorm_pow_le (P := sLaw mat tr n) (measurable_const.add (measurable_opNormMax _ _))
    (by omega : 2 * (2 * (k + 1)) ≠ 0) h
  have e : 2 * (2 * (k + 1)) = 4 * (k + 1) := by ring
  have hKs := Kstar_nonneg 1 (M + 1)
  rw [e, ← ENNReal.ofReal_pow (by positivity)] at h2
  refine (lintegral_congr fun W => ?_).trans_le h2
  have hV : 0 ≤ 1 + opMax mat tr W := by linarith [opNormMax_nonneg (S0 mat tr) (ProgramsModes.wd n) W]
  rw [Pi.add_apply, Real.enorm_eq_ofReal hV, ENNReal.ofReal_pow hV]

/-- **P71 Lemma 8**: once the G-vars before k have width-uniform moment tables, the mean-square clipping gap of
    G-var k is O(K^-e) for every e, uniformly in the width. -/
theorem lintegral_gap_le (h : Clippable X Xc T Λ P) {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ}
    (hMo : ∀ n, 1 ≤ n → ∀ b < k, ∀ m, ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr X n W b i| ^ m) / n)
      ∂sLaw mat tr n ≤ ENNReal.ofReal (Mo b m))
    (e : ℕ) : ∃ C₂ : ℝ, 0 ≤ C₂ ∧ ∀ K : ℝ, 1 ≤ K → ∀ n, 1 ≤ n →
      ∫⁻ W, ENNReal.ofReal ((∑ i, (col mat tr X n W k i - col mat tr (Xc K) n W k i) ^ 2) / n) ∂sLaw mat tr n ≤
        ENNReal.ofReal (C₂ / K ^ e) := by
  set s := P * (2 * k) + e
  obtain ⟨C, m, hC, hdef⟩ := h.defect (2 * s)
  have hΛ : 0 ≤ Λ := by simpa using (h.clipped 1 le_rfl).ℓ_nonneg
  have hKs := Kstar_nonneg 1 (M + 1)
  set Op := (1 + Kstar 1 (M + 1) + 2 * Real.sqrt (2 * (2 * (k + 1) : ℕ))) ^ (4 * (k + 1))
  have hOp : 0 ≤ Op := by positivity
  set H := ∑ b ∈ range k, max (Mo b m) 0
  have hH : 0 ≤ H := sum_nonneg fun _ _ => le_max_right _ _
  refine ⟨(k + 1) ^ 2 * (1 + Λ) ^ (2 * k) / 2 * ((1 + C) * Op + C * H), by positivity, fun K hK n hn => ?_⟩
  have hK0 : 0 < K := by linarith
  set c := (k + 1) ^ 2 * (1 + Λ * K ^ P) ^ (2 * k) / (2 * K ^ s)
  have hc : 0 ≤ c := by positivity
  have hpt : ∀ W : Seed mat tr n, (∑ i, (col mat tr X n W k i - col mat tr (Xc K) n W k i) ^ 2) / n ≤
      c * (1 + C) * (1 + opMax mat tr W) ^ (4 * (k + 1)) +
        ∑ b ∈ range k, c * C * ((∑ i, |col mat tr X n W b i| ^ m) / n) := fun W => by
    refine (gap_pt_le h hC hdef hK W hk).trans_eq ?_
    rw [mul_add, ← mul_assoc, mul_sum, mul_sum]
    refine congrArg _ (sum_congr rfl fun b _ => ?_)
    ring
  refine (lintegral_ofReal_le (range k) (mul_nonneg hc (by linarith)) hOp (fun _ => mul_nonneg hc hC)
    (fun _ => le_max_right _ 0) ((measurable_const.add (measurable_opNormMax _ _)).pow_const _) (fun b => ?_)
    (fun W => pow_nonneg (add_nonneg zero_le_one (opNormMax_nonneg _ _ W)) _)
    (fun _ _ => by positivity) hpt
    (lintegral_opMax_pow_le mat tr hn k) fun b hb => (hMo n hn b (mem_range.1 hb) m).trans
      (ENNReal.ofReal_le_ofReal (le_max_left _ _))).trans (ENNReal.ofReal_le_ofReal ?_)
  · exact (Finset.measurable_sum _ fun i _ => (measurable_col h.meas b i).abs.pow_const m).div_const _
  · have hKP : 1 ≤ K ^ P := one_le_pow₀ hK
    have hcle : c ≤ (k + 1) ^ 2 * (1 + Λ) ^ (2 * k) / 2 / K ^ e := by
      have h1 : (1 + Λ * K ^ P) ^ (2 * k) ≤ (1 + Λ) ^ (2 * k) * K ^ (P * (2 * k)) := by
        calc (1 + Λ * K ^ P) ^ (2 * k) ≤ ((1 + Λ) * K ^ P) ^ (2 * k) :=
              pow_le_pow_left₀ (by positivity) (by nlinarith) _
          _ = (1 + Λ) ^ (2 * k) * K ^ (P * (2 * k)) := by rw [mul_pow, ← pow_mul]
      have hs : K ^ s = K ^ (P * (2 * k)) * K ^ e := pow_add K _ _
      simp only [c]
      rw [hs, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
      calc (k + 1) ^ 2 * (1 + Λ * K ^ P) ^ (2 * k) * (2 * K ^ e)
          ≤ (k + 1) ^ 2 * ((1 + Λ) ^ (2 * k) * K ^ (P * (2 * k))) * (2 * K ^ e) := by gcongr
        _ = (k + 1) ^ 2 * (1 + Λ) ^ (2 * k) * (2 * (K ^ (P * (2 * k)) * K ^ e)) := by ring
    rw [← mul_sum]
    calc c * (1 + C) * Op + c * C * H = c * ((1 + C) * Op + C * H) := by ring
      _ ≤ (k + 1) ^ 2 * (1 + Λ) ^ (2 * k) / 2 / K ^ e * ((1 + C) * Op + C * H) := by gcongr
      _ = _ := by ring

end TensorEngine.Programs.ClipMom
