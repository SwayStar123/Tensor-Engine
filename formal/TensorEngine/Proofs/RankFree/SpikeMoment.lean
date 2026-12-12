import TensorEngine.Proofs.RankFree.SpikePairing
import TensorEngine.Proofs.RankFree.SpikePlateau

open Filter MeasureTheory ProbabilityTheory Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

set_option maxHeartbeats 1200000 in
/-- Explicit good-event estimate for the moving-threshold spike. The constants are
kept separate from the polynomial asymptotic comparisons. -/
private lemma spike_good_lower {n : ℕ} (hn : 0 < n) {p γ T b : ℝ}
    (hp : 0 < p) (hγ : 0 < γ) (hγ' : γ < 1) (hT : 0 ≤ T) (hb : 0 < b)
    (z a ξ w : Row n) (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1)
    (hz : ∀ i, |z i| ≤ T) (ha : ∀ i, |a i| ≤ T) (hξ : ∀ i, |ξ i| ≤ T)
    (hocc : 4 * b ≤ avg (fun i => if 1 ≤ |a i| then (1 : ℝ) else 0))
    (hm : avg w ≤ 1/2) :
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let η := m / π
    let Y : Row n := fun i => signPow γ (m * z i + π * a i)
    let β := √(ip Y Y)
    let q : Row n := fun i => r i / π
    let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
    0 < π → η ≤ 1 → 2 * η ^ γ * T ^ (γ + 1) ≤ b →
    (2 * T) ^ γ * (T * (2 * η)) ≤ b → 3 * ((2 * T) ^ γ * T) * π ≤ b / 2 →
    0 < β ∧
    (avg fun i => if w i = 1 then (1 : ℝ) else 0) * ((b / 2) * π ^ (γ - 1)) ^ p ≤
      avg (fun i => |G i| ^ p) := by
  dsimp only
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let η := m / π
  let Y : Row n := fun i => signPow γ (m * z i + π * a i)
  let β := √(ip Y Y)
  let q : Row n := fun i => r i / π
  let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
  change 0 < π → η ≤ 1 → _ → _ → _ → 0 < β ∧ _ ≤ avg (fun i => |G i| ^ p)
  intro hπ hη hpair hproj herror
  have hη₀ : 0 ≤ η := div_nonneg (avg_nonneg fun i => (hw i).1) hπ.le
  have hπp := Real.rpow_pos_of_pos hπ γ
  have hY (i : Fin n) : Y i = π ^ γ * signPow γ (a i + η * z i) := by
    unfold Y
    rw [show m*z i + π*a i = π * (a i + η*z i) by
      dsimp [η]
      field_simp [hπ.ne']
      ring,
      signPow_mul_pos γ hπ]
  have hco : 3 * b * π ^ γ ≤ ip a Y := by
    have hp₁ := signed_pairing_lower hn hγ hγ' hη₀ hT a z ha hz
    rw [show ip a Y = π ^ γ * ip a (fun i => signPow γ (a i + η * z i)) by
      change avg (fun i => a i * Y i) = π ^ γ * avg _
      simp_rw [hY, mul_left_comm (a _), avg_mul_const]]
    rw [mul_comm (3 * b)]
    apply mul_le_mul_of_nonneg_left _ hπp.le
    linarith only [hp₁, hocc, hpair]
  have hcap (i : Fin n) : |Y i| ≤ π ^ γ * (2 * T) ^ γ := by
    have hnorm : |a i + η * z i| ≤ 2 * T := by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_nonneg hη₀]
      have hηz : η * |z i| ≤ T := (mul_le_mul_of_nonneg_right hη (abs_nonneg _)).trans (by simpa using hz i)
      linarith only [ha i, hηz]
    rw [hY, abs_mul, abs_of_pos hπp]
    apply mul_le_mul_of_nonneg_left _ hπp.le
    unfold signPow
    rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    have hsign : |Real.sign (a i + η * z i)| ≤ 1 := by
      rcases lt_trichotomy (a i + η * z i) 0 with h | h | h <;> simp [Real.sign_of_neg, Real.sign_of_pos, h]
    exact (mul_le_mul_of_nonneg_right hsign (Real.rpow_nonneg (abs_nonneg _) _)).trans
      (by simpa only [one_mul] using Real.rpow_le_rpow (abs_nonneg _) hnorm hγ.le)
  have hC : 0 ≤ π ^ γ * (2*T)^γ := by positivity
  have hβ₁ : β ≤ π ^ γ * (2*T)^γ := sqrt_ip_le hC Y hcap
  have hβ₀ : 0 < β := by
    have hNZ : Y ≠ 0 := by
      intro h
      rw [h, ip_zero_right] at hco
      exact (not_le.mpr (mul_pos (by positivity) hπp)) hco
    exact Real.sqrt_pos_of_pos (lt_of_le_of_ne (ip_self_nonneg Y) (fun h => hNZ (eq_zero_of_ip_self Y h.symm)))
  have hb₁ : |ip z Y| ≤ T * (π ^ γ * (2*T)^γ) := abs_ip_le z Y hT hC hz hcap
  have hd : 2*b*π^γ ≤ ip a Y - β * (T * (2 * avg w / π)) := by
    have hfac : 2 * avg w / π = 2 * η := by
      dsimp [η, m]
      ring
    rw [hfac]
    have h₁ := mul_le_mul_of_nonneg_right hβ₁ (show 0 ≤ T * (2 * η) by positivity)
    have h₂ := mul_le_mul_of_nonneg_left hproj hπp.le
    linarith only [h₁.trans (by convert h₂ using 1 <;> ring), hco]
  have hpoint (i : Fin n) (hi : w i = 1) : (b/2) * π ^ (γ-1) ≤ |G i| := by
    refine le_trans ?_ (active_spike_coordinate w ξ hn (fun j => (hw j).1) hπ hT hξ hm
      hβ₀.le (by positivity : 0 ≤ 2*b*π^γ) hd i hi)
    have hE : |ip z Y| + β * (2*T) ≤ π ^ γ * (3 * ((2 * T) ^ γ * T)) := by
      have h := add_le_add hb₁ (mul_le_mul_of_nonneg_right hβ₁ (show 0 ≤ 2*T by positivity))
      convert h using 1 <;> ring
    rw [Real.rpow_sub hπ, Real.rpow_one]
    apply (le_sub_iff_add_le).2
    refine (add_le_add_right hE _).trans ?_
    have h := mul_le_mul_of_nonneg_left herror (show 0 ≤ π ^ γ / π by positivity)
    apply (le_of_sub_nonpos ?_)
    convert sub_nonpos.mpr h using 1 <;> field_simp [hπ.ne'] <;> ring
  refine ⟨hβ₀, ?_⟩
  rw [mul_comm, ← avg_mul_const]
  apply avg_le_avg
  intro i
  split_ifs with hi
  · rw [mul_one]
    exact Real.rpow_le_rpow (by positivity) (hpoint i hi) hp.le
  · rw [mul_zero]
    exact Real.rpow_nonneg (abs_nonneg _) _

private lemma eventually_mul_rpow_le {C B e : ℝ} (hB : 0 < B) (he : e < 0) :
    ∀ᶠ n : ℕ in atTop, C * (n : ℝ) ^ e ≤ B := by
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have ht := (tendsto_rpow_neg_atTop (neg_pos.mpr he)).comp hcast
  have h : Tendsto (fun n : ℕ => C * (n : ℝ) ^ e) atTop (𝓝 0) := by
    simpa only [Function.comp_def, neg_neg, mul_zero] using ht.const_mul C
  exact h.eventually (Iic_mem_nhds hB)

set_option maxHeartbeats 1200000 in
/-- On simultaneous width-uniform counting and maximum events, the moment
exceeds any fixed threshold. -/
private lemma spike_growth_on_good {p γ b : ℝ} (hp : 2 < p) (hγ : 0 < γ)
    (hγp : γ < (p - 2) / p) (hb : 0 < b) :
    ∃ δ > (0 : ℝ), δ < 1/4 ∧ ∀ B : ℝ, ∀ᶠ n : ℕ in atTop,
      ∀ (E : Fin n → Row 3),
        let z : Row n := fun i => E i 0
        let a : Row n := fun i => E i 1
        let ξ : Row n := fun i => E i 2
        let w : Row n := fun i => movingGate (z i) (avg z)
        let T := (n : ℝ)^δ
        avg w ≤ (n : ℝ)^(-1/2 + δ) →
        (n : ℝ)^(-1/2 - δ) ≤ (avg fun i => if w i = 1 then (1 : ℝ) else 0) →
        4*b ≤ (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) →
        (∀ i, |z i| ≤ T) → (∀ i, |a i| ≤ T) → (∀ i, |ξ i| ≤ T) →
        B < avg (fun i => |GenX.colOf (GenX.resGen (spikeProgram false γ).mat
            (spikeProgram false γ).tr (spikeProgram false γ).input 3 E) 2 i|^p) := by
  have hp₀ : 0 < p := by linarith
  have hpγ : p * γ < p - 2 := by linarith only [(lt_div_iff₀ hp₀).mp hγp]
  have hγ₁ : γ < 1 := by
    by_contra! h
    have h := mul_le_mul_of_nonneg_left h hp₀.le
    linarith
  let a₀ := p * (1 - γ) / 4 - 1/2
  let A := 1 + p * (1 - γ)
  have ha₀ : 0 < a₀ := by
    dsimp [a₀]
    linarith
  have hA : 0 < A := by
    dsimp [A]
    positivity
  let δ := min (1/32 : ℝ) (min (γ / (8 * (3*γ+1))) (a₀ / (2*A)))
  have hδ : 0 < δ := lt_min (by norm_num) (lt_min (by positivity) (by positivity))
  have hδ₀ : δ ≤ 1/32 := min_le_left _ _
  have hδ₁ : δ * (3*γ+1) ≤ γ/8 := by
    have h : δ ≤ γ / (8 * (3*γ+1)) :=
      (min_le_right _ _).trans (min_le_left _ _)
    apply (le_div_iff₀ (by positivity : 0 < 3 * γ + 1)).mp
    convert h using 1 <;> field_simp [show (3*γ+1 : ℝ) ≠ 0 by positivity] <;> ring
  have hδ₂ : δ * A ≤ a₀ / 2 := by
    have h : δ ≤ a₀ / (2*A) := (min_le_right _ _).trans (min_le_right _ _)
    apply (le_div_iff₀ hA).mp
    convert h using 1 <;> ring
  have hγdecay : 0 > (-1/4 + 2*δ)*γ + (γ+1)*δ := by nlinarith only [hδ₁, hγ]
  have hηdecay : 0 > -1/4+2*δ := by linarith
  have hprojdecay : 0 > (γ+1)*δ + (-1/4+2*δ) := by
    nlinarith only [hδ₀, hδ, hγ₁, mul_pos (sub_pos.mpr hγ₁) hδ]
  have herrdecay : 0 > (γ+1)*δ + (-1/4+δ) := by linarith
  let e := -1/2 - δ + p*((-1/4 + δ)*(γ-1))
  have he : 0 < e := by
    have heq : e = a₀ - δ * A := by
      dsimp [e, a₀, A]
      ring
    linarith only [hδ₂, ha₀, heq]
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hevent := ((tendsto_rpow_atTop he).comp hcast).const_mul_atTop (Real.rpow_pos_of_pos (half_pos hb) p)
  refine ⟨δ, hδ, (by linarith), fun B => ?_⟩
  filter_upwards [eventually_ge_atTop (1 : ℕ),
    ((tendsto_rpow_atTop hδ).comp hcast).eventually_ge_atTop 4,
    eventually_mul_rpow_le (C := 1) (by norm_num : (0 : ℝ) < 1/2) (show -1/2 + δ < 0 by linarith),
    eventually_mul_rpow_le (C := 2) hb hγdecay,
    eventually_mul_rpow_le (C := 2 * (2 : ℝ)^γ) hb hprojdecay,
    eventually_mul_rpow_le (C := 3 * (2 : ℝ)^γ) (half_pos hb) herrdecay,
    hevent.eventually (eventually_gt_atTop B)] with n hn hfour hmean hpair hproj herr hB
  intro E
  dsimp only
  let z : Row n := fun i => E i 0
  let a : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w : Row n := fun i => movingGate (z i) (avg z)
  let T := (n : ℝ)^δ
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let η := m / π
  let Y : Row n := fun i => signPow γ (m*z i+π*a i)
  let β := √(ip Y Y)
  let q : Row n := fun i => r i / π
  let G : Row n := fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)
  change m ≤ _ → (n : ℝ)^(-1/2-δ) ≤ (avg fun i => if w i = 1 then (1 : ℝ) else 0) →
    4*b ≤ (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) →
    (∀ i, |z i| ≤ T) → (∀ i, |a i| ≤ T) → (∀ i, |ξ i| ≤ T) → _
  intro hm ha₀ hcount hz ha hξ
  have hn' : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hm' : m ≤ 1/2 := hm.trans (by simpa using hmean)
  have hVar := plateau_variance w (fun i => movingGate_bounds _ _) hm'
  have hπlo : (n : ℝ)^(-1/4-δ) ≤ π := by
    have hT : 0 < T := Real.rpow_pos_of_pos hn' _
    have hv := (div_le_div_of_nonneg_right ha₀ (by norm_num : (0:ℝ) ≤ 4)).trans hVar.1
    apply (Real.le_sqrt (Real.rpow_nonneg hn'.le _) (ip_self_nonneg r)).2
    refine le_trans ?_ hv
    rw [← Real.rpow_mul_natCast hn'.le, show (-1/4-δ)*((2:ℕ):ℝ) = -1/2-δ-δ by
      push_cast
      ring,
      Real.rpow_sub hn']
    exact div_le_div_of_nonneg_left (Real.rpow_nonneg hn'.le _) (by norm_num) hfour
  have hπ : 0 < π := (Real.rpow_pos_of_pos hn' _).trans_le hπlo
  have hπhi : π ≤ (n : ℝ)^(-1/4+δ) := by
    refine Real.sqrt_le_iff.2 ⟨Real.rpow_nonneg hn'.le _, hVar.2.trans (hm.trans ?_)⟩
    rw [← Real.rpow_mul_natCast hn'.le]
    apply Real.rpow_le_rpow_of_exponent_le hn₁
    push_cast
    linarith
  have hη₀ : 0 ≤ η := div_nonneg (avg_nonneg fun i => (movingGate_bounds _ _).1) hπ.le
  have hηpow : η ≤ (n : ℝ)^(-1/4+2*δ) := by
    calc
      _ ≤ (n : ℝ)^(-1/2+δ) / (n : ℝ)^(-1/4-δ) := div_le_div₀
        (Real.rpow_nonneg hn'.le _) hm (Real.rpow_pos_of_pos hn' _) hπlo
      _ = _ := by
        rw [← Real.rpow_sub hn']
        congr 1 <;> ring
  have hη : η ≤ 1 := hηpow.trans (Real.rpow_le_one_of_one_le_of_nonpos hn₁ hηdecay.le)
  have hE₁ : 2 * η^γ * T^(γ+1) ≤ b := by
    refine le_trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hη₀ hηpow hγ.le) (by norm_num)) (by positivity)) ?_
    dsimp [T]
    rw [← Real.rpow_mul hn'.le, ← Real.rpow_mul hn'.le, mul_assoc, ← Real.rpow_add hn']
    simpa only [mul_comm δ (γ+1)] using hpair
  have hE₂ : (2*T)^γ * (T * (2*η)) ≤ b := by
    have ht : 0 ≤ T := Real.rpow_nonneg hn'.le _
    refine le_trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left hηpow (by norm_num)) ht) (by positivity)) ?_
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) ht]
    dsimp [T]
    rw [show ∀ x y z d : ℝ, (x*y)*(z*(2*d)) = (2*x)*(y*z*d) by
      intros
      ring,
      ← Real.rpow_mul hn'.le, ← Real.rpow_add hn', ← Real.rpow_add hn']
    convert hproj using 1
    congr 1
    ring
  have hE₃ : 3 * ((2*T)^γ*T)*π ≤ b/2 := by
    refine le_trans (mul_le_mul_of_nonneg_left hπhi (by positivity)) ?_
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) (Real.rpow_nonneg hn'.le _)]
    dsimp [T]
    rw [show ∀ x y z d : ℝ, 3 * (x*y*z)*d = (3*x)*(y*z*d) by
      intros
      ring,
      ← Real.rpow_mul hn'.le, ← Real.rpow_add hn', ← Real.rpow_add hn']
    convert herr using 1
    congr 1
    ring
  have hgood := spike_good_lower (show 0 < n by omega) hp₀ hγ hγ₁
    (Real.rpow_nonneg hn'.le _) hb z a ξ w (fun i => movingGate_bounds _ _)
    hz ha hξ hcount hm' hπ hη hE₁ hE₂ hE₃
  obtain ⟨hβ, hG⟩ := hgood
  rw [spike_replay_formula (show 0 < n by omega) γ E hπ (show 0 < β from hβ)]
  change B < avg (fun i => |G i|^p)
  refine lt_of_lt_of_le hB (le_trans ?_ hG)
  have hmul : (n : ℝ) ^ e * ((b/2)^p) =
      (n : ℝ)^(-1/2 - δ) * ((b/2) * (n : ℝ)^((-1/4+δ)*(γ-1)))^p := by
    rw [Real.mul_rpow (half_pos hb).le (Real.rpow_nonneg hn'.le _), ← Real.rpow_mul hn'.le]
    rw [show e = (-1/2-δ) + ((-1/4+δ)*(γ-1))*p by
      dsimp [e]
      ring, Real.rpow_add hn']
    ring
  rw [Function.comp_apply, mul_comm, hmul]
  refine mul_le_mul ha₀ (Real.rpow_le_rpow (by positivity) ?_ hp₀.le) (by positivity)
    (avg_nonneg fun i => by split_ifs <;> norm_num)
  apply mul_le_mul_of_nonneg_left _ (half_pos hb).le
  rw [Real.rpow_mul hn'.le]
  exact Real.rpow_le_rpow_of_nonpos hπ hπhi (by linarith)

set_option maxHeartbeats 1200000 in
lemma spike_diverges {p γ : ℝ} (hp : 2 < p) (hγ : 0 < γ) (hγp : γ < (p - 2) / p) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      (avg fun i => |(spikeProgram false γ).rows 3 n W i 2| ^ p) ≤ B} := by
  obtain ⟨b, hb, hCount⟩ := gaussian_positive_fraction
  obtain ⟨δ, hδ, hδ', hGood⟩ := spike_growth_on_good hp hγ hγp hb
  have hγ' : γ < 1 := hγp.trans (by
    apply (div_lt_iff₀ (show 0 < p by linarith)).2
    linarith)
  let P := spikeProgram false γ
  obtain ⟨hφ, hψ⟩ := spike_linear_hypotheses (γ := γ) hγ hγ'.le
  have hX : GenX.Meas P.input := input_measurable P ∅ (degree_program_mixed P hφ hψ)
  intro B
  let S (n : ℕ) : Set (Fin n → Row 3) :=
    {G | (avg fun i => |G i 2| ^ p) ≤ B}
  have hS (n : ℕ) : MeasurableSet (S n) := by
    apply measurableSet_le _ measurable_const
    unfold avg
    fun_prop
  let col {n : ℕ} (j : Fin 3) (E : Fin n → Row 3) : Row n := fun i => E i j
  let H (n : ℕ) : Set (Row n) := {z |
    (n : ℝ)^(-1/2+δ) < avg (fun i => movingGate (z i) (avg z)) ∨
    (avg fun i => if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) < (n : ℝ)^(-1/2-δ)}
  let C (n : ℕ) : Set (Row n) := {a | (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) < 4*b}
  let M (n : ℕ) : Set (Row n) := {z | ∃ i, (n : ℝ)^δ < |z i|}
  have hMm (n : ℕ) : MeasurableSet (M n) := by
    have hU : M n = ⋃ i : Fin n, {z : Row n | (n : ℝ)^δ < |z i|} := by
      ext z
      simp [M]
    rw [hU]
    exact MeasurableSet.iUnion fun i => measurableSet_lt measurable_const (measurable_pi_apply i).abs
  have hCm (n : ℕ) : MeasurableSet (C n) := by
    apply measurableSet_lt _ measurable_const
    exact (Finset.measurable_sum _ fun i _ =>
      Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply i).abs)
        measurable_const measurable_const).div_const _
  have hHm (n : ℕ) : MeasurableSet (H n) := by
    have hAvg : Measurable (avg (n := n)) := by
      unfold avg
      fun_prop
    have hw (i : Fin n) : Measurable (fun z : Row n => movingGate (z i) (avg z)) :=
      movingGate_measurable.comp ((measurable_pi_apply i).prodMk hAvg)
    have hW : Measurable (fun z : Row n => avg (fun i => movingGate (z i) (avg z))) :=
      (Finset.measurable_sum _ fun i _ => hw i).div_const _
    have hSat (i : Fin n) : Measurable (fun z : Row n =>
        if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_eq_fun (hw i) measurable_const) measurable_const measurable_const
    have hCount : Measurable (fun z : Row n =>
        avg fun i => if movingGate (z i) (avg z) = 1 then (1 : ℝ) else 0) :=
      (Finset.measurable_sum _ fun i _ => hSat i).div_const _
    exact (measurableSet_lt measurable_const hW).union (measurableSet_lt hCount measurable_const)
  have hM := gaussian_max_power hδ
  have hPlateau := movingGate_plateau_band hδ hδ'
  have hUnion : Rate.ProbRate (fun n => (stdPi n) (H n) + (stdPi n) (C n) +
      (stdPi n) (M n) + (stdPi n) (M n) + (stdPi n) (M n)) :=
    Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add
      (Rate.rateIdeal_probRate.add (Rate.rateIdeal_probRate.add hPlateau hCount) hM) hM) hM
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hUnion (.of_forall fun _ => bot_le) ?_
  filter_upwards [hGood B] with n hn
  have hle (T : Set (Row n)) (hm : MeasurableSet T) (j : Fin 3) :
      Limits.weightLaw n 3 (col j ⁻¹' T) = stdPi n T :=
    (weightLaw_column n 3 j).measure_preimage hm.nullMeasurableSet
  have hLaw : matsLaw 2 n ((P.rows 3 n) ⁻¹' S n) =
      Limits.weightLaw n 3 ((GenX.resGen P.mat P.tr P.input 3) ⁻¹' S n) := by
    rw [← Measure.map_apply (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 3) (hS n),
      GenX.resampleGen_law P.mat P.tr P.input hX,
      Measure.map_apply (GenX.measurable_resGen P.mat P.tr P.input hX 3) (hS n)]
  change matsLaw 2 n ((P.rows 3 n) ⁻¹' S n) ≤ _
  rw [hLaw]
  let A₀ := col 0 ⁻¹' H n
  let A₁ := col 1 ⁻¹' C n
  let A₂ := col 0 ⁻¹' M n
  let A₃ := col 1 ⁻¹' M n
  let A₄ := col 2 ⁻¹' M n
  refine (measure_mono (t := A₀ ∪ A₁ ∪ A₂ ∪ A₃ ∪ A₄) ?_).trans ?_
  · intro E hbad
    by_contra! hc
    have h₀ : E ∉ A₀ := fun h => hc (Or.inl (Or.inl (Or.inl (Or.inl h))))
    have h₁ : E ∉ A₁ := fun h => hc (Or.inl (Or.inl (Or.inl (Or.inr h))))
    have h₂ : E ∉ A₂ := fun h => hc (Or.inl (Or.inl (Or.inr h)))
    have h₃ : E ∉ A₃ := fun h => hc (Or.inl (Or.inr h))
    have h₄ : E ∉ A₄ := fun h => hc (Or.inr h)
    have hzL := le_of_not_gt (fun h => h₀ (Or.inl h))
    have hzU := le_of_not_gt (fun h => h₀ (Or.inr h))
    have ha : 4*b ≤ (avg fun i => if 1 ≤ |col 1 E i| then (1 : ℝ) else 0) :=
      le_of_not_gt (show ¬ (avg fun i => if 1 ≤ |col 1 E i| then (1 : ℝ) else 0) < 4*b from h₁)
    have hz (i : Fin n) : |col 0 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₂ ⟨i, h⟩)
    have hA (i : Fin n) : |col 1 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₃ ⟨i, h⟩)
    have hξ (i : Fin n) : |col 2 E i| ≤ (n : ℝ)^δ := le_of_not_gt (fun h => h₄ ⟨i, h⟩)
    exact not_lt_of_ge hbad (hn E hzL hzU ha hz hA hξ)
  · refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 2).le))
    refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 1).le))
    refine (measure_union_le _ _).trans (add_le_add ?_ (by exact (hle (M n) (hMm n) 0).le))
    exact (measure_union_le _ _).trans (add_le_add (hle (H n) (hHm n) 0).le (hle (C n) (hCm n) 1).le)

end TensorEngine.Programs.RankFree
