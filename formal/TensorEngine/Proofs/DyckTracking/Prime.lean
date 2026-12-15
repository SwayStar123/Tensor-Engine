/- P483 Theorem 1': the good-event tracking error of an observable at every positive profile, with `cc`, `c₀`, `C₀`
   independent of the tolerance exponent, the order and the observables. -/
import TensorEngine.Proofs.DyckTracking.Matrices
import TensorEngine.Proofs.DyckTracking.PopChain
import TensorEngine.Proofs.DyckTracking.ChkTheorem
import TensorEngine.Proofs.DyckTracking.PopRate

open MeasureTheory Finset Filter Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {U : Usage C M 0}

/-- Fit data with the size as the controlling quantity and pairwise distinct slope, scale and scalar coordinates in a
    cube
of `2K+2+L` parameters, with unit scalar radius. -/
def fbFit {ι : Type} {L : ℕ} (U : Usage C M L) (N : ι → PosProfile C) (K : ℕ) (a : C) (tt : ℕ → ℕ)
    (Γ : ∀ j, Row j → Mask L → Row L → ℝ) : FitData U N (2 * K + 2 + L) where
  cls := a
  tt := tt
  B := fun _ => 1
  c := fun _ => 0
  ρ := fun i => size U K (N i)
  κ := fun j => ⟨min j K, by omega⟩
  κ' := fun j => ⟨K + 1 + min j K, by omega⟩
  κθ := fun ℓ => ⟨2 * K + 2 + ℓ, by omega⟩
  rθ := fun _ => 1
  Γ := Γ

/-- The error bound of the good event is below the tolerance once the profile is large. -/
lemma rate_numeric {ν ρ Cp P κ : ℝ} {cp : ℕ} (hν : 1 ≤ ν) (hρ : 1 ≤ ρ) (hCp : 0 ≤ Cp)
    (hP : P ≤ Cp * ρ ^ cp) (hκ : κ < 1 / 8) (hl : (2 * (1 + Cp)) ^ 6 ≤ ν) :
    ν ^ (-(3 / 8) : ℝ) + ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) * P < ν ^ (-κ) * ρ ^ cp := by
  have hν0 : 0 < ν := by linarith
  have hX : 1 ≤ ρ ^ cp := one_le_pow₀ hρ
  have hb : 1 ≤ 2 * (1 + Cp) := by linarith
  have h316 : 2 * (1 + Cp) ≤ ν ^ (3 / 16 : ℝ) := by
    calc 2 * (1 + Cp) = (2 * (1 + Cp)) ^ (1 : ℝ) := (Real.rpow_one _).symm
      _ ≤ (2 * (1 + Cp)) ^ (9 / 8 : ℝ) := Real.rpow_le_rpow_of_exponent_le hb (by norm_num)
      _ = ((2 * (1 + Cp)) ^ 6) ^ (3 / 16 : ℝ) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
        norm_num
      _ ≤ ν ^ (3 / 16 : ℝ) := Real.rpow_le_rpow (by positivity) hl (by norm_num)
  have hκ' : ν ^ (3 / 16 : ℝ) ≤ ν ^ (5 / 16 - κ) := Real.rpow_le_rpow_of_exponent_le hν (by linarith)
  have hb1 : 1 ≤ ν ^ (1 / 16 : ℝ) := Real.one_le_rpow hν (by norm_num)
  have hneg : 0 < ν ^ (-(5 / 16) : ℝ) := Real.rpow_pos_of_pos hν0 _
  have hε : 0 < ν ^ (-(3 / 8) : ℝ) := Real.rpow_pos_of_pos hν0 _
  have hsplit : ν ^ (-κ) = ν ^ (-(5 / 16) : ℝ) * ν ^ (5 / 16 - κ) := by
    rw [← Real.rpow_add hν0]
    ring_nf
  have hmerge : ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) = ν ^ (-(5 / 16) : ℝ) := by
    rw [← Real.rpow_add hν0]
    norm_num
  have hbX : 1 ≤ ν ^ (1 / 16 : ℝ) * ρ ^ cp := one_le_mul_of_one_le_of_one_le hb1 hX
  have hlhs : ν ^ (-(3 / 8) : ℝ) + ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) * P ≤
      ν ^ (-(5 / 16) : ℝ) * ((1 + Cp) * ρ ^ cp) := by
    have h1 : ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) * P ≤ ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) * (Cp * ρ ^ cp) :=
      mul_le_mul_of_nonneg_left hP (by positivity)
    have h2 : ν ^ (-(3 / 8) : ℝ) ≤ ν ^ (-(3 / 8) : ℝ) * (ν ^ (1 / 16 : ℝ) * ρ ^ cp) :=
      le_mul_of_one_le_right hε.le hbX
    calc _ ≤ ν ^ (-(3 / 8) : ℝ) * (ν ^ (1 / 16 : ℝ) * ρ ^ cp) +
          ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) * (Cp * ρ ^ cp) := add_le_add h2 h1
      _ = ν ^ (-(5 / 16) : ℝ) * ((1 + Cp) * ρ ^ cp) := by
        rw [← hmerge]
        ring
  have hlt : ν ^ (-(5 / 16) : ℝ) * ((1 + Cp) * ρ ^ cp) < ν ^ (-(5 / 16) : ℝ) * (ν ^ (5 / 16 - κ) * ρ ^ cp) :=
    mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_right (by linarith) (by positivity)) hneg
  calc _ ≤ _ := hlhs
    _ < _ := hlt
    _ = ν ^ (-κ) * ρ ^ cp := by
      rw [hsplit]
      ring

omit [Fintype C] [Nonempty C] in
/-- The pairwise distinctness of the cube coordinates of `fbFit`. -/
lemma fbFit_distinct {ι : Type} {L : ℕ} {U : Usage C M L} (N : ι → PosProfile C) (a : C) (tt : ℕ → ℕ)
    (Γ : ∀ j, Row j → Mask L → Row L → ℝ) :
    (∀ j < K, ∀ j' < K, (fbFit U N K a tt Γ).κ j = (fbFit U N K a tt Γ).κ j' → j = j') ∧
    (∀ j < K, ∀ j' < K, (fbFit U N K a tt Γ).κ' j = (fbFit U N K a tt Γ).κ' j' → j = j') ∧
    (∀ j < K, ∀ j' < K, (fbFit U N K a tt Γ).κ j ≠ (fbFit U N K a tt Γ).κ' j') ∧
    (∀ ℓ, ∀ j < K, (fbFit U N K a tt Γ).κθ ℓ ≠ (fbFit U N K a tt Γ).κ j) ∧
    (∀ ℓ, ∀ j < K, (fbFit U N K a tt Γ).κθ ℓ ≠ (fbFit U N K a tt Γ).κ' j) ∧
    StrictMono (fbFit U N K a tt Γ).κθ := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals first
    | exact fun ℓ ℓ' hℓ => by
        simp only [fbFit, Fin.mk_lt_mk]
        omega
    | (intro j hj j' hj' he
       have := congrArg Fin.val he
       simp only [fbFit] at this
       omega)
    | (intro ℓ j hj he
       have := congrArg Fin.val he
       simp only [fbFit] at this
       omega)

/-- Every step of an admissible program has a θ-jet of its link feature: some scalar jets make `fbFit` jet-regular. -/
lemma fbFit_jets {ι : Type} {L : ℕ} {U : Usage C M L} (N : ι → PosProfile C) (h : Admissible U K) (a : C)
    {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) :
    ∃ Γ, (fbFit U N K a tt Γ).Jets K := by
  have H : ∀ j, ∃ Γ : Row j → Mask L → Row L → ℝ, j < K → (∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧
      ∀ (c : Row L) (r : ℝ), 0 < r → r ≤ 1 → TJet (A * (2 + ‖c‖) ^ e) d c r (fun u θ => feature U j (tt j) θ u) Γ) ∧
      (∀ u v : Row j, (∀ i : Fin j, i.val ∈ U.reads (tt j) → u i = v i) → Γ u = Γ v) ∧
      (tt j = j → ∀ u a θ, Γ u a θ = 0) := fun j => by
    by_cases hj : j < K
    · obtain ⟨Γ, A, d, e, hA, hd, hT, hS, hz⟩ := (htt j hj).tjet h hj
      exact ⟨Γ, fun _ => ⟨⟨A, d, e, hA, hd, hT⟩, hS, hz⟩⟩
    · exact ⟨fun _ _ _ => 0, fun hj' => absurd hj' hj⟩
  choose Γ hΓ using H
  have hd := fbFit_distinct (U := U) (K := K) N a tt Γ
  exact ⟨Γ, hd.2.2.2.2.2, fun l j hj => ⟨hd.2.2.2.1 l j hj, hd.2.2.2.2.1 l j hj⟩, fun _ => ⟨one_pos, le_rfl⟩,
    fun _ => by simpa [fbFit] using one_le_size,
    fun j hj => (hΓ j hj).1, fun j hj => (hΓ j hj).2.1, fun j hj => (hΓ j hj).2.2⟩

/-- A probability at most `K' / ν^s` once `ν₀ ≤ ν` is at most `(|K'| + ν₀^s) / ν^s` for every `ν > 0`. -/
lemma rate_of_large {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ] {S : Set α} {ν ν₀ K' : ℝ}
    {s : ℕ} (hν : 0 < ν) (hν₀ : 0 ≤ ν₀) (h : ν₀ ≤ ν → μ S ≤ ENNReal.ofReal (K' / ν ^ s)) :
    μ S ≤ ENNReal.ofReal ((|K'| + ν₀ ^ s) / ν ^ s) := by
  by_cases hl : ν₀ ≤ ν
  · exact (h hl).trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
      (by linarith [le_abs_self K', pow_nonneg hν₀ s]) (by positivity)))
  · refine prob_le_one.trans (ENNReal.one_le_ofReal.mpr ?_)
    rw [le_div_iff₀ (by positivity)]
    linarith [abs_nonneg K', pow_le_pow_left₀ hν.le (not_le.mp hl).le s]

/-- P483 Theorem 1' on matrix draws, for Borel observables chosen per profile under a common polynomial envelope
`A·(1+‖u‖)^q`: for every positive profile with `ν ≥ 2` and `size^c₀ ≤ √ν / C₀` the average is within `ν^(-κ) size^cc`
of its limit except on probability `K' / ν^s`. The constants `cc`, `c₀`, `C₀` depend on the program, the class and the
envelope, `K'` also on `s`, and none on `κ` or on the observables. -/
theorem dyck_rate_uniform (h : Admissible U K) (a : C) {A : ℝ} (hA : 0 ≤ A) (q : ℕ) :
    ∃ (cc c₀ : ℕ) (C₀ : ℝ), 0 < C₀ ∧ ∀ s : ℕ, ∃ K' : ℝ, ∀ κ : ℝ, 0 < κ → κ < 1 / 8 →
      ∀ F : PosProfile C → Observable K 0, (∀ n, Measurable fun u => F n (u, 0)) →
      (∀ n u, |F n (u, 0)| ≤ A * (1 + ‖u‖) ^ q) → ∀ n : PosProfile C,
      2 ≤ (minDim n.val : ℝ) → size U K n ^ c₀ ≤ √(minDim n.val : ℝ) / C₀ →
      matsLaw M (Width n) {W | (minDim n.val : ℝ) ^ (-κ) * size U K n ^ cc ≤
        |U.skeleton.average .input n a (F n) W - U.skeleton.realLimit (moving U n) a (F n)|} ≤
        ENNReal.ofReal (K' / (minDim n.val : ℝ) ^ s) := by
  choose! tt htt using fun j : ℕ => Link.exists U j
  obtain ⟨Γ, hJ⟩ := fbFit_jets id h a (fun j hj => htt j)
  have h1 : ∀ n, 1 ≤ (fbFit U id K a tt Γ).ρ n := fun n => one_le_size
  have hρ : ∀ n, size U K n ≤ (fbFit U id K a tt Γ).ρ n := fun _ => le_rfl
  have H : Population U id (fbFit U id K a tt Γ).ρ K := dyck_population (N := id) h
      (fun _ hj => branched_of_subsingleton h hj) le_rfl hρ
  obtain ⟨hκ, hκ', hκκ', -⟩ := fbFit_distinct (U := U) (K := K) id a tt Γ
  obtain ⟨B, c, σ, hB, hch⟩ :=
    exists_chains_test (R := ⊤) (fbFit U id K a tt Γ) hJ h (fun j _ => htt j) h1 hρ H hκ hκ' hκκ' q hA
  have h1' : ∀ n, 1 ≤ ((fbFit U id K a tt Γ).withB B c).ρ n := h1
  obtain ⟨c₀, C₀, V, d, hc₀, hC₀, hV, hd, hv, Hs⟩ := chk_rate h (fun j _ => htt j) h1' hB hρ σ
  obtain ⟨Cp, cp, hCp, hPb⟩ := Ctl.sum h1' (range K) fun j _ => ctl_stepW (V := V) h1' (σ (Fin.last K)) j
  refine ⟨cp, c₀, C₀, by linarith, fun s => ?_⟩
  obtain ⟨Ks, HK⟩ := Hs s
  refine ⟨|Ks| + ((2 * (1 + Cp)) ^ 6) ^ s, fun κ hκ0 hκ1 F hm hq n hν hsz => ?_⟩
  have htest := fun n => observe_test (U := U) a hA (hm n) (hq n)
  obtain ⟨ch, g, hσ, hgK, hdown, hG⟩ := hch (fun n => (htest n).meas) (fun n => (htest n).reads) fun n =>
    (htest n).growth
  have hν0 : (0 : ℝ) < minDim n.val := by linarith
  refine rate_of_large hν0 (by positivity) fun hl => ?_
  let i : Region U K ⊤ := ⟨n, fun _ _ _ _ => le_top⟩
  obtain ⟨thr, ε', Ens, S, hprob, cap⟩ := HK ch hσ n i rfl hν hsz
  have hε : 0 < (minDim n.val : ℝ) ^ (-κ) * size U K n ^ cp :=
    mul_pos (Real.rpow_pos_of_pos hν0 _) (pow_pos (zero_lt_one.trans_le one_le_size) _)
  rw [on_matrices₀ h a i (F n) (hm n) hε]
  refine (measure_mono ?_).trans hprob
  intro e he hc
  have hgd := good_error h (fun j _ => htt j) h1' hB S hd hV hv cap (g := g n) (hdown n) (hG n) e hc
  rw [hgK n, show (lastPkg ch).toPkgBounds = σ (Fin.last K) from congrFun hσ (Fin.last K)] at hgd
  have hP : ∑ j ∈ range K, stepW _ (σ (Fin.last K)) V n j ≤ Cp * size U K n ^ cp := (le_abs_self _).trans (hPb n)
  have hlt := rate_numeric (cp := cp) (by linarith) one_le_size hCp hP hκ1 hl
  have he' : (minDim n.val : ℝ) ^ (-κ) * size U K n ^ cp ≤
      |emp (⟨i, e⟩ : Sample U K ⊤ K) a (observe U a (F n) 0) - pop i (observe U a (F n) 0)| := he
  exact lt_irrefl _ ((he'.trans hgd).trans_lt hlt)

/-- Along profiles with `ν → ∞` and size `ν^o(1)` the average of every observable under the envelope tracks at every
tolerance and order, with `K'` depending on the program, the class, the envelope and the order alone (P483 §16.2). -/
theorem dyck_rate_subpoly (h : Admissible U K) (a : C) {A : ℝ} (hA : 0 ≤ A) (q s : ℕ) :
    ∃ K' : ℝ, ∀ {ι : Type} {l : Filter ι} (N : ι → PosProfile C),
      Tendsto (fun i => (minDim (N i).val : ℝ)) l atTop →
      (∀ δ : ℝ, 0 < δ → ∀ᶠ i in l, size U K (N i) ≤ (minDim (N i).val : ℝ) ^ δ) → ∀ {ε : ℝ}, 0 < ε →
      ∀ᶠ i in l, ∀ F : PosProfile C → Observable K 0, (∀ n, Measurable fun u => F n (u, 0)) →
        (∀ n u, |F n (u, 0)| ≤ A * (1 + ‖u‖) ^ q) → matsLaw M (Width (N i))
          {W | ε ≤ |U.skeleton.average .input (N i) a (F (N i)) W -
            U.skeleton.realLimit (moving U (N i)) a (F (N i))|} ≤
          ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  obtain ⟨cc, c₀, C₀, hC₀, H⟩ := dyck_rate_uniform h a hA q
  obtain ⟨K', hK'⟩ := H s
  refine ⟨K', fun {ι l} N hν hρ {ε} hε => ?_⟩
  set δ : ℝ := 1 / (32 * ((c₀ + cc : ℕ) + 1)) with hδ
  have hδ0 : 0 < δ := by positivity
  have ha := ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 15 / 32)).comp hν).eventually_ge_atTop C₀
  have hb := ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 32)).comp hν).eventually_gt_atTop ε⁻¹
  filter_upwards [hν.eventually_ge_atTop 2, ha, hb, hρ δ hδ0] with i hi2 hia hib hsz F hm hq
  have hν1 : 1 ≤ (minDim (N i).val : ℝ) := by linarith
  have hs1 : 1 ≤ size U K (N i) := one_le_size
  have hpow : ∀ c : ℕ, c ≤ c₀ + cc → size U K (N i) ^ c ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) := by
    intro c hc
    have hc' : (c : ℝ) ≤ ((c₀ + cc : ℕ) : ℝ) + 1 := by exact_mod_cast hc.trans (Nat.le_succ _)
    calc size U K (N i) ^ c ≤ ((minDim (N i).val : ℝ) ^ δ) ^ c := pow_le_pow_left₀ (zero_le_one.trans hs1) hsz c
      _ = (minDim (N i).val : ℝ) ^ (δ * c) := by rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
      _ ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) := Real.rpow_le_rpow_of_exponent_le hν1 (by
          calc δ * c ≤ δ * (((c₀ + cc : ℕ) : ℝ) + 1) := mul_le_mul_of_nonneg_left hc' hδ0.le
            _ = 1 / 32 := by
              rw [hδ]
              field_simp)
  refine (measure_mono fun W hW => ?_).trans (hK' (1 / 16) (by norm_num) (by norm_num) F hm hq (N i) hi2 ?_)
  · have hlt : (minDim (N i).val : ℝ) ^ (-(1 / 16) : ℝ) * size U K (N i) ^ cc < ε := by
      calc _ ≤ (minDim (N i).val : ℝ) ^ (-(1 / 16) : ℝ) * (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) :=
            mul_le_mul_of_nonneg_left (hpow cc (Nat.le_add_left _ _)) (Real.rpow_nonneg (by linarith) _)
        _ = ((minDim (N i).val : ℝ) ^ (1 / 32 : ℝ))⁻¹ := by
          rw [← Real.rpow_add (by linarith), ← Real.rpow_neg (by linarith)]
          norm_num
        _ < ε := (inv_lt_comm₀ hε (lt_of_le_of_lt (inv_nonneg.mpr hε.le) hib)).mp hib
    exact hlt.le.trans hW
  · rw [Real.sqrt_eq_rpow, le_div_iff₀ hC₀]
    calc size U K (N i) ^ c₀ * C₀ ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) * (minDim (N i).val : ℝ) ^ (15 / 32 : ℝ) :=
          mul_le_mul (hpow c₀ (Nat.le_add_right _ _)) hia hC₀.le (Real.rpow_nonneg (by linarith) _)
      _ = (minDim (N i).val : ℝ) ^ (1 / 2 : ℝ) := by
        rw [← Real.rpow_add (by linarith)]
        norm_num

end TensorEngine.DyckTracking
