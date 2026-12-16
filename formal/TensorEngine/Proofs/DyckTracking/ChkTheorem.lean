/- P483 §13-§14: the failure rate `K_s ν^(-s)` of the good event, and the rate theorem for the fitted chains. -/
import TensorEngine.Proofs.DyckTracking.ChkCaps
import TensorEngine.Proofs.DyckTracking.ChkRate

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M 0}
  {N : ι → PosProfile C} {E : FitData U N p}

/-- The good event fails with probability at most `failConst / ν^s₁`, given uniform constants and size powers below
`ν^s₁`. -/
theorem chk_prob_rate (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ m, 1 ≤ E.ρ m)
    (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) 0 u| ≤ V j * (1 + ‖u‖)^(d j)) (ch : Chains E K R) (i : Region U K R)
    (ix : ι) (hix : i.val = N ix) (hρ : size U K i.val ≤ E.ρ ix) (hpoly : ∀ k < K, PolyMoments (laws U K R k i)) {s₁
        mL : ℕ} (hs : 1 ≤ s₁)
    (hν : 1 ≤ (least i : ℝ)) (hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
    (hmL : 0 < mL) (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) (hm2 : (least i : ℝ) ^ (1 / 4 : ℝ) ≤ 2 * mL)
    {α : ℝ} {c δ rm : ℕ} (hα : 0 ≤ α) (hδ : 1 ≤ δ)
    (hu : ∀ j < K, E.coef ix j ≤ α * E.ρ ix ^ c ∧ V j ≤ α * E.ρ ix ^ c ∧ d j ≤ δ)
    (hg : ∀ m : Fin (K + 1), ∀ a, (ch.pkg m m.2).gcoef a (E.ρ ix) ≤ α * E.ρ ix ^ c)
    (hr : ∀ m : Fin (K + 1), ∀ a, ∀ j ≤ K, (ch.pkg m m.2).r a j ≤ rm)
    (hsl₁ : E.ρ ix ^ (2 * c * δ ^ K * K * ((64 * s₁ + 4) * (δ * (rm + 1)))) ≤ (least i : ℝ) ^ s₁)
    (hsl₂ : E.ρ ix ^ (2 * c * ((4 * (16 * s₁) + 4) * (rm + 1))) ≤ (least i : ℝ) ^ s₁) :
    seedLaw i K (ChkSet i ch ix (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁)))) K)ᶜ ≤
      ENNReal.ofReal (failConst 0 p K s₁ α δ rm / (least i : ℝ) ^ s₁) := by
  set ν : ℝ := (least i : ℝ) with hνd
  have hν0 : 0 < ν := by linarith
  have hρ1 := h1 ix
  have hρ0 : 0 < E.ρ ix := by linarith
  have hη : 0 < 1 / (2 * (K : ℝ) + 2) := by positivity
  have S := chkSetup_of_poly h htt h1 hB hd hV hv ch i ix hix hρ hs hν hP hm1
    le_rfl (stepCap_of_poly h1 hB hV ch i ix hν hP)
  have hbc := boundedCost_nonneg p (2 * (16 * s₁))
  have htc := tailCost_nonneg p
  have hrc := rawCap_nonneg hα (4 * (16 * s₁) + 4) rm
  have hmc := momCap_nonneg hα δ K ((64 * s₁ + 4) * (δ * (rm + 1)))
  have hcE : ∀ k < K, ∀ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k,
      ENNReal.ofReal (momConst (E.coef ix) V (E.coef ix) d k pr.1 / pr.2) ≤
        ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) := by
    intro k hk pr hpr
    have hdk : d k ≤ δ := (hu k hk).2.2
    obtain ⟨h2, hle⟩ : pr.2 = ν ^ (2 * s₁) ∧ pr.1 ≤ (64 * s₁ + 4) * (δ * (rm + 1)) := by
      rcases mem_union.mp hpr with hpr | hpr
      · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
        refine ⟨rfl, ?_⟩
        have := hr ma.1 ma.2 (k + 1) hk
        calc (4 * (16 * s₁) + 4) * d k * (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) ≤ (64 * s₁ + 4) * δ * (rm + 1) :=
              Nat.mul_le_mul (Nat.mul_le_mul (by omega) hdk) (by omega)
          _ = _ := by ring
      · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
        refine ⟨rfl, ?_⟩
        have := hr ma.1 ma.2 (k + 1) hk
        calc d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * (32 * s₁) ≤ δ * (rm + 1) * (64 * s₁ + 4) :=
              Nat.mul_le_mul (Nat.mul_le_mul hdk (by omega)) (by omega)
          _ = _ := by ring
    rw [h2]
    refine ENNReal.ofReal_le_ofReal (markov_arith hν hmc ?_ hsl₁)
    exact momConst_rate hρ1 hα hδ (fun j hj => ⟨⟨E.coef_nonneg hB hρ0.le j, (hu j hj).1⟩,
      ⟨hV j, (hu j hj).2.1⟩, ⟨E.coef_nonneg hB hρ0.le j, (hu j hj).1⟩, hd j, (hu j hj).2.2⟩) hk.le hle
  have hcB : ∀ k < K, ∀ (m : Fin (K + 1)) (a : TestIdx 0), floorBound p (16 * s₁) mL (1 / (2 * K + 2))
      ((ch.pkg m m.2).gcoef a (E.ρ ix)) (E.coef ix k) (V k)
      (E.coef ix k) (ν ^ (2 * s₁)) ((ch.pkg m m.2).r a (k + 1)) ≤
      ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁) := by
    intro k hk m a
    unfold floorBound
    refine ENNReal.ofReal_le_ofReal ?_
    have hak := E.coef_nonneg hB hρ0.le (i := ix) k
    have hraw := rawMoment_rate (c := c) (R := 4 * (16 * s₁) + 4) hρ1 hα
      ⟨(ch.pkg m m.2).gcoef_nonneg a hρ0.le, hg m a⟩ ⟨hak, (hu k hk).1⟩
      ⟨hV k, (hu k hk).2.1⟩ ⟨hak, (hu k hk).1⟩ (hr m a (k + 1) hk)
    set y := E.ρ ix ^ (2 * c * ((4 * (16 * s₁) + 4) * (rm + 1))) with hy
    have hy0 : 0 ≤ y := by positivity
    have hT0 : 0 ≤ ν ^ (2 * s₁) := by positivity
    have hη2 : 0 < (1 / (2 * (K : ℝ) + 2)) ^ 2 := by positivity
    have hD1 : 0 ≤ boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) := by positivity
    have hD2 : 0 ≤ tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 := by positivity
    have hnum : tailCost p * (rawMoment ((ch.pkg m m.2).gcoef a (E.ρ ix))
        (E.coef ix k) (V k) (E.coef ix k) ((ch.pkg m m.2).r a (k + 1)) (4 * (16 * s₁) + 4) *
        ν ^ (2 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ 2 ≤
        tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 * y * ν ^ (2 * s₁) := by
      calc _ ≤ tailCost p * (rawCap α (4 * (16 * s₁) + 4) rm * y * ν ^ (2 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ 2 := by
            gcongr
        _ = _ := by ring
    calc _ ≤ (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
          tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 * y * ν ^ (2 * s₁)) /
          (mL : ℝ) ^ (16 * s₁) := by
          gcongr
      _ ≤ 2 ^ (16 * s₁) * (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
          tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2) / ν ^ s₁ :=
          floor_arith hν hmL hm2 hD1 hD2 hsl₂
      _ = _ := by
          unfold floorCap
          ring
  have hbN : ∀ k < K, ∀ e ∈ ChkSet i ch ix (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)))) k ∩
      PreSet i (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)))) E k,
      stdPi (Width i.val) {z | snocCol (e, z) ∈ {e : StageSeed i (k + 1) | NoBad ch ix
        (floorThr E.cls i (1 / (2 * K + 2)) mL) (⟨i, e⟩ : Sample U K R (k + 1))}ᶜ} ≤
      ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) := by
    intro k hk e he
    obtain ⟨hc, hEn, hdd⟩ := he
    obtain ⟨hr', hl'⟩ := chk_record h htt S k hk.le e hc
    refine (noBad_prob h htt S hk hc hdd (hd k) (hV k) (hv k hk) (fun _ _ => 16 * s₁) hmL
      (fun _ _ => 1 / (2 * (K : ℝ) + 2)) (fun _ _ => hη) (fun m a hkm hcl => by
        simp only [floorThr, if_pos (And.intro hkm hcl)]) (fun _ _ => ν ^ (2 * s₁))
      (fun m a _ _ => hEn _ (mem_union_left _ (mem_image.mpr ⟨(m, a), mem_univ _, rfl⟩))) hr' hl').trans ?_
    calc _ ≤ ∑ _m : Fin (K + 1), ∑ _a : TestIdx 0, ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁) :=
          sum_le_sum fun m _ => sum_le_sum fun a _ => by
            split_ifs
            · exact hcB k hk m a
            · exact bot_le
      _ = _ := by
          simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          push_cast
          ring
  have hβ : ∀ k < K, ∑ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k,
      ENNReal.ofReal (momConst (E.coef ix) V (E.coef ix) d k pr.1 / pr.2) +
      ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) ≤
      (((K + 1) * 10 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) +
        ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) := by
    intro k hk
    refine add_le_add ?_ le_rfl
    have hcard : (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k).card ≤ (K + 1) * 10 := by
      refine (card_union_le _ _).trans ?_
      have h4 (f : Fin (K + 1) × TestIdx 0 → ℕ × ℝ) :
          ((univ : Finset (Fin (K + 1) × TestIdx 0)).image f).card ≤ (K + 1) * 5 :=
        card_image_le.trans (by simp)
      have := add_le_add (h4 fun ma : Fin (K + 1) × TestIdx 0 => ((4 * (16 * s₁) + 4) * d k *
        (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1), ν ^ (2 * s₁)))
        (h4 fun ma : Fin (K + 1) × TestIdx 0 => (d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * (32 * s₁), ν ^ (2 * s₁)))
      omega
    calc _ ≤ ∑ _pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k,
          ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) := sum_le_sum (hcE k hk)
      _ = _ := by rw [sum_const, nsmul_eq_mul]
      _ ≤ _ := mul_le_mul' (Nat.cast_le.mpr hcard) le_rfl
  have hT : ∀ k, ∀ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k, 0 < pr.2 := by
    intro k pr hpr
    rcases mem_union.mp hpr with hpr | hpr
    · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
      exact pow_pos hν0 _
    · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
      exact pow_pos hν0 _
  refine (chk_fail h htt _ hT S hd hV hv (fun j => (hB j).le) hpoly hbN hβ).trans (le_of_eq ?_)
  have hx : 0 ≤ momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁ := by positivity
  have hy : 0 ≤ floorCap p K s₁ α rm / ν ^ s₁ := by
    unfold floorCap
    positivity
  have e : failConst 0 p K s₁ α δ rm / ν ^ s₁ = recConst K * ((((K + 1) * 10 : ℕ) : ℝ) * (momCap α δ K ((64 * s₁ + 4) *
      (δ * (rm + 1))) / ν ^ s₁) + ((K + 1 : ℕ) : ℝ) * (5 * (floorCap p K s₁ α rm / ν ^ s₁))) := by
    unfold failConst
    push_cast
    ring
  rw [e, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_add (by positivity) (by positivity),
    ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_mul (Nat.cast_nonneg _),
    ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_natCast, ENNReal.ofReal_natCast, ENNReal.ofReal_natCast,
    ENNReal.ofReal_ofNat]

/-- The constants of the steps, features and chains, the step degrees and the chain degrees are uniformly bounded. -/
lemma exists_uniform_consts (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j)
    {d : ℕ → ℕ} (σ : Fin (K + 1) → FitData.PkgBounds 0) :
    ∃ (α : ℝ) (c δ rm : ℕ), 0 ≤ α ∧ 1 ≤ δ ∧
      (∀ ix, (∀ j < K, E.coef ix j ≤ α * E.ρ ix ^ c ∧ V j ≤ α * E.ρ ix ^ c) ∧
        ∀ m : Fin (K + 1), ∀ a, (σ m).gcoef a (E.ρ ix) ≤ α * E.ρ ix ^ c) ∧
      (∀ j < K, d j ≤ δ) ∧ ∀ m : Fin (K + 1), ∀ a, ∀ j ≤ K, (σ m).r a j ≤ rm := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun ix => zero_le_one.trans (h1 ix)
  have hc (j : ℕ) : Ctl E.ρ fun ix => E.coef ix j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have hQ : Ctl E.ρ fun ix => ∑ j ∈ range K, (E.coef ix j + V j) +
      ∑ m : Fin (K + 1), ∑ a : TestIdx 0, (σ m).gcoef a (E.ρ ix) :=
    (Ctl.sum h1 _ fun j _ => (hc j).add h1 (Ctl.const E.ρ (V j))).add h1
      (Ctl.sum h1 _ fun m _ => Ctl.sum h1 _ fun a _ =>
        (Ctl.const E.ρ _).mul h1 (hρ.pow h1 _))
  obtain ⟨α, c, hα, hb⟩ := hQ
  have hg (m : Fin (K + 1)) (a : TestIdx 0) (ix : ι) : 0 ≤ (σ m).gcoef a (E.ρ ix) :=
    (σ m).gcoef_nonneg a (zero_le_one.trans (h1 ix))
  have hj (j : ℕ) (ix : ι) : 0 ≤ E.coef ix j + V j :=
    add_nonneg (E.coef_nonneg hB (zero_le_one.trans (h1 ix)) j) (hV j)
  have hS1 (ix : ι) : 0 ≤ ∑ j ∈ range K, (E.coef ix j + V j) := sum_nonneg fun j _ => hj j ix
  have hS2 (ix : ι) : 0 ≤ ∑ m : Fin (K + 1), ∑ a : TestIdx 0, (σ m).gcoef a (E.ρ ix) :=
    sum_nonneg fun m _ => sum_nonneg fun a _ => hg m a ix
  refine ⟨α, c, 1 + ∑ j ∈ range K, d j, ∑ m : Fin (K + 1), ∑ a : TestIdx 0, ∑ j ∈ range (K + 1), (σ m).r a j, hα,
    le_add_of_nonneg_right (Nat.zero_le _), fun ix => ⟨fun j hjK => ?_, fun m a => ?_⟩, fun j hjK => ?_,
      fun m a j hjK => ?_⟩
  · have := single_le_sum (f := fun j => E.coef ix j + V j) (fun j _ => hj j ix) (mem_range.mpr hjK)
    have h2 := (this.trans (le_add_of_nonneg_right (hS2 ix))).trans ((le_abs_self _).trans (hb ix))
    exact ⟨by linarith [hV j], by linarith [E.coef_nonneg hB (zero_le_one.trans (h1 ix)) j]⟩
  · have h3 := single_le_sum (f := fun a : TestIdx 0 => (σ m).gcoef a (E.ρ ix))
      (fun a _ => hg m a ix) (mem_univ a)
    have h4 := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : TestIdx 0, (σ m).gcoef a (E.ρ ix))
      (fun m _ => sum_nonneg fun a _ => hg m a ix) (mem_univ m)
    exact (h3.trans h4).trans ((le_add_of_nonneg_left (hS1 ix)).trans ((le_abs_self _).trans (hb ix)))
  · exact le_add_left (single_le_sum (f := d) (fun j _ => Nat.zero_le _) (mem_range.mpr hjK))
  · have h3 := single_le_sum (f := fun j => (σ m).r a j) (fun j _ => Nat.zero_le _)
      (mem_range.mpr (Nat.lt_succ_of_le hjK))
    have h4 := single_le_sum (f := fun a : TestIdx 0 => ∑ j ∈ range (K + 1), (σ m).r a j)
      (fun a _ => Nat.zero_le _) (mem_univ a)
    have h5 := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : TestIdx 0, ∑ j ∈ range (K + 1), (σ m).r a j)
      (fun m _ => Nat.zero_le _) (mem_univ m)
    exact h3.trans (h4.trans h5)

/-- Constants `c₀`, `C₀`, `V`, `d` independent of `s`, and for each `s` a `K_s` independent of the chains with
constants `σ`: at every region profile with `ν ≥ 2` and `ρ^c₀ ≤ √ν / C₀` the `ChkSetup` facts hold at `ε = ν^(-3/8)`
and the energy cap holds, outside an event of probability at most `K_s / ν^s`. -/
theorem chk_rate (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j)
    (hρ : ∀ m, size U K (N m) ≤ E.ρ m) (σ : Fin (K + 1) → FitData.PkgBounds 0) :
    ∃ (c₀ : ℕ) (C₀ : ℝ) (V : ℕ → ℝ) (d : ℕ → ℕ), 0 < c₀ ∧ 1 ≤ C₀ ∧ (∀ j, 0 ≤ V j) ∧ (∀ j, 1 ≤ d j) ∧
      (∀ j < K, ∀ u, |feature U j (E.tt j) 0 u| ≤ V j * (1 + ‖u‖) ^ d j) ∧
      ∀ s : ℕ, ∃ Ks : ℝ, ∀ ch : Chains E K R, ch.bounds = σ → ∀ (ix : ι) (i : Region U K R), i.val = N ix → 2 ≤
          (least i : ℝ) → E.ρ ix ^ c₀ ≤
        √(least i : ℝ) / C₀ →
        ∃ (thr ε' : ℕ → TestIdx 0 → ℕ → ℝ) (Ens : ℕ → Finset (ℕ × ℝ)),
          ChkSetup ch i ix ((least i : ℝ) ^ (-(3 / 8) : ℝ)) ((least i : ℝ) ^ (-(3 / 8) : ℝ)) thr ε' (EnergyOk Ens) ∧
          seedLaw i K (ChkSet i ch ix thr (EnergyOk Ens) K)ᶜ ≤ ENNReal.ofReal (Ks / (least i : ℝ) ^ s) ∧
          EnergyCap ch d i Ens := by
  obtain ⟨V, d, hV, hd, hv⟩ := exists_growth h htt
  obtain ⟨Zc, Ze, hZ0, hZ⟩ := ctl_polyBound h1 hB (V := V) σ
  obtain ⟨α, c, δ, rm, hα, hδ, hu, hdδ, hr⟩ := exists_uniform_consts h1 hB hV (d := d) σ
  set E₂ : ℕ := 2 * c * δ ^ K * K * (δ * (rm + 1)) with hE₂
  set E₃ : ℕ := 2 * c * (rm + 1) with hE₃
  have hc0 : 0 < 512 * (E₂ + E₃ + Ze + 1) := Nat.mul_pos (by norm_num) (Nat.succ_pos _)
  refine ⟨512 * (E₂ + E₃ + Ze + 1), max 1 (Zc ^ 32), V, d, hc0, le_max_left _ _, hV, hd, hv, fun s =>
    ⟨failConst 0 p K (s + 1) α δ rm, fun ch hch ix i hix hν2 hsize => ?_⟩⟩
  subst hch
  have hν : 1 ≤ (least i : ℝ) := by linarith
  have hν0 : 0 < (least i : ℝ) := by linarith
  have hρi := h1 ix
  have hC : 1 ≤ max 1 (Zc ^ 32) := le_max_left _ _
  have hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ) :=
    (le_abs_self _).trans ((hZ ix).trans (poly_le hc0 hρi hC hsize hZ0 (le_max_right _ _) (by omega)))
  have hsl₁ : E.ρ ix ^ (2 * c * δ ^ K * K * ((64 * (s + 1) + 4) * (δ * (rm + 1)))) ≤ (least i : ℝ) ^ (s + 1) := by
    have := slope_le_pow hc0 hρi hC hsize (E := E₂) (by omega) (s₁ := s + 1) (by omega)
    rwa [hE₂, show 2 * c * δ ^ K * K * (δ * (rm + 1)) * (64 * (s + 1) + 4) =
      2 * c * δ ^ K * K * ((64 * (s + 1) + 4) * (δ * (rm + 1))) by ring] at this
  have hsl₂ : E.ρ ix ^ (2 * c * ((4 * (16 * (s + 1)) + 4) * (rm + 1))) ≤ (least i : ℝ) ^ (s + 1) := by
    have := slope_le_pow hc0 hρi hC hsize (E := E₃) (by omega) (s₁ := s + 1) (by omega)
    rwa [hE₃, show 2 * c * (rm + 1) * (64 * (s + 1) + 4) =
      2 * c * ((4 * (16 * (s + 1)) + 4) * (rm + 1)) by ring] at this
  obtain ⟨mL, hmL, hm1, hm2⟩ := exists_mL hν
  have hpoly : ∀ k < K, PolyMoments (laws U K R k i) := fun k hk =>
    show PolyMoments (lawAt U i.val k) from hix ▸ (dyck_population (N := N) (ρ := E.ρ) h
      (fun _ hj => branched_of_subsingleton h hj) hk.le (fun m => (size_mono hk.le).trans (hρ m))).regular.poly ix
  refine ⟨floorThr E.cls i (1 / (2 * K + 2)) mL, gapErr ch i ix V ((least i : ℝ) ^ (1 / 16 : ℝ)),
    energyChecks ch d (16 * (s + 1)) (32 * (s + 1)) ((least i : ℝ) ^ (2 * (s + 1))),
    chkSetup_of_poly h htt h1 hB hd hV hv ch i ix hix (hix ▸ hρ ix) (by omega) hν hP hm1 le_rfl
      (stepCap_of_poly h1 hB hV ch i ix hν hP), ?_,
    fun m hm a k e hEn => energy_cap (by omega) hν hm a k e hEn⟩
  refine (chk_prob_rate h htt h1 hB hd hV hv ch i ix hix (hix ▸ hρ ix) hpoly (s₁ := s + 1) (by omega) hν hP hmL hm1
      hm2 hα hδ
    (fun j hj => ⟨((hu ix).1 j hj).1, ((hu ix).1 j hj).2, hdδ j hj⟩) (hu ix).2 hr hsl₁ hsl₂).trans
    (ENNReal.ofReal_le_ofReal ?_)
  exact div_le_div_of_nonneg_left (failConst_nonneg hα 0 p K (s + 1) δ rm) (pow_pos hν0 s)
    (pow_le_pow_right₀ hν (Nat.le_succ s))

end TensorEngine.DyckTracking
