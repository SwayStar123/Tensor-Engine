/- P483 Theorem 1' and P485 Theorem 3′: the tracking error of an observable and of the scalars at every profile of a
   family with an inactivity radius, with `cc`, `c₀`, `C₀` independent of the tolerance exponent, the order and the
   observables. -/
import TensorEngine.Proofs.DyckTracking.FbCore

open MeasureTheory Finset Filter Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {U : Usage C M L}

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

/-- P485 Theorem 3′: for every profile `N i` of a family with an inactivity radius, `ν ≥ 2` and
`(size/r)^c₀ ≤ √ν / C₀`, the average of every observable with the polynomial θ-jet envelope `(A, q, e)` and the
terminal scalars are within `ν^(-κ) (size/r)^cc` of their limits except on probability `K' / ν^s`. The constants `cc`,
`c₀`, `C₀` depend on the program, the class, the family with its radius and the envelope, `K'` also on `s`, and none
on `κ` or on the observables. -/
theorem dyck_rate_uniform {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K) (hp : PolyMaps U)
    (hI : InactiveRadius U K N r) (hb : JetBoxes U K N r) {S₀ : Set (Row L)}
    (hS₀ : ∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (a : C) (A : ℝ) (q e : ℕ) :
    ∃ (cc c₀ : ℕ) (C₀ : ℝ), 0 < C₀ ∧ ∀ s : ℕ, ∃ K' : ℝ, ∀ κ : ℝ, 0 < κ → κ < 1 / 8 →
      ∀ F : ι → Observable K L, (∀ j, PolyJetBy A q e S₀ fun u θ => F j (u, θ)) → ∀ i : ι,
      2 ≤ (minDim (N i).val : ℝ) → (size U K (N i) / r i) ^ c₀ ≤ √(minDim (N i).val : ℝ) / C₀ →
      matsLaw M (Width (N i)) {W | (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
          |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
        (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
          ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
        ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  let P : Finset (Fin K) → Type := fun Z => {i : ι // ∀ j : Fin K, pivot U (N i) j = 0 ↔ j ∈ Z}
  have hZ : ∀ Z : Finset (Fin K), ∃ (cc c₀ : ℕ) (C₀ : ℝ), 0 < C₀ ∧ ∀ s : ℕ, ∃ K' : ℝ, ∀ κ : ℝ, 0 < κ → κ < 1 / 8 →
      ∀ F : P Z → Observable K L, (∀ j, PolyJetBy A q e S₀ fun u θ => F j (u, θ)) → ∀ i : P Z,
      2 ≤ (minDim (N i.val).val : ℝ) → (size U K (N i.val) / r i.val) ^ c₀ ≤ √(minDim (N i.val).val : ℝ) / C₀ →
      matsLaw M (Width (N i.val)) {W | (minDim (N i.val).val : ℝ) ^ (-κ) * (size U K (N i.val) / r i.val) ^ cc ≤
          |U.skeleton.average .input (N i.val) a (F i) W - U.skeleton.realLimit (moving U (N i.val)) a (F i)| ∨
        (minDim (N i.val).val : ℝ) ^ (-κ) * (size U K (N i.val) / r i.val) ^ cc ≤
          ‖U.skeleton.parameters .input (N i.val) K W - thetaStar U (N i.val) K‖} ≤
        ENNReal.ofReal (K' / (minDim (N i.val).val : ℝ) ^ s) := fun Z => by
    refine fb_rate_core (N := fun i : P Z => N i.val) (r := fun i => r i.val) h hp
      ⟨fun i => hI.pos _, fun i => hI.dead _⟩ (hb.comap Subtype.val) (fun i => hS₀ i.val)
      htime (fun j hj => ?_) a A q e
    · intro _
      by_cases hm : (⟨j, hj⟩ : Fin K) ∈ Z
      · exact Or.inl fun i => (i.2 ⟨j, hj⟩).2 hm
      · exact Or.inr fun i => lt_of_le_of_ne (h.pivot_nonneg hj (N i.val)) fun hz => hm ((i.2 ⟨j, hj⟩).1 hz.symm)
  choose cc c₀ C₀ hC₀ HK using hZ
  refine ⟨∑ Z, cc Z, ∑ Z, c₀ Z, 1 + ∑ Z, C₀ Z, add_pos_of_pos_of_nonneg one_pos (sum_nonneg fun Z _ => (hC₀ Z).le),
      fun s => ?_⟩
  choose K' hK' using fun Z => HK Z s
  refine ⟨∑ Z, |K' Z|, fun κ hκ0 hκ1 F hF i hν hsz => ?_⟩
  set Z : Finset (Fin K) := univ.filter fun j : Fin K => pivot U (N i) j = 0 with hZd
  have hnZ : ∀ j : Fin K, pivot U (N i) j = 0 ↔ j ∈ Z := fun j => by simp [hZd]
  set ρ : ℝ := size U K (N i) / r i with hρd
  have hρ1 : 1 ≤ ρ := one_le_size.trans (le_div_self (zero_le_one.trans one_le_size) (hI.pos i).1 (hI.pos i).2)
  have hν0 : 0 < (minDim (N i).val : ℝ) := by linarith
  have hC1 : C₀ Z ≤ 1 + ∑ Z, C₀ Z := by
    linarith [single_le_sum (f := C₀) (fun Z _ => (hC₀ Z).le) (mem_univ Z)]
  have hsz' : ρ ^ c₀ Z ≤ √(minDim (N i).val : ℝ) / C₀ Z :=
    ((pow_le_pow_right₀ hρ1 (single_le_sum (f := c₀) (fun _ _ => Nat.zero_le _) (mem_univ Z))).trans hsz).trans
      (div_le_div_of_nonneg_left (Real.sqrt_nonneg _) (hC₀ Z) hC1)
  have hmono : {W | (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ (∑ Z, cc Z) ≤
        |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
      (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ (∑ Z, cc Z) ≤
        ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ⊆
      {W | (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ cc Z ≤
        |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
      (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ cc Z ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} := by
    have : (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ cc Z ≤ (minDim (N i).val : ℝ) ^ (-κ) * ρ ^ (∑ Z, cc Z) :=
      mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hρ1 (single_le_sum (f := cc)
          (fun _ _ => Nat.zero_le _) (mem_univ Z)))
        (Real.rpow_nonneg hν0.le _)
    exact fun W hW => hW.imp this.trans this.trans
  refine (measure_mono hmono).trans <| (hK' Z κ hκ0 hκ1 (fun m => F m.val) (fun m => hF m.val) ⟨i, hnZ⟩
      hν hsz').trans ?_
  exact ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
    ((le_abs_self _).trans (single_le_sum (f := fun Z => |K' Z|)
        (fun _ _ => abs_nonneg _) (mem_univ Z))) (by positivity))

/-- Along profiles with `ν → ∞` and size `ν^o(1)` the average of every observable under the envelope tracks at every
tolerance and order, with `K'` depending on the program, the class, the envelope and the order alone (P483 §16.2). -/
theorem dyck_rate_subpoly {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : Admissible U K) (hp : PolyMaps U)
    (hI : InactiveRadius U K N r) (hb : JetBoxes U K N r) {S₀ : Set (Row L)}
    (hS₀ : ∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) (htime : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K)
    (a : C) (A : ℝ) (q e s : ℕ) :
    ∃ K' : ℝ, ∀ {l : Filter ι},
      Tendsto (fun i => (minDim (N i).val : ℝ)) l atTop →
      (∀ δ : ℝ, 0 < δ → ∀ᶠ i in l, size U K (N i) / r i ≤ (minDim (N i).val : ℝ) ^ δ) → ∀ {ε : ℝ}, 0 < ε →
      ∀ᶠ i in l, ∀ F : ι → Observable K L, (∀ j, PolyJetBy A q e S₀ fun u θ => F j (u, θ)) →
        matsLaw M (Width (N i))
          {W | ε ≤ |U.skeleton.average .input (N i) a (F i) W -
            U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
            ε ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
          ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s) := by
  obtain ⟨cc, c₀, C₀, hC₀, H⟩ := dyck_rate_uniform h hp hI hb hS₀ htime a A q e
  obtain ⟨K', hK'⟩ := H s
  refine ⟨K', fun {l} hν hρ {ε} hε => ?_⟩
  set δ : ℝ := 1 / (32 * ((c₀ + cc : ℕ) + 1)) with hδ
  have hδ0 : 0 < δ := by positivity
  have ha := ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 15 / 32)).comp hν).eventually_ge_atTop C₀
  have hb := ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 32)).comp hν).eventually_gt_atTop ε⁻¹
  filter_upwards [hν.eventually_ge_atTop 2, ha, hb, hρ δ hδ0] with i hi2 hia hib hsz F hF
  have hν1 : 1 ≤ (minDim (N i).val : ℝ) := by linarith
  have hs1 : 1 ≤ size U K (N i) / r i :=
    one_le_size.trans (le_div_self (zero_le_one.trans one_le_size) (hI.pos i).1 (hI.pos i).2)
  have hpow : ∀ c : ℕ, c ≤ c₀ + cc → (size U K (N i) / r i) ^ c ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) := by
    intro c hc
    have hc' : (c : ℝ) ≤ ((c₀ + cc : ℕ) : ℝ) + 1 := by exact_mod_cast hc.trans (Nat.le_succ _)
    calc (size U K (N i) / r i) ^ c ≤ ((minDim (N i).val : ℝ) ^ δ) ^ c :=
        pow_le_pow_left₀ (zero_le_one.trans hs1) hsz c
      _ = (minDim (N i).val : ℝ) ^ (δ * c) := by rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
      _ ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) := Real.rpow_le_rpow_of_exponent_le hν1 (by
          calc δ * c ≤ δ * (((c₀ + cc : ℕ) : ℝ) + 1) := mul_le_mul_of_nonneg_left hc' hδ0.le
            _ = 1 / 32 := by
              rw [hδ]
              field_simp)
  refine (measure_mono fun W hW => ?_).trans (hK' (1 / 16) (by norm_num) (by norm_num) F hF i hi2 ?_)
  · have hlt : (minDim (N i).val : ℝ) ^ (-(1 / 16) : ℝ) * (size U K (N i) / r i) ^ cc < ε := by
      calc _ ≤ (minDim (N i).val : ℝ) ^ (-(1 / 16) : ℝ) * (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) :=
            mul_le_mul_of_nonneg_left (hpow cc (Nat.le_add_left _ _)) (Real.rpow_nonneg (by linarith) _)
        _ = ((minDim (N i).val : ℝ) ^ (1 / 32 : ℝ))⁻¹ := by
          rw [← Real.rpow_add (by linarith), ← Real.rpow_neg (by linarith)]
          norm_num
        _ < ε := (inv_lt_comm₀ hε (lt_of_le_of_lt (inv_nonneg.mpr hε.le) hib)).mp hib
    exact hW.imp hlt.le.trans hlt.le.trans
  · rw [Real.sqrt_eq_rpow, le_div_iff₀ hC₀]
    calc (size U K (N i) / r i) ^ c₀ * C₀ ≤ (minDim (N i).val : ℝ) ^ (1 / 32 : ℝ) *
        (minDim (N i).val : ℝ) ^ (15 / 32 : ℝ) :=
          mul_le_mul (hpow c₀ (Nat.le_add_right _ _)) hia hC₀.le (Real.rpow_nonneg (by linarith) _)
      _ = (minDim (N i).val : ℝ) ^ (1 / 2 : ℝ) := by
        rw [← Real.rpow_add (by linarith)]
        norm_num

end TensorEngine.DyckTracking
