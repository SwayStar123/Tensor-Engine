import TensorEngine.Proofs.VardimRate.BetaStar.Main
import TensorEngine.Proofs.VardimRate.BorelTails.SquareLower

open Filter MeasureTheory TensorEngine.VardimRate
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

private lemma bounded_branch_lt (p d : ℕ) :
    1 / ((p:ℝ)+1)^(d/2) < 2 / (((p:ℝ)+1)^((d-1)/2)) := by
  have hp : (1:ℝ) ≤ p + 1 := by simp
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith [pow_le_pow_right₀ hp (show (d-1)/2 ≤ d/2 by omega),
    pow_pos (zero_lt_one.trans_le hp) (d/2)]

/-- The β* witnesses only need two slots in forward mode, and label one for a bounded test. -/
private lemma witness_exponent (forward : Bool) (D p b : ℕ) (hD : 1 ≤ D) :
    orientedExponent forward D (p+1:ℕ) b =
      BetaStar.exponent (if forward then min D 2 else D) p (b-1) := by
  let d := if forward then min D 2 else D
  have he : orientedExponent forward D (p+1:ℕ) b = exponent d (p+1:ℕ) b := by
    cases forward
    · rfl
    · by_cases h : D ≤ 1
      · have : D = 1 := by omega
        subst D
        simp [orientedExponent, forwardExponent, exponent, d]
      · simp [orientedExponent, forwardExponent, exponent, d, h, min_eq_right (by omega : 2 ≤ D),
          min_assoc]
  rw [he]
  change exponent d _ _ = BetaStar.exponent d p (b-1)
  cases b with
  | succ b =>
    simpa only [Nat.cast_succ, Nat.add_sub_cancel] using exponent_eq_betaStar d p b
  | zero =>
    have hlt := bounded_branch_lt p d
    have hu : 1 / ((p:ℝ)+1)^(d/2) ≤ 1 :=
      div_le_one_of_le₀ (one_le_pow₀ (by simp)) (by positivity)
    simp only [exponent, BetaStar.exponent, Nat.zero_sub, Nat.cast_zero, Nat.cast_succ,
      ite_true, zero_add, one_mul, min_eq_left hlt.le, min_eq_left hu]

/-- Moment-free beta-star witness transfer (linear or bounded readout, variance spike, terminal spike). -/
lemma depth_witness (forward : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (c : C) (a : ℝ) (ha : 0 < a) :
    ∃ P : Observable C, P.cls = c ∧ DepthClass forward D q b P ∧
      (∀ r' : C → ℝ, (∀ c, 0 < r' c) → center P r' = center P (fun _ => 1)) ∧
      ∃ ε > (0 : ℝ), LocalLower P r (fun x => x ^ orientedExponent forward D q b) a ε := by
  cases q with
  | zero => omega
  | succ p =>
    let d := if forward then min D 2 else D
    let j := b-1
    have hd : 1 ≤ d := by
      unfold d
      split <;> omega
    have hle : d ≤ D := by
      unfold d
      split <;> omega
    have hfw : forward = true → d ≤ 2 := by
      intro h
      simp [d, h]
    rw [witness_exponent forward D p b hD]
    rcases BetaStar.active_branch d p j hd with h | ⟨hd₂,hp,h⟩ | h
    · rw [show (if forward then min D 2 else D) = d from rfl, show b-1 = j from rfl, h]
      exact bounded_lower c D p b hD forward r hr a ha
    · obtain ⟨T,_,hv,_,_,ε,hε,_,hl⟩ := BetaStar.variance_lower c d p j j hd₂ hp (Or.inl rfl) ha h
      simp only [show (j != j) = false by simp, BetaStar.varianceWitness] at hv hl
      have hf : Continuous (fun x : ℝ => min |x| 1) := continuous_abs.min continuous_const
      have hg : ∃ K > (0:ℝ), ∀ x : ℝ, |min |x| 1| ≤ K * (1 + |x|)^b := by
        refine ⟨1,one_pos,fun x => ?_⟩
        rw [one_mul, abs_of_nonneg (le_min (abs_nonneg _) zero_le_one)]
        exact (min_le_right _ _).trans (one_le_pow₀ (le_add_of_nonneg_right (abs_nonneg _)))
      obtain ⟨P,hc,hpd,htr,hpoly,hctr,ht⟩ :=
        square_lower c d _ _ _ _ _ _ hd p j b r hr _ a ε hf hg hv hl
      refine ⟨P,hc,⟨by omega,by omega,hpoly,?_⟩,hctr,ε,hε,ht⟩
      intro hfor i hi
      have hd' := hfw hfor
      have he : d = 2 := by omega
      rw [htr]
      simp only [he]
      have : i < 2 := by omega
      interval_cases i <;> rfl
    · have hbj : b = j+1 := by
        by_cases hb : b = 0
        · have hlt := bounded_branch_lt p d
          have hle' : BetaStar.exponent d p j ≤ 1 / ((p:ℝ)+1)^(d/2) :=
            (min_le_right _ _).trans (min_le_left _ _)
          simp only [j,hb,Nat.zero_sub,Nat.cast_zero,zero_add,one_mul] at h hle'
          exact (hlt.not_ge (h ▸ hle')).elim
        unfold j
        omega
      obtain ⟨T,_,hv,_,_,hl⟩ := BetaStar.power_lower c d p j j hd (Or.inl rfl) ha h
      simp only [show (j != j) = false by simp, BetaStar.powerWitness, BetaStar.chain] at hv hl
      let κ := ((BetaStar.chain c d p (BetaStar.reluPow j T) false id).center (fun _ => 1))⁻¹
      let f := fun x => κ * BetaStar.reluPow j T x
      have hf : Continuous f := by
        unfold f BetaStar.reluPow
        fun_prop
      have hg : ∃ K > (0:ℝ), ∀ x, |f x| ≤ K * (1 + |x|)^b := by
        have hpl := BetaStar.scalar_pl_mul (BetaStar.reluPow_pl j T) κ
        let L := |κ| * (((j:ℝ)+1)*(1+|T|)^j)
        refine ⟨|f 0| + |L| + 1, by positivity, fun x => ?_⟩
        rw [hbj, ← Real.norm_eq_abs x]
        exact (Limits.PLn.growth hpl x).trans
          (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (by positivity))
      obtain ⟨P,hc,hpd,htr,hpoly,hctr,ht⟩ :=
        square_lower c d _ _ _ _ f _ hd p j b r hr _ a 1 hf hg hv hl
      refine ⟨P,hc,⟨by omega,by omega,hpoly,?_⟩,hctr,1,one_pos,ht⟩
      intro hfor i hi
      have hd' := hfw hfor
      have hi' : i < d := by omega
      rw [htr]
      interval_cases d <;> interval_cases i <;> rfl

/-- Turning a one-class lower tail into a matching box tail only rescales the exponent constant. -/
lemma local_lower_to_box (P : Observable C) (H : ℝ → ℝ) (h : ∀ r : C → ℝ, (∀ c, 0 < r c) → center P r = center P (fun _ => 1))
    (β R a ε : ℝ) (hR : 1 ≤ R) (hβ : 0 < β) (ha : 0 < a) (hH : H = fun x => x ^ β)
    (hl : LocalLower P (fun _ => 1) H (a / R ^ β) ε) :
    ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ box R, N ≤ minDim n →
      ENNReal.ofReal (k * Real.exp (-(a * H (minDim n : ℝ)))) ≤
        tail P n (center P (VardimRate.minimumRatios n)) ε := by
  subst H
  obtain ⟨K, hK, N, hl⟩ := hl
  refine ⟨K, hK, N, fun n hn hN => ?_⟩
  have hbox : Balanced n R (minDim n) := hn
  have hnc : N ≤ n P.cls := hN.trans (Nat.cast_le.mp (hbox.lower _))
  have hc := hl n hnc
  have hp : ∀ c, 0 < VardimRate.minimumRatios n c :=
    fun c => div_pos (Nat.cast_pos.2 (hbox.pos c)) (zero_lt_one.trans_le hbox.one_le)
  rw [h _ hp]
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) hc
  apply mul_le_mul_of_nonneg_left _ hK.le
  apply Real.exp_le_exp.2
  apply neg_le_neg
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  have hRp : 0 < R ^ β := Real.rpow_pos_of_pos hR₀ _
  calc
    a / R ^ β * (n P.cls : ℝ) ^ β ≤ a / R ^ β * (R * (minDim n : ℝ)) ^ β :=
      mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Nat.cast_nonneg _) (hbox.upper _) hβ.le)
        (div_nonneg ha.le hRp.le)
    _ = a * (minDim n : ℝ) ^ β := by
      rw [Real.mul_rpow hR₀.le (Nat.cast_nonneg _), ← mul_assoc, div_mul_cancel₀ _ hRp.ne']

/-- Matching upper-width cost for integer labels; formulated at a prescribed square reference ratio. -/
theorem vardim_borel_depth_sharp (forward : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (a : ℝ) (ha : 0 < a) :
    ∃ P : Observable C, DepthClass forward D q b P ∧ ∃ ε > (0 : ℝ),
      LocalLower P (fun _ => 1) (fun x => x ^ orientedExponent forward D q b) a ε := by
  obtain ⟨P, _, hc, _, ε, hε, hl⟩ := depth_witness forward D q b hD hq
    (fun _ => 1) (fun _ => one_pos) (Classical.arbitrary C) a ha
  exact ⟨P, hc, ε, hε, hl⟩

/-- A matching moving-centre lower bound on every balanced box, for integer labels only. -/
theorem vardim_borel_box_sharp (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (R a : ℝ) (hR : 1 ≤ R) (ha : 0 < a) :
    ∃ P : Observable C, DepthClass false D q b P ∧ ∃ ε > (0 : ℝ),
      ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ box R, N ≤ minDim n →
        ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ exponent D q b))) ≤
          tail P n (center P (VardimRate.minimumRatios n)) ε := by
  let β := exponent D q b
  have hβ : 0 < β := by
    unfold β exponent
    have hq₀ : (0 : ℝ) < q := by exact_mod_cast (show 0 < q from zero_lt_one.trans_le hq)
    have hb₀ : (0 : ℝ) ≤ b := Nat.cast_nonneg b
    refine lt_min one_pos (lt_min (by positivity) ?_)
    split_ifs with hb
    · exact one_pos
    · have : (0 : ℝ) < b := lt_of_le_of_ne hb₀ (Ne.symm hb)
      positivity
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  obtain ⟨P, _, hc, hcenter, ε, hε, hl⟩ := depth_witness false D q b hD hq
    (fun _ => 1) (fun _ => one_pos) (Classical.arbitrary C) (a / R ^ β) (by positivity)
  exact ⟨P, hc, ε, hε, local_lower_to_box P _ hcenter β R a ε hR hβ ha rfl hl⟩

#print axioms vardim_borel_box_sharp
#print axioms vardim_borel_depth_sharp

end TensorEngine.VardimReal.BorelTails
