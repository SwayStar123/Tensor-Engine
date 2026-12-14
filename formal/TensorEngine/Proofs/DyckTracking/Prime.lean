/- P483 Theorem 1': the good-event tracking error of an observable at every positive profile, with `c`, `c₀`, `C₀`
   independent of the tolerance exponent and the order. -/
import TensorEngine.Proofs.DyckTracking.PopRate
import TensorEngine.Proofs.DyckTracking.PopChain
import TensorEngine.Proofs.DyckTracking.Matrices

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {U : Usage C M}

/-- Fit data with the size as the controlling quantity and pairwise distinct slope and scale parameters. -/
def sizeFit (U : Usage C M) (K : ℕ) (a : C) (tt : ℕ → ℕ) : FitData U (2 * K + 2) where
  cls := a
  tt := tt
  B := fun _ => 1
  c := fun _ => 0
  ρ := size U K
  κ := fun j => ⟨min j K, by omega⟩
  κ' := fun j => ⟨K + 1 + min j K, by omega⟩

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

/-- P483 Theorem 1' on matrix draws: for every positive profile with `ν ≥ 2` and `size^c₀ ≤ √ν / C₀` the average of a
Borel observable is within `ν^(-κ) size^c` of its limit except on probability `K' / ν^s`, the constants `c`, `c₀`,
`C₀` depending on the program and on the growth of the observable alone. -/
theorem dyck_rate_uniform (h : Admissible U K) (a : C) (F : Observable K) (hm : Measurable fun u => F (u, 0))
    (hg : PolyBounded fun u => F (u, 0)) :
    ∃ (cc c₀ : ℕ) (C₀ : ℝ), ∀ κ : ℝ, 0 < κ → κ < 1 / 8 → ∀ s : ℕ, ∃ K' : ℝ, ∀ n : PosProfile C,
      2 ≤ (minDim n.val : ℝ) → size U K n ^ c₀ ≤ √(minDim n.val : ℝ) / C₀ →
      matsLaw M (Width n) {W | (minDim n.val : ℝ) ^ (-κ) * size U K n ^ cc ≤
        |U.skeleton.average .input n a F W - U.skeleton.realLimit (moving U n) a F|} ≤
        ENNReal.ofReal (K' / (minDim n.val : ℝ) ^ s) := by
  obtain ⟨A, hA, q, hq⟩ := hg.exists_nonneg
  have htest := observe_test (U := U) a hA hm hq
  choose! tt htt using fun j : ℕ => Link.exists U j
  have h1 : ∀ n, 1 ≤ (sizeFit U K a tt).ρ n := fun n => one_le_size
  have hρ : ∀ n, size U K n ≤ (sizeFit U K a tt).ρ n := fun _ => le_rfl
  have H : Population U id (sizeFit U K a tt).ρ K := dyck_population (N := id) h le_rfl hρ
  obtain ⟨B, c, hB, ch, g, hgK, hdown, hG⟩ := exists_chains_test (R := ⊤) (sizeFit U K a tt) h (fun j _ => htt j) h1 hρ H
    (fun j hj j' hj' he => by
      have := congrArg Fin.val he
      simp only [sizeFit] at this
      omega)
    (fun j hj j' hj' he => by
      have := congrArg Fin.val he
      simp only [sizeFit] at this
      omega)
    (fun j hj j' hj' he => by
      have := congrArg Fin.val he
      simp only [sizeFit] at this
      omega)
    htest.meas htest.reads hA htest.growth
  have h1' : ∀ n, 1 ≤ ((sizeFit U K a tt).withB B c).ρ n := h1
  obtain ⟨c₀, C₀, V, d, hc₀, hC₀, hV, hd, hv, Hs⟩ := chk_rate h (fun j _ => htt j) h1' hB hρ ch
  obtain ⟨Cp, cp, hCp, hPb⟩ := Ctl.sum h1' (range K) fun j _ => ctl_stepW (V := V) h1' ch j
  refine ⟨cp, c₀, C₀, fun κ hκ0 hκ1 s => ?_⟩
  obtain ⟨Ks, HK⟩ := Hs s
  refine ⟨|Ks| + ((2 * (1 + Cp)) ^ 6) ^ s, fun n hν hsz => ?_⟩
  have hν0 : (0 : ℝ) < minDim n.val := by linarith
  by_cases hl : (2 * (1 + Cp)) ^ 6 ≤ (minDim n.val : ℝ)
  · let i : Region U K ⊤ := ⟨n, fun _ _ _ _ => le_top⟩
    obtain ⟨thr, ε', Ens, S, hprob, cap⟩ := HK i hν hsz
    rw [on_matrices h a i F hm]
    refine (measure_mono ?_).trans (hprob.trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
      (by linarith [le_abs_self Ks, pow_nonneg (pow_nonneg (by linarith : (0 : ℝ) ≤ 2 * (1 + Cp)) 6) s]) (by positivity))))
    intro e he hc
    have hgd := good_error h (fun j _ => htt j) h1' hB S hd hV hv cap (g := g n) (hdown n) (hG n) e hc
    rw [hgK n] at hgd
    have hP : ∑ j ∈ range K, stepW ch V n j ≤ Cp * size U K n ^ cp := (le_abs_self _).trans (hPb n)
    have hlt := rate_numeric (cp := cp) (by linarith) one_le_size hCp hP hκ1 hl
    have he' : (minDim n.val : ℝ) ^ (-κ) * size U K n ^ cp ≤
        |emp (⟨i, e⟩ : Sample U K ⊤ K) a (observe U a F) - pop i (observe U a F)| := he
    exact lt_irrefl _ ((he'.trans hgd).trans_lt hlt)
  · refine (prob_le_one).trans (ENNReal.one_le_ofReal.mpr ?_)
    rw [le_div_iff₀ (by positivity)]
    have : (minDim n.val : ℝ) ^ s ≤ ((2 * (1 + Cp)) ^ 6) ^ s := pow_le_pow_left₀ hν0.le (not_le.mp hl).le s
    linarith [abs_nonneg Ks]

end TensorEngine.DyckTracking
