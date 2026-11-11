import TensorEngine.Proofs.Blocks.RectZdot.RayReal.Det
import TensorEngine.Proofs.Programs.Stability.Program

/-! The setup of `RayReal` and the quantitative stability of the inputs (`avg_prob`). -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

section Quant

/-- A class program of sizes n1 and a block program of sizes μ d on the square width w, all sizes at least κ w and
    within η w of each other (eventually). -/
structure RealSetup (P : CSpec) (d : Fin P.C → ℕ) (μ : ℕ → ℕ) (n1 : ℕ → Fin P.C → ℕ) (κ η : ℝ) : Prop where
  le1w : ∀ w c, n1 w c ≤ w
  le2w : ∀ w c, μ w * d c ≤ w
  hμ : Tendsto μ atTop atTop
  κ_pos : 0 < κ
  η_nonneg : 0 ≤ η
  lower1 : ∀ᶠ w in atTop, ∀ c, κ * w ≤ n1 w c
  lower2 : ∀ᶠ w in atTop, ∀ c, κ * w ≤ ((μ w * d c : ℕ) : ℝ)
  close : ∀ᶠ w in atTop, ∀ c, |(n1 w c : ℝ) - (μ w * d c : ℕ)| ≤ η * w

/-- The coefficient of the earlier columns' mean squares in the input difference of instruction k. -/
def Aco (P : CSpec) (L : ℕ → NNReal) (κ : ℝ) (k : ℕ) : ℝ := 2 * P.σ k ^ 2 * (L k : ℝ) ^ 2 / κ

/-- The coefficient of η in the input difference of instruction k. -/
def Eco (P : CSpec) (B : ℕ → ℝ) (κ : ℝ) (k : ℕ) : ℝ := P.σ k ^ 2 * B k ^ 2 * (2 / κ ^ 2 + 2 / κ)

/-- Σ_{s<k} 64 T_s for T_k = A_k Σ_{s<k} 64 T_s + E_k. -/
def Upre (A E : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => Upre A E k + 64 * (A k * Upre A E k + E k)

lemma sum_Tco (A E : ℕ → ℝ) (k : ℕ) : ∑ s : Fin k, 64 * (A s * Upre A E s + E s) = Upre A E k := by
  induction k with
  | zero => simp [Upre]
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    simp [Upre]

lemma sq_sub_le_abs {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : (a - b) ^ 2 ≤ |a ^ 2 - b ^ 2| := by
  have : a ^ 2 - b ^ 2 = (a - b) * (a + b) := by ring
  rw [this, abs_mul, abs_of_nonneg (add_nonneg ha hb), ← sq_abs (a - b), sq]
  exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith, by linarith⟩) (abs_nonneg _)

variable {P : CSpec} {d : Fin P.C → ℕ} {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {κ η : ℝ}

/-- The input difference of the class program and the block program, eventually in the width. -/
lemma input_det (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (k : ℕ) :
    ∀ᶠ w in atTop, ∀ Ws : Idx P.M w → ℝ,
      Stab.ms (xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k)
      ≤ Aco P L κ k * ∑ s : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i s
          - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s) + Eco P B κ k * η := by
  filter_upwards [H.lower1, H.lower2, H.close, eventually_gt_atTop 0] with w h1 h2 h3 hw0 Ws
  have hκ := H.κ_pos
  have hη := H.η_nonneg
  have hw0' : (0 : ℝ) < w := by exact_mod_cast hw0
  let φ' : (Fin k → ℝ) → ℝ := fun u => P.φ k (fun t => if P.outC t = P.inC k then u t else 0)
  have hφ' : ∀ u v, |φ' u - φ' v| ≤ (L k : ℝ) * ‖u - v‖ := fun u v => lip_mask (P.φ k) (hL k) _ u v
  have hx : (xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k)
      = fun j : Fin w => (if (j : ℕ) < n1 w (P.inC k) then Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j)) else 0)
        - (if (j : ℕ) < blkSize P d μ w (P.inC k) then Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j)) else 0) := by
    funext j
    simp only [Pi.sub_apply, Stab.xin_self]
    rfl
  rw [hx]
  refine (ms_input_le_b (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) _ _ (P.σ k) (B k)
    (fun j => φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j))
    (fun j => φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j)) (fun j => hB k _) (fun j => hB k _)).trans ?_
  have hms := Stab.ms_rowwise_le φ' hφ' (gvarsT P.mat P.tr (cX P n1) w k Ws)
    (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws)
  set S := ∑ s : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i s
          - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s) with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun s _ => Stab.ms_nonneg _
  set c := P.colC (P.mat k) with hc
  have hn1 : κ * w ≤ n1 w c := h1 c
  have hn2 : κ * w ≤ (blkSize P d μ w c : ℕ) := h2 c
  have hn1p : (0 : ℝ) < n1 w c := lt_of_lt_of_le (by positivity) hn1
  have hn2p : (0 : ℝ) < (blkSize P d μ w c : ℕ) := lt_of_lt_of_le (by positivity) hn2
  have hsq : ∀ (n : ℕ), Real.sqrt ((w : ℝ) / n) ^ 2 = (w : ℝ) / n := fun n =>
    Real.sq_sqrt (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  have ha1 : (w : ℝ) / n1 w c ≤ 1 / κ := by
    rw [div_le_div_iff₀ hn1p hκ]
    nlinarith
  have ha2 : (w : ℝ) / (blkSize P d μ w c : ℕ) ≤ 1 / κ := by
    rw [div_le_div_iff₀ hn2p hκ]
    nlinarith
  have hdiff : (Real.sqrt ((w : ℝ) / n1 w c) - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2 ≤ η / κ ^ 2 := by
    refine (sq_sub_le_abs (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)).trans ?_
    rw [hsq, hsq]
    have e : (w : ℝ) / n1 w c - (w : ℝ) / (blkSize P d μ w c : ℕ)
        = w * ((blkSize P d μ w c : ℕ) - n1 w c) / (n1 w c * (blkSize P d μ w c : ℕ)) := by
      field_simp
    rw [e, abs_div, abs_mul, abs_of_pos hw0', abs_of_pos (mul_pos hn1p hn2p), abs_sub_comm]
    have h3c := h3 c
    rw [div_le_div_iff₀ (mul_pos hn1p hn2p) (by positivity)]
    have hk2 : (κ * w) * (κ * w) ≤ n1 w c * (blkSize P d μ w c : ℕ) :=
      mul_le_mul hn1 hn2 (by positivity) hn1p.le
    have : (w : ℝ) * |(n1 w c : ℝ) - (blkSize P d μ w c : ℕ)| ≤ w * (η * w) :=
      mul_le_mul_of_nonneg_left h3c hw0'.le
    nlinarith [mul_nonneg hη (sq_nonneg (w : ℝ)), sq_nonneg κ]
  have hcard : (((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => min (n1 w (P.inC k))
        (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧ (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card
        : ℝ) / w ≤ η := by
    rw [div_le_iff₀ hw0']
    have hc1 := card_Ico_le (w := w) (min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))
      (max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))
    have hc2 : (((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => min (n1 w (P.inC k))
        (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧ (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card
        : ℝ) ≤ |(n1 w (P.inC k) : ℝ) - (blkSize P d μ w (P.inC k) : ℕ)| := by
      have hle : min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) ≤ max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) :=
        (min_le_left _ _).trans (le_max_left _ _)
      have := (Nat.cast_le (α := ℝ)).2 hc1
      rw [Nat.cast_sub hle] at this
      refine this.trans ?_
      rcases le_total (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) with h | h
      · rw [min_eq_left h, max_eq_right h, abs_sub_comm]
        exact le_abs_self _
      · rw [min_eq_right h, max_eq_left h]
        exact le_abs_self _
    exact hc2.trans (h3 (P.inC k))
  have hσ := sq_nonneg (P.σ k)
  have hBk : 0 ≤ B k := (abs_nonneg _).trans (hB k 0)
  have t1 : 2 * P.σ k ^ 2 * Real.sqrt ((w : ℝ) / n1 w c) ^ 2 * Stab.ms (fun j =>
      φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j) - φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j))
      ≤ Aco P L κ k * S := by
    rw [hsq]
    calc _ ≤ 2 * P.σ k ^ 2 * ((w : ℝ) / n1 w c) * ((L k : ℝ) ^ 2 * S) :=
          mul_le_mul_of_nonneg_left hms (by positivity)
      _ ≤ 2 * P.σ k ^ 2 * (1 / κ) * ((L k : ℝ) ^ 2 * S) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ha1 (by positivity)) (by positivity)
      _ = Aco P L κ k * S := by unfold Aco; field_simp
  have t2 : 2 * P.σ k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c) - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2
      * B k ^ 2 ≤ 2 * P.σ k ^ 2 * B k ^ 2 * (η / κ ^ 2) := by
    calc _ = 2 * P.σ k ^ 2 * B k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c)
          - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hdiff (by positivity)
  have t3 : P.σ k ^ 2 * B k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c) ^ 2
      + Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ)) ^ 2) * ((((Finset.univ : Finset (Fin w)).filter
        (fun j : Fin w => min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧
          (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card : ℝ) / w)
      ≤ P.σ k ^ 2 * B k ^ 2 * (2 / κ) * η := by
    rw [hsq, hsq]
    have : (w : ℝ) / n1 w c + (w : ℝ) / (blkSize P d μ w c : ℕ) ≤ 2 / κ := by
      have := add_le_add ha1 ha2
      linarith [show 1 / κ + 1 / κ = 2 / κ by ring]
    exact mul_le_mul (mul_le_mul_of_nonneg_left this (by positivity)) hcard (by positivity) (by positivity)
  have e : Eco P B κ k * η = 2 * P.σ k ^ 2 * B k ^ 2 * (η / κ ^ 2) + P.σ k ^ 2 * B k ^ 2 * (2 / κ) * η := by
    unfold Eco
    ring
  rw [e]
  linarith [t1, t2, t3]

/-- **The inputs are close if the earlier columns are** (quantitative form: ms ≤ θ + o(1) in probability). -/
lemma input_approx (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (k : ℕ) (θ : ℕ → ℝ)
    (hθ : Aco P L κ k * ∑ c : Fin k, 64 * θ c + Eco P B κ k * η ≤ θ k)
    (hc : ∀ c : Fin k, Stab.MsApprox (64 * θ c) (fun w Ws i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
        - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)) :
    Stab.MsApprox (θ k) (fun w Ws => xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k) := by
  intro ε hε
  have hA : 0 ≤ Aco P L κ k := div_nonneg (by positivity) H.κ_pos.le
  set Ak := Aco P L κ k with hAk
  set ε₁ : ℝ := ε / (2 * (Ak * k + 1)) with hε₁
  have hε₁pos : 0 < ε₁ := by positivity
  have hsum : Tendsto (fun n => ∑ c : Fin k, matsLaw P.M n {Ws | 64 * θ c + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) n k Ws i c - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n k Ws i c)})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin k)) fun c _ => hc c ε₁ hε₁pos
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [input_det L hL B hB H k] with w hw
  refine (measure_mono (t := ⋃ c : Fin k, {Ws | 64 * θ c + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) w k Ws i c - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)})
    fun Ws (hWs : θ k + ε ≤ _) => ?_).trans (measure_iUnion_fintype_le _ _)
  by_contra hcon
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hcon
  have h1 := hw Ws
  have h2 : ∑ c : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c) ≤ ∑ c : Fin k, (64 * θ c + ε₁) :=
    Finset.sum_le_sum fun c _ => (hcon c).le
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
  have h3 : Ak * ∑ c : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)
      ≤ Ak * (∑ c : Fin k, 64 * θ c + k * ε₁) := mul_le_mul_of_nonneg_left h2 hA
  have h4 : Ak * (k * ε₁) ≤ ε / 2 := by
    rw [hε₁, ← mul_assoc, mul_div_assoc']
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith [mul_nonneg hA (Nat.cast_nonneg k : (0 : ℝ) ≤ k)]
  nlinarith

lemma cols_restrict_approx (X X' : InMap) {k K : ℕ} (hk : k ≤ K) (θ : ℕ → ℝ)
    (hs : ∀ s : Fin K, (s : ℕ) < k → Stab.MsApprox (64 * θ s) (fun n Ws i =>
      gvarsT P.mat P.tr X n K Ws i s - gvarsT P.mat P.tr X' n K Ws i s)) :
    ∀ c : Fin k, Stab.MsApprox (64 * θ c) (fun n Ws i =>
      gvarsT P.mat P.tr X n k Ws i c - gvarsT P.mat P.tr X' n k Ws i c) := by
  intro c
  have he : (fun n (Ws : Idx P.M n → ℝ) i => gvarsT P.mat P.tr X n k Ws i c - gvarsT P.mat P.tr X' n k Ws i c)
      = (fun n Ws i => gvarsT P.mat P.tr X n K Ws i (Fin.castLE hk c)
          - gvarsT P.mat P.tr X' n K Ws i (Fin.castLE hk c)) := by
    funext n Ws i
    rw [← congrFun (congrFun (Stab.gvars_restrict P.mat P.tr X Ws hk) i) c,
      ← congrFun (congrFun (Stab.gvars_restrict P.mat P.tr X' Ws hk) i) c]
  rw [he]
  have := hs (Fin.castLE hk c) c.isLt
  simpa using this

/-- The coefficient sequence: T_k = A_k Σ_{s<k} 64 T_s + E_k. -/
def Tco (P : CSpec) (L : ℕ → NNReal) (B : ℕ → ℝ) (κ : ℝ) (k : ℕ) : ℝ :=
  Aco P L κ k * Upre (Aco P L κ) (Eco P B κ) k + Eco P B κ k

/-- **Every G-var column of the class program is within 64 η T_s of that of the block program** in mean square. -/
lemma gvar_approx (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (K : ℕ) (s : Fin K) :
    Stab.MsApprox (64 * (η * Tco P L B κ s)) (fun n Ws i => gvarsT P.mat P.tr (cX P n1) n K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s) := by
  have hθ : ∀ k, Aco P L κ k * ∑ c : Fin k, 64 * (η * Tco P L B κ c) + Eco P B κ k * η
      ≤ η * Tco P L B κ k := by
    intro k
    have e : ∑ c : Fin k, 64 * (η * Tco P L B κ c) = η * Upre (Aco P L κ) (Eco P B κ) k := by
      rw [← sum_Tco (Aco P L κ) (Eco P B κ) k, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      unfold Tco
      ring
    rw [e]
    unfold Tco
    exact le_of_eq (by ring)
  have hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → Stab.MsApprox (64 * (η * Tco P L B κ s)) (fun n Ws i =>
        gvarsT P.mat P.tr (cX P n1) n K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s)) →
      Stab.MsApprox (η * Tco P L B κ k) (fun n Ws => xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) n k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) n k Ws) k) := by
    intro k hk hs
    exact input_approx L hL B hB H k (fun k => η * Tco P L B κ k) (hθ k)
      (cols_restrict_approx (cX P n1) (cX P (blkSize P d μ)) hk.le (fun k => η * Tco P L B κ k) hs)
  exact Stab.gvars_msApprox64 P.mat P.tr (cX P n1) (cX P (blkSize P d μ)) K (fun k => η * Tco P L B κ k) hin s

lemma ms_mask_le {w K : ℕ} (c : Fin P.C) (G1 G2 : Fin w → Fin K → ℝ) (s : Fin K) :
    Stab.ms (fun i => (fun t : Fin K => if P.outC t = c then G1 i t else 0) s
      - (fun t : Fin K => if P.outC t = c then G2 i t else 0) s) ≤ Stab.ms (fun i => G1 i s - G2 i s) := by
  unfold Stab.ms
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg w)
  by_cases h : P.outC s = c
  · simp [h]
  · simp [h]
    positivity

/-- The class averages of the two programs differ by at most this, from the closeness of the columns. -/
lemma cAvg_close_det (H : RealSetup P d μ n1 κ η) {K : ℕ} (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) {Bf Lf : ℝ}
    (hBf : 0 ≤ Bf) (hLf : 0 ≤ Lf) (hb : ∀ u, |f u| ≤ Bf) (hl : ∀ u v, |f u - f v| ≤ Lf * ‖u - v‖) {w : ℕ}
    (hw : 0 < w) (h1 : ∀ c, κ * w ≤ n1 w c) (h2 : ∀ c, κ * w ≤ ((μ w * d c : ℕ) : ℝ))
    (h3 : ∀ c, |(n1 w c : ℝ) - (μ w * d c : ℕ)| ≤ η * w) (Ws : Idx P.M w → ℝ) :
    |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
        - cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f|
      ≤ 3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K, Stab.ms (fun i =>
          gvarsT P.mat P.tr (cX P n1) w K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) / κ) := by
  have hκ := H.κ_pos
  have hη := H.η_nonneg
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  rw [cAvg_eq_gvarsT P n1 (H.le1w w) Ws K c f, cAvg_eq_gvarsT P (blkSize P d μ) (H.le2w w) Ws K c f]
  have e1 : (∑ i : Fin (n1 w c), f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P n1) w K Ws ⟨i, lt_of_lt_of_le i.2 (H.le1w w c)⟩ t else 0))
      = ∑ j : Fin w, if (j : ℕ) < n1 w c then f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0) else 0 :=
    (sum_fin_lt (H.le1w w c) (fun j => f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0))).symm
  have e2 : (∑ i : Fin (blkSize P d μ w c), f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws ⟨i, lt_of_lt_of_le i.2 (H.le2w w c)⟩ t else 0))
      = ∑ j : Fin w, if (j : ℕ) < blkSize P d μ w c then f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0) else 0 :=
    (sum_fin_lt (H.le2w w c) (fun j => f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0))).symm
  rw [e1, e2]
  have hq : κ * w ≤ ((min (n1 w c) (blkSize P d μ w c) : ℕ) : ℝ) := by
    rcases le_total (n1 w c) (blkSize P d μ w c) with h | h
    · rw [min_eq_left h]; exact h1 c
    · rw [min_eq_right h]; exact h2 c
  have hmain := avg_det f hBf hLf hκ hb hl
    (fun j => fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0)
    (fun j => fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
    (H.le1w w c) hq (by positivity)
  refine hmain.trans (add_le_add ?_ ?_)
  · rw [div_le_div_iff₀ (lt_of_lt_of_le (by positivity) hq) hκ]
    have a := mul_le_mul_of_nonneg_left (h3 c) (by positivity : 0 ≤ 3 * Bf * κ)
    have b := mul_le_mul_of_nonneg_left hq (by positivity : 0 ≤ 3 * Bf * η)
    calc 3 * Bf * |(n1 w c : ℝ) - (blkSize P d μ w c : ℕ)| * κ = 3 * Bf * κ * |(n1 w c : ℝ) - (μ w * d c : ℕ)| := by
          simp only [blkSize]; ring
      _ ≤ 3 * Bf * κ * (η * w) := a
      _ = 3 * Bf * η * (κ * w) := by ring
      _ ≤ _ := b
  · refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) hLf
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun s _ => ms_mask_le c _ _ s) hκ.le

lemma pl_of_lip {K : ℕ} {f : (Fin K → ℝ) → ℝ} {Lf : NNReal} (hf : LipschitzWith Lf f) :
    PseudoLipschitz f (Lf : ℝ) 1 := by
  intro u v
  refine (lip_abs hf u v).trans ?_
  rw [pow_one]
  have : (1 : ℝ) ≤ 1 + ‖u‖ + ‖v‖ := by linarith [norm_nonneg u, norm_nonneg v]
  have h0 : 0 ≤ (Lf : ℝ) * ‖u - v‖ := mul_nonneg Lf.2 (norm_nonneg _)
  nlinarith

variable {D : ℕ} (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

include hD hdD in
/-- The block master theorem at square width w (the sizes only need the two `RealSetup` facts about the block part). -/
lemma cvp_block_real (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RealSetup P d μ n1 κ η) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ)
    (hf : PseudoLipschitz f L 1) :
    CvP (fun w => matsLaw P.M w)
      (fun w Ws => cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
  have h : CvP (fun w => cLaw P (blkSize P d μ w)) (fun w W => cAvg P (blkSize P d μ w) W K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
    intro ε hε
    have h2 := (cAvg_tendsto_blockLimit P d hD hdD hφ K c f L hf ε hε).comp H.hμ
    simp only [Function.comp_def] at h2
    exact h2
  have hmeas : ∀ w, Measurable (cRestrict P (blkSize P d μ w) (H.le2w w)) := fun w =>
    measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hmap : ∀ w, (matsLaw P.M w).map (cRestrict P (blkSize P d μ w) (H.le2w w)) = cLaw P (blkSize P d μ w) :=
    fun w => cLaw_restrict P (blkSize P d μ w) (H.le2w w)
  have := CvP.transport (Ω := fun w => CIdx P (blkSize P d μ w) → ℝ) (μ := fun w => cLaw P (blkSize P d μ w))
    (Ω' := fun w => Idx P.M w → ℝ) (μ' := fun w => matsLaw P.M w)
    (f := fun w => cRestrict P (blkSize P d μ w) (H.le2w w)) hmeas hmap h
  intro ε hε
  exact this ε hε

include hD hdD in
/-- **The class average of the class program is within Θ(η) of the block limit, in probability.** -/
theorem avg_prob (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (L : ℕ → NNReal)
    (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ) (hB : ∀ k u, |P.φ k u| ≤ B k)
    (H : RealSetup P d μ n1 κ η) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (Lf : NNReal)
    (hf : LipschitzWith Lf f) (Bf : ℝ) (hfb : ∀ u, |f u| ≤ Bf) (ε' : ℝ) (hε' : 0 < ε') :
    Tendsto (fun w => matsLaw P.M w {Ws | 3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K,
        64 * (η * Tco P L B κ s)) / κ) + ε' ≤ |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
          - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|}) atTop (𝓝 0) := by
  have hκ := H.κ_pos
  have hBf : 0 ≤ Bf := (abs_nonneg _).trans (hfb 0)
  set x0 : ℝ := ∑ s : Fin K, 64 * (η * Tco P L B κ s) with hx0
  set ℓ := blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f) with hℓ
  have hcont : Continuous (fun x : ℝ => (Lf : ℝ) * Real.sqrt (x / κ)) :=
    continuous_const.mul (Real.continuous_sqrt.comp (continuous_id.div_const κ))
  obtain ⟨δ, hδ, hδ'⟩ := Metric.continuousAt_iff.1 (hcont.continuousAt (x := x0)) (ε' / 4) (by positivity)
  set ε₁ : ℝ := δ / (2 * (K + 1)) with hε₁
  have hε₁pos : 0 < ε₁ := by positivity
  have hsum : Tendsto (fun n => ∑ s : Fin K, matsLaw P.M n {Ws | 64 * (η * Tco P L B κ s) + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) n K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s)})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin K)) fun s _ => gvar_approx L hL B hB H K s ε₁ hε₁pos
  have hblk := cvp_block_real hD hdD hφ H K c f _ (pl_of_lip hf) (ε' / 2) (half_pos hε')
  have hup := hsum.add hblk
  rw [zero_add] at hup
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [H.lower1, H.lower2, H.close, eventually_gt_atTop 0] with w h1 h2 h3 hw
  refine (measure_mono (t := (⋃ s : Fin K, {Ws | 64 * (η * Tco P L B κ s) + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) w K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)})
      ∪ {Ws | ε' / 2 ≤ |cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f - ℓ|})
    ?_).trans ((measure_union_le _ _).trans (add_le_add (measure_iUnion_fintype_le _ _) le_rfl))
  intro Ws hWs
  simp only [Set.mem_ofPred_eq] at hWs
  by_contra hcon
  simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le] at hcon
  obtain ⟨hcol, hblk2⟩ := hcon
  have hS : (∑ s : Fin K, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) ≤ x0 + K * ε₁ := by
    have := Finset.sum_le_sum fun s (_ : s ∈ Finset.univ) => (hcol s).le
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
    exact this
  have hKε : (K : ℝ) * ε₁ < δ := by
    rw [hε₁]
    have : (0 : ℝ) < K + 1 := by positivity
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith [Nat.cast_nonneg (α := ℝ) K]
  have hg := hδ' (x := x0 + K * ε₁) (by
    rw [Real.dist_eq]
    simpa [abs_of_nonneg (mul_nonneg (Nat.cast_nonneg K) hε₁pos.le)] using hKε)
  rw [Real.dist_eq] at hg
  have hgS : (Lf : ℝ) * Real.sqrt ((∑ s : Fin K, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) / κ)
      ≤ (Lf : ℝ) * Real.sqrt ((x0 + K * ε₁) / κ) :=
    mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hS hκ.le)) Lf.2
  have hdet := cAvg_close_det H c f (Bf := Bf) (Lf := (Lf : ℝ)) hBf Lf.2 hfb (lip_abs hf) hw h1 h2 h3 Ws
  have hg2 := (abs_lt.1 hg).2
  have hz : |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
      - cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f| < 3 * Bf * η / κ
        + (Lf : ℝ) * Real.sqrt (x0 / κ) + ε' / 4 := by linarith
  have htri := abs_sub_le (cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f)
    (cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f) ℓ
  linarith

end Quant

end TensorEngine.Blocks
