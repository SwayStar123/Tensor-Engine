/- Deterministic trained-network comparison from initial interval control. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfSignals
import TensorEngine.Proofs.BlockDepthTwo.Perturbation
import TensorEngine.Proofs.BlockDepthTwo.Probability

open Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet
open DepthRay (E)

variable {n : ℕ}

def firstOp (c a χ : ℝ) (A B : Mat n) (x d : Vec n) : E n →L[ℝ] E n :=
  c • (matOp B * matOp (deltaA a χ B x d) + matOp (deltaB a χ A x d) * matOp A)

def crossOp (c a χ : ℝ) (A B : Mat n) (x d : Vec n) : E n →L[ℝ] E n :=
  c • (matOp (deltaB a χ A x d) * matOp (deltaA a χ B x d))

lemma cross_mv (a χ : ℝ) (A B : Mat n) (x d y : Vec n) :
    mv (deltaB a χ A x d) (mv (deltaA a χ B x d) y)
      = fun i => a ^ 2 * χ ^ 2 * corr A B x d * ip x y * d i := by
  rw [deltaA, deltaB, mv_rank, mv_rank]
  erw [ip_smul_right]
  funext i
  simp only [corr]
  ring

lemma crossOp_rank (c a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    crossOp c a χ A B x d = c • matOp (rank (a ^ 2 * χ ^ 2 * corr A B x d) d x) := by
  apply ContinuousLinearMap.ext
  intro y
  change c • (matOp (deltaB a χ A x d) (matOp (deltaA a χ B x d) (WithLp.toLp 2 (WithLp.ofLp y)))) = _
  rw [matOp_toLp, matOp_toLp, cross_mv]
  change _ = c • matOp (rank (a ^ 2 * χ ^ 2 * corr A B x d) d x) (WithLp.toLp 2 (WithLp.ofLp y))
  rw [matOp_toLp, mv_rank]

lemma firstOp_norm_le {c a χ R U : ℝ} (hR : 0 ≤ R) (hU : 0 ≤ U)
    {A B : Mat n} {x d : Vec n} (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R)
    (hda : Stab.OpNormLe (deltaA a χ B x d) U) (hdb : Stab.OpNormLe (deltaB a χ A x d) U) :
    ‖firstOp c a χ A B x d‖ ≤ 2 * |c| * R * U := by
  rw [firstOp, norm_smul, Real.norm_eq_abs]
  calc |c| * ‖matOp B * matOp (deltaA a χ B x d) + matOp (deltaB a χ A x d) * matOp A‖
      ≤ |c| * (R * U + U * R) := mul_le_mul_of_nonneg_left
        ((norm_add_le _ _).trans (add_le_add
          ((norm_mul_le _ _).trans (mul_le_mul (matOp_norm_le hR hB) (matOp_norm_le hU hda) (norm_nonneg _) hR))
          ((norm_mul_le _ _).trans (mul_le_mul (matOp_norm_le hU hdb) (matOp_norm_le hR hA) (norm_nonneg _) hU))))
        (abs_nonneg c)
    _ = _ := by ring

lemma crossOp_norm_coarse {c a χ U : ℝ} (hU : 0 ≤ U) {A B : Mat n} {x d : Vec n}
    (hda : Stab.OpNormLe (deltaA a χ B x d) U) (hdb : Stab.OpNormLe (deltaB a χ A x d) U) :
    ‖crossOp c a χ A B x d‖ ≤ |c| * U ^ 2 := by
  rw [crossOp, norm_smul, Real.norm_eq_abs, pow_two]
  exact mul_le_mul_of_nonneg_left ((norm_mul_le _ _).trans
    (mul_le_mul (matOp_norm_le hU hdb) (matOp_norm_le hU hda) (norm_nonneg _) hU)) (abs_nonneg c)

lemma crossOp_norm_corr (hn : 0 < n) (c a χ : ℝ) (A B : Mat n) (x d : Vec n) :
    ‖crossOp c a χ A B x d‖ ≤ |c| * a ^ 2 * χ ^ 2 * |corr A B x d| * nrm d * nrm x := by
  rw [crossOp_rank, norm_smul, Real.norm_eq_abs]
  have hrank := DepthRay.opNormLe_smul hn (a ^ 2 * χ ^ 2 * corr A B x d)
    (DepthRay.opNormLe_rankOne hn d x) (mul_nonneg (nrm_nonneg d) (nrm_nonneg x))
  have hb := matOp_norm_le
    (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg d) (nrm_nonneg x))) hrank
  have h := mul_le_mul_of_nonneg_left hb (abs_nonneg c)
  change |c| * ‖matOp (fun i j => (a ^ 2 * χ ^ 2 * corr A B x d) * (d i * x j / n))‖ ≤ _
  simpa only [abs_mul, abs_of_nonneg (sq_nonneg a), abs_of_nonneg (sq_nonneg χ), mul_assoc] using h

lemma tangentOp_toLp (c a χ : ℝ) (A B : Mat n) (x d y : Vec n) :
    (1 + c • (matOp B * matOp A) + firstOp c a χ A B x d) (WithLp.toLp 2 y)
      = WithLp.toLp 2 (fun i => y i + c * tangentBranch a χ A B x d y i) := by
  simp only [firstOp, add_apply, one_apply_eq_self, smul_apply, mul_apply_eq_comp, matOp_toLp]
  ext i
  change (y i + c * branch A B y i) + c *
    (mv B (mv (deltaA a χ B x d) y) i + mv (deltaB a χ A x d) (mv A y) i) = _
  simp only [tangentBranch]
  ring

lemma trainedOp_toLp (c a χ : ℝ) (A B : Mat n) (x d y : Vec n) :
    (1 + c • (matOp B * matOp A) + (firstOp c a χ A B x d + crossOp c a χ A B x d))
      (WithLp.toLp 2 y)
      = WithLp.toLp 2 (fun i => y i + c * trainedBranch a χ A B x d y i) := by
  rw [← add_assoc]
  rw [add_apply, tangentOp_toLp]
  simp only [crossOp, smul_apply, mul_apply_eq_comp, matOp_toLp, cross_mv]
  ext i
  have hcross := congrFun (trained_sub_tangent a χ A B x d y) i
  change (y i + c * tangentBranch a χ A B x d y i) +
    c * (a ^ 2 * χ ^ 2 * corr A B x d * ip x y * d i) = y i + c * trainedBranch a χ A B x d y i
  rw [← hcross]
  ring

lemma phi_toLp_stack (c : ℝ) (F : ℕ → E n →L[ℝ] E n) (f : ℕ → Vec n → Vec n)
    (hF : ∀ l x, F l (WithLp.toLp 2 x) = WithLp.toLp 2 (fun i => x i + c * f l x i))
    (u : Vec n) : ∀ l, HDepth.phi F l 0 (WithLp.toLp 2 u) = WithLp.toLp 2 (stack c f u l)
  | 0 => rfl
  | l + 1 => by
    rw [HDepth.phi_succ F (Nat.zero_le l)]
    change F l (HDepth.phi F l 0 (WithLp.toLp 2 u)) = _
    rw [phi_toLp_stack c F f hF u l, hF]
    rfl

lemma nrm_op_apply_le (hn : 0 < n) (T : E n →L[ℝ] E n) (x y : Vec n)
    (hT : T (WithLp.toLp 2 x) = WithLp.toLp 2 y) : nrm y ≤ ‖T‖ * nrm x := by
  have h := T.le_opNorm (WithLp.toLp 2 x)
  rw [hT, DepthRay.norm_toLp_eq hn, DepthRay.norm_toLp_eq hn] at h
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
  nlinarith

/-- The block-product error is controlled by initial interval products and a summable SGD perturbation. -/
theorem stack_trained_tangent_interval_bound {c a χ R D M H : ℝ}
    (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D) (hM : 0 ≤ M) (hH : 0 ≤ H) (hχ : |χ| ≤ H)
    (A B : ℕ → Mat n) (x d : ℕ → Vec n) (z : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hx : ∀ l < L, nrm (x l) ≤ D) (hd : ∀ l < L, nrm (d l) ≤ D)
    (hPhi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + c • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    let U := |a| * H * R * D ^ 2
    nrm (fun i => stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) z L i
      - stack c (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) z L i)
      ≤ nrm z * M ^ 2 * Real.exp (M * ((4 * |c| * R * U + |c| * U ^ 2) * L))
        * (|c| * a ^ 2 * H ^ 2 * D ^ 2) * ∑ l ∈ range L, |corr (A l) (B l) (x l) (d l)| := by
  dsimp only
  let U := |a| * H * R * D ^ 2
  have hU : 0 ≤ U := by positivity
  have hscale : |a * χ| * R * D ^ 2 ≤ U := by
    dsimp only [U]
    rw [abs_mul]
    gcongr
  have hχsq : χ ^ 2 ≤ H ^ 2 := by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg χ) hχ 2
  have hda : ∀ l < L, Stab.OpNormLe (deltaA a χ (B l) (x l) (d l)) U := fun l hl =>
    DepthRay.opNormLe_mono (opNorm_deltaA hn hR hD (hB l hl) (hx l hl) (hd l hl)) (by positivity) hscale
  have hdb : ∀ l < L, Stab.OpNormLe (deltaB a χ (A l) (x l) (d l)) U := fun l hl =>
    DepthRay.opNormLe_mono (opNorm_deltaB hn hR hD (hA l hl) (hx l hl) (hd l hl)) (by positivity) hscale
  let F := fun l => (1 : E n →L[ℝ] E n) + c • (matOp (B l) * matOp (A l))
  let T := fun l => firstOp c a χ (A l) (B l) (x l) (d l)
  let Q := fun l => crossOp c a χ (A l) (B l) (x l) (d l)
  have hT : ∀ l < L, ‖T l‖ ≤ 2 * |c| * R * U := fun l hl =>
    firstOp_norm_le hR hU (hA l hl) (hB l hl) (hda l hl) (hdb l hl)
  have hQ : ∀ l < L, ‖Q l‖ ≤ |c| * U ^ 2 := fun l hl =>
    crossOp_norm_coarse hU (hda l hl) (hdb l hl)
  have hQc : ∀ l < L, ‖Q l‖ ≤ |c| * a ^ 2 * H ^ 2 * D ^ 2 * |corr (A l) (B l) (x l) (d l)| := by
    intro l hl
    refine (crossOp_norm_corr hn c a χ (A l) (B l) (x l) (d l)).trans ?_
    have hx0 := nrm_nonneg (x l)
    have hd0 := nrm_nonneg (d l)
    calc |c| * a ^ 2 * χ ^ 2 * |corr (A l) (B l) (x l) (d l)| * nrm (d l) * nrm (x l)
        ≤ |c| * a ^ 2 * H ^ 2 * |corr (A l) (B l) (x l) (d l)| * D * D := by
          gcongr
          · exact hd l hl
          · exact hx l hl
      _ = _ := by ring
  have hop := norm_phi_two_perturbations F (fun l => T l + Q l) T
    (fun _ => 2 * |c| * R * U + |c| * U ^ 2) (fun _ => 2 * |c| * R * U)
    (fun l => |c| * a ^ 2 * H ^ 2 * D ^ 2 * |corr (A l) (B l) (x l) (d l)|) L hM
    (fun _ => by positivity) (fun _ => by positivity) (fun _ => by positivity) hPhi
    (fun l hl => (norm_add_le _ _).trans (add_le_add (hT l hl) (hQ l hl))) hT
    (fun l hl => by simpa using hQc l hl)
  have hleft := phi_toLp_stack c (fun l => F l + (T l + Q l))
    (fun l => trainedBranch a χ (A l) (B l) (x l) (d l))
    (fun l y => trainedOp_toLp c a χ (A l) (B l) (x l) (d l) y) z L
  have hright := phi_toLp_stack c (fun l => F l + T l)
    (fun l => tangentBranch a χ (A l) (B l) (x l) (d l))
    (fun l y => tangentOp_toLp c a χ (A l) (B l) (x l) (d l) y) z L
  have hnorm := nrm_op_apply_le hn
    (HDepth.phi (fun l => F l + (T l + Q l)) L 0 - HDepth.phi (fun l => F l + T l) L 0) z
    (fun i => stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) z L i
      - stack c (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) z L i)
    (by rw [sub_apply, hleft, hright]; rfl)
  refine hnorm.trans ((mul_le_mul_of_nonneg_right hop (nrm_nonneg z)).trans_eq ?_)
  simp only [sum_const, card_range, nsmul_eq_mul, ← mul_sum]
  have hexp : M * ((L : ℝ) * (2 * |c| * R * U + |c| * U ^ 2) + L * (2 * |c| * R * U)) =
      M * ((4 * |c| * R * U + |c| * U ^ 2) * L) := by ring
  rw [hexp]
  dsimp only [U]
  ring

#print axioms stack_trained_tangent_interval_bound

def halfGapConstant (c0 η H R M K : ℝ) : ℝ :=
  let D := M * K
  K ^ 2 * M ^ 2 * Real.exp (M * (4 * |η| * c0 ^ 2 * H * R ^ 2 * D ^ 2 +
    η ^ 2 * c0 ^ 3 * H ^ 2 * R ^ 2 * D ^ 4)) * η ^ 2 * c0 ^ 3 * H ^ 2 * D ^ 2

/-- The actual network at the square-root depth scale, with a depth-independent constant. -/
theorem outputGap_half_on_event {L : ℕ} {c0 η H R M K : ℝ}
    (hn : 0 < n) (hL : 0 < L) (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (hM : 0 ≤ M) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (χ : (Idx (2 * L) n → ℝ) → ℝ) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    {W : Idx (2 * L) n → ℝ} (hχ : |χ W| ≤ H)
    (hW : ∀ k, Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R)
    (hphi : ∀ m ≤ L, ∀ j ≤ m, ‖HDepth.phi (initBlockOp (c0 / Real.sqrt L) W) m j‖ ≤ M) :
    outputGap (c0 / Real.sqrt L) (η * c0 / Real.sqrt L) χ u v W
      ≤ halfGapConstant c0 η H R M K / ((L : ℝ) * Real.sqrt L) *
        ∑ l ∈ range L, |corr (gaussA W l) (gaussB W l)
          (netX (c0 / Real.sqrt L) (gaussA W) (gaussB W) u l)
          (downstream (c0 / Real.sqrt L) L (gaussA W) (gaussB W) v l)| := by
  let D := M * K
  let s := Real.sqrt (L : ℝ)
  have hs : 0 < s := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hL)
  have hs1 : 1 ≤ s := by
    dsimp only [s]
    exact Real.one_le_sqrt.mpr (by exact_mod_cast hL)
  have hs2 : s ^ 2 = (L : ℝ) := Real.sq_sqrt (Nat.cast_nonneg _)
  have hD : 0 ≤ D := mul_nonneg hM hK
  have hsignals := interval_signal_bounds (c := c0 / s) hn hM (gaussA W) (gaussB W) u v hu hv hphi
  have h := stack_trained_tangent_interval_bound (c := c0 / s) (a := η * c0 / s) (χ := χ W)
    hn hR hD hM hH hχ (gaussA W) (gaussB W)
    (netX (c0 / s) (gaussA W) (gaussB W) u)
    (downstream (c0 / s) L (gaussA W) (gaussB W) v) u L
    (fun l _ => hW (2 * l)) (fun l _ => hW (2 * l + 1))
    (fun l hl => hsignals.1 l (by omega)) hsignals.2 hphi
  dsimp only at h
  let S := ∑ l ∈ range L, |corr (gaussA W l) (gaussB W l)
    (netX (c0 / s) (gaussA W) (gaussB W) u l)
    (downstream (c0 / s) L (gaussA W) (gaussB W) v l)|
  have hS : 0 ≤ S := sum_nonneg fun l _ => abs_nonneg _
  have hout : outputGap (c0 / s) (η * c0 / s) χ u v W ≤
      K ^ 2 * M ^ 2 * Real.exp (M *
        ((4 * |c0 / s| * R * (|η * c0 / s| * H * R * D ^ 2) +
          |c0 / s| * (|η * c0 / s| * H * R * D ^ 2) ^ 2) * L)) *
        (|c0 / s| * (η * c0 / s) ^ 2 * H ^ 2 * D ^ 2) * S := by
    unfold outputGap
    rw [ip_sub_right]
    have h1 := (abs_avg_le v _).trans (mul_le_mul_of_nonneg_left h (nrm_nonneg v))
    change _ ≤ nrm v * (nrm u * M ^ 2 * Real.exp _ * _ * S) at h1
    refine h1.trans ?_
    have hu0 := nrm_nonneg u
    have hv0 := nrm_nonneg v
    calc nrm v * (nrm u * M ^ 2 * Real.exp _ * _ * S)
        ≤ K * (K * M ^ 2 * Real.exp _ * _ * S) := by gcongr
      _ = _ := by ring
  have habsc : |c0 / s| = c0 / s := abs_of_nonneg (div_nonneg hc0 hs.le)
  have habsa : |η * c0 / s| = |η| * c0 / s := by
    rw [abs_div, abs_mul, abs_of_nonneg hc0, abs_of_pos hs]
  have hfirst : 4 * (c0 / s) * R * (|η| * c0 / s * H * R * D ^ 2) * L =
      4 * |η| * c0 ^ 2 * H * R ^ 2 * D ^ 2 := by
    rw [← hs2]
    field_simp
  have hsecond : (c0 / s) * (|η| * c0 / s * H * R * D ^ 2) ^ 2 * L =
      η ^ 2 * c0 ^ 3 * H ^ 2 * R ^ 2 * D ^ 4 / s := by
    rw [← hs2]
    field_simp
    rw [sq_abs]
    ring
  have hexp : M * ((4 * |c0 / s| * R * (|η * c0 / s| * H * R * D ^ 2) +
          |c0 / s| * (|η * c0 / s| * H * R * D ^ 2) ^ 2) * L)
      ≤ M * (4 * |η| * c0 ^ 2 * H * R ^ 2 * D ^ 2 + η ^ 2 * c0 ^ 3 * H ^ 2 * R ^ 2 * D ^ 4) := by
    rw [habsc, habsa, add_mul, hfirst, hsecond]
    gcongr
    exact div_le_self (by positivity) hs1
  have hcoeff : |c0 / s| * (η * c0 / s) ^ 2 * H ^ 2 * D ^ 2 =
      (η ^ 2 * c0 ^ 3 * H ^ 2 * D ^ 2) / ((L : ℝ) * s) := by
    rw [habsc, ← hs2]
    field_simp
  refine hout.trans ?_
  rw [hcoeff]
  calc K ^ 2 * M ^ 2 * Real.exp _ *
        ((η ^ 2 * c0 ^ 3 * H ^ 2 * D ^ 2) / ((L : ℝ) * s)) * S
      ≤ K ^ 2 * M ^ 2 * Real.exp
        (M * (4 * |η| * c0 ^ 2 * H * R ^ 2 * D ^ 2 + η ^ 2 * c0 ^ 3 * H ^ 2 * R ^ 2 * D ^ 4)) *
        ((η ^ 2 * c0 ^ 3 * H ^ 2 * D ^ 2) / ((L : ℝ) * s)) * S := by gcongr
    _ = _ := by unfold halfGapConstant; dsimp only [D, S, s]; ring

#print axioms outputGap_half_on_event

end TensorEngine.BlockDepthTwo
