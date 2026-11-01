/- Deterministic comparison of the executed SGD stack and its blockwise linearization. -/
import TensorEngine.Proofs.BlockDepthTwo.Basic
import TensorEngine.Proofs.DepthRay.OpBounds

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

lemma mv_add_weight (A B : Mat n) (y : Vec n) :
    mv (fun i j => A i j + B i j) y = fun i => mv A y i + mv B y i := by
  funext i
  simp [mv, add_mul, sum_add_distrib]

lemma mv_add_input (A : Mat n) (y z : Vec n) :
    mv A (fun i => y i + z i) = fun i => mv A y i + mv A z i := by
  funext i
  simp [mv, mul_add, sum_add_distrib]

lemma mv_sub_input (A : Mat n) (y z : Vec n) :
    mv A (fun i => y i - z i) = fun i => mv A y i - mv A z i := by
  funext i
  simp [mv, mul_sub, sum_sub_distrib]

lemma mv_rank (s : ℝ) (x y z : Vec n) : mv (rank s x y) z = fun i => s * dot y z * x i := by
  funext i
  simp only [mv, rank, dot, sum_div, sum_mul, mul_sum]
  exact sum_congr rfl fun j _ => by ring

lemma dot_smul_right (x y : Vec n) (s : ℝ) : dot x (fun i => s * y i) = s * dot x y := by
  simp only [dot, ← mul_div_assoc, mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

lemma trained_sub_tangent (a χ : ℝ) (A B : Mat n) (x d y : Vec n) :
    (fun i => trainedBranch a χ A B x d y i - tangentBranch a χ A B x d y i)
      = fun i => a ^ 2 * χ ^ 2 * corr A B x d * dot x y * d i := by
  unfold trainedBranch tangentBranch branch
  simp only [mv_add_weight, mv_add_input]
  have hcross : mv (deltaB a χ A x d) (mv (deltaA a χ B x d) y)
      = fun i => a ^ 2 * χ ^ 2 * corr A B x d * dot x y * d i := by
    rw [deltaA, deltaB, mv_rank, mv_rank, dot_smul_right]
    funext i
    simp only [corr]
    ring
  funext i
  have := congrFun hcross i
  linarith

lemma nrm_trained_sub_tangent (a χ : ℝ) (A B : Mat n) (x d y : Vec n) :
    nrm (fun i => trainedBranch a χ A B x d y i - tangentBranch a χ A B x d y i)
      ≤ a ^ 2 * χ ^ 2 * |corr A B x d| * nrm x * nrm d * nrm y := by
  rw [trained_sub_tangent, nrm_smul]
  have h := abs_avg_le x y
  have hd := nrm_nonneg d
  change |dot x y| ≤ nrm x * nrm y at h
  rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg a), abs_of_nonneg (sq_nonneg χ)]
  calc a ^ 2 * χ ^ 2 * |corr A B x d| * |dot x y| * nrm d
      ≤ a ^ 2 * χ ^ 2 * |corr A B x d| * (nrm x * nrm y) * nrm d := by
        gcongr
    _ = _ := by ring

lemma nrm_branch_le {R : ℝ} (hR : 0 ≤ R) {A B : Mat n}
    (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R) (x : Vec n) :
    nrm (branch A B x) ≤ R ^ 2 * nrm x := by
  have ha := DepthRay.nrm_mv_le hA x
  have hb := DepthRay.nrm_mv_le hB (mv A x)
  rw [abs_of_nonneg hR] at ha hb
  exact hb.trans (by nlinarith)

lemma branch_sub (A B : Mat n) (x y : Vec n) :
    (fun i => branch A B x i - branch A B y i) = branch A B (fun i => x i - y i) := by
  unfold branch
  rw [mv_sub_input, mv_sub_input]

lemma nrm_stack_le {c G : ℝ} (_hG : 0 ≤ G) (F : ℕ → Vec n → Vec n) (u : Vec n) (L : ℕ)
    (hF : ∀ l < L, ∀ x, nrm (F l x) ≤ G * nrm x) :
    ∀ l ≤ L, nrm (stack c F u l) ≤ Real.exp (|c| * G * l) * nrm u := by
  intro l
  induction l with
  | zero => simp [stack]
  | succ l ih =>
    intro hl
    have hprev := ih (by omega)
    have hstep := nrm_add_le (stack c F u l) (fun i => c * F l (stack c F u l) i)
    rw [nrm_smul] at hstep
    change nrm (stack c F u (l + 1)) ≤ _ at hstep
    have hbranch := hF l (by omega) (stack c F u l)
    calc nrm (stack c F u (l + 1)) ≤ (1 + |c| * G) * nrm (stack c F u l) := by
          nlinarith [mul_le_mul_of_nonneg_left hbranch (abs_nonneg c)]
      _ ≤ Real.exp (|c| * G) * (Real.exp (|c| * G * l) * nrm u) := by
          apply mul_le_mul
          · linarith [Real.add_one_le_exp (|c| * G)]
          · exact hprev
          · exact nrm_nonneg _
          · exact (Real.exp_pos _).le
      _ = Real.exp (|c| * G * ((l + 1 : ℕ) : ℝ)) * nrm u := by
          rw [← mul_assoc, ← Real.exp_add]
          congr 2
          push_cast
          ring

lemma nrm_netX_le {c R : ℝ} (hR : 0 ≤ R) (A B : ℕ → Mat n) (u : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ l ≤ L, nrm (netX c A B u l) ≤ Real.exp (|c| * R ^ 2 * l) * nrm u :=
  nrm_stack_le (sq_nonneg R) _ u L (fun l hl x => nrm_branch_le hR (hA l hl) (hB l hl) x)

lemma nrm_netD_le {c R : ℝ} (hR : 0 ≤ R) (A B : ℕ → Mat n) (v : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R) :
    ∀ k ≤ L, nrm (netD c L A B v k) ≤ Real.exp (|c| * R ^ 2 * k) * nrm v := by
  apply nrm_stack_le (sq_nonneg R)
  intro k hk x
  apply nrm_branch_le hR
  · exact Stab.opNormLe_transpose (hB _ (by omega))
  · exact Stab.opNormLe_transpose (hA _ (by omega))

lemma opNorm_deltaA {a χ R D : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D)
    {B : Mat n} (hB : Stab.OpNormLe B R) {x d : Vec n} (hx : nrm x ≤ D) (hd : nrm d ≤ D) :
    Stab.OpNormLe (deltaA a χ B x d) (|a * χ| * R * D ^ 2) := by
  have hbase := DepthRay.opNormLe_smul hn (-a * χ)
    (DepthRay.opNormLe_rankOne hn (mv (trans B) d) x)
    (mul_nonneg (nrm_nonneg _) (nrm_nonneg _))
  apply DepthRay.opNormLe_mono hbase
    (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))
  have ht := DepthRay.nrm_mv_le (Stab.opNormLe_transpose hB) d
  rw [abs_of_nonneg hR] at ht
  rw [neg_mul, abs_neg]
  have hx0 := nrm_nonneg x
  calc |a * χ| * (nrm (mv (trans B) d) * nrm x) ≤ |a * χ| * ((R * D) * D) := by
        gcongr
        exact ht.trans (mul_le_mul_of_nonneg_left hd hR)
    _ = _ := by ring

lemma opNorm_deltaB {a χ R D : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D)
    {A : Mat n} (hA : Stab.OpNormLe A R) {x d : Vec n} (hx : nrm x ≤ D) (hd : nrm d ≤ D) :
    Stab.OpNormLe (deltaB a χ A x d) (|a * χ| * R * D ^ 2) := by
  have hbase := DepthRay.opNormLe_smul hn (-a * χ)
    (DepthRay.opNormLe_rankOne hn d (mv A x))
    (mul_nonneg (nrm_nonneg _) (nrm_nonneg _))
  apply DepthRay.opNormLe_mono hbase
    (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))
  have ht := DepthRay.nrm_mv_le hA x
  rw [abs_of_nonneg hR] at ht
  rw [neg_mul, abs_neg]
  have hx0 := nrm_nonneg (mv A x)
  calc |a * χ| * (nrm d * nrm (mv A x)) ≤ |a * χ| * (D * (R * D)) := by
        gcongr
        exact ht.trans (mul_le_mul_of_nonneg_left hx hR)
    _ = _ := by ring

lemma nrm_tangentBranch_le {a χ R U : ℝ} (hR : 0 ≤ R) (hU : 0 ≤ U)
    {A B : Mat n} {x d : Vec n} (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R)
    (hda : Stab.OpNormLe (deltaA a χ B x d) U) (hdb : Stab.OpNormLe (deltaB a χ A x d) U)
    (y : Vec n) : nrm (tangentBranch a χ A B x d y) ≤ (R + U) ^ 2 * nrm y := by
  have h1 := nrm_add_le
    (fun i => branch A B y i + mv B (mv (deltaA a χ B x d) y) i)
    (mv (deltaB a χ A x d) (mv A y))
  have h2 := nrm_add_le (branch A B y) (mv B (mv (deltaA a χ B x d) y))
  have h3 := nrm_branch_le hR hA hB y
  have h4 := DepthRay.nrm_mv_le hB (mv (deltaA a χ B x d) y)
  have h5 := DepthRay.nrm_mv_le hda y
  have h6 := DepthRay.nrm_mv_le hdb (mv A y)
  have h7 := DepthRay.nrm_mv_le hA y
  rw [abs_of_nonneg hR] at h4 h7
  rw [abs_of_nonneg hU] at h5 h6
  have h45 := h4.trans (mul_le_mul_of_nonneg_left h5 hR)
  have h67 := h6.trans (mul_le_mul_of_nonneg_left h7 hU)
  change nrm (tangentBranch a χ A B x d y) ≤ _ at h1
  nlinarith [mul_nonneg (sq_nonneg U) (nrm_nonneg y)]

/-- A stack comparison from local gains and local errors; the depth factor is explicit. -/
lemma nrm_stack_sub_le {c G : ℝ} (hG : 0 ≤ G) (F H : ℕ → Vec n → Vec n)
    (u : Vec n) (L : ℕ) (E : ℕ → ℝ) (hE : ∀ l, 0 ≤ E l)
    (hF : ∀ l < L, ∀ x y, nrm (fun i => F l x i - F l y i) ≤ G * nrm (fun i => x i - y i))
    (hH : ∀ l < L, ∀ x, nrm (H l x) ≤ G * nrm x)
    (hFH : ∀ l < L, ∀ x, nrm (fun i => F l x i - H l x i) ≤ E l * nrm x) :
    nrm (fun i => stack c F u L i - stack c H u L i)
      ≤ Real.exp (2 * (|c| * G * L)) * nrm u * |c| * ∑ l ∈ range L, E l := by
  have hu := nrm_nonneg u
  have hHL : ∀ l ≤ L, nrm (stack c H u l) ≤ Real.exp (|c| * G * L) * nrm u := by
    intro l hl
    refine (nrm_stack_le hG H u L hH l hl).trans ?_
    gcongr
  have hstep : ∀ l < L,
      nrm (fun i => stack c F u (l + 1) i - stack c H u (l + 1) i)
      ≤ (1 + |c| * G) * nrm (fun i => stack c F u l i - stack c H u l i)
        + |c| * E l * (Real.exp (|c| * G * L) * nrm u) := by
    intro l hl
    set x := stack c F u l
    set y := stack c H u l
    have heq : (fun i => stack c F u (l + 1) i - stack c H u (l + 1) i)
        = fun i => (x i - y i) + c * (F l x i - F l y i) + c * (F l y i - H l y i) := by
      funext i
      simp only [stack, x, y]
      ring
    rw [heq]
    have h1 := nrm_add_le (fun i => (x i - y i) + c * (F l x i - F l y i))
      (fun i => c * (F l y i - H l y i))
    have h2 := nrm_add_le (fun i => x i - y i) (fun i => c * (F l x i - F l y i))
    rw [nrm_smul] at h1 h2
    have h3 := mul_le_mul_of_nonneg_left (hF l hl x y) (abs_nonneg c)
    have h4 := mul_le_mul_of_nonneg_left
      ((hFH l hl y).trans (mul_le_mul_of_nonneg_left (hHL l (by omega)) (hE l))) (abs_nonneg c)
    change _ ≤ (1 + |c| * G) * nrm (fun i => x i - y i) + _
    linarith
  have h := DepthRay.gronwall_var
    (a := fun l => nrm (fun i => stack c F u l i - stack c H u l i))
    (r := fun _ => |c| * G)
    (κ := fun l => |c| * E l * (Real.exp (|c| * G * L) * nrm u))
    (fun _ => nrm_nonneg _) (fun _ => mul_nonneg (abs_nonneg _) hG)
    (fun l => by have := hE l; positivity) L hstep
  have hz : nrm (fun i => stack c F u 0 i - stack c H u 0 i) = 0 := by
    simp [stack, nrm, Stab.ms]
  rw [hz] at h
  simp only [zero_add, sum_const, card_range, nsmul_eq_mul, ← sum_mul, ← mul_sum] at h
  refine h.trans_eq ?_
  rw [show (L : ℝ) * (|c| * G) = |c| * G * L by ring]
  rw [show Real.exp (|c| * G * L) * (|c| * (∑ l ∈ range L, E l) *
      (Real.exp (|c| * G * L) * nrm u)) =
      (Real.exp (|c| * G * L) * Real.exp (|c| * G * L)) * nrm u * |c| *
        ∑ l ∈ range L, E l by ring]
  rw [← Real.exp_add]
  congr 3
  ring

/-- Explicit one-step matrices; both comparison stacks can start at any common input z. -/
theorem stack_trained_tangent_bound {c a χ R D : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hD : 0 ≤ D)
    (A B : ℕ → Mat n) (x d : ℕ → Vec n) (z : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hx : ∀ l < L, nrm (x l) ≤ D) (hd : ∀ l < L, nrm (d l) ≤ D) :
    nrm (fun i => stack c (fun l => trainedBranch a χ (A l) (B l) (x l) (d l)) z L i
        - stack c (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) z L i)
      ≤ Real.exp (2 * (|c| * (R + |a * χ| * R * D ^ 2) ^ 2 * L))
        * nrm z * |c| * (a ^ 2 * χ ^ 2 * D ^ 2) * ∑ l ∈ range L, |corr (A l) (B l) (x l) (d l)| := by
  set U := |a * χ| * R * D ^ 2 with hUdef
  have hU : 0 ≤ U := by positivity
  have hda : ∀ l < L, Stab.OpNormLe (deltaA a χ (B l) (x l) (d l)) U :=
    fun l hl => opNorm_deltaA hn hR hD (hB l hl) (hx l hl) (hd l hl)
  have hdb : ∀ l < L, Stab.OpNormLe (deltaB a χ (A l) (x l) (d l)) U :=
    fun l hl => opNorm_deltaB hn hR hD (hA l hl) (hx l hl) (hd l hl)
  have h := nrm_stack_sub_le (c := c) (sq_nonneg (R + U))
    (fun l => trainedBranch a χ (A l) (B l) (x l) (d l))
    (fun l => tangentBranch a χ (A l) (B l) (x l) (d l)) z L
    (fun l => a ^ 2 * χ ^ 2 * D ^ 2 * |corr (A l) (B l) (x l) (d l)|)
    (fun _ => by positivity) ?_ ?_ ?_
  · simpa only [← mul_sum, mul_assoc, hUdef] using h
  · intro l hl y w
    unfold trainedBranch
    rw [branch_sub]
    exact nrm_branch_le (add_nonneg hR hU)
      (DepthRay.opNormLe_add hn (hA l hl) (hda l hl) hR hU)
      (DepthRay.opNormLe_add hn (hB l hl) (hdb l hl) hR hU) _
  · intro l hl y
    exact nrm_tangentBranch_le hR hU (hA l hl) (hB l hl) (hda l hl) (hdb l hl) y
  · intro l hl y
    refine (nrm_trained_sub_tangent a χ (A l) (B l) (x l) (d l) y).trans ?_
    have hy0 := nrm_nonneg y
    have hx0 := nrm_nonneg (x l)
    have hd0 := nrm_nonneg (d l)
    calc a ^ 2 * χ ^ 2 * |corr (A l) (B l) (x l) (d l)| * nrm (x l) * nrm (d l) * nrm y
        ≤ a ^ 2 * χ ^ 2 * |corr (A l) (B l) (x l) (d l)| * D * D * nrm y := by
          gcongr
          · exact hx l hl
          · exact hd l hl
      _ = _ := by ring

lemma initial_signal_bounds {c R K : ℝ} (hR : 0 ≤ R) (_hK : 0 ≤ K)
    (A B : ℕ → Mat n) (u v : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    (∀ l ≤ L, nrm (netX c A B u l) ≤ Real.exp (|c| * R ^ 2 * L) * K) ∧
    (∀ l < L, nrm (downstream c L A B v l) ≤ Real.exp (|c| * R ^ 2 * L) * K) := by
  have hu0 := nrm_nonneg u
  have hv0 := nrm_nonneg v
  constructor
  · intro l hl
    refine (nrm_netX_le hR A B u L hA hB l hl).trans ?_
    gcongr
  · intro l _
    refine (nrm_netD_le hR A B v L hA hB (L - (l + 1)) (by omega)).trans ?_
    gcongr
    exact Nat.sub_le _ _

/-- The bound for the complete executed network; all signal bounds follow from initialization. -/
theorem trained_tangent_bound {c a χ R K : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hK : 0 ≤ K)
    (A B : ℕ → Mat n) (u v : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let D := Real.exp (|c| * R ^ 2 * L) * K
    nrm (fun i => trained c a χ L A B u v L i - tangent c a χ L A B u v L i)
      ≤ Real.exp (2 * (|c| * (R + |a * χ| * R * D ^ 2) ^ 2 * L))
        * nrm u * |c| * (a ^ 2 * χ ^ 2 * D ^ 2)
        * ∑ l ∈ range L, |corr (A l) (B l) (netX c A B u l) (downstream c L A B v l)| := by
  dsimp only
  have hD : 0 ≤ Real.exp (|c| * R ^ 2 * L) * K := by positivity
  have hb := initial_signal_bounds (c := c) hR hK A B u v L hA hB hu hv
  exact stack_trained_tangent_bound hn hR hD A B (netX c A B u) (downstream c L A B v) u L
    hA hB (fun l hl => hb.1 l (by omega)) hb.2

lemma dot_sub_right (w x y : Vec n) :
    dot w x - dot w y = dot w (fun i => x i - y i) := by
  simp [dot, mul_sub, sum_sub_distrib, sub_div]

/-- A fixed readout of the full trained and block-linearized stacks. -/
theorem trained_tangent_output_bound {c a χ R K : ℝ} (hn : 0 < n) (hR : 0 ≤ R) (hK : 0 ≤ K)
    (A B : ℕ → Mat n) (u v w : Vec n) (L : ℕ)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u ≤ K) (hv : nrm v ≤ K) :
    let D := Real.exp (|c| * R ^ 2 * L) * K
    |dot w (trained c a χ L A B u v L) - dot w (tangent c a χ L A B u v L)|
      ≤ nrm w * (Real.exp (2 * (|c| * (R + |a * χ| * R * D ^ 2) ^ 2 * L))
        * nrm u * |c| * (a ^ 2 * χ ^ 2 * D ^ 2)
        * ∑ l ∈ range L, |corr (A l) (B l) (netX c A B u l) (downstream c L A B v l)|) := by
  dsimp only
  rw [dot_sub_right]
  exact (abs_avg_le _ _).trans (mul_le_mul_of_nonneg_left
    (trained_tangent_bound hn hR hK A B u v L hA hB hu hv) (nrm_nonneg w))

end TensorEngine.BlockDepthTwo
