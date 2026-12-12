import TensorEngine.Proofs.BorelFeedback.ModeModel
import TensorEngine.Proofs.Programs.Measurable.Design

open Finset
open TensorEngine.Programs
open TensorEngine.Programs.Measurable (abs_winAvg_le winAvg_mono winAvg_const)

noncomputable section

namespace TensorEngine.BorelFeedback

private def PowerBound {Ω E : Type*} [Norm E] (B : Ω → ℝ) (f : Ω → E) : Prop :=
  ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ x, ‖f x‖ ≤ C * (B x)^p

private lemma power_foldl {Ω E : Type*} [Norm E] {B : Ω → ℝ} {m : ℕ}
    (f : Ω → E → Fin m → E)
    (hf : ∀ i x, PowerBound B x → PowerBound B (fun ω => f ω (x ω) i))
    (x : Ω → E) (hx : PowerBound B x) :
    PowerBound B (fun ω => Fin.foldl m (f ω) (x ω)) := by
  induction m generalizing x with
  | zero => exact hx
  | succ m ih =>
    simpa only [Fin.foldl_succ] using ih (fun ω a i => f ω a i.succ)
      (fun i y hy => hf i.succ y hy) (fun ω => f ω (x ω) 0) (hf 0 x hx)

private lemma pow_budget_le {R u v C D : ℝ} {p q : ℕ} (hR : 1 ≤ R)
    (hC : 0 ≤ C) (hD : 0 ≤ D) (hu : u ≤ C * R^p) (hv : v ≤ D * R^q) :
    1+u+v ≤ (1+C+D)*R^(max p q) := by
  have hp := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hR (le_max_left p q)) hC
  have hq := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hR (le_max_right p q)) hD
  nlinarith [one_le_pow₀ hR (n := max p q)]

private lemma norm_restr_for_budget {j k : ℕ} (hj : j ≤ k) (u : Row k) : ‖GenX.restrRow hj u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun _ => norm_le_pi_norm u _

/-- A globally polynomial scalar fold is polynomial in the maximum observed row norm. -/
lemma global_scalars_budget {M L K : ℕ} {P : Program M L} (hg : GlobalProgram P K) (k : ℕ) :
    ∃ C ≥ (0:ℝ), ∃ p : ℕ, ∀ n > 0, ∀ G : Fin n → Row k,
      ‖P.evalScalars G‖ ≤ C*(1+‖G‖)^p := by
  let Ω := Σ n : {n : ℕ // 0 < n}, Fin n.val → Row k
  let B (ω : Ω) := 1+‖ω.2‖
  have hB (ω : Ω) : 1 ≤ B ω := le_add_of_nonneg_right (norm_nonneg _)
  let val (ω : Ω) (t : Row L) (j : Fin L) (hj : P.time j ≤ k) : ℝ :=
    match P.scalar j with
    | .map Φ => Φ (prior j t)
    | .moment ψ => avg fun i => ψ (GenX.restrRow hj (ω.2 i), prior j t)
  have hVal (j : Fin L) : ∃ C ≥ (0:ℝ), ∃ p : ℕ,
      ∀ ω t (hj : P.time j ≤ k), |val ω t j hj| ≤ C*(B ω + ‖t‖)^p := by
    have hg₁ := hg.1.2 j
    have hg₂ := hg.2 j
    cases hs : P.scalar j with
    | map Φ =>
      rw [hs] at hg₂
      obtain ⟨C,p,hC⟩ := hg₂
      have hC₀ : 0 ≤ C := (abs_nonneg _).trans (by simpa using hC 0)
      refine ⟨C,hC₀,p,fun ω t hj => ?_⟩
      have hn : ‖prior j t‖ ≤ ‖t‖ :=
        (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun _ => norm_le_pi_norm t _
      simp only [val, hs]
      exact (hC _).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith [hB ω]) _) hC₀)
    | moment ψ =>
      rw [hs] at hg₁
      obtain ⟨C,p,hC⟩ := hg₁
      have hC₀ : 0 ≤ C := (abs_nonneg _).trans (by simpa using hC 0 0)
      refine ⟨C,hC₀,p,fun ω t hj => ?_⟩
      simp only [val, hs]
      refine (abs_winAvg_le _ _).trans ((winAvg_mono _ (h := fun _ => C*(B ω + ‖t‖)^p) ?_).trans_eq
        (winAvg_const ω.1.property le_rfl _))
      intro i _
      have hGi := (norm_restr_for_budget hj (ω.2 i)).trans (norm_le_pi_norm ω.2 i)
      have hsum : 1 + ‖GenX.restrRow hj (ω.2 i)‖ + ‖t‖ ≤ B ω + ‖t‖ :=
        add_le_add (add_le_add le_rfl hGi) le_rfl
      exact (hC _ _).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hsum _) hC₀)
  let step (ω : Ω) (t : Row L) (j : Fin L) :=
    if hj : P.time j ≤ k then Function.update t j (val ω t j hj) else t
  have hstep (j : Fin L) (t : Ω → Row L) (ht : PowerBound B t) :
      PowerBound B (fun ω => step ω (t ω) j) := by
    by_cases hj : P.time j ≤ k
    · obtain ⟨C,hC,p,hp⟩ := ht
      obtain ⟨A,hA,q,hq⟩ := hVal j
      let E := max p ((p+1)*q)
      let D := A*(1+C)^q
      have hD : 0 ≤ D := by positivity
      refine ⟨max C D, hC.trans (le_max_left _ _), E, fun ω => ?_⟩
      simp only [step, dite_eq_left hj]
      refine (pi_norm_le_iff_of_nonneg (mul_nonneg (hC.trans (le_max_left _ _))
        (pow_nonneg (zero_le_one.trans (hB ω)) _))).2 fun i => ?_
      by_cases hi : i = j
      · subst i
        rw [Function.update_self, Real.norm_eq_abs]
        have hsum : B ω + ‖t ω‖ ≤ (1+C)*(B ω)^(p+1) := by
          have h1 := le_self_pow₀ (hB ω) (show p+1 ≠ 0 by omega)
          have hp' := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hB ω) (Nat.le_succ p)) hC
          calc
            _ ≤ (B ω)^(p+1) + C*(B ω)^(p+1) := add_le_add h1 ((hp ω).trans hp')
            _ = _ := by ring
        calc
          _ ≤ A*(B ω+‖t ω‖)^q := hq ω (t ω) hj
          _ ≤ A*((1+C)*(B ω)^(p+1))^q :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith [hB ω, norm_nonneg (t ω)]) hsum _) hA
          _ = D * (B ω)^((p+1)*q) := by
            simp only [D, mul_pow, pow_mul]
            ring
          _ ≤ max C D*(B ω)^E := mul_le_mul (le_max_right _ _)
            (pow_le_pow_right₀ (hB ω) (le_max_right _ _)) (pow_nonneg (zero_le_one.trans (hB ω)) _)
            (hD.trans (le_max_right _ _))
      · rw [Function.update_of_ne hi]
        exact ((norm_le_pi_norm (t ω) i).trans (hp ω)).trans
          (mul_le_mul (le_max_left _ _) (pow_le_pow_right₀ (hB ω) (le_max_left _ _))
            (pow_nonneg (zero_le_one.trans (hB ω)) _) (hC.trans (le_max_left _ _)))
    · simpa only [step, dite_eq_right hj] using ht
  have hzero : PowerBound B (fun _ => (0 : Row L)) := ⟨0, le_rfl, 0, by simp⟩
  obtain ⟨C,hC,p,h⟩ := power_foldl step hstep _ hzero
  exact ⟨C,hC,p,fun n hn G => h ⟨⟨n,hn⟩,G⟩⟩

/-- Each entry is bounded by the operator norm, in either orientation. -/
private lemma abs_entry_le_op {n : ℕ} {A : Fin n → Fin n → ℝ} {t : ℝ}
    (h : Programs.Stab.OpNormLe A t) (ht : 0 ≤ t) (i j : Fin n) : |A i j| ≤ t := by
  classical
  let v : Fin n → ℝ := Pi.single j 1
  have hp := h v
  have he (k : Fin n) : ∑ l, A k l * v l = A k j := by
    simp [v, Pi.single_apply, mul_ite]
  simp only [he] at hp
  simp only [v, Pi.single_apply, ite_pow, one_pow, zero_pow (by decide : (2:ℕ) ≠ 0),
    Finset.sum_ite_eq', mem_univ, ite_true, mul_one] at hp
  have hi := (single_le_sum (f := fun k => (A k j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans hp
  simpa only [abs_of_nonneg ht] using (sq_le_sq.1 hi)

/-- Width and a common scaled operator-norm bound control every executed row by a polynomial. -/
lemma global_rows_budget {M L K : ℕ} {P : Program M L} (hg : GlobalProgram P K) :
    ∀ k ≤ K, ∃ C ≥ (0:ℝ), ∃ p : ℕ, ∀ n > 0, ∀ t ≥ (1:ℝ), ∀ W : Idx M n → ℝ,
      (∀ w, Programs.Stab.OpNormLe (fun i j => blk W w i j / Real.sqrt n) t) →
      ‖P.run n k W‖ ≤ C*((n:ℝ)*t)^p := by
  intro k hk
  induction k with
  | zero =>
    refine ⟨0,le_rfl,0,fun n _ t _ W _ => ?_⟩
    have he : P.run n 0 W = 0 := by
      funext i j
      exact j.elim0
    simp [he]
  | succ k ih =>
    obtain ⟨C,hC,p,hrows⟩ := ih (Nat.le_of_succ_le hk)
    obtain ⟨A,hA,q,hsca⟩ := global_scalars_budget hg k
    obtain ⟨D,r,hi⟩ := hg.1.1 k hk
    have hD : 0 ≤ D := (abs_nonneg _).trans (by simpa using hi 0 0)
    let H := A*(1+C)^q
    let s := p*(q+1)
    let E := D*(1+C+H)^r
    have hH : 0 ≤ H := by positivity
    have hE : 0 ≤ E := by positivity
    refine ⟨max C E,hC.trans (le_max_left _ _),max p (s*r+1), fun n hn t ht W hW => ?_⟩
    let B := (n:ℝ)*t
    have hn₁ : (1:ℝ) ≤ n := by exact_mod_cast hn
    have hB : 1 ≤ B := one_le_mul_of_one_le_of_one_le hn₁ ht
    have hB₀ := zero_le_one.trans hB
    let G := P.run n k W
    have hG : ‖G‖ ≤ C*B^p := hrows n hn t ht W hW
    have hsum : 1+‖G‖ ≤ (1+C)*B^p := by nlinarith [one_le_pow₀ hB (n := p)]
    have hsc : ‖P.evalScalars G‖ ≤ H*B^(p*q) := by
      refine (hsca n hn G).trans ((mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hsum q) hA).trans_eq ?_)
      simp only [H,mul_pow,pow_mul]
      ring
    have hbase : 1+‖G‖+‖P.evalScalars G‖ ≤ (1+C+H)*B^s := by
      have h := pow_budget_le hB hC hH hG hsc
      apply h.trans
      apply mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB ?_) (by positivity)
      dsimp [s]
      rw [Nat.mul_succ]
      omega
    have hx (i : Fin n) : |P.X k G i| ≤ E*B^(s*r) := by
      have he := hi (G i) (P.evalScalars G)
      change |P.X k G i| ≤ _ at he
      have hsmall : 1+‖G i‖+‖P.evalScalars G‖ ≤ (1+C+H)*B^s :=
        (add_le_add (add_le_add le_rfl (norm_le_pi_norm G i)) le_rfl).trans hbase
      exact he.trans ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsmall _) hD).trans_eq
        (by
          simp only [E,mul_pow,pow_mul]
          ring))
    have hlin (A' : Fin n → Fin n → ℝ)
        (hA : ∀ i j, |A' i j / Real.sqrt n| ≤ t) (i : Fin n) :
        |Ops.linear (1 / Real.sqrt n) A' (P.X k G) i| ≤ E*B^(s*r+1) := by
      rw [Ops.linear_apply, Finset.sum_mul]
      calc
        _ ≤ ∑ j, |(A' i j / Real.sqrt n) * P.X k G j| := by
          simpa only [div_eq_mul_inv,one_mul,mul_right_comm] using
            (abs_sum_le_sum_abs (fun j : Fin n => (A' i j / Real.sqrt n) * P.X k G j) univ)
        _ ≤ ∑ _ : Fin n, t * (E*B^(s*r)) :=
          sum_le_sum fun j _ => by
            rw [abs_mul]
            exact mul_le_mul (hA i j) (hx j) (abs_nonneg _) (zero_le_one.trans ht)
        _ = _ := by
          simp [B,pow_succ]
          ring
    have hlast (i : Fin n) : ‖P.run n (k+1) W i (Fin.last k)‖ ≤ E*B^(s*r+1) := by
      have he : P.run n (k+1) W i (Fin.last k) = ClipMom.act P.mat P.tr W k (P.X k G) i :=
        congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.X (k := k) W) i
      rw [he, Real.norm_eq_abs]
      unfold ClipMom.act
      split_ifs
      · rw [show Ops.linearT (1 / Real.sqrt n) (blk W (P.mat k)) (P.X k G) i =
            Ops.linear (1 / Real.sqrt n) (fun a b => blk W (P.mat k) b a) (P.X k G) i by
              simp only [Ops.linearT_apply, Ops.linear_apply]
              congr 1
              exact Finset.sum_congr rfl fun j _ => mul_comm _ _]
        exact hlin _ (fun a b => abs_entry_le_op (hW (P.mat k)) (zero_le_one.trans ht) b a) i
      · exact hlin _ (fun a b => abs_entry_le_op (hW (P.mat k)) (zero_le_one.trans ht) a b) i
    have hmax₀ : C*B^p ≤ max C E*B^(max p (s*r+1)) :=
      mul_le_mul (le_max_left _ _) (pow_le_pow_right₀ hB (le_max_left _ _))
        (pow_nonneg hB₀ _) (hC.trans (le_max_left _ _))
    have hmax₁ : E*B^(s*r+1) ≤ max C E*B^(max p (s*r+1)) :=
      mul_le_mul (le_max_right _ _) (pow_le_pow_right₀ hB (le_max_right _ _))
        (pow_nonneg hB₀ _) (hE.trans (le_max_right _ _))
    have htarget : 0 ≤ max C E*B^(max p (s*r+1)) :=
      mul_nonneg (hC.trans (le_max_left _ _)) (pow_nonneg hB₀ _)
    refine (pi_norm_le_iff_of_nonneg htarget).2 fun i => (pi_norm_le_iff_of_nonneg htarget).2 ?_
    refine Fin.lastCases ((hlast i).trans hmax₁) fun j => ?_
    have hprev : P.run n (k+1) W i (Fin.castSucc j) = G i j := by
      simp only [Program.run, GenX.gvarsT, Fin.snoc_castSucc, G]
    rw [hprev]
    exact (norm_le_pi_norm (G i) j).trans ((norm_le_pi_norm G i).trans (hG.trans hmax₀))

/-- The same polynomial budget controls the augmented row, including shared scalars. -/
lemma global_augmented_budget {M L K : ℕ} {P : Program M L} (hg : GlobalProgram P K) :
    ∃ C ≥ (0:ℝ), ∃ p : ℕ, ∀ n > 0, ∀ t ≥ (1:ℝ), ∀ W : Idx M n → ℝ,
      (∀ w, Programs.Stab.OpNormLe (fun i j => blk W w i j / Real.sqrt n) t) →
      ∀ i, 1 + ‖Fin.append (P.augmented n K W i).1 (P.augmented n K W i).2‖ ≤ C*((n:ℝ)*t)^p := by
  obtain ⟨C,hC,p,hrows⟩ := global_rows_budget hg K le_rfl
  obtain ⟨A,hA,q,hsca⟩ := global_scalars_budget hg K
  let H := A*(1+C)^q
  have hH : 0 ≤ H := by positivity
  refine ⟨1+C+H, by positivity, max p (p*q), fun n hn t ht W hW i => ?_⟩
  let B := (n:ℝ)*t
  have hn₁ : (1:ℝ) ≤ n := by exact_mod_cast hn
  have hB : 1 ≤ B := one_le_mul_of_one_le_of_one_le hn₁ ht
  let G := P.run n K W
  have hG : ‖G‖ ≤ C*B^p := hrows n hn t ht W hW
  have hsum : 1+‖G‖ ≤ (1+C)*B^p := by nlinarith [one_le_pow₀ hB (n := p)]
  have hsc : ‖P.evalScalars G‖ ≤ H*B^(p*q) := by
    refine (hsca n hn G).trans ((mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) hsum q) hA).trans_eq ?_)
    simp only [H,mul_pow,pow_mul]
    ring
  change 1 + ‖Fin.append (G i) (P.evalScalars G)‖ ≤ (1+C+H)*B^(max p (p*q))
  calc
    _ ≤ 1 + ‖G i‖ + ‖P.evalScalars G‖ := by linarith [norm_append_le (G i) (P.evalScalars G)]
    _ ≤ _ := pow_budget_le hB hC hH ((norm_le_pi_norm G i).trans hG) hsc

end TensorEngine.BorelFeedback
