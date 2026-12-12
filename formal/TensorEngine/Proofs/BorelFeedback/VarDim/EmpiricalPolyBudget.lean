import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowClassBudget
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeLocalization

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimRate VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {v : Convention}

/-- A coarse global budget may depend polynomially on the padded width; it is
    used only for truncation, never as a substitute for the active-window rate. -/
def widthEntryBudget (n : PosProfile C) (W : Draw M n) : ℝ :=
  1 + (Width n : ℝ) + ‖W‖

lemma widthEntryBudget_one_le (n : PosProfile C) (W : Draw M n) :
    1 ≤ widthEntryBudget n W := by
  unfold widthEntryBudget
  linarith [norm_nonneg W]

/-- A data quantity with a fixed polynomial coefficient and exponent in the coarse budget. -/
def WidthPoly (g : ∀ n : PosProfile C, Draw M n → ℝ) : Prop :=
  ∃ K : ℝ, 0 ≤ K ∧ ∃ d : ℕ, ∀ n W, |g n W| ≤ K*(widthEntryBudget n W)^d

lemma WidthPoly.of_abs_le {f g : ∀ n : PosProfile C, Draw M n → ℝ}
    (h : WidthPoly g) (he : ∀ n W, |f n W| ≤ |g n W|) : WidthPoly f := by
  obtain ⟨A,hA,d,h⟩ := h
  exact ⟨A,hA,d,fun n W => (he n W).trans (h n W)⟩

lemma WidthPoly.const (x : ℝ) : WidthPoly (M := M) (C := C) (fun _ _ => x) :=
  ⟨|x|,abs_nonneg _,0,fun _ _ => by simp⟩

lemma WidthPoly.add {f g : ∀ n : PosProfile C, Draw M n → ℝ} (hf : WidthPoly f) (hg : WidthPoly g) :
    WidthPoly (fun n W => f n W+g n W) := by
  obtain ⟨A,hA,d,hf⟩ := hf
  obtain ⟨B,hB,e,hg⟩ := hg
  refine ⟨A+B,by positivity,max d e,fun n W => ?_⟩
  have hB₀ := widthEntryBudget_one_le n W
  refine (abs_add_le _ _).trans ((add_le_add ((hf n W).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_right₀ hB₀ (le_max_left d e)) hA)) ((hg n W).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_right₀ hB₀ (le_max_right d e)) hB))).trans_eq ?_)
  ring

lemma WidthPoly.mul {f g : ∀ n : PosProfile C, Draw M n → ℝ} (hf : WidthPoly f) (hg : WidthPoly g) :
    WidthPoly (fun n W => f n W*g n W) := by
  obtain ⟨A,hA,d,hf⟩ := hf
  obtain ⟨B,hB,e,hg⟩ := hg
  refine ⟨A*B,by positivity,d+e,fun n W => ?_⟩
  rw [abs_mul,pow_add]
  have hb : 0 ≤ widthEntryBudget n W := zero_le_one.trans (widthEntryBudget_one_le _ _)
  exact (mul_le_mul (hf n W) (hg n W) (abs_nonneg _) (mul_nonneg hA (pow_nonneg hb _))).trans_eq (by ring)

lemma WidthPoly.pow {f : ∀ n : PosProfile C, Draw M n → ℝ} (hf : WidthPoly f) (q : ℕ) :
    WidthPoly (fun n W => (f n W)^q) := by
  induction q with
  | zero => simpa only [pow_zero] using WidthPoly.const (M := M) (C := C) 1
  | succ q ih => simpa only [pow_succ] using ih.mul hf

lemma WidthPoly.budget : WidthPoly (widthEntryBudget (C := C) (M := M)) := by
  refine ⟨1,zero_le_one,1,fun n W => ?_⟩
  rw [abs_of_nonneg (zero_le_one.trans (widthEntryBudget_one_le _ _)),pow_one,one_mul]

lemma globalPoly_growth {a b : ℕ} {f : Row a × Row b → ℝ} (hf : GlobalPoly f) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ u t, |f (u,t)| ≤ A*(1+‖u‖+‖t‖)^d := by
  obtain ⟨A,hA,d,hf⟩ := PolyBounded.exists_nonneg hf
  refine ⟨A,hA,d,fun u t => ?_⟩
  have hN : ‖Fin.append u t‖ ≤ ‖u‖+‖t‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 ?_
    refine Fin.addCases (fun i => ?_) (fun j => ?_)
    · rw [Fin.append_left]
      exact (norm_le_pi_norm u i).trans (le_add_of_nonneg_right (norm_nonneg _))
    · rw [Fin.append_right]
      exact (norm_le_pi_norm t j).trans (le_add_of_nonneg_left (norm_nonneg _))
  have h := hf (Fin.append u t)
  simp only [Fin.append_left,Fin.append_right] at h
  exact h.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hA)

private lemma growth_join_budget {a b : ℕ} {f : Row a × Row b → ℝ} (hf : GlobalPoly f)
    {u : ∀ n : PosProfile C, Draw M n → Fin (Width n) → Row a}
    {t : ∀ n : PosProfile C, Draw M n → Row b}
    (hu : ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i, ‖u n W i‖ ≤ A*(widthEntryBudget n W)^d)
    (ht : WidthPoly (fun n W => ‖t n W‖)) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i, |f (u n W i,t n W)| ≤ A*(widthEntryBudget n W)^d := by
  obtain ⟨A,hA,d,hu⟩ := hu
  obtain ⟨B,hB,e,ht⟩ := ht
  obtain ⟨C,hC,g,hf⟩ := globalPoly_growth hf
  let s := max d e
  refine ⟨C*(1+A+B)^g,by positivity,s*g,fun n W i => ?_⟩
  let H := widthEntryBudget n W
  have hH : 1 ≤ H := widthEntryBudget_one_le _ _
  have hD := (hu n W i).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hH (le_max_left d e)) hA)
  have hE := (le_abs_self ‖t n W‖).trans ((ht n W).trans
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hH (le_max_right d e)) hB))
  have hb : 1+‖u n W i‖+‖t n W‖ ≤ (1+A+B)*H^s := by
    have hOne : 1 ≤ H^s := one_le_pow₀ hH
    linarith
  refine (hf (u n W i) (t n W)).trans
    ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) hC).trans_eq ?_)
  rw [mul_pow,← pow_mul,mul_assoc]

/-- A finite triangular scalar fold maps global width-polynomial budgets to budgets. -/
lemma width_poly_scalars (h : P.globalPoly K) (hk : k ≤ K)
    (G : ∀ n : PosProfile C, Draw M n → Fin (Width n) → Row k)
    (hG : ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i, ‖G n W i‖ ≤ A*(widthEntryBudget n W)^d) :
    WidthPoly (fun n W => ‖P.scalars n (G n W)‖) := by
  let rhs (j : Fin L) (n : PosProfile C) (W : Draw M n) (t : Row L) : ℝ :=
    match P.scalar j with
    | .map Φ => Φ (prior j t)
    | .moment ψ => if hj : P.time j ≤ k then winAvg (n.1 (P.momentClass j))
        (fun i => ψ (GenX.restrRow hj (P.mask (P.momentClass j) (G n W i)),prior j t)) else 0
  let step (j : Fin L) (n : PosProfile C) (W : Draw M n) (t : Row L) :=
    if P.time j ≤ k then Function.update t j (rhs j n W t) else t
  have hBound (j : Fin L) (t : ∀ n : PosProfile C, Draw M n → Row L)
      (ht : WidthPoly (fun n W => ‖t n W‖)) :
      WidthPoly (fun n W => ‖step j n W (t n W)‖) := by
    by_cases hj : P.time j ≤ k
    · have hValue : WidthPoly (fun n W => rhs j n W (t n W)) := by
        cases he : P.scalar j with
        | map Φ =>
          have hh := h.2 j
          rw [he] at hh
          obtain ⟨A,hA,d,hG⟩ := PolyBounded.exists_nonneg hh
          have ht' : WidthPoly (fun n W => 1+‖t n W‖) := (WidthPoly.const 1).add ht
          have h' := (WidthPoly.const (M := M) (C := C) A).mul (ht'.pow d)
          apply h'.of_abs_le
          intro n W
          change |rhs j n W (t n W)| ≤ _
          simp only [rhs,he]
          rw [abs_of_nonneg (by positivity : 0 ≤ A * (1+‖t n W‖)^d)]
          have hP : ‖prior j (t n W)‖ ≤ ‖t n W‖ :=
            (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm (t n W) _
          exact (hG (prior j (t n W))).trans (mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hP) d) hA)
        | moment ψ =>
          have hh := h.1.2 j
          rw [he] at hh
          let u (n : PosProfile C) (W : Draw M n) (i : Fin (Width n)) :=
            GenX.restrRow hj (G n W i)
          have hu : ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i, ‖u n W i‖ ≤ A*(widthEntryBudget n W)^d := by
            obtain ⟨A,hA,d,hG⟩ := hG
            refine ⟨A,hA,d,fun n W i => ?_⟩
            exact ((pi_norm_le_iff_of_nonneg (norm_nonneg (G n W i))).2
              (fun _ => norm_le_pi_norm (G n W i) _)).trans (hG n W i)
          obtain ⟨A,hA,d,hg⟩ := growth_join_budget hh hu ht
          refine ⟨A,hA,d,fun n W => ?_⟩
          simp only [rhs,he,dite_eq_left hj]
          refine (abs_winAvg_le _ _).trans ((winAvg_mono _ (h := fun _ => A*(widthEntryBudget n W)^d) (fun i _ => ?_)).trans_eq ?_)
          · exact hg n W i
          · exact winAvg_const (n.2 _) (le_outerWidth n.1 _) _
      have hAbs : WidthPoly (fun n W => |rhs j n W (t n W)|) :=
        hValue.of_abs_le (fun _ _ => by simp)
      apply (ht.add hAbs).of_abs_le
      intro n W
      have hUp : ‖Function.update (t n W) j (rhs j n W (t n W))‖ ≤
          ‖t n W‖+|rhs j n W (t n W)| := by
        refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
        by_cases hi : i = j
        · subst i
          rw [Function.update_self,Real.norm_eq_abs]
          linarith [norm_nonneg (t n W)]
        · rw [Function.update_of_ne hi]
          exact (norm_le_pi_norm (t n W) i).trans (le_add_of_nonneg_right (abs_nonneg _))
      simp only [step,hj,ite_true,abs_of_nonneg (norm_nonneg _)]
      exact hUp.trans (le_abs_self _)
    · simpa only [step,hj,ite_false] using ht
  have hFold : ∀ (d : ℕ) (J : Fin d → Fin L) (t : ∀ n : PosProfile C, Draw M n → Row L),
      WidthPoly (fun n W => ‖t n W‖) →
      WidthPoly (fun n W => ‖Fin.foldl d (fun s j => step (J j) n W s) (t n W)‖) := by
    intro d
    induction d with
    | zero =>
      intro J t h
      exact h
    | succ d ih =>
      intro J t h
      simpa only [Fin.foldl_succ] using ih (fun j => J j.succ)
        (fun n W => step (J 0) n W (t n W)) (hBound (J 0) t h)
  have hStep (n : PosProfile C) (W : Draw M n) :
      P.scalars n (G n W) = Fin.foldl L (fun s j => step j n W s) 0 := by
    simp only [Program.scalarsWith]
    congr 1
    funext t j
    by_cases hj : P.time j ≤ k
    · cases he : P.scalar j <;> simp only [step,hj,ite_true,dite_true,rhs,dite_eq_left hj,he]
    · simp only [step,hj,ite_false,dite_false,dite_eq_right hj]
  simpa only [hStep,id_eq] using hFold L id (fun _ _ => 0) (by simpa only [norm_zero] using WidthPoly.const (M := M) (C := C) 0)

/-- Crude pointwise bounds on execution are uniform in the maximum width
    and all matrix entries, without requiring a balanced profile. -/
lemma global_run_width_budget (h : P.globalPoly K) (hk : k ≤ K) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i, ‖P.run v n k W i‖ ≤ A*(widthEntryBudget n W)^d := by
  induction k with
  | zero =>
    exact ⟨0,le_rfl,0,fun n W i => by rw [Subsingleton.elim (P.run v n 0 W i) 0]; simp⟩
  | succ k ih =>
    have hk' : k < K := Nat.succ_le_iff.1 hk
    obtain ⟨A,hA,d,hG⟩ := ih hk'.le
    have ht := width_poly_scalars h hk'.le (fun n W => P.run v n k W) ⟨A,hA,d,hG⟩
    obtain ⟨B,hB,e,hGate⟩ := growth_join_budget (h.1.1 k hk') ⟨A,hA,d,hG⟩ ht
    let q := max d (e+3)
    refine ⟨A+B,by positivity,q,fun n W i => ?_⟩
    let H := widthEntryBudget n W
    have hH : 1 ≤ H := widthEntryBudget_one_le _ _
    have hH₀ : 0 ≤ H := zero_le_one.trans hH
    let G := P.run v n k W
    let t := P.scalars n G
    let X : GenX.InMap := P.paddedWith v n (fun _ => none)
    let x := GenX.xin X G k
    have hN : (1 : ℝ) ≤ Width n := by exact_mod_cast (n.2 (P.inputClass k)).trans_le (le_outerWidth n.1 _)
    have hD : (1 : ℝ) ≤ n.1 (P.normalizer v k) := by exact_mod_cast (n.2 _)
    have hS₀ : 0 ≤ √((Width n : ℝ)/n.1 (P.normalizer v k)) := Real.sqrt_nonneg _
    have hS : √((Width n : ℝ)/n.1 (P.normalizer v k)) ≤ H := by
      have hG : (Width n : ℝ)/n.1 (P.normalizer v k) ≤ Width n :=
        div_le_self (by positivity) hD
      refine (Real.sqrt_le_sqrt hG).trans ?_
      rw [Real.sqrt_le_iff]
      refine ⟨hH₀,?_⟩
      have hW : (Width n : ℝ) ≤ H := by
        unfold H widthEntryBudget
        linarith [norm_nonneg W]
      nlinarith
    have hF : 0 ≤ 1/√(Width n : ℝ) ∧ 1/√(Width n : ℝ) ≤ 1 := by
      refine ⟨by positivity,?_⟩
      exact (div_le_one (Real.sqrt_pos.2 (by linarith))).2 (by simpa using Real.sqrt_le_sqrt hN)
    have hx (j : Fin (Width n)) : |x j| ≤ B*H^(e+1) := by
      have he : x j = _ := window_xin_eq (P := P) (v := v) n (fun _ => none) G (le_rfl : k ≤ k) j
      rw [he]
      split_ifs
      · rw [abs_mul,abs_of_nonneg hS₀,pow_succ]
        refine (mul_le_mul hS (hGate n W j) (abs_nonneg _) hH₀).trans_eq ?_
        ring
      · rw [abs_zero]
        positivity
    have hEntry (j l : Fin (Width n)) : |blk W (P.mat k) j l| ≤ H := by
      have hW : |blk W (P.mat k) j l| ≤ ‖W‖ := by
        simpa only [Real.norm_eq_abs,blk] using norm_le_pi_norm W (P.mat k,j,l)
      exact hW.trans (le_add_of_nonneg_left (by positivity))
    have hNew (j : Fin (Width n)) :
        |P.run v n (k+1) W j (Fin.last k)| ≤ B*H^(e+3) := by
      have hLin (U : Fin (Width n) → ℝ) (hU : ∀ l, |U l| ≤ H) :
          |(∑ l, U l*x l)*(1/√(Width n : ℝ))| ≤ B*H^(e+3) := by
        rw [mul_comm,abs_mul,abs_of_nonneg hF.1]
        have hSum : |∑ l, U l*x l| ≤ (Width n : ℝ)*(H*(B*H^(e+1))) := by
          refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum
            fun l _ => (abs_mul _ _).trans_le (mul_le_mul (hU l) (hx l) (abs_nonneg _) hH₀)).trans_eq ?_)
          simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
        refine (mul_le_mul hF.2 hSum (abs_nonneg _) zero_le_one).trans ?_
        rw [one_mul]
        have hN' : (Width n : ℝ) ≤ H := by dsimp only [H,widthEntryBudget]; linarith [norm_nonneg W]
        refine (mul_le_mul_of_nonneg_right hN' (by positivity)).trans_eq ?_
        rw [show e+3 = (e+1)+2 by omega,pow_add]
        ring
      simp only [Program.run,GenX.gvarsT,Fin.snoc_last]
      change |(if P.tr k then Ops.linearT (1 / √(Width n : ℝ)) (blk W (P.mat k)) x
        else Ops.linear (1 / √(Width n : ℝ)) (blk W (P.mat k)) x) j| ≤ _
      cases ht : P.tr k
      · simpa only [ht,Bool.false_eq_true,ite_false,Ops.linear,Ops.dot,Ops.sumFin_eq_sum] using
          hLin (fun l => blk W (P.mat k) j l) (hEntry j)
      · have he : (∑ l, x l*blk W (P.mat k) l j) = ∑ l, blk W (P.mat k) l j*x l :=
          Finset.sum_congr rfl fun l _ => mul_comm _ _
        simpa only [ht,ite_true,Ops.linearT,Ops.dot,Ops.sumFin_eq_sum,he] using
          hLin (fun l => blk W (P.mat k) l j) (fun l => hEntry l j)
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    refine Fin.lastCases ?_ (fun j => ?_) j
    · rw [Real.norm_eq_abs]
      exact (hNew i).trans ((mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hH (le_max_right d (e+3))) hB).trans
        (mul_le_mul_of_nonneg_right (by linarith) (by positivity)))
    · simp only [Program.run,GenX.gvarsT,Fin.snoc_castSucc]
      exact (norm_le_pi_norm (G i) j).trans ((hG n W i).trans
        ((mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hH (le_max_left d (e+3))) hA).trans
        (mul_le_mul_of_nonneg_right (by linarith) (by positivity))))

/-- Window averages inherit a crude width-polynomial bound under global growth. -/
lemma global_average_width_budget {c : C} {g : Row K × Row L → ℝ}
    (h : P.globalPoly K) (hg : GlobalPoly g) :
    WidthPoly (P.average v · c g) := by
  have hRun := global_run_width_budget (P := P) (v := v) h le_rfl
  obtain ⟨A,hA,d,hA'⟩ := id hRun
  have hMasked : ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ n W i,
      ‖P.mask c (P.run v n K W i)‖ ≤ A*(widthEntryBudget n W)^d :=
    ⟨A,hA,d,fun n W i => (norm_window_mask_le c _).trans (hA' n W i)⟩
  have hS := width_poly_scalars h le_rfl (fun n W => P.run v n K W) ⟨A,hA,d,hA'⟩
  obtain ⟨B,hB,e,hG⟩ := growth_join_budget hg hMasked hS
  refine ⟨B,hB,e,fun n W => ?_⟩
  unfold Program.average
  exact (abs_winAvg_le _ _).trans ((winAvg_mono _ fun i _ => hG n W i).trans_eq
    (winAvg_const (n.2 c) (le_outerWidth n.1 c) _))

/-- Any fixed positive power of the Gaussian matrix array's sup norm is bounded
    in mean by the number of its coordinates times a one-coordinate moment. -/
lemma matrix_sup_power_integral (n : PosProfile C) (s : ℕ) (hs : 0 < s) :
    Integrable (fun W : Draw M n => ‖W‖^s) (matsLaw M (Width n)) ∧
    (∫ W : Draw M n, ‖W‖^s ∂matsLaw M (Width n)) ≤
      (M : ℝ)*(Width n : ℝ)^2*(∫ x : ℝ, (1+|x|)^s ∂gaussianReal 0 1) := by
  let N := Width n
  let μ := matsLaw M N
  let ν := gaussianReal 0 1
  let f (x : ℝ) := (1+|x|)^s
  let h (W : Draw M n) := ∑ j : Idx M N, f (W j)
  have hfi : Integrable f ν := Limits.integrable_one_add_abs_pow s 1
  have hE (j : Idx M N) : MeasurePreserving (fun W : Draw M n => W j) μ ν :=
    measurePreserving_eval (fun _ : Idx M N => ν) j
  have hF (j : Idx M N) : Integrable (fun W : Draw M n => f (W j)) μ :=
    (hE j).integrable_comp_of_integrable hfi
  have hH : Integrable h μ := integrable_finset_sum Finset.univ fun j _ => hF j
  have hLe (W : Draw M n) : ‖W‖^s ≤ h W := by
    have hH₀ : 0 ≤ h W := Finset.sum_nonneg fun j _ => by dsimp [f]; positivity
    have hpos : (s : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hs.ne'
    have hp : 0 ≤ (h W)^((s:ℝ)⁻¹) := Real.rpow_nonneg hH₀ _
    have hbound : ‖W‖ ≤ (h W)^((s:ℝ)⁻¹) := by
      apply (pi_norm_le_iff_of_nonneg hp).2
      intro j
      have hj : |W j|^s ≤ h W :=
        (pow_le_pow_left₀ (abs_nonneg _) (by linarith [abs_nonneg (W j)]) s).trans
          (single_le_sum (f := fun j => f (W j)) (fun _ _ => by dsimp [f]; positivity) (mem_univ j))
      have hk := Real.rpow_le_rpow (pow_nonneg (abs_nonneg (W j)) s) hj (inv_nonneg.2 (Nat.cast_nonneg s))
      rwa [← Real.rpow_natCast_mul (abs_nonneg (W j)) s, mul_inv_cancel₀ hpos, Real.rpow_one,← Real.norm_eq_abs] at hk
    have h := pow_le_pow_left₀ (norm_nonneg _) hbound s
    rwa [← Real.rpow_mul_natCast hH₀, inv_mul_cancel₀ hpos,Real.rpow_one] at h
  have hi : Integrable (fun W : Draw M n => ‖W‖^s) μ := by
    refine hH.mono' (by fun_prop) (ae_of_all _ fun W => ?_)
    rw [Real.norm_of_nonneg (by positivity)]
    exact hLe W
  refine ⟨hi,(integral_mono hi hH hLe).trans_eq ?_⟩
  unfold h
  rw [integral_finsetSum _ fun j _ => hF j]
  have hEach (j : Idx M N) : (∫ W : Draw M n, f (W j) ∂μ) = ∫ x, f x ∂ν := by
    have hm := hfi.aestronglyMeasurable
    rw [← (hE j).map_eq] at hm ⊢
    exact (integral_map (μ := μ) (hE j).measurable.aemeasurable hm).symm
  simp_rw [hEach]
  simp only [sum_const,card_univ,Idx,Fintype.card_prod,Fintype.card_fin,nsmul_eq_mul,Nat.cast_mul]
  ring

end TensorEngine.BorelFeedback.VarDim
