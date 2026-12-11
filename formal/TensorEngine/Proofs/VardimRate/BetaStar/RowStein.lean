-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Rows
import TensorEngine.Proofs.VardimRate.BetaStar.SteinMoment
import TensorEngine.Proofs.VardimRate.BetaStar.QueryOrthogonality

open MeasureTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [DecidableEq C] (P : Program C)

/-- Read symbolic inputs as functions on the formal hat coordinates, prior to inserting their covariance. -/
def formalInput (θ : P.Params) (t : Fin P.T) (u : Fin P.T → ℝ) : ℝ :=
  P.rowInput θ t (fun s => P.symbolic θ u t (Fin.castLE le_rfl s))

private def frozenMom (θ : P.Params) (i : ℕ) : ℝ := if hi : i < P.T then θ.mu ⟨i,hi⟩ else 0

private def frozenCoef (θ : P.Params) (i j : ℕ) : ℝ :=
  if hi : i < P.T then if hj : j < P.T then
    if ⟨j,hj⟩ ∈ P.opposite ⟨i,hi⟩ then θ.gamma ⟨i,hi⟩ ⟨j,hj⟩ else 0 else 0 else 0

private theorem frozenInput_eq (θ : P.Params) (k i : ℕ) (v : Fin k → ℝ) :
    (P.spec.freeze (P.frozenMom θ)).rowInput v i =
      P.rowInput θ i (fun s => if hs : s.val < k then v ⟨s,hs⟩ else 0) := by
  simp only [Spec.rowInput, Spec.freeze, rowInput]
  congr 1
  change P.spec.φ i (P.momPrefix θ i) _ = P.spec.φ i (P.momPrefix θ i) _
  apply congrArg (P.spec.φ i (P.momPrefix θ i))
  funext s
  change (if h : s.val < k then
      if P.spec.outputClass s = P.spec.inputClass i then v ⟨s,h⟩ else 0 else 0) =
    (if P.spec.outputClass s = P.spec.inputClass i then if h : s.val < k then v ⟨s,h⟩ else 0 else 0)
  split_ifs <;> rfl

/-- The existing frozen finite-prefix row recursion exactly represents the symbolic unwind. -/
theorem symbolic_frozen_eq (θ : P.Params) (u : Fin P.T → ℝ) (k : ℕ) (hk : k ≤ P.T) :
    P.symbolic θ u k = (P.spec.freeze (P.frozenMom θ)).row (P.frozenCoef θ)
      (fun j => if h : j < P.T then u ⟨j,h⟩ else 0) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < P.T := hk
    let t : Fin P.T := ⟨k,hk'⟩
    rw [symbolic, Spec.row]
    simp only [dif_pos hk', ← ih hk'.le, t]
    congr 2
    let e : Fin k ↪ Fin P.T := ⟨Fin.castLE hk'.le,Fin.castLE_injective _⟩
    have he : ((univ : Finset (Fin k)).filter fun j => e j ∈ P.opposite t).map e =
        P.opposite t := by
      ext j
      constructor
      · intro hj
        obtain ⟨i,hi,rfl⟩ := mem_map.mp hj
        exact (mem_filter.mp hi).2
      · intro hj
        have hlt : j.val < k := (mem_filter.mp hj).2.1
        exact mem_map.mpr ⟨⟨j.val,hlt⟩,mem_filter.mpr ⟨mem_univ _,hj⟩,Fin.ext rfl⟩
    rw [← he,sum_map,sum_filter]
    refine sum_congr rfl fun j _ => ?_
    have hj : j.val < P.T := j.isLt.trans hk'
    simp only [frozenCoef,dif_pos hk',dif_pos hj,P.frozenInput_eq]
    have heq : e j = (⟨j.val,hj⟩ : Fin P.T) := Fin.ext rfl
    rw [heq]
    by_cases h : (⟨j.val,hj⟩ : Fin P.T) ∈ P.opposite t
    · have h' : (⟨j.val,hj⟩ : Fin P.T) ∈ P.opposite ⟨k,hk'⟩ := h
      simp only [if_pos h,if_pos h']
    · have h' : (⟨j.val,hj⟩ : Fin P.T) ∉ P.opposite ⟨k,hk'⟩ := h
      simp only [if_neg h,if_neg h',zero_mul]

/-- The formal-input row is uniformly pseudo-Lipschitz while the scalar parameters range over a compact box. -/
theorem formalInput_regular (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) (t : Fin P.T) :
    ∃ L ≥ (0 : ℝ), ∃ e : ℕ, ∀ θ : P.Params, θ.Bounded K →
      Limits.PseudoLipschitz (P.formalInput θ t) L e := by
  obtain ⟨L,hL⟩ := hp.regularity
  obtain ⟨B,hB,hbias⟩ := exists_bias_bound P.spec P.T
  let F := L*(1+2*(P.T:ℝ)*K)^p
  let B' := B+L*(1+K)^p*K
  have hF : 0 ≤ F := by unfold F; have := hL.L_nonneg; positivity
  have hB' : 0 ≤ B' := by unfold B'; have := hL.L_nonneg; positivity
  let l := compK F B' p (rowK F B' K p t)
  let e := compE p (rowE p t)
  let c := max (1:ℝ) P.T
  have hc : 1 ≤ c := le_max_left _ _
  have hln : 0 ≤ l := compK_nonneg hF hB' (rowK_nonneg hF hB' hK.le p t) p
  refine ⟨l*c^(e+1),by positivity,e,?_⟩
  intro θ hθ
  let S := P.spec.freeze (P.frozenMom θ)
  have hFm : freezeConst L p P.T (P.frozenMom θ) ≤ F := by
    unfold freezeConst F
    have hsum : ∑ b ∈ range P.T, |P.frozenMom θ b| ≤ (P.T:ℝ)*K := by
      calc
        _ ≤ ∑ _ ∈ range P.T, K := sum_le_sum fun i hi => by
          simpa only [frozenMom,dif_pos (mem_range.mp hi)] using hθ.2 ⟨i,mem_range.mp hi⟩
        _ = _ := by simp
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hsum]) _) hL.L_nonneg
  have hS : PLProgram S P.T F p := (hL.freeze_pl (P.frozenMom θ)).mono_const hFm
  have hB₂ (i : ℕ) (hi : i < P.T) : |S.σ i*S.φ i 0 0| ≤ B' := by
    let v := Fin.append (P.momPrefix θ i) (0 : Fin i → ℝ)
    have hnorm : ‖v‖ ≤ K := by
      refine (pi_norm_le_iff_of_nonneg hK.le).2 fun j => ?_
      refine Fin.addCases (fun a => ?_) (fun a => ?_) j
      · simpa only [v,Fin.append_left,momPrefix,dif_pos (a.isLt.trans hi),Real.norm_eq_abs] using
          hθ.2 ⟨a,a.isLt.trans hi⟩
      · simpa only [v,Fin.append_right,Pi.zero_apply,norm_zero] using hK.le
    let F (x : Fin (i+i) → ℝ) := P.spec.σ i *
      P.spec.φ i (fun a => x (Fin.castAdd i a)) (fun b => x (Fin.natAdd i b))
    have hd : |F v-F 0| ≤ L*(1+‖v‖)^p*‖v‖ := by
      simpa only [sub_zero,norm_zero,add_zero] using hL.input_pl i hi v 0
    have heF : F v = S.σ i*S.φ i 0 0 := by
      unfold F v S
      simp only [Spec.freeze,Fin.append_left,Fin.append_right,frozenMom,momPrefix] <;> rfl
    have he0 : F 0 = P.spec.σ i*P.spec.φ i 0 0 := rfl
    have hn : L*(1+‖v‖)^p*‖v‖ ≤ L*(1+K)^p*K :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hL.L_nonneg)
        hnorm (norm_nonneg _) (by have := hL.L_nonneg; positivity)
    have he : |S.σ i*S.φ i 0 0-P.spec.σ i*P.spec.φ i 0 0| ≤ L*(1+K)^p*K := by
      have hh : |S.σ i*S.φ i 0 0-P.spec.σ i*P.spec.φ i 0 0| ≤ L*(1+‖v‖)^p*‖v‖ := by
        simpa only [heF,he0] using hd
      exact hh.trans hn
    unfold B'
    calc
      _ ≤ |P.spec.σ i * P.spec.φ i 0 0| +
          |S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0| := by
        have habs := abs_add_le (P.spec.σ i * P.spec.φ i 0 0)
          (S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0)
        have hsum : P.spec.σ i * P.spec.φ i 0 0 +
            (S.σ i * S.φ i 0 0 - P.spec.σ i * P.spec.φ i 0 0) = S.σ i * S.φ i 0 0 := by ring
        rwa [hsum] at habs
      _ ≤ _ := add_le_add (hbias i hi) he
  have hcoef (i j : ℕ) (hi : i < t.val) (hj : j < i) : |P.frozenCoef θ i j| ≤ K := by
    simp only [frozenCoef,dif_pos (hi.trans t.isLt),dif_pos (hj.trans (hi.trans t.isLt))]
    split
    · exact (hθ.1 _ _).2
    · simpa using hK.le
  have hPrefix : PrefixPL t l e (fun h => S.rowInput (S.row (P.frozenCoef θ) h t) t) :=
    ((S.prefixPL_row hS hB' hB₂ hK.le t.isLt.le (fun i hi j hj => hcoef i j hi hj)).2 t le_rfl t.isLt)
  intro v w
  let v' (i : ℕ) := if hi : i < P.T then v ⟨i,hi⟩ else 0
  let w' (i : ℕ) := if hi : i < P.T then w ⟨i,hi⟩ else 0
  have hsym (u : Fin P.T → ℝ) :
      (S.rowInput (S.row (P.frozenCoef θ) (fun i => if hi : i < P.T then u ⟨i,hi⟩ else 0) t) t) =
        P.formalInput θ t u := by
    rw [← P.symbolic_frozen_eq θ u t t.isLt.le,P.frozenInput_eq]
    simp [formalInput]
  have hv' : S.rowInput (S.row (P.frozenCoef θ) v' t) t = P.formalInput θ t v := hsym v
  have hw' : S.rowInput (S.row (P.frozenCoef θ) w' t) t = P.formalInput θ t w := hsym w
  have h := hPrefix.1 v' w'
  change |S.rowInput (S.row (P.frozenCoef θ) v' t) t -
    S.rowInput (S.row (P.frozenCoef θ) w' t) t| ≤ _ at h
  rw [hv',hw'] at h
  have sumNorm (u : Fin P.T → ℝ) :
      (∑ s : Fin t.val, |(if hs : s.val < P.T then u ⟨s,hs⟩ else 0)|) ≤ c*‖u‖ := by
    calc
      _ ≤ ∑ _ : Fin t.val, ‖u‖ := sum_le_sum fun s _ => by
        simpa only [dif_pos (s.isLt.trans t.isLt),Real.norm_eq_abs] using
          norm_le_pi_norm u ⟨s,s.isLt.trans t.isLt⟩
      _ = (t.val:ℝ)*‖u‖ := by simp
      _ ≤ _ := by
        have hT : (t.val:ℝ) ≤ P.T := by exact_mod_cast t.isLt.le
        exact mul_le_mul_of_nonneg_right (hT.trans (le_max_right _ _)) (norm_nonneg _)
  have hd : (∑ s : Fin t.val, |v' s-w' s|) ≤ c*‖v-w‖ := by
    have he (s : Fin t.val) :
        v' s - w' s = (if h : s.val < P.T then (v-w) ⟨s,h⟩ else 0) := by
      simp only [v',w',Pi.sub_apply,dif_pos (s.isLt.trans t.isLt)]
    simp_rw [he]
    exact sumNorm (v-w)
  have hs : 1+∑ s : Fin t.val, |v' s| + ∑ s : Fin t.val, |w' s| ≤ c*(1+‖v‖+‖w‖) := by
    have hv := sumNorm v
    have hw := sumNorm w
    change _ ≤ c*(1+‖v‖+‖w‖)
    nlinarith only [hv,hw,hc]
  exact h.trans ((mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hs _) hln)
    hd (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)).trans_eq (by rw [mul_pow,pow_succ]; ring))

private theorem symbolic_hat_congr (θ : P.Params) (u v : Fin P.T → ℝ) (k : ℕ)
    (hk : k ≤ P.T) (hv : ∀ i : Fin P.T, i.val < k → u i = v i) :
    P.symbolic θ u k = P.symbolic θ v k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [symbolic,symbolic,ih (Nat.le_of_succ_le hk) (fun i hi => hv i (hi.trans (Nat.lt_succ_self _)))]
    simp only [dif_pos (show k < P.T from hk),hv ⟨k,hk⟩ (Nat.lt_succ_self k)]

/-- Bounded Stein coefficients at one query, even when the triangular hat block is singular. -/
theorem stein_step (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) (K R : ℝ) (hK : 0 < K) (hR : 1 ≤ R) :
    ∃ B > (0 : ℝ), ∀ (θ : P.Params) (ratio : ℝ), θ.Bounded K → 1/R ≤ ratio → ratio ≤ R →
      ∃ γ : Fin P.T → ℝ, (∀ r, |γ r| ≤ B) ∧
        ∀ s ∈ P.opposite t,
          ratio * (∫ z, z s * P.rowH θ z t ∂Programs.stdPi P.T) =
            ∑ r ∈ P.opposite t, (if s ≤ r then θ.a r s else 0) * γ r := by
  obtain ⟨L,_,e,hPL⟩ := P.formalInput_regular p q hp K hK t
  let n := (P.T:ℝ)
  let τ := n*K*n
  have hn : 1 ≤ n := by dsimp [n]; exact_mod_cast Nat.one_le_of_lt t.isLt
  have hτ : 0 ≤ τ := by unfold τ n; positivity
  obtain ⟨B,hB,hStein⟩ := bounded_matrix_stein P.T e L τ hτ
  refine ⟨R*B,mul_pos (zero_lt_one.trans_le hR) hB,?_⟩
  intro θ ratio hθ hratio hratio'
  let A : Matrix (Fin P.T) (Fin P.T) ℝ := Matrix.of fun r s =>
    if r < t ∧ s ∈ insert r (P.same r) then θ.a r s else 0
  have hA (z : EuclideanSpace ℝ (Fin P.T)) :
      ‖Matrix.toEuclideanCLM (𝕜 := ℝ) A z‖ ≤ τ*‖z‖ := by
    have hc (r : Fin P.T) :
        |(A *ᵥ z.ofLp) r| ≤ n*K*‖z‖ := by
      rw [Matrix.mulVec_apply_eq_sum]
      refine (abs_sum_le_sum_abs _ _).trans ?_
      calc
        _ ≤ ∑ _ : Fin P.T, K*‖z‖ := by
          refine sum_le_sum fun s _ => ?_
          rw [abs_mul]
          have h : |A r s| ≤ K := by
            simp only [A,Matrix.of_apply]
            split
            · exact (hθ.1 r s).1
            · simpa using hK.le
          exact mul_le_mul h (by simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le z s)
            (abs_nonneg _) hK.le
        _ = _ := by simp [n,mul_assoc]
    rw [EuclideanSpace.norm_eq]
    simp only [Matrix.ofLp_toEuclideanCLM]
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity,?_⟩
    calc
      _ ≤ ∑ _ : Fin P.T, (n*K*‖z‖)^2 := sum_le_sum fun r _ => by
        rw [Real.norm_eq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hc r) _
      _ = n*(n*K*‖z‖)^2 := by simp [n]
      _ ≤ (τ*‖z‖)^2 := by
        have hn0 : 0 ≤ n := zero_le_one.trans hn
        have hnn : n ≤ n^2 := by nlinarith [mul_nonneg hn0 (sub_nonneg.mpr hn)]
        have hmul := mul_le_mul_of_nonneg_right hnn (sq_nonneg (n*K*‖z‖))
        calc
          _ ≤ n^2*(n*K*‖z‖)^2 := hmul
          _ = _ := by unfold τ; ring
  obtain ⟨γ,hγ,hEq⟩ := hStein _ (hPL θ hθ) A hA
  have hr0 : 0 ≤ ratio := (div_nonneg zero_le_one (zero_le_one.trans hR)).trans hratio
  refine ⟨fun r => ratio*γ r,fun r => ?_,fun s hs => ?_⟩
  · rw [abs_mul,abs_of_nonneg hr0]
    exact mul_le_mul hratio' (hγ r) (abs_nonneg _) (zero_le_one.trans hR)
  · have hatsEq (z : Fin P.T → ℝ) (i : Fin P.T) (hi : i.val < t.val) :
        (A *ᵥ z) i = P.hats θ z i := by
      rw [Matrix.mulVec_apply_eq_sum,hats]
      have hlt : i < t := hi
      calc
        _ = ∑ j ∈ insert i (P.same i), A i j * z j :=
          (sum_subset (subset_univ _) (fun j _ hj => by
            simp only [A,Matrix.of_apply,hlt,true_and,if_neg hj,zero_mul])).symm
        _ = _ := sum_congr rfl fun j hj =>
          by simp only [A,Matrix.of_apply,hlt,true_and,if_pos hj]
    have hFun (z : Fin P.T → ℝ) : P.formalInput θ t (A *ᵥ z) = P.rowH θ z t := by
      rw [formalInput,P.symbolic_hat_congr θ _ (P.hats θ z) t t.isLt.le (hatsEq z)]
      unfold rowH rowG
      congr 1
      funext j
      exact (P.symbolic_prefix θ (P.hats θ z) t.isLt.le j).symm
    simp_rw [hFun] at hEq
    rw [hEq s,mul_sum]
    have hs' := (mem_filter.mp hs).2
    have hRmem {r : Fin P.T} (hr : r < t) (hm : s ∈ insert r (P.same r)) : r ∈ P.opposite t := by
      rcases mem_insert.mp hm with rfl | hm
      · exact hs
      · obtain ⟨_,hm',ht'⟩ := (mem_filter.mp hm).2
        exact mem_filter.mpr ⟨mem_univ r,hr,hm'.trans hs'.2.1,fun he => hs'.2.2 (ht'.symm.trans he)⟩
    rw [← sum_subset (subset_univ (P.opposite t)) (fun r _ hro => by
      have he : ¬(r < t ∧ s ∈ insert r (P.same r)) := fun h => hro (hRmem h.1 h.2)
      simp only [A,Matrix.of_apply,if_neg he,zero_mul,mul_zero])]
    refine sum_congr rfl fun r hr => ?_
    obtain ⟨hrt,hm,ht⟩ := (mem_filter.mp hr).2
    have he : s ∈ insert r (P.same r) ↔ s ≤ r := by
      simp only [same,mem_insert,mem_filter,mem_univ,true_and]
      have hsᵣ : P.spec.sameClass r s := by
        exact ⟨hm.trans hs'.2.1.symm,Queries.bool_same_of_ne _ _ _ ht hs'.2.2⟩
      simp only [hsᵣ,and_true]
      constructor
      · rintro (hh | hh)
        · exact hh.le
        · exact hh.le
      · exact eq_or_lt_of_le
    simp only [A,Matrix.of_apply,hrt,true_and,he]
    ring

end TensorEngine.VardimReal.BetaStar.Program
