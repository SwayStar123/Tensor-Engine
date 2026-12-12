import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The first slot and the output after each completed transpose round trip. -/
def chainRow (c : C) (D p : ℕ) (f : ℝ → ℝ) (flag : Bool) (test : ℝ → ℝ) (n : C → ℕ)
    (W : WIdx (chain c D p f flag test).spec n → ℝ) (r : ℕ) (i : Fin (n c)) : ℝ :=
  execute (chain c D p f flag test).spec n W (2*r+1) (Fin.last (2*r)) i

/-- The effective slots of the chain strictly precede the single optional duplicate. -/
theorem chain_eff_eq {D t : ℕ} (hD : 1 ≤ D) (ht : t ≤ 2*((D-1)/2)) :
    (if t = D-1 ∧ D%2 = 0 then t-1 else t) = t := by
  rw [if_neg]
  omega

theorem chain_mat_eq (c : C) (D p : ℕ) (f : ℝ → ℝ) (flag : Bool) (test : ℝ → ℝ)
    (hD : 1 ≤ D) (t : ℕ) (ht : t ≤ 2*((D-1)/2)) :
    (chain c D p f flag test).spec.mat t = ⟨(t+1)/2,by
      change (t+1)/2 < D+1
      omega⟩ := by
  have hkey : (t+1)/2 < D+1 := by omega
  simp only [chain,square,chain_eff_eq hD ht,dif_pos hkey]

private def chainEff (D t : ℕ) := if t = D-1 ∧ D%2 = 0 then t-1 else t

private theorem chain_input_formula (c : C) (D p : ℕ) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (t : ℕ) (G : Fin t → ℕ → ℝ) (i : ℕ) :
    input (chain c D p f flag test).spec n G i =
      if t < D then
        if chainEff D t = 0 then 1 else if chainEff D t%2 = 1 then
          reluPow p 0 (readAt (fun j => G j i) (chainEff D t-1))
        else readAt (fun j => G j i) (chainEff D t-1)
      else 0 := by
  let S := (chain c D p f flag test).spec
  have hClass (j : Fin t) : S.outputClass j = S.inputClass t := by
    unfold Spec.outputClass Spec.inputClass
    split <;> split <;> rfl
  have he : history S (S.inputClass t) G i = fun j => G j i := by
    funext j
    exact if_pos (hClass j)
  change input S n G i = _
  rw [input,he,show S.σ t = 1 from rfl,one_mul]
  rfl

/-- One active slot of the square chain is the literal oriented matrix action on its input. -/
theorem chain_next_mulVec (c : C) (D p : ℕ) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (W : WIdx (chain c D p f flag test).spec n → ℝ) (t : ℕ)
    (G : Fin t → ℕ → ℝ) (m : Fin (chain c D p f flag test).spec.M)
    (hm : (chain c D p f flag test).spec.mat t = m)
    (v : Fin (n c) → ℝ) (hv : ∀ i : Fin (n c), input (chain c D p f flag test).spec n G i = v i)
    (i : Fin (n c)) :
    let S := (chain c D p f flag test).spec
    let B : Matrix (Fin (n c)) (Fin (n c)) ℝ := factor S n m • matrix S W m
    next S n W G i = (if S.tr t then B.transpose else B).mulVec v i := by
  let S := (chain c D p f flag test).spec
  let raw (j : Fin S.M) : Fin (n c) → Fin (n c) → ℝ := matrix S W j
  let M := raw m
  let a : ℝ := factor S n m
  let B : Matrix (Fin (n c)) (Fin (n c)) ℝ := a • M
  have hm' := congrArg raw hm
  have hf := congrArg (factor S n) hm
  have hvin : (fun j : Fin (n c) => input S n G j) = v := funext hv
  change next S n W G i = (if S.tr t then B.transpose else B).mulVec v i
  unfold next
  by_cases ht : S.tr t = true
  · simp only [if_pos ht]
    change Programs.eg (Ops.linearT (factor S n (S.mat t)) (raw (S.mat t))
      (fun j : Fin (n c) => input S n G j)) i = B.transpose.mulVec v i
    erw [hf,hm',hvin]
    calc
      _ = Ops.linearT a M v i := Programs.eg_of_lt _ i
      _ = _ := by
        rw [Ops.linearT_apply,Matrix.mulVec_apply_eq_sum,sum_mul]
        exact sum_congr rfl fun j _ => by
          change (v j*M j i)*a = (a*M j i)*v j
          ring
  · simp only [if_neg ht]
    change Programs.eg (Ops.linear (factor S n (S.mat t)) (raw (S.mat t))
      (fun j : Fin (n c) => input S n G j)) i = B.mulVec v i
    erw [hf,hm',hvin]
    calc
      _ = Ops.linear a M v i := Programs.eg_of_lt _ i
      _ = _ := by
        rw [Ops.linear_apply,Matrix.mulVec_apply_eq_sum,sum_mul]
        exact sum_congr rfl fun j _ => by
          change (M i j*v j)*a = (a*M i j)*v j
          ring

/-- A whole transpose round trip is the square action A Aᵀ on the previous gate. -/
theorem chain_roundtrip_eq (c : C) (D p : ℕ) (hD : 1 ≤ D) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (W : WIdx (chain c D p f flag test).spec n → ℝ)
    (r : ℕ) (hr : r < (D-1)/2) :
    let S := (chain c D p f flag test).spec
    let m : Fin S.M := ⟨r+1,by
      change r+1 < D+1
      omega⟩
    let A : Matrix (Fin (n c)) (Fin (n c)) ℝ := factor S n m • matrix S W m
    chainRow c D p f flag test n W (r+1) =
      (A*A.transpose).mulVec (fun i => reluPow p 0 (chainRow c D p f flag test n W r i)) := by
  let S := (chain c D p f flag test).spec
  let m : Fin S.M := ⟨r+1,by
    change r+1 < D+1
    omega⟩
  let A : Matrix (Fin (n c)) (Fin (n c)) ℝ := factor S n m • matrix S W m
  let G (i : Fin (n c)) := reluPow p 0 (chainRow c D p f flag test n W r i)
  have h₁ : 2*r+1 ≤ 2*((D-1)/2) := by omega
  have h₂ : 2*(r+1) ≤ 2*((D-1)/2) := by omega
  have hk₁ : S.mat (2*r+1) = m := by
    rw [chain_mat_eq c D p f flag test hD _ h₁]
    apply Fin.ext
    change (2*r+1+1)/2 = r+1
    omega
  have hk₂ : S.mat (2*(r+1)) = m := by
    rw [chain_mat_eq c D p f flag test hD _ h₂]
    apply Fin.ext
    change (2*(r+1)+1)/2 = r+1
    omega
  have ht₁ : 2*r+1 < D := by omega
  have ht₂ : 2*(r+1) < D := by omega
  have hp₁ : (2*r+1)%2 = 1 := by omega
  have hp₂ : (2*(r+1))%2 ≠ 1 := by omega
  have htr₁ : S.tr (2*r+1) = true := by
    simp only [S,chain,square,chain_eff_eq hD h₁,hp₁,decide_true]
  have htr₂ : S.tr (2*(r+1)) = false := by
    simp only [S,chain,square,chain_eff_eq hD h₂,hp₂,decide_false]
  have he₁ : chainEff D (2*r+1) = 2*r+1 := chain_eff_eq hD h₁
  have he₂ : chainEff D (2*(r+1)) = 2*(r+1) := chain_eff_eq hD h₂
  have hIn₁ (i : Fin (n c)) : input S n (execute S n W (2*r+1)) i = G i := by
    rw [chain_input_formula c D p f flag test,he₁]
    simp only [if_pos ht₁,if_pos hp₁,if_neg (show 2*r+1 ≠ 0 by omega),
      readAt,dif_pos (show 2*r+1-1 < 2*r+1 by omega)]
    rfl
  have hIn₂ (i : Fin (n c)) :
      input S n (execute S n W (2*(r+1))) i = A.transpose.mulVec G i := by
    rw [chain_input_formula c D p f flag test,he₂]
    simp only [if_pos ht₂,if_neg hp₂,if_neg (show 2*(r+1) ≠ 0 by omega),readAt,
      dif_pos (show 2*(r+1)-1 < 2*(r+1) by omega),execute_at]
    have h := chain_next_mulVec c D p f flag test n W (2*r+1) (execute S n W (2*r+1)) m hk₁ G hIn₁ i
    change next S n W (execute S n W (2*r+1)) i =
      (if S.tr (2*r+1) then A.transpose else A).mulVec G i at h
    simp only [htr₁,if_true] at h
    change next S n W (execute S n W (2*(r+1)-1)) i = _
    rwa [show 2*(r+1)-1 = 2*r+1 by omega]
  funext i
  change execute S n W (2*(r+1)+1) (Fin.last (2*(r+1))) i = (A*A.transpose).mulVec G i
  rw [execute,Fin.snoc_last,← Matrix.mulVec_mulVec]
  have h := chain_next_mulVec c D p f flag test n W (2*(r+1)) (execute S n W (2*(r+1)))
    m hk₂ (A.transpose.mulVec G) hIn₂ i
  change next S n W (execute S n W (2*(r+1))) i =
    (if S.tr (2*(r+1)) then A.transpose else A).mulVec (A.transpose.mulVec G) i at h
  simpa only [htr₂,Bool.false_eq_true,if_false] using h

/-- The optional even-depth slot repeats the preceding action with identical reads. -/
theorem chain_final_eq (c : C) (D p : ℕ) (hD : 1 ≤ D) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (W : WIdx (chain c D p f flag test).spec n → ℝ)
    (hn : 0 < n c) :
    execute (chain c D p f flag test).spec n W (D-1+1) (Fin.last (D-1)) 0 =
      chainRow c D p f flag test n W ((D-1)/2) ⟨0,hn⟩ := by
  let S := (chain c D p f flag test).spec
  let j := (D-1)/2
  by_cases h : D%2=0
  · have heff₁ : (if D-1 = D-1 ∧ D%2=0 then D-1-1 else D-1) = 2*j := by
      simp [h]
      omega
    have heff₂ : (if 2*j = D-1 ∧ D%2=0 then 2*j-1 else 2*j) = 2*j :=
      chain_eff_eq hD le_rfl
    have hj : 2*j < D := by
      unfold j
      omega
    have hmat : S.mat (D-1) = S.mat (2*j) := by
      have he : (if D%2=0 then D-1-1 else D-1) = 2*j := by simpa only [true_and] using heff₁
      simp only [S,chain,square,true_and,he,heff₂]
    have htr : S.tr (D-1) = S.tr (2*j) := by
      have he : (if D%2=0 then D-1-1 else D-1) = 2*j := by simpa only [true_and] using heff₁
      simp only [S,chain,square,true_and,he,heff₂]
    have hDeff₁ : chainEff D (D-1) = 2*j := heff₁
    have hDeff₂ : chainEff D (2*j) = 2*j := heff₂
    have hInput (i : ℕ) : input S n (execute S n W (D-1)) i = input S n (execute S n W (2*j)) i := by
      rw [chain_input_formula c D p f flag test,chain_input_formula c D p f flag test,hDeff₁,hDeff₂,
        if_pos hj,if_pos (show D-1<D by omega)]
      by_cases h0 : 2*j=0
      · simp [h0]
      · have hlt : 2*j-1 < 2*j := by omega
        have hlt' : 2*j-1 < D-1 := by omega
        simp only [if_neg h0,readAt,dif_pos hlt,dif_pos hlt']
        have hx : execute S n W (D-1) ⟨2*j-1,hlt'⟩ i = execute S n W (2*j) ⟨2*j-1,hlt⟩ i := by
          simp only [execute_at]
        simp_rw [hx]
    change execute S n W (D-1+1) (Fin.last (D-1)) 0 =
      execute S n W (2*j+1) (Fin.last (2*j)) 0
    simp only [execute,Fin.snoc_last]
    let i₀ : Fin (n c) := ⟨0,hn⟩
    let v (i : Fin (n c)) := input S n (execute S n W (2*j)) i
    let m := S.mat (2*j)
    let A : Matrix (Fin (n c)) (Fin (n c)) ℝ := factor S n m • matrix S W m
    have hL := chain_next_mulVec c D p f flag test n W (D-1) (execute S n W (D-1)) m hmat v
      (fun i => hInput i) i₀
    have hR := chain_next_mulVec c D p f flag test n W (2*j) (execute S n W (2*j)) m rfl v
      (fun _ => rfl) i₀
    change next S n W (execute S n W (D-1)) 0 = (if S.tr (D-1) then A.transpose else A).mulVec v i₀ at hL
    change next S n W (execute S n W (2*j)) 0 = (if S.tr (2*j) then A.transpose else A).mulVec v i₀ at hR
    rw [htr] at hL
    exact hL.trans hR.symm
  · have hslot : D-1 = 2*j := by
      unfold j
      omega
    change execute S n W (D-1+1) (Fin.last (D-1)) 0 =
      execute S n W (2*j+1) (Fin.last (2*j)) 0
    conv_lhs => rw [hslot]

end TensorEngine.VardimReal.BetaStar
