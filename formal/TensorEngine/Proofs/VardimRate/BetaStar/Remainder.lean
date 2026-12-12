import TensorEngine.Proofs.VardimRate.BetaStar.ApproxEquations
import TensorEngine.Proofs.VardimRate.BetaStar.FittedReadout
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderGram

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Uniform comparison after the remainder induction. -/
theorem remainder_compare (p q : ℕ) (hp : P.Valid p q) (R : ℝ) (K : P.Radii R) (M : ℝ) :
    ∃ A > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (B δ Y : ℝ), 0 < δ → δ ≤ 1 →
      P.Good n x p q (K.radius P.T) M δ Y →
      ∀ J : P.Fitted n x p K B δ Y (exponent P.depth p (P.outDegree p q)),
        P.ApproxEquations (VardimRate.minimumRatios n) J.θ (A * δ) ∧
        |P.average n x.1 - P.rowMean P.testClass (P.rowTest J.θ)| ≤ A * δ := by
  obtain ⟨Ag,hAg,hgram⟩ := P.remainder_gram_compare p q hp R K M
  obtain ⟨L,hL⟩ := hp.regularity
  obtain ⟨Lt,hLt,hPLt⟩ := hp.test_regularity
  obtain ⟨Am,hAm,hm⟩ := P.fitted_readout_transfer p q p hp R K M L hL.L_nonneg
  obtain ⟨At,hAt,ht⟩ := P.fitted_readout_transfer p q q hp R K M Lt hLt
  let A := 1+Ag+Am+At
  let r₁ := 2*(p+1)^(P.depth/2)
  let r₂ := (P.outDegree p q+1)*(p+1)^((P.depth-1)/2)
  let β := exponent P.depth p (P.outDegree p q)
  have hβ : 0 ≤ β := by unfold β exponent; positivity
  have he₁ : (r₁:ℝ)*β ≤ 2 := by
    have h := (min_le_right (1:ℝ) _).trans
      (min_le_left (1/((p:ℝ)+1)^(P.depth/2)) (2/(((P.outDegree p q:ℝ)+1)*((p:ℝ)+1)^((P.depth-1)/2))))
    have h' := mul_le_mul_of_nonneg_left h (Nat.cast_nonneg r₁)
    change (r₁:ℝ)*β ≤ _ at h'
    refine h'.trans_eq ?_
    unfold r₁
    push_cast
    field_simp
  have he₂ : (r₂:ℝ)*β ≤ 2 := by
    have h := (min_le_right (1:ℝ) _).trans
      (min_le_right (1/((p:ℝ)+1)^(P.depth/2)) (2/(((P.outDegree p q:ℝ)+1)*((p:ℝ)+1)^((P.depth-1)/2))))
    have h' := mul_le_mul_of_nonneg_left h (Nat.cast_nonneg r₂)
    change (r₂:ℝ)*β ≤ _ at h'
    refine h'.trans_eq ?_
    unfold r₂
    push_cast
    field_simp
  have hexp {d : ℕ} (hd : d ≤ max r₁ r₂) : (d:ℝ)*β ≤ 2 := by
    rcases le_total r₁ r₂ with h|h
    · exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hd.trans_eq (max_eq_right h)) hβ).trans he₂
    · exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hd.trans_eq (max_eq_left h)) hβ).trans he₁
  refine ⟨A,by unfold A; positivity,?_⟩
  intro n hn x B δ Y hδ hδ₁ hg J
  have htri (a b c : ℝ) : |a-c| ≤ |a-b| +|b-c| := by
    simpa only [sub_add_sub_cancel] using abs_add_le (a-b) (b-c)
  have hh (d : ℝ) (hd : d ≤ Ag+Am+At) : (1+d)*δ ≤ A*δ := by
    unfold A
    exact mul_le_mul_of_nonneg_right (by linarith only [hd]) hδ.le
  refine ⟨⟨?_,?_⟩,?_⟩
  · intro t r hr s hs
    exact (hgram n hn x B δ Y hδ hδ₁ hg J t r hr s hs).trans
      (mul_le_mul_of_nonneg_right (by unfold A; linarith [hAg,hAm,hAt]) hδ.le)
  · intro j hj
    let c := P.spec.momentClass j
    let ι : Fin j.val → Fin P.T := Fin.castLE j.isLt.le
    let a := P.momentReads j
    let v (i : Fin (n c)) := history P.spec c (execute P.spec n x.1 j.val) i
    let v' (i : Fin (n c)) (s : Fin j.val) := if P.spec.outputClass s = c then
      P.rowG J.θ (P.gaussianRow n x c i) (ι s) else 0
    let b (s : Fin j.val) := outMoment P.spec n x.1 s
    let b' := P.momPrefix J.θ j
    have hb' (s : Fin j.val) : b' s = J.θ.mu (ι s) := by
      unfold b' momPrefix
      rw [dif_pos (s.isLt.trans j.isLt)]
      exact congrArg J.θ.mu (Fin.ext rfl)
    have hb (s : Fin j.val) : |b' s| ≤ K.radius P.T := by
      rw [hb']
      exact J.bound.2 (ι s)
    have hba (s : Fin j.val) (hs : s.val ∈ a.scalar) : b s = b' s := by
      have h := (P.kept_moment_closed p q hp).2.1 j j.isLt hj s hs
      rw [hb']
      simpa only [b,ι,Fin.val_castLE] using (J.actual_mu (ι s) (ι s).isLt h).symm
    have hV (s : Fin j.val) (hs : s.val ∈ a.vec) :
        (ι s).val ∈ P.steps ∧ P.spec.outputClass (ι s) = c ∧
        (p+1)*(p+1)^(P.rank (ι s)/2) ≤ max r₁ r₂ ∧
        ((p+1:ℕ):ℝ)*(((p+1:ℕ)^(P.rank (ι s)/2):ℕ):ℝ)*β ≤ 2 := by
      obtain ⟨hstep,_,hcl⟩ := hp.moment_vec j j.isLt s hs
      have hD := P.kept_moment_degree_le p q hp j.isLt hj hs
      exact ⟨hstep,hcl,hD,by simpa only [ι,Fin.val_castLE,Nat.cast_mul] using hexp hD⟩
    have hrow := hm n hn x B δ Y hδ hδ₁ hg J c j.val j.isLt.le ι a
      (P.spec.ψ j) (hp.moment j j.isLt) (hL.moment_pl j j.isLt) b b' v v' hb hba hV
      (fun i s hs => if_pos (hV s hs).2.1)
      (fun i s hs hc => by
        have hc' : P.spec.outputClass s = c := by simpa only [ι,Fin.val_castLE] using hc
        simp only [v',if_pos hc']
        exact (P.fitted_gError_coord n x J.θ j.isLt.le s c hc i).symm)
    have hExec : outMoment P.spec n x.1 j = (∑ i, P.spec.ψ j b (v i))/n c :=
      outMoment_eq P.spec n x.1 j
    have hPred : (∑ i, P.spec.ψ j b' (v' i))/n c =
        P.rowAverage n x c (fun z => P.rowMoment J.θ z j) := rfl
    rw [hPred,← hExec,← J.actual_mu j j.isLt hj] at hrow
    have hA := (htri _ _ _).trans (add_le_add hrow (hg.2.1.moment J.θ J.bound j hj))
    refine hA.trans ((?_ : Am*δ+δ = (1+Am)*δ).le.trans (hh Am (by linarith [hAg,hAt])))
    ring
  · let c := P.testClass
    let a := P.testReads
    let v (i : Fin (n c)) := history P.spec c (execute P.spec n x.1 P.T) i
    let v' (i : Fin (n c)) (s : Fin P.T) := if P.spec.outputClass s = c then
      P.rowG J.θ (P.gaussianRow n x c i) s else 0
    let b (s : Fin P.T) := outMoment P.spec n x.1 s
    let b' := J.θ.mu
    let f (α u : Fin P.T → ℝ) := P.test (Fin.append α u)
    have hPL : Limits.PseudoLipschitz (fun v : Fin (P.T+P.T) → ℝ =>
        f (fun i => v (Fin.castAdd P.T i)) (fun j => v (Fin.natAdd P.T j))) Lt q := by
      simpa only [f,Fin.append_castAdd_natAdd] using hPLt
    have hba (s : Fin P.T) (hs : s.val ∈ a.scalar) : b s = b' s := by
      exact (J.actual_mu s s.isLt ((P.kept_moment_closed p q hp).2.2 s hs)).symm
    have hV (s : Fin P.T) (hs : s.val ∈ a.vec) :
        s.val ∈ P.steps ∧ P.spec.outputClass s = c ∧
        (q+1)*(p+1)^(P.rank s/2) ≤ max r₁ r₂ ∧
        ((q+1:ℕ):ℝ)*(((p+1:ℕ)^(P.rank s/2):ℕ):ℝ)*β ≤ 2 := by
      obtain ⟨hstep,hc⟩ := hp.test_vec s hs
      have hd := (P.test_degree_le p q hp hs).trans (le_max_right r₁ r₂)
      exact ⟨hstep,hc,hd,by simpa only [Nat.cast_mul] using hexp hd⟩
    have hrow := ht n hn x B δ Y hδ hδ₁ hg J c P.T le_rfl id a f hp.test hPL b b' v v'
      J.bound.2 hba hV (fun i s hs => if_pos (hV s hs).2.1) (fun i s hs hc => by
        change P.spec.outputClass s = c at hc
        simp only [v',if_pos hc,id]
        exact (P.fitted_gError_coord n x J.θ le_rfl s c hc i).symm)
    change |P.average n x.1-P.rowAverage n x c (P.rowTest J.θ)| ≤ At*δ at hrow
    have hA := (htri _ _ _).trans (add_le_add hrow (hg.2.1.test J.θ J.bound))
    refine hA.trans ((?_ : At*δ+δ = (1+At)*δ).le.trans (hh At (by linarith [hAg,hAm])))
    ring

/-- The deterministic conclusions of Lemma 5 (first error zero; output and Gram anchoring). -/
structure Decomposition (n : C → ℕ) (x : P.Sample n) (p : ℕ) (K : P.Radii R) (B δ Y : ℝ)
    (β : ℝ) where
  fitConstant : ℝ
  fit : P.Fitted n x p K fitConstant δ Y β
  equations : P.ApproxEquations (VardimRate.minimumRatios n) fit.θ (B * δ)
  test_error : |P.average n x.1 - P.rowMean P.testClass (P.rowTest fit.θ)| ≤ B * δ

/-- The remainder induction (2.4)–(2.10), applied pointwise on the good event. -/
theorem decompose (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
    ∃ c₀ > (0 : ℝ), c₀ ≤ 1 ∧ ∃ N : ℕ, ∀ n, Balanced n R (minDim n) → N ≤ minDim n →
    ∀ x, let Y := c₀ * (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
    P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.Decomposition n x p K B δ Y
      (exponent P.depth p (P.outDegree p q))) := by
  obtain ⟨B, _, hfit⟩ := P.fit_remainder p q hp hD R hR K M hM
  obtain ⟨A, hA, hcompare⟩ := P.remainder_compare p q hp R K M
  refine ⟨A, hA, ?_⟩
  intro δ hδ hδ1
  obtain ⟨c₀, hc₀, hc₁, N, h⟩ := hfit δ hδ hδ1
  refine ⟨c₀, hc₀, hc₁, N, ?_⟩
  intro n hn hN x
  dsimp only
  intro hg
  obtain ⟨J⟩ := h n hn hN x hg
  obtain ⟨heq, htest⟩ := hcompare n hn x _ δ _ hδ hδ1 hg J
  exact ⟨⟨B, J, heq, htest⟩⟩

end TensorEngine.VardimReal.BetaStar.Program
