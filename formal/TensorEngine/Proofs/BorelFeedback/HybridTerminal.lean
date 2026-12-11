-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.HybridCenter
import TensorEngine.Proofs.BorelFeedback.HybridTailEstimate
import TensorEngine.Proofs.Programs.Measurable.Design

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded winAvg_self winAvg_mono abs_winAvg_le winAvg_sub)

variable {M L K k : ℕ} {P : Program M L}

private lemma resRate_union {A B : ∀ n, Set (Fin n → Row K)} (hA : resRate A) (hB : resRate B) :
    resRate (fun n => A n ∪ B n) :=
  Rate.FastRate.mono (fun n _ => measure_union_le _ _) (hA.add hB)

private lemma resRate_subset {A B : ∀ n, Set (Fin n → Row K)} (h : ∀ n, 1 ≤ n → A n ⊆ B n)
    (hB : resRate B) : resRate A :=
  Rate.FastRate.mono (fun n hn => measure_mono (h n hn)) hB

private lemma resRate_null {A : ∀ n, Set (Fin n → Row K)} (h : ∀ n, Limits.weightLaw n K (A n) = 0) :
    resRate A :=
  Rate.FastRate.mono (fun n _ => le_of_eq (h n)) Rate.FastRate.zero

private lemma avg_add_coeffs {n : ℕ} (a b c : Fin n → ℝ) (u v : ℝ) :
    avg (fun i => a i + u*b i + v*c i) = avg a + u*avg b + v*avg c := by
  simp only [avg,winAvg_self,Finset.sum_add_distrib,← Finset.mul_sum]
  ring

/-- Exact reconstruction plus vanishing empirical dead errors transfers hybrid tests. -/
lemma hybrid_transfer_at {dead : Set ℕ} {c : Coefficients L} (h : HybridHyp P K dead c) (hk : k ≤ K)
    (s : RowSupport P (.hybrid dead c) k) (hRec : s.Hybrid)
    (hReduced : (StagePolicy.hybrid dead c).ReducedRates P k)
    (t : ∀ n, (Fin n → Row k) → Row L)
    (hSc : ∀ ε > 0, resRate (k := k) fun n => {E | ε ≤ ‖t n E-(P.pop k).θ‖})
    (hRows : ∀ n E, E ∈ s.good n → ∀ i, P.resampled E i =
      P.embed dead c k (t n E) (pick (P.pos k) (P.resampled E i)) (pick (P.deadAt dead k) (P.resampled E i)))
    {F : Row k × Row L → ℝ} (hFm : Measurable F) (hf : P.deadOsc dead c F) :
    ∀ ε > 0, resRate (k := k) fun n =>
      {E | ε ≤ |avg (fun i => F (P.resampled E i,t n E)) - P.center F|} := by
  classical
  obtain ⟨r₀,C,p,N,D,hD⟩ := hf
  let A := P.surrogate dead k
  let θ := (P.pop k).θ
  let ν := P.reducedLaw k
  let J (x : (Row (Fintype.card ↑(P.pos k)) × Row (Fintype.card ↑(P.deadAt dead k))) × Row L) :=
    F (P.embed dead c k x.2 x.1.1 x.1.2,x.2)
  let g (u : Row (Fintype.card ↑(P.pos k))) := J ((u,A u),θ)
  let f (u : Row (Fintype.card ↑(P.pos k))) := (1+‖u‖)^(2*p)
  let m := p+1
  let B := 2*C*(2*(1+‖A‖))^p
  have hC : 0 ≤ C := by
    have h := hD.growth 0 0 θ (by simpa [θ] using hD.envelope.positive.le)
    simp only [norm_zero,add_zero,one_pow,mul_one] at h
    exact (abs_nonneg _).trans h
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hμg : (∫ u, g u ∂ν) = P.center F := by
    have he (u : Row (Fintype.card ↑(P.pos k))) :
        g u = F (P.frozenEmbed k u,θ) := by
      dsimp [g,J,A,θ]
      rw [hybrid_embed_center_of_coefficients h.causal hk
        (fun j hj => hybrid_exact_coeff_center h j (hj.trans_le hk))]
    have hm : Measurable (fun u : Row k => F (u, (P.pop k).θ)) :=
      hFm.comp (measurable_id.prodMk measurable_const)
    simp_rw [he]
    unfold Program.center
    rw [← reduced_frozen_pushforward h.standing k hk,
      integral_map (measurable_frozen_embed P k).aemeasurable hm.aestronglyMeasurable] <;> rfl
  have hν := (reduced_probability_moments h.standing k hk).2
  have hG := (borel_feedback_cutoff hν hD).2
    (fun _ => A) measurable_const continuousAt_const rfl
  obtain ⟨hGm,rg,hrg,Cg,pg,hGg⟩ := hG.1
  have hgm : Measurable g := hGm.comp (measurable_id.prodMk measurable_const)
  have hgp : PolyBounded g := ⟨Cg,pg,fun u => hGg u θ (by simpa [θ] using hrg.le)⟩
  have hfm : Measurable f := by dsimp [f]; fun_prop
  have hfp : PolyBounded f := ⟨1,2*p,fun u => by dsimp [f]; rw [abs_of_nonneg (by positivity),one_mul]⟩
  let Mf := (∫ u, f u ∂ν)+1
  have hMf : 0 ≤ Mf := add_nonneg (integral_nonneg (fun u => by dsimp [f]; positivity)) zero_le_one
  intro ε hε
  have h₈ : 0 < ε/8 := by positivity
  have h₂ : 0 < ε/2 := by positivity
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds hD.envelope.positive)
  have hsmall : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, (∫ u, D r u ∂ν) < ε/8 :=
    (tendsto_order.1 hD.envelope.vanishes).2 _ h₈
  obtain ⟨r, ⟨hr,hr₀⟩,hMean⟩ := ((hpos.and hle).and hsmall).exists
  obtain ⟨C₀,p₀,hDb⟩ := hD.envelope.bound
  obtain ⟨hDm,hDb'⟩ := hDb r hr hr₀
  have hDp : PolyBounded (D r) := ⟨C₀,p₀,fun u => by
    rw [abs_of_nonneg (hDb' u).1]
    exact (hDb' u).2⟩
  let η := ε/(8*(B+1)*(Mf+1))
  have hη : 0 < η := by dsimp [η]; positivity
  let C₁ := B*(1+(r^(2*m))⁻¹+(r^(2*m)*η)⁻¹)
  have hC₁ : 0 ≤ C₁ := by dsimp [C₁]; positivity
  let β := ε/(8*(C₁+1))
  have hβ : 0 < β := by dsimp [β]; positivity
  have hηM : B*η*Mf ≤ ε/8 := by
    have hP : B*Mf ≤ (B+1)*(Mf+1) := by nlinarith
    have hh := (mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).2 hP) h₈.le)
    convert hh using 1 <;> (try dsimp [η]) <;> field_simp <;> ring
  have hβC : C₁*β ≤ ε/8 := by
    have hh := mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).2
      (show C₁ ≤ C₁+1 by linarith)) h₈.le
    convert hh using 1 <;> (try dsimp [β]) <;> field_simp <;> ring
  let u (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.pos k) (P.resampled E i)
  let v (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.deadAt dead k) (P.resampled E i)
  let Z (n : ℕ) : Set (Fin n → Row k) := ⋃ i : Fin n, s.good n ∩ {E | u n E i ∈ N}
  let Bθ (n : ℕ) := {E | r ≤ ‖t n E-θ‖}
  let BD (n : ℕ) := {E | ε/8 ≤ |avg (fun i => D r (u n E i)) - ∫ w, D r w ∂ν|}
  let Bf (n : ℕ) := {E | 1 ≤ |avg (fun i => f (u n E i)) - ∫ w, f w ∂ν|}
  let Be (n : ℕ) := {E | β ≤ avg (fun i => ‖v n E i-A (u n E i)‖^(2*m))}
  let Bg (n : ℕ) := {E | ε/2 ≤ |avg (fun i => g (u n E i)) - ∫ w, g w ∂ν|}
  have hZ : resRate Z :=
    resRate_null fun n => measure_iUnion_null_iff.2 fun i => s.ac n N hD.nullMeas hD.null i
  have hgood : resRate (fun n => (s.good n)ᶜ) := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.diff_eq,Set.univ_inter] using s.high
  have hθ : resRate Bθ := by
    exact hSc r hr
  have hDr : resRate BD := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,BD,u,ν] using hReduced (D r) hDm hDp _ h₈
  have hfr : resRate Bf := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,Bf,u,ν] using hReduced f hfm hfp 1 one_pos
  have her : resRate Be := hRec.2 m (Nat.succ_pos _) β hβ
  have hgr : resRate Bg := by
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,Bg,u,ν] using hReduced g hgm hgp _ h₂
  apply resRate_subset _ (resRate_union (resRate_union (resRate_union
    (resRate_union (resRate_union (resRate_union hgood hθ) hDr) hfr) her) hgr) hZ)
  intro n _ E hE
  by_contra H
  have hgoodE : E ∈ s.good n := by
    by_contra hn
    exact H (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hn))))))
  have htE : ‖t n E-θ‖ ≤ r := le_of_lt (lt_of_not_ge fun h => H
    (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr h)))))))
  have hDE : avg (fun i => D r (u n E i)) < ε/4 := by
    have h : |avg (fun i => D r (u n E i)) - ∫ w, D r w ∂ν| < ε/8 :=
      lt_of_not_ge fun h => H (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr h)))))
    linarith [le_abs_self (avg (fun i => D r (u n E i)) - ∫ w, D r w ∂ν)]
  have hfE : avg (fun i => f (u n E i)) ≤ Mf := by
    have h : |avg (fun i => f (u n E i)) - ∫ w, f w ∂ν| < 1 :=
      lt_of_not_ge fun h => H (Or.inl (Or.inl (Or.inl (Or.inr h))))
    dsimp [Mf]
    linarith [le_abs_self (avg (fun i => f (u n E i)) - ∫ w, f w ∂ν)]
  have heE : avg (fun i => ‖v n E i-A (u n E i)‖^(2*m)) ≤ β := le_of_lt (lt_of_not_ge fun h =>
    H (Or.inl (Or.inl (Or.inr h))))
  have hgE : |avg (fun i => g (u n E i)) - P.center F| < ε/2 := by
    rw [← hμg]
    exact lt_of_not_ge fun h => H (Or.inl (Or.inr h))
  have hpoint (i : Fin n) : |F (P.resampled E i,t n E)-g (u n E i)| ≤
      D r (u n E i) + B*η*f (u n E i) + C₁*‖v n E i-A (u n E i)‖^(2*m) := by
    have huN : u n E i ∉ N := fun h => H (Or.inr (Set.mem_iUnion.2 ⟨i,hgoodE,h⟩))
    have he : P.resampled E i = P.embed dead c k (t n E) (u n E i) (v n E i) :=
      hRows n E hgoodE i
    have hh := hybrid_tail_oscillation hD hC hr hr₀ hη (u n E i) huN (v n E i) (t n E) htE
    rw [he]
    exact hh
  have hMismatch : |avg (fun i => F (P.resampled E i,t n E))-avg (fun i => g (u n E i))| < ε/2 := by
    have hle : |avg (fun i => F (P.resampled E i,t n E))-avg (fun i => g (u n E i))| ≤
        avg (fun i => D r (u n E i) + B*η*f (u n E i) + C₁*‖v n E i-A (u n E i)‖^(2*m)) := by
      unfold avg
      rw [← winAvg_sub]
      exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ => hpoint i)
    rw [avg_add_coeffs] at hle
    linarith [mul_le_mul_of_nonneg_left hfE (mul_nonneg hB hη.le),
      mul_le_mul_of_nonneg_left heE hC₁]
  have hd := (abs_sub_le _ _ _).trans_lt (add_lt_add hMismatch hgE)
  have hLarge : ε ≤ |avg (fun i => F (P.resampled E i,t n E)) - P.center F| := hE
  linarith

lemma hybrid_terminal_rate_before {dead : Set ℕ} (h : HybridHyp P K dead c) (hk : k ≤ K)
    (hs : (StagePolicy.hybrid dead c).Invariant P k)
    {F : Row k × Row L → ℝ} (hFm : Measurable F) (hf : P.deadOsc dead c F) :
    ∀ ε > 0, resRate (k := k) fun _ =>
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} := by
  obtain ⟨s,hRec⟩ := hs.1
  refine hybrid_transfer_at h hk s hRec hs.2.1 (fun _ E => P.evalScalars (P.resampled E))
    (fun ε hε => ?_) (fun n E hE => (hRec.1 n E hE).1) hFm hf
  simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter] using hs.2.2 ε hε

lemma hybrid_terminal_rate {dead : Set ℕ} (h : HybridHyp P K dead c)
    (hs : (StagePolicy.hybrid dead c).Invariant P K)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hf : P.deadOsc dead c F) :
    ∀ ε > 0, resRate (k := K) fun _ =>
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} :=
  hybrid_terminal_rate_before h le_rfl hs hFm hf

end TensorEngine.BorelFeedback
