import TensorEngine.Proofs.BorelFeedback.HybridTailEstimate
import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {C : Type} [Fintype C] [Nonempty C] {L d e l : ℕ} {D₀ : WindowFamily C L}
  {ν : Measure (Row d)} {θ : Row l} {S : Sample D₀.Index d l} {R good : ∀ z, Set (S.Ω z)}

/-- The same transfer certificate for either the fixed or uniform profile rates. -/
structure FamilyTransferReady (T : (Row d → ℝ) → Prop) (S : Sample D₀.Index d l)
    (ν : Measure (Row d)) (θ : Row l) (R good : ∀ z, Set (S.Ω z)) : Prop where
  bad : D₀.rate fun z => S.P z (R z \ good z)
  ac : ∀ z, RestrictedAC (S.P z) ν (good z) (S.row z)
  frozen : ∀ g : Row d → ℝ, Measurable g → T g → ∀ η > 0,
    D₀.rate fun z => S.P z (R z ∩ {w | η ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|})

lemma winAvg_add_window {n : ℕ} (r : ℕ) (g h : Fin n → ℝ) :
    winAvg r (fun i => g i + h i) = winAvg r g + winAvg r h := by
  simp only [winAvg,← mul_add,← sum_add_distrib]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> simp)

lemma winAvg_const_mul_window {n : ℕ} (r : ℕ) (a : ℝ) (g : Fin n → ℝ) :
    winAvg r (fun i => a*g i) = a*winAvg r g := by
  simpa only [mul_comm a] using winAvg_mul_const r g a

/-- The singular block needs only vanishing averaged residual moments on the active window. -/
def DeadWindowRates (A : Row d →L[ℝ] Row e)
    (V : ∀ z, Fin (S.size z) → S.Ω z → Row e) : Prop :=
  ∀ q : ℕ, 0 < q → ∀ ε > (0 : ℝ), D₀.rate fun z => S.P z
    (R z ∩ {w | ε ≤ avg (fun i => ‖V z i w - A (S.row z i w)‖ ^ (2*q))})

/-- Use one small radius for the envelope and the Young inequality. At fixed radius
the residual multiplier can be arbitrarily large since the residual tends to zero. -/
lemma perturbation_rate (hI : Rate.RateClosed D₀.rate) (hR : ∀ z, MeasurableSet (R z))
    (hf : ∀ g : Row d → ℝ, Measurable g → PolyBounded g → ∀ δ > 0,
      D₀.rate fun z => S.P z (R z ∩ {w | δ ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|}))
    {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D) (p : ℕ) (B : ℝ) (K : ℝ → ℝ)
    (X : ∀ z, S.Ω z → ℝ) (hx : ∀ z w, 0 ≤ X z w)
    (hX : ∀ δ > 0, D₀.rate fun z => S.P z (R z ∩ {w | δ ≤ X z w})) {ε : ℝ} (hε : 0 < ε) :
    ∃ r > 0, r ≤ r₀ ∧ D₀.rate fun z => S.P z (R z ∩ {w | ε ≤
      avg (fun i => D r (S.row z i w)) + B*r*avg (fun i => (1+‖S.row z i w‖)^p) + K r*X z w}) := by
  let μ z := (S.P z).restrict (R z)
  have frozen (g : Row d → ℝ) (hg : Measurable g) (hp : PolyBounded g) :
      Rate.CvI D₀.rate μ (fun z w => avg fun i => g (S.row z i w)) (∫ u, g u ∂ν) := by
    exact (S.cvI_restrict_iff hR).2 (hf g hg hp)
  have hX' : Rate.CvI D₀.rate μ X 0 := by
    refine (S.cvI_restrict_iff hR).2 ?_
    simpa only [sub_zero, abs_of_nonneg (hx _ _)] using hX
  let H (u : Row d) := (1+‖u‖)^p
  have hH := frozen H ((measurable_const.add measurable_id.norm).pow_const _)
    ⟨1,p,fun u => by simp [H,one_mul,abs_of_nonneg (pow_nonneg (by positivity : 0 ≤ 1+‖u‖) p)]⟩
  have hlim : Tendsto (fun r => B*r*(∫ u, H u ∂ν)) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    have hc : Continuous (fun r : ℝ => B*r*(∫ u, H u ∂ν)) := by fun_prop
    simpa using hc.continuousWithinAt (x := 0) (s := Set.Ioi 0) |>.tendsto
  obtain ⟨r,hr,hrr,hs,hm,hp⟩ := hD.small_slice hlim hε
  have hDr := frozen (D r) hm hp
  have hY := (hDr.add hI ((Rate.CvI.const hI (B*r)).mul hI hH)).add hI
    ((Rate.CvI.const hI (K r)).mul hI hX')
  let y := (∫ u, D r u ∂ν) + B*r*(∫ u, H u ∂ν) + K r*0
  have hy : y < ε := by simpa only [y,mul_zero,add_zero] using hs
  have ht := (S.cvI_restrict_iff hR).1 hY (ε-y) (sub_pos.2 hy)
  refine ⟨r,hr,hrr,hI.subset ?_ ht⟩
  exact fun _ _ hw => ⟨hw.1,(sub_le_sub_right hw.2 y).trans (le_abs_self _)⟩

/-- A common empirical H2(b) cutoff; restricted and dead branches can supply different residual bounds. -/
lemma hybrid_window_transfer_local (hD₀ : Rate.RateClosed D₀.rate)
    (hR : ∀ z, MeasurableSet (R z)) (h : FamilyTransferReady (D₀ := D₀) PolyBounded S ν θ R good)
    {A : Row d →L[ℝ] Row e} {V : ∀ z, Fin (S.size z) → S.Ω z → Row e}
    (hV : DeadWindowRates (D₀ := D₀) (S := S) (R := R) A V)
    {F : (Row d × Row e) × Row l → ℝ} (hF : H2b ν A θ F) {ε : ℝ} (hε : 0 < ε) :
    ∃ r > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w | ‖S.param z w - θ‖ ≤ r ∧ ε ≤
      |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) -
        ∫ u, F ((u,A u),θ) ∂ν|}) := by
  obtain ⟨r₀,C,p,N,D,hOsc⟩ := hF
  have hC : 0 ≤ C := by
    have h := hOsc.growth 0 0 θ (by simpa using hOsc.envelope.positive.le)
    exact (abs_nonneg _).trans (by simpa using h)
  let g (u : Row d) := F ((u,A u),θ)
  let B := 2*C*(2*(1+‖A‖))^p
  let q := p+1
  have hgm : Measurable g :=
    hOsc.measurable.comp ((measurable_id.prodMk A.continuous.measurable).prodMk measurable_const)
  have hg : PolyBounded g := by
    refine ⟨C*(1+‖A‖)^p,p,fun u => (hOsc.growth u (A u) θ
      (by simpa using hOsc.envelope.positive.le)).trans ?_⟩
    have hu : 1+‖u‖+‖A u‖ ≤ (1+‖A‖)*(1+‖u‖) := by nlinarith [A.le_opNorm u,norm_nonneg A]
    exact (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hu _) hC).trans_eq
      (by rw [mul_pow,mul_assoc])
  let X z w := avg (fun i => ‖V z i w - A (S.row z i w)‖^(2*q))
  let K (r : ℝ) := B*(1+(r^(2*q))⁻¹+(r^(2*q)*r)⁻¹)
  obtain ⟨r,hr,hrr,ht⟩ := perturbation_rate (S := S) hD₀ hR h.frozen hOsc.envelope (2*p) B K X
    (fun z w => winAvg_nonneg _ fun _ => by positivity) (hV q (Nat.succ_pos _)) (half_pos hε)
  let Z z := ⋃ i : Fin (S.size z), good z ∩ S.row z i ⁻¹' N
  have hZ : D₀.rate fun z => S.P z (Z z) :=
    hD₀.of_eq_zero fun z => measure_iUnion_null fun i => h.ac z N hOsc.nullMeas hOsc.null i
  refine ⟨r,hr,hD₀.subset ?_ (hD₀.union (hD₀.union h.bad hZ)
    (hD₀.union ht (h.frozen g hgm hg _ (half_pos hε))))⟩
  rintro z w ⟨hwR,hw,he⟩
  by_contra hn
  have hg' : w ∈ good z := not_not.1 fun h => hn (Or.inl (Or.inl ⟨hwR,h⟩))
  have hu (i) : S.row z i w ∉ N := fun h => hn (Or.inl (Or.inr (mem_iUnion.2 ⟨i,hg',h⟩)))
  have hsmall : avg (fun i => D r (S.row z i w)) +
      B*r*avg (fun i => (1+‖S.row z i w‖)^(2*p)) + K r*X z w < ε/2 :=
    lt_of_not_ge fun h => hn (Or.inr (Or.inl ⟨hwR,h⟩))
  have hfr : |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν| < ε/2 :=
    lt_of_not_ge fun h => hn (Or.inr (Or.inr ⟨hwR,h⟩))
  refine (not_lt_of_ge he) ((abs_sub_le _ (avg (fun i => g (S.row z i w))) _).trans_lt
    ((add_lt_add (lt_of_le_of_lt ?_ hsmall) hfr).trans_eq (add_halves ε)))
  unfold X avg
  rw [← winAvg_sub, ← winAvg_const_mul_window, ← winAvg_const_mul_window, ← winAvg_add_window, ← winAvg_add_window]
  exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ =>
    hybrid_tail_oscillation hOsc hC hr hrr hr _ (hu i) _ _ hw)

end TensorEngine.BorelFeedback.VarDim
