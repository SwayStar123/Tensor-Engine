import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Initial

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

variable {N n : ℕ}

def gate (φ : ℝ → ℝ) (S : Finset (Fin N)) (ψ : Fin N → ℝ) (e : Fin N) :=
  if e ∈ S then φ (ψ e) / ∑ j ∈ S, φ (ψ j) else 0

def gateZero (S : Finset (Fin N)) (e : Fin N) : ℝ :=
  if e ∈ S then 1 / S.card else 0

theorem gate_at_zero (φ : ℝ → ℝ) (hφ : 0 < φ 0) (S : Finset (Fin N)) (e : Fin N) :
    gate φ S 0 e = gateZero S e := by
  by_cases he : e ∈ S
  · simp only [gate, gateZero, if_pos he, Pi.zero_apply, Finset.sum_const, nsmul_eq_mul]
    have hcard : (S.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_pos.mpr ⟨e, he⟩).ne'
    field_simp [hφ.ne']
  · simp [gate, gateZero, he]

theorem moeOut_eq_sum_readout (act φ : ℝ → ℝ) (S : Finset (Fin N)) (θ : MoeW N n)
    (x : Fin 2 → ℝ) :
    moeOut act φ (1 / (n : ℝ)) S θ x =
      ∑ e ∈ S, moeGate act φ (1 / (n : ℝ)) S θ x e * readout act θ x e := by
  simp only [moeOut, moeY, readout, Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Scalar multiplying a member's backward vector. -/
def expertCoeff (act φ dl : ℝ → ℝ) (S : Finset (Fin N)) (θ : MoeW N n)
    (x : Fin 2 → ℝ) (e : Fin N) : ℝ :=
  dl (moeOut act φ (1 / (n : ℝ)) S θ x) * moeGate act φ (1 / (n : ℝ)) S θ x e

/-- Scalar multiplying a router row or the router gradient's feature vector. -/
def routerCoeff (act φ dφ dl : ℝ → ℝ) (S : Finset (Fin N)) (θ : MoeW N n)
    (x : Fin 2 → ℝ) (e : Fin N) : ℝ :=
  dl (moeOut act φ (1 / (n : ℝ)) S θ x) * moeDLogit act φ dφ (1 / (n : ℝ)) S θ x e

/-- The coefficient limits require only continuity at zero and the two init readout limits. -/
theorem coefficients_of_init {act φ dφ dl : ℝ → ℝ}
    (hφ : ContinuousAt φ 0) (hdφ : ContinuousAt dφ 0) (hdl : ContinuousAt dl 0)
    (hpos : 0 < φ 0) (S : Finset (Fin N)) (x : Fin 2 → ℝ) (e : Fin N)
    (hlogit : ∀ j, Programs.CvP (moeLaw N) (fun n θ => moeLogit act (1 / (n : ℝ)) θ x j) 0)
    (hread : ∀ j, Programs.CvP (moeLaw N) (fun _ θ => readout act θ x j) 0) :
    Programs.CvP (moeLaw N)
      (fun _ θ => expertCoeff act φ dl S θ x e - dl 0 * gateZero S e) 0 ∧
    Programs.CvP (moeLaw N) (fun _ θ => routerCoeff act φ dφ dl S θ x e) 0 := by
  let Z := Sum (Fin N) (Fin N) → ℝ
  let ψ : Z → Fin N → ℝ := fun z j => z (.inl j)
  let r : Z → Fin N → ℝ := fun z j => z (.inr j)
  let X (n : ℕ) (θ : MoeW N n) : Z := Sum.elim (moeLogit act (1 / (n : ℝ)) θ x) (readout act θ x)
  have hX (i) : Programs.CvP (moeLaw N) (fun n θ => X n θ i) 0 := by
    cases i
    · exact hlogit _
    · exact hread _
  have hp' (j : Fin N) : ContinuousAt (fun z : Z => φ (ψ z j)) 0 :=
    hφ.comp_of_eq (continuous_apply (@Sum.inl (Fin N) (Fin N) j)).continuousAt rfl
  have hd' (j : Fin N) : ContinuousAt (fun z : Z => dφ (ψ z j)) 0 :=
    hdφ.comp_of_eq (continuous_apply (@Sum.inl (Fin N) (Fin N) j)).continuousAt rfl
  have hr (j : Fin N) : Continuous (fun z : Z => r z j) := continuous_apply (@Sum.inr (Fin N) (Fin N) j)
  let den (z : Z) := ∑ j ∈ S, φ (ψ z j)
  have hden : ContinuousAt den 0 := tendsto_finsetSum _ fun j _ => (hp' j).tendsto
  have hden0 : e ∈ S → den 0 ≠ 0 := by
    intro he
    exact (Finset.sum_pos (fun j _ => hpos) ⟨e, he⟩).ne'
  let g (j : Fin N) (z : Z) := gate φ S (ψ z) j
  have hg (j : Fin N) : ContinuousAt (g j) 0 := by
    by_cases hj : j ∈ S
    · simp only [g, gate, if_pos hj]
      exact (hp' j).div hden
        ((Finset.sum_pos (fun _ _ => hpos) ⟨j, hj⟩).ne')
    · simp [g, gate, hj, continuousAt_const]
  let out (z : Z) := ∑ j ∈ S, g j z * r z j
  have ho : ContinuousAt out 0 := by
    unfold ContinuousAt
    exact tendsto_finsetSum _ fun j _ => ((hg j).mul (hr j).continuousAt).tendsto
  have hr0 (j : Fin N) : r 0 j = 0 := rfl
  have ho0 : out 0 = 0 := by
    change (∑ j ∈ S, g j 0 * r 0 j) = 0
    exact Finset.sum_eq_zero fun j _ => by rw [hr0 j, mul_zero]
  let der (z : Z) := if e ∈ S then dφ (ψ z e) / den z * (r z e - out z) else 0
  have hder : ContinuousAt der 0 := by
    by_cases he : e ∈ S
    · simp only [der, if_pos he]
      exact ((hd' e).div hden (hden0 he)).mul ((hr e).continuousAt.sub ho)
    · simp [der, he, continuousAt_const]
  have hder0 : der 0 = 0 := by
    change (if e ∈ S then dφ (ψ 0 e) / den 0 * (r 0 e - out 0) else 0) = 0
    rw [hr0 e, ho0, sub_self, mul_zero, ite_self]
  have hout (n) (θ : MoeW N n) :
      moeOut act φ (1 / (n : ℝ)) S θ x = out (X n θ) :=
    moeOut_eq_sum_readout act φ S θ x
  have hg0 : g e 0 = gateZero S e := gate_at_zero φ hpos S e
  constructor
  · have hc : ContinuousAt (fun z => dl (out z) * g e z) 0 := (hdl.comp_of_eq ho ho0).mul (hg e)
    have hs := small_continuous hX hc
    change Programs.CvP (moeLaw N)
      (fun n θ => dl (out (X n θ)) * g e (X n θ) - dl (out 0) * g e 0) 0 at hs
    rw [ho0, hg0] at hs
    simp only [expertCoeff, hout]
    exact hs
  · have hc : ContinuousAt (fun z => dl (out z) * der z) 0 := (hdl.comp_of_eq ho ho0).mul hder
    have hgoal := small_continuous hX hc
    change Programs.CvP (moeLaw N)
      (fun n θ => dl (out (X n θ)) * der (X n θ) - dl (out 0) * der 0) 0 at hgoal
    simp only [hder0, mul_zero, sub_zero] at hgoal
    convert hgoal using 1
    ext n θ
    unfold routerCoeff
    rw [hout, moeDLogit]
    rfl

theorem fixed_coefficients {act dact φ dφ dl : ℝ → ℝ} (hreg : MoeReg act dact φ dφ)
    (hdl : Continuous dl) (S : Finset (Fin N)) (x : Fin 2 → ℝ) (e : Fin N) :
    Programs.CvP (moeLaw N)
      (fun _ θ => expertCoeff act φ dl S θ x e - dl 0 * gateZero S e) 0 ∧
    Programs.CvP (moeLaw N) (fun _ θ => routerCoeff act φ dφ dl S θ x e) 0 := by
  obtain ⟨L, hL⟩ := hreg.act_lip
  obtain ⟨Lp, hp⟩ := hreg.φ_lip
  obtain ⟨Ld, hd⟩ := hreg.dφ_lip
  exact coefficients_of_init hp.continuous.continuousAt hd.continuous.continuousAt hdl.continuousAt
    (hreg.φ_pos 0) S x e (initial_logit_small hL x) (readout_small hL x)

end TensorEngine.TopKLimit.FirstStepTie
