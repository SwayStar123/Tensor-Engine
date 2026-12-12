-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import TensorEngine.Proofs.VardimRate.BetaStar.Reflection

import TensorEngine.Proofs.VardimRate.BetaStar.ChainProbability
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeAmplification
open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The Gaussian innovation at one observed coordinate of a real MatMul slot. -/
def spikeValue (P : Program C) (n : C → ℕ) (W : WIdx P.spec n → ℝ) (j : ℕ) : ℝ :=
  execute P.spec n W (j+1) (Fin.last j) 0

/-- Successive independent square refocusing steps preserve high coordinates. -/
theorem chain_coordinate_tail (c : C) (D p : ℕ) (hD : 1 ≤ D) :
    ∃ k > (0 : ℝ), ∃ b > (0 : ℝ), ∃ N : ℕ, ∀ (f : ℝ → ℝ) (terminal : Bool)
      (scalarTest : ℝ → ℝ) (n : C → ℕ), (∀ c, 0 < n c) → N ≤ n c → ∀ u : ℝ, 0 ≤ u →
      let P := chain c D p f terminal scalarTest
      ENNReal.ofReal (k * Real.exp (-(b * u ^ (2 / ((p : ℝ)+1)^((D-1)/2))))) ≤
        law P.spec n {W | u ≤ spikeValue P n W (D-1)} := by
  obtain ⟨B,hB,hGauss⟩ := standard_positive_tail_lower
  let j := (D-1)/2
  let gain := amplificationGain p j
  let b := gain ^ (-(2/((p:ℝ)+1)^j))
  have hb : 0 < b := Real.rpow_pos_of_pos (amplificationGain_pos p j) _
  refine ⟨B*(1/4:ℝ)^j,by positivity,b,hb,16,?_⟩
  intro f terminal test n hpos hN u hu
  let S := (chain c D p f terminal test).spec
  let X (r : ℕ) (W : WIdx S n → ℝ) :=
    chainRow c D p f terminal test n W r ⟨0,hpos c⟩
  have hseed (v : ℝ) (hv : 0 ≤ v) :
      ENNReal.ofReal (B*Real.exp (-(1*v^2))) ≤ law S n {W | v ≤ X 0 W} := by
    have hpres := chain_initial_law c D p hD f terminal test n (hpos c)
    have hI : MeasurableSet {z : ℝ | v ≤ z} := measurableSet_le measurable_const measurable_id
    have hh := (hpres.measure_preimage hI.nullMeasurableSet).symm
    change ENNReal.ofReal (B*Real.exp (-(1*v^2))) ≤ law S n ((X 0) ⁻¹' {z : ℝ | v ≤ z})
    simpa only [one_mul] using (hGauss v hv).trans_eq hh
  have hstep (r : ℕ) (hr : r < j) (v : ℝ) (hv : 0 ≤ v) :
      ENNReal.ofReal (1/4:ℝ) * law S n {W | v ≤ X r W} ≤
        law S n {W | v^(p+1)/2 ≤ X (r+1) W} := by
    rw [ENNReal.ofReal_div_of_pos (by norm_num : (0:ℝ) < 4)]
    simpa only [ENNReal.ofReal_one,ENNReal.ofReal_ofNat]
      using chain_roundtrip_tail c D p hD f terminal test n hN r hr v hv
  have h := roundtrip_tail (law S n) X p j hB zero_lt_one (by norm_num : (0:ℝ) < 1/4) hseed hstep u hu
  change _ ≤ law S n {W | u ≤ spikeValue (chain c D p f terminal test) n W (D-1)}
  simp only [spikeValue,chain_final_eq c D p hD f terminal test n _ (hpos c)]
  simpa only [b,gain,one_mul,X] using h

/-- The variance witness shares its initial refocusing prefix with the chain. -/
theorem variance_coordinate_tail (c : C) (D p : ℕ) (hD : 2 ≤ D) :
    ∃ k > (0 : ℝ), ∃ b > (0 : ℝ), ∃ N : ℕ, ∀ T : ℝ,
      ∀ terminal : Bool, ∀ n, (∀ c, 0 < n c) → N ≤ n c → ∀ u : ℝ, 0 ≤ u →
        ENNReal.ofReal (k * Real.exp (-(b * u ^ (2 / ((p : ℝ)+1)^(D/2-1))))) ≤
        law (varianceWitness c D p T terminal).spec n
          {W | u ≤ spikeValue (varianceWitness c D p T terminal) n W (2*(D/2)-2)} := by
  let j := 2*(D/2)-1
  have hj : 1 ≤ j := by unfold j; omega
  have hjD : j ≤ D := by unfold j; omega
  have hjodd : j % 2 ≠ 0 := by unfold j; omega
  obtain ⟨k,hk,b,hb,N,hc⟩ := chain_coordinate_tail c j p hj
  refine ⟨k,hk,b,hb,N,?_⟩
  intro threshold terminal n hn hN u hu
  let P := varianceWitness c D p threshold terminal
  let Z := chain c j p id false id
  let idx (a : WIdx Z.spec n) : WIdx P.spec n :=
    ⟨Fin.castLE (Nat.succ_le_succ hjD) a.1, a.2⟩
  have hi : Function.Injective idx := by
    rintro ⟨a,i⟩ ⟨b,j⟩ h
    obtain ⟨he,h'⟩ := Sigma.mk.inj h
    have hval : a.val = b.val := congrArg (fun x : Fin P.spec.M => x.val) he
    have hab : a = b := Fin.ext hval
    subst b
    exact congrArg (Sigma.mk a) (eq_of_heq h')
  let f (W : WIdx P.spec n → ℝ) (a : WIdx Z.spec n) := W (idx a)
  have hpres : MeasurePreserving f (law P.spec n) (law Z.spec n) :=
    ⟨Measurable.of_eval fun a => measurable_pi_apply (idx a),Programs.stdG_map_comp hi⟩
  have hnext (W : WIdx P.spec n → ℝ) (t : ℕ) (ht : t < j) (G : Fin t → ℕ → ℝ) :
      next P.spec n W G = next Z.spec n (f W) G := by
    have hl : t < D := ht.trans_le hjD
    have ht' : t < 2*(D/2)-1 := ht
    have hkey : (t+1)/2 < j+1 := by omega
    have hkey' : (t+1)/2 < D+1 := hkey.trans_le (Nat.succ_le_succ hjD)
    have heff : ¬(t = j-1 ∧ j%2 = 0) := fun h => hjodd h.2
    have hleft (s : Fin t) : P.spec.outputClass s = P.spec.inputClass t := by
      unfold Spec.outputClass Spec.inputClass
      split <;> split <;> rfl
    have hright (s : Fin t) : Z.spec.outputClass s = Z.spec.inputClass t := by
      unfold Spec.outputClass Spec.inputClass
      split <;> split <;> rfl
    have hphi (i : ℕ) : input P.spec n G i = input Z.spec n G i := by
      have hP : history P.spec (P.spec.inputClass t) G i = fun s => G s i :=
        funext (fun s => if_pos (hleft s))
      have hZ : history Z.spec (Z.spec.inputClass t) G i = fun s => G s i :=
        funext (fun s => if_pos (hright s))
      unfold input
      rw [hP,hZ]
      simp only [P,Z,varianceWitness,chain,square,if_pos ht,if_pos ht',if_pos hl,if_neg heff]
    have htr : P.spec.tr t = Z.spec.tr t := by
      change decide (t < j ∧ t%2 = 1) = decide ((if t = j-1 ∧ j%2 = 0 then t-1 else t)%2 = 1)
      simp only [ht,true_and,if_neg heff]
    have hmP : P.spec.mat t = ⟨(t+1)/2,hkey'⟩ := by
      simp only [P,varianceWitness,square,if_pos ht,if_pos ht',dif_pos hkey']
    have hmZ : Z.spec.mat t = ⟨(t+1)/2,hkey⟩ :=
      chain_mat_eq c j p id false id hj t (by omega)
    have hcast : Fin.castLE (Nat.succ_le_succ hjD) (Z.spec.mat t) = P.spec.mat t := by
      rw [hmP,hmZ]
      apply Fin.ext
      rfl
    let A : Fin (n c) → Fin (n c) → ℝ := matrix P.spec W (P.spec.mat t)
    let A' : Fin (n c) → Fin (n c) → ℝ := matrix Z.spec (f W) (Z.spec.mat t)
    have hA : A = A' := by
      funext a d
      apply congrArg W
      change (⟨P.spec.mat t,(a,d)⟩ : WIdx P.spec n) =
        ⟨Fin.castLE (Nat.succ_le_succ hjD) (Z.spec.mat t),(a,d)⟩
      exact congrArg (fun m : Fin P.spec.M => (⟨m,(a,d)⟩ : WIdx P.spec n)) hcast.symm
    let α : ℝ := factor P.spec n (P.spec.mat t)
    have hσ : factor Z.spec n (Z.spec.mat t) = α := rfl
    let v : Fin (n c) → ℝ := fun i => input P.spec n G i
    let v' : Fin (n c) → ℝ := fun i => input Z.spec n G i
    have hv : v = v' := funext (fun i => hphi i)
    change (if P.spec.tr t then Programs.eg (Ops.linearT α A v)
      else Programs.eg (Ops.linear α A v)) =
      (if Z.spec.tr t then Programs.eg (Ops.linearT (factor Z.spec n (Z.spec.mat t)) A' v')
      else Programs.eg (Ops.linear (factor Z.spec n (Z.spec.mat t)) A' v'))
    rw [htr,hA,hσ,hv]
  have hval (W : WIdx P.spec n → ℝ) : spikeValue P n W (j-1) = spikeValue Z n (f W) (j-1) := by
    have he := execute_eq_of_next_eq P.spec Z.spec n W (f W) (j-1+1)
      (fun i hi => hnext W i (by omega))
    exact congrFun (congrFun he (Fin.last (j-1))) 0
  have hm : Measurable (fun W : WIdx Z.spec n → ℝ => spikeValue Z n W (j-1)) := by
    exact (continuous_chain_execute c j p id false id n (j-1+1) (by omega)
      (Fin.last (j-1)) 0).measurable
  have hh := hc id false id n hn hN u hu
  change ENNReal.ofReal (k*Real.exp (-(b*u^(2/((p:ℝ)+1)^((j-1)/2))))) ≤
    law Z.spec n {W | u ≤ spikeValue Z n W (j-1)} at hh
  have he : (j-1)/2 = D/2-1 := by unfold j; omega
  have hj' : j-1 = 2*(D/2)-2 := by unfold j; omega
  rw [he] at hh
  change _ ≤ law P.spec n {W | u ≤ spikeValue P n W (2*(D/2)-2)}
  rw [← hj']
  simp only [hval]
  exact hh.trans_eq ((hpres.measure_preimage (measurableSet_le measurable_const hm).nullMeasurableSet).symm)

end TensorEngine.VardimReal.BetaStar
