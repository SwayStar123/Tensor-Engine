/- The program's moments as averages of row functions of its own rows and moments (continuation of `Prog.lean`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.Prog

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Moments

variable (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

local notation "Rw" => RwN act dact dl s η γ T Ws
local notation "Mo" => MoN act dact dl s η γ T Ws

lemma h1N_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : bSN T t ≤ k) :
    h1N act dact s η γ T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t
      = h1N act dact s η γ T (Rw j) Mo t :=
  h1N_congr _ _ _ _ t htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_of_lt_of_le hi hb))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_of_lt_of_le hb' hb))

lemma x1N_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : bSN T t < k) :
    x1N act dact s η γ T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t
      = x1N act dact s η γ T (Rw j) Mo t :=
  x1N_congr _ _ _ _ htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_trans hi hb))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_of_le_of_lt hb' hb))

lemma dxN_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : bI T t < k) :
    dxN act dact s η γ T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t
      = dxN act dact s η γ T (Rw j) Mo t :=
  dxN_congr _ _ _ _ htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_of_le_of_lt hi hb))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_trans hb' hb))

lemma dAN_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : tauI T t < k) :
    dAN act dact s η γ T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t
      = dAN act dact s η γ T (Rw j) Mo t :=
  dAN_congr _ _ _ _ htT
    (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_of_le_of_lt hi ((bI_lt_tauI T t).trans hb)))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_of_le_of_lt hb' hb))

lemma h2N_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : fI T t < k) :
    h2N act dact dl η T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t = h2N act dact dl η T (Rw j) Mo t ∧
    vN act dact dl η T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t = vN act dact dl η T (Rw j) Mo t :=
  h2N_congr _ _ _ _ t htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_of_le_of_lt hi hb))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_trans hb' hb))

lemma d2N_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {t : ℕ} (htT : t ≤ T) (hb : oI T t < k) :
    d2N act dact dl η T (eg fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c))
        (eg fun c : Fin k => MoN act dact dl s η γ T Ws c) t = d2N act dact dl η T (Rw j) Mo t :=
  d2N_congr _ _ _ _ htT
    (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_of_le_of_lt hi ((fI_lt_oI T t).trans hb)))
    (fun b hb' => eg_trunc_mom act dact dl s η γ T Ws (lt_of_le_of_lt hb' hb))

/-- (P3) μ_t = ms(act(h1_t)). -/
lemma MoN_mu {t : ℕ} (htT : t ≤ T) :
    Mo (muI T t) = (∑ i, act (h1N act dact s η γ T (Rw i) Mo t) * act (h1N act dact s η γ T (Rw i) Mo t)) / n := by
  have hk : muI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [psiN_muI, h1N_trunc act dact dl s η γ T Ws hk i htT (by rw [muI_eq])]

/-- (P4) ⟨x1_r, x1_t⟩_n (r < t ≤ T). -/
lemma MoN_p {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    Mo (pI T r t) = (∑ i, x1N act dact s η γ T (Rw i) Mo r * x1N act dact s η γ T (Rw i) Mo t) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : pI T r t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hbt : bSN T t < pI T r t := bSN_lt_idx_of_pos T (by omega)
  rw [psiN_pI T act dact dl s η γ t hrT hrt, x1N_trunc act dact dl s η γ T Ws hk i hrT.le
    ((bSN_lt_bSN T hrt).trans hbt), x1N_trunc act dact dl s η γ T Ws hk i htT hbt]

/-- (P5) f_t = ⟨v_t, act(h2_t)⟩_n. -/
lemma MoN_out {t : ℕ} (htT : t ≤ T) :
    Mo (oI T t) = (∑ i, vN act dact dl η T (Rw i) Mo t * act (h2N act dact dl η T (Rw i) Mo t)) / n := by
  have hk : oI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := h2N_trunc act dact dl s η γ T Ws hk i htT (fI_lt_oI T t)
  rw [psiN_oI, h.1, h.2]

/-- (P6) ⟨δh2_r, δh2_t⟩_n (r < t ≤ T). -/
lemma MoN_q {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    Mo (qI T r t) = (∑ i, d2N act dact dl η T (Rw i) Mo r * d2N act dact dl η T (Rw i) Mo t) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : qI T r t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hor : oI T r < qI T r t := idx_lt_idx_of_lt T (by unfold bzN; omega) hrt
  rw [psiN_qI T act dact dl s η γ t hrT hrt, d2N_trunc act dact dl s η γ T Ws hk i hrT.le hor,
    d2N_trunc act dact dl s η γ T Ws hk i htT (oI_lt_qI T t)]

/-- (P7) τ_t = ⟨γ δx1_t, act(h1_t)⟩_n. -/
lemma MoN_tau {t : ℕ} (htT : t ≤ T) :
    Mo (tauI T t) = (∑ i, (γ * dxN act dact s η γ T (Rw i) Mo t) * act (h1N act dact s η γ T (Rw i) Mo t)) / n := by
  have hk : tauI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hb : bI T t < tauI T t := bI_lt_tauI T t
  rw [psiN_tauI, dxN_trunc act dact dl s η γ T Ws hk i htT hb,
    h1N_trunc act dact dl s η γ T Ws hk i htT ((bSN_le_idx T t _).trans hb.le)]

/-- (P8) υ_t = ms(γ δx1_t). -/
lemma MoN_up {t : ℕ} (htT : t ≤ T) :
    Mo (upI T t) = (∑ i, (γ * dxN act dact s η γ T (Rw i) Mo t) * (γ * dxN act dact s η γ T (Rw i) Mo t)) / n := by
  have hk : upI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [psiN_upI, dxN_trunc act dact dl s η γ T Ws hk i htT ((bI_lt_tauI T t).trans (tauI_lt_upI T t))]

/-- (P9) D_t = ms(dA_t). -/
lemma MoN_d {t : ℕ} (htT : t ≤ T) :
    Mo (dI T t) = (∑ i, dAN act dact s η γ T (Rw i) Mo t * dAN act dact s η γ T (Rw i) Mo t) / n := by
  have hk : dI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  rw [MoN_eq act dact dl s η γ T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [psiN_dI, dAN_trunc act dact dl s η γ T Ws hk i htT (tauI_lt_dI T t)]

end Moments

end TensorEngine.Programs.NormNet
