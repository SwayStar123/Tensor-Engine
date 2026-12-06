import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.SpanBatch.RowsProg

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

section Prog

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

lemma muPhi_fIdx (t : ℕ) (m u : Fin (C.lay.fIdx t) → ℝ) :
    muPhi C μ ks nz act dact dl η lam (C.lay.fIdx t) m u
      = act (h1B C μ ks nz act dact η lam (eg u) (eg m) t) :=
  SpanBatch.phi_fIdx C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam t m u

lemma muPhi_bIdx {t : ℕ} (ht : t < C.lay.S) (m u : Fin (C.lay.bIdx t) → ℝ) :
    muPhi C μ ks nz act dact dl η lam (C.lay.bIdx t) m u
      = d2B C μ ks nz act dact dl η lam (eg u) (eg m) t :=
  SpanBatch.phi_bIdx C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam ht m u

lemma muG_col {k : ℕ} (hk : k < C.lay.tK) (i : Fin n) :
    muG C μ ks nz act dact dl η lam Ws i ⟨k, hk⟩
      = (if C.lay.tTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => muPhi C μ ks nz act dact dl η lam k (fun b : Fin k => muMo C μ ks nz act dact dl η lam Ws b)
              (fun c => muG C μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => muPhi C μ ks nz act dact dl η lam k (fun b : Fin k => muMo C μ ks nz act dact dl η lam Ws b)
              (fun c => muG C μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))) i :=
  SpanBatch.rows_col C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws hk i

lemma muG_fIdx {t : ℕ} (ht : t < C.lay.nb) (i : Fin n) :
    muRw C μ ks nz act dact dl η lam Ws i (C.lay.fIdx t)
      = (∑ j, blk Ws 0 i j * act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws j)
          (muMo C μ ks nz act dact dl η lam Ws) t)) * (1 / Real.sqrt n) :=
  SpanBatch.rows_fIdx C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws (core_causal C μ ks nz) ht i

lemma muG_bIdx {t : ℕ} (ht : t < C.lay.S) (i : Fin n) :
    muRw C μ ks nz act dact dl η lam Ws i (C.lay.bIdx t)
      = (∑ l, d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws l)
          (muMo C μ ks nz act dact dl η lam Ws) t * blk Ws 0 l i) * (1 / Real.sqrt n) :=
  SpanBatch.rows_bIdx C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws (core_causal C μ ks nz) ht i

lemma muMo_eq {b : ℕ} (hb : b < C.lay.tK) :
    muMo C μ ks nz act dact dl η lam Ws b
      = (∑ i, muPsi C μ ks nz act dact dl η lam b (fun c : Fin b => muMo C μ ks nz act dact dl η lam Ws c)
          (fun c => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hb.le c))) / n :=
  SpanBatch.moments_eq C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws hb

lemma muMo_out {t : ℕ} (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.outIdx t)
      = (∑ i, vB C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t
          * act (h2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t)) / n :=
  SpanBatch.moments_out C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws (core_causal C μ ks nz) ht

lemma muMo_p {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.pIdx r t)
      = (∑ i, act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) r)
          * act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t)) / n :=
  SpanBatch.moments_p C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws (core_causal C μ ks nz) hrt hrS ht

lemma muMo_q {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.qIdx r t)
      = (∑ i, d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) r
          * d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t) / n :=
  SpanBatch.moments_q C (fun _ => 1) (muCore C μ ks nz) act dact dl η lam Ws (core_causal C μ ks nz) hrt hrS ht

end Prog

end TensorEngine.Programs.GenX.MuonBatch
