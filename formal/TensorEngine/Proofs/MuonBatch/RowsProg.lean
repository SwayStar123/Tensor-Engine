import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.MuonBatch.Defs
import TensorEngine.Proofs.SpanBatch.RowsProg

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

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

end Prog

end TensorEngine.Programs.GenX.MuonBatch
