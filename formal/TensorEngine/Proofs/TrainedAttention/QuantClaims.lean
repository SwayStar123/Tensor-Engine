/- The part of `Proofs/TrainedAttention/Quant.lean` with the results that use proven claims. -/
import TensorEngine.Proofs.TrainedAttention.LocalClaims
import TensorEngine.Proofs.TrainedAttention.Quant

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

section Defs

variable (A : Finset String) (r : String → ℝ) (p : Par) (V H D : ℝ → ℕ)

end Defs

/-! ### the realisation's prefix, bounded -/

end TensorEngine.Rules.TrainedAttn

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

section Chain

variable (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)

/-- **The prefix of a realisation satisfying `Cond`, bounded by the prefix quantities** (at every position). -/
theorem prefix_chain (N : ℝ) (hNW : 0 < NW A r N) (I : Inst (V N) (H N) (D N) (T N)) (hC : Cond p N I) :
    (∀ s, meanSquare (H N * D N) (I.h s) ≤ (q1 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dh c s) ≤ chq (q1 p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) (I.xh s) ≤ (q2 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dxh c s) ≤ chq (q2 p V H D) c N) ∧
    (meanSquare (H N * D N) I.q ≤ (q3 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dq c) ≤ chq (q3 A r p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) (I.k s) ≤ (q4 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dk c s) ≤ chq (q4 A r p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) (I.v s) ≤ (q5 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dv c s) ≤ chq (q5 A r p V H D) c N) := by
  obtain ⟨hV, hH, hD⟩ := hC.pos
  have hn : 0 < H N * D N := Nat.mul_pos hH hD
  obtain ⟨mke, mkq, mkk, mkv, -, -, -⟩ := hC.mult
  -- embed
  have hemb : ∀ s, meanSquare (H N * D N) (I.h s) ≤ (q1 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dh c s) ≤ chq (q1 p V H D) c N := fun s =>
    linQ_chain hn hV I.ke (p.sE N) (p.aE N) (p.gE N) I.We I.Ge I.dWe hC.opE hC.eE.1 hC.eE.2 (I.x s) noIn
      p.ke p.sE p.aE p.gE (rho (PE V H D) (fun _ => 1)) (PE V H D) (fun _ => 1) V (q0 V) N mke rfl rfl rfl rfl
      (by rw [Inst.x, ms_onehot]; rfl)
      (all_ch (f := fun c => meanSquare (V N) (noIn c)) (le_of_eq (ms_zero' _))
        (le_of_eq (ms_zero' _)) (le_of_eq (ms_zero' _)) (le_of_eq (ms_zero' _)))
      rfl (one_le_rho _ _ _) (by simpa using P_le_rho (PE V H D) (fun _ => 1) N one_pos)
  -- ln
  have hln : ∀ s, meanSquare (H N * D N) (I.xh s) ≤ (q2 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) (I.dxh c s) ≤ chq (q2 p V H D) c N := fun s => by
    obtain ⟨h1, h2⟩ := norm_local I.eps hC.eps.1 I.Γ I.dΓ (I.h s) (fun c => I.dh c s) (p.γ N) (p.aG N) (p.xl N)
      hC.gain.1 hC.gain.2.1 hC.xpos.1 (hC.low.1 s) (hC.postDivisor.1 s)
      (fun c => chq (q1 p V H D) c N) (fun c => (hemb s).2 c)
    refine ⟨h1, all_ch (f := fun c => meanSquare (H N * D N) (I.dxh c s)) ?_ ?_ ?_ ?_⟩
    · have := h2 0; simpa [Inst.dxh, q2, relQ, chq0] using this
    · have := h2 1; simpa [Inst.dxh, q2, relQ, chq1] using this
    · have := h2 2; simpa [Inst.dxh, q2, relQ, chq2] using this
    · have := h2 3; simpa [Inst.dxh, q2, relQ, chq3] using this
  have hPS : PS H D N = 64 * (((H N * D N : ℕ) : ℝ) + ((H N * D N : ℕ) : ℝ) ^ 2 / ((H N * D N : ℕ) : ℝ)) := rfl
  have hρS : PS H D N ≤ rho (PS H D) (NW A r) N * NW A r N := P_le_rho _ _ N hNW
  refine ⟨hemb, hln, ?_, fun s => ?_, fun s => ?_⟩
  · exact linQ_chain hn hn I.kq (p.sQ N) (p.aQ N) (p.gQ N) I.Wq I.Gq I.dWq hC.opQ hC.eQ.1 hC.eQ.2 (I.xh I.qr)
      (fun c => I.dxh c I.qr) p.kq p.sQ p.aQ p.gQ (rho (PS H D) (NW A r)) (PS H D) (NW A r) (nd H D)
      (q2 p V H D) N mkq rfl rfl rfl rfl (hln I.qr).1 (hln I.qr).2 hPS (one_le_rho _ _ _) hρS
  · exact linQ_chain hn hn I.kk (p.sK N) (p.aK N) (p.gK N) I.Wk I.Gk I.dWk hC.opK hC.eK.1 hC.eK.2 (I.xh s)
      (fun c => I.dxh c s) p.kk p.sK p.aK p.gK (rho (PS H D) (NW A r)) (PS H D) (NW A r) (nd H D)
      (q2 p V H D) N mkk rfl rfl rfl rfl (hln s).1 (hln s).2 hPS (one_le_rho _ _ _) hρS
  · exact linQ_chain hn hn I.kv (p.sV N) (p.aV N) (p.gV N) I.Wv I.Gv I.dWv hC.opV hC.eV.1 hC.eV.2 (I.xh s)
      (fun c => I.dxh c s) p.kv p.sV p.aV p.gV (rho (PS H D) (NW A r)) (PS H D) (NW A r) (nd H D)
      (q2 p V H D) N mkv rfl rfl rfl rfl (hln s).1 (hln s).2 hPS (one_le_rho _ _ _) hρS

end Chain

end TensorEngine.Rules.TrainedAttn
