/- The program's G-vars and moments in terms of the row functions (`Defs.lean`): at every width and for every matrix, the
   forward use of W at step t is W_0 x1_t/√n, the transposed use is W_0ᵀ δh2_t/√n, and the moments are the empirical
   averages of the corresponding products of row functions of the program's own rows (and, for the later row functions,
   of its own moments). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.Congr
import TensorEngine.Proofs.Programs.General.X.MlpTExec

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Eval

variable (T : ℕ) (act dact dl s : ℝ → ℝ) (η γ : ℝ)

/-- psiN at each kind of host (the nested conditions resolved). -/
lemma psiN_muI (t : ℕ) (m u : Fin (muI T t) → ℝ) :
    psiN act dact dl s η γ T (muI T t) m u = act (h1N act dact s η γ T (eg u) (eg m) t)
      * act (h1N act dact s η γ T (eg u) (eg m) t) := by
  unfold psiN
  rw [poN_muI, stN_muI, if_pos ⟨two_le_idx T t 0, rfl⟩]

lemma psiN_pI {r : ℕ} (t : ℕ) (hr : r < T) (hrt : r < t) (m u : Fin (pI T r t) → ℝ) :
    psiN act dact dl s η γ T (pI T r t) m u = x1N act dact s η γ T (eg u) (eg m) r
      * x1N act dact s η γ T (eg u) (eg m) t := by
  unfold psiN
  rw [poN_pI T t hr, stN_pI T t hr, if_neg (fun h => by omega),
    if_pos ⟨two_le_idx T t _, by omega, by omega, by omega⟩, show 1 + r - 1 = r by omega]

lemma psiN_oI (t : ℕ) (m u : Fin (oI T t) → ℝ) :
    psiN act dact dl s η γ T (oI T t) m u = vN act dact dl η T (eg u) (eg m) t
      * act (h2N act dact dl η T (eg u) (eg m) t) := by
  unfold psiN
  rw [poN_oI, stN_oI, if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_pos ⟨two_le_idx T t _, rfl⟩]

lemma psiN_qI {r : ℕ} (t : ℕ) (hr : r < T) (hrt : r < t) (m u : Fin (qI T r t) → ℝ) :
    psiN act dact dl s η γ T (qI T r t) m u = d2N act dact dl η T (eg u) (eg m) r
      * d2N act dact dl η T (eg u) (eg m) t := by
  unfold psiN
  rw [poN_qI T t hr, stN_qI T t hr, if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_neg (fun h => by omega), if_pos ⟨two_le_idx T t _, by omega, by omega, by omega⟩,
    show T + 3 + r - (T + 3) = r by omega]

lemma psiN_tauI (t : ℕ) (m u : Fin (tauI T t) → ℝ) :
    psiN act dact dl s η γ T (tauI T t) m u
      = (γ * dxN act dact s η γ T (eg u) (eg m) t) * act (h1N act dact s η γ T (eg u) (eg m) t) := by
  unfold psiN
  rw [poN_tauI, stN_tauI, if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_neg (fun h => by omega), if_neg (fun h => by omega), if_pos ⟨two_le_idx T t _, rfl⟩]

lemma psiN_upI (t : ℕ) (m u : Fin (upI T t) → ℝ) :
    psiN act dact dl s η γ T (upI T t) m u
      = (γ * dxN act dact s η γ T (eg u) (eg m) t) * (γ * dxN act dact s η γ T (eg u) (eg m) t) := by
  unfold psiN
  rw [poN_upI, stN_upI, if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_neg (fun h => by omega), if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_pos ⟨two_le_idx T t _, rfl⟩]

lemma psiN_dI (t : ℕ) (m u : Fin (dI T t) → ℝ) :
    psiN act dact dl s η γ T (dI T t) m u
      = dAN act dact s η γ T (eg u) (eg m) t * dAN act dact s η γ T (eg u) (eg m) t := by
  unfold psiN
  rw [poN_dI, stN_dI, if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_neg (fun h => by omega), if_neg (fun h => by omega), if_neg (fun h => by omega),
    if_neg (fun h => by omega), if_pos ⟨two_le_idx T t _, rfl⟩]

end Eval

section Prog

variable (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

/-- The input of instruction k of the program, read from the full array. -/
lemma GN_col {k : ℕ} (hk : k < kN T) (i : Fin n) :
    GN act dact dl s η γ T Ws i ⟨k, hk⟩
      = (if trN T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (matN T k))
            (fun j => phiN act dact dl s η γ T k (fun b : Fin k => MoN act dact dl s η γ T Ws b)
              (fun c => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (matN T k))
            (fun j => phiN act dact dl s η γ T k (fun b : Fin k => MoN act dact dl s η γ T Ws b)
              (fun c => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c)))) i := by
  unfold GN
  rw [GenX.gvarsT_col (matN T) (trN T) _ Ws hk i]
  have hx : GenX.xin (GenX.xM (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T))
      (GenX.gvarsT (matN T) (trN T) (GenX.xM (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)) n k Ws) k
      = fun j => phiN act dact dl s η γ T k (fun b : Fin k => MoN act dact dl s η γ T Ws b)
          (fun c => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [GenX.xin_xM_gvarsT (matN T) (trN T) Ws _ _ _ hk.le j, one_mul]
  rw [hx]

lemma MoN_eq {b : ℕ} (hb : b < kN T) :
    MoN act dact dl s η γ T Ws b = (∑ i, psiN act dact dl s η γ T b (fun c : Fin b => MoN act dact dl s η γ T Ws c)
      (fun c => GN act dact dl s η γ T Ws i (Fin.castLE hb.le c))) / n := by
  show GenX.momF _ _ b = _
  rw [GenX.momF_eq, dif_pos hb.le]

/-- The truncated rows read back the full row below the truncation. -/
lemma eg_trunc {k : ℕ} (hk : k < kN T) (j : Fin n) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => GN act dact dl s η γ T Ws j (Fin.castLE hk.le c)) i = RwN act dact dl s η γ T Ws j i := by
  have hk' : k ≤ kN T := hk.le
  simp only [RwN]
  exact eg_castLE hk' _ hi

lemma eg_trunc_mom {k : ℕ} {b : ℕ} (hb : b < k) :
    eg (fun c : Fin k => MoN act dact dl s η γ T Ws c) b = MoN act dact dl s η γ T Ws b := eg_mom _ hb

/-- (P1) The forward use at step t ≤ T: g^(fI t) = W_0 x1_t/√n. -/
lemma GN_fI {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    RwN act dact dl s η γ T Ws i (fI T t)
      = (∑ j, blk Ws 0 i j * x1N act dact s η γ T (RwN act dact dl s η γ T Ws j) (MoN act dact dl s η γ T Ws) t)
        * (1 / Real.sqrt n) := by
  have hk : fI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  simp only [RwN, eg, dif_pos hk]
  rw [GN_col act dact dl s η γ T Ws hk i, trN_fI, matN_fI]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [phiN_fI]
  congr 1
  have hbs : bSN T t < fI T t := bSN_lt_idx_of_pos T (by omega)
  exact x1N_congr _ _ _ _ htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk j (lt_trans hi hbs))
    (fun b hb => eg_trunc_mom act dact dl s η γ T Ws (lt_of_le_of_lt hb hbs))

/-- (P2) The transposed use at step t ≤ T: g^(bI t) = W_0ᵀ δh2_t/√n. -/
lemma GN_bI {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    RwN act dact dl s η γ T Ws i (bI T t)
      = (∑ l, d2N act dact dl η T (RwN act dact dl s η γ T Ws l) (MoN act dact dl s η γ T Ws) t * blk Ws 0 l i)
        * (1 / Real.sqrt n) := by
  have hk : bI T t < kN T := idx_lt_kN T (by unfold bzN; omega) htT
  simp only [RwN, eg, dif_pos hk]
  rw [GN_col act dact dl s η γ T Ws hk i, trN_bI, matN_bI]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [phiN_bI]
  congr 1
  exact d2N_congr _ _ _ _ htT (fun i hi => eg_trunc act dact dl s η γ T Ws hk l (lt_of_le_of_lt hi (fI_lt_bI T t)))
    (fun b hb => eg_trunc_mom act dact dl s η γ T Ws (lt_of_le_of_lt hb (oI_lt_bI T t)))

end Prog

end TensorEngine.Programs.NormNet
