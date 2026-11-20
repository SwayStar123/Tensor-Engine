/- P137's additive HDEPTH (κ = 0) for the gain-free pre-norm relu MLP at alpha = 1/2, from the init maps' dyadic
   Hölder bound (P137 (7), `InitHolder`) with a constant K of bounded moments. The trained stream y_l = x_l + s_l is a
   path of the init maps F_l(y) = y + k b_l(y) forced by e_l = k (db_S + db_L + db_PG + k_B W0_B dh_PG) (`es_eq`), and the
   base-point stream x_l an unforced path. On the gains every forcing is O(1/L) without the stream's change, because the
   RMS norm's outputs have mean square at most 1 (`ms_es_le`). The channel identity P137 (8) (`kres_sum_db_two`) writes
   the scaled prop prefix sum k Σ_(l<j) db_l,P through both paths, so the dyadic sewing estimate (`Sewing.sewing`) bounds
   it pointwise on the event by C (1 + K)^6 (`prefix_pt`), and HDEPTH's slack is C E[(1 + K)^12] (`hdepth_of_flow`). -/
import TensorEngine.Proofs.TrainedDeep.Sewing
import TensorEngine.Proofs.TrainedDeep.Sym
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

/-- The root mean square √(ms v) as a seminorm. -/
noncomputable def rmsSN (n : ℕ) : AddGroupSeminorm (Fin n → ℝ) where
  toFun v := Real.sqrt (ms n v)
  map_zero' := by sorry
  add_le' := by sorry
  neg' := by sorry

theorem rmsSN_apply (n : ℕ) (v : Fin n → ℝ) : rmsSN n v = Real.sqrt (ms n v) := rfl

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's init map F_l(y) = y + k b_l(y) (every matrix at its init value). -/
noncomputable def Fi (N : ℝ) (ω : Ω N) (l : ℕ) (y : Fin (n N) → ℝ) : Fin (n N) → ℝ :=
  fun i => y i + M.kres N * M.bb l N ω y i

/-- The init maps padded by the identity after the L blocks. -/
noncomputable def Fpad (L : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : (Fin (n N) → ℝ) → Fin (n N) → ℝ :=
  if l < L then M.Fi N ω l else fun y => y

/-- The trained stream y_l = x_l + s_l. -/
noncomputable def ys (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := fun i => M.xs N ω l i + M.ss N ω l i

/-- Block l's forcing e_l = y_(l+1) - F_l(y_l). -/
noncomputable def es (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  fun i => M.ys N ω (l + 1) i - M.Fi N ω l (M.ys N ω l) i

/-- Block l's grown hidden change read by the second init matrix, k_B W0_B,l dh_l,PG. -/
noncomputable def bhG (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := linAt (M.Wb l) N ω (M.dh N ω l 3)

/-- The channel identity: b_l(y_l) - b_l(x_l) = db_l,P - k_B W0_B,l dh_l,PG. -/
theorem bb_ys_sub (N : ℝ) (ω : Ω N) (l : ℕ) :
    (fun i => M.bb l N ω (M.ys N ω l) i - M.b N ω l i) = fun i => M.db N ω l 2 i - M.bhG N ω l i := by
  sorry

/-- **P137 (8)**: k Σ_(l<j) db_l,P = (y_j - y_0) - (x_j - x_0) - Σ_(l<j) e_l + k Σ_(l<j) k_B W0_B,l dh_l,PG. -/
theorem kres_sum_db_two (N : ℝ) (ω : Ω N) (j : ℕ) :
    (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i) = fun i =>
      (M.ys N ω j i - M.ys N ω 0 i) - (M.xs N ω j i - M.xs N ω 0 i) - ∑ l ∈ range j, M.es N ω l i
        + M.kres N * ∑ l ∈ range j, M.bhG N ω l i := by
  sorry

/-- The forcing through the channels: e_l = k (db_l,S + db_l,L + db_l,PG + k_B W0_B,l dh_l,PG). -/
theorem es_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.es N ω l = fun i => M.kres N * (M.db N ω l 0 i + M.db N ω l 1 i + M.db N ω l 3 i + M.bhG N ω l i) := by
  sorry

/-- The forcing's gain constant. -/
noncomputable def esU (gA sA tA gB sB tB : ℝ) : ℝ :=
  4 * (blkU0 gA sA tA gB sB tB + blkU1 gA sA tA gB sB tB + 36 * tB * (gA + tA) + 12 * gB * tA)

/-- **The forcings on the gains, without the stream's change** (the RMS norm's outputs have mean square ≤ 1). -/
theorem ms_es_le (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) :
    ms (n N) (M.bhG N ω l) ≤ 12 * gB * tA ∧ ms (n N) (M.es N ω l) ≤ M.kres N ^ 2 * esU gA sA tA gB sB tB := by
  sorry

/-- P137 (7) for the network's init maps at one draw: the padded maps on the grid of 2^⌈log₂ L⌉ steps, constant K. -/
def InitHolder (Lb : ℝ → ℕ) (N : ℝ) (ω : Ω N) (K : ℝ) : Prop :=
  Sewing.DyadicHolder (rmsSN (n N)) (M.Fpad (Lb N) N ω) (Nat.clog 2 (Lb N)) K

/-- **The scaled prop prefix sums, pointwise**: on the gains (all their products below at most c ≥ 1), a bounded
    input and (7) with constant K, ms(k Σ_(l<j) db_l,P) ≤ 9 sewC² (1 + 6c)^12 (1 + K)^12 for every j ≤ L. -/
theorem prefix_pt (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {L : ℕ} (hL : 0 < L) {gE sE tE gA sA tA gB sB tB Cx c : ℝ}
    (hge : Gains (M.We.kf N) (M.We.W0' N ω) (M.We.G N ω) (M.We.ΔW N ω) gE sE tE)
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hx : ms (d0 N) (M.X0 N ω) ≤ Cx) (hCx : 0 ≤ Cx)
    (hc : 1 ≤ c) (hcE : gE * Cx ≤ c) (hcS : 9 * (sE * Cx) ≤ c) (hck : M.kres N ^ 2 * L ≤ c)
    (hcU : L * esU gA sA tA gB sB tB ≤ c) (hcG : L * (12 * gB * tA) ≤ c) {K : ℝ} (hK : 0 ≤ K)
    (hF : Sewing.DyadicHolder (rmsSN (n N)) (M.Fpad L N ω) (Nat.clog 2 L) K) :
    ∀ j ≤ L, ms (n N) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i)
      ≤ 9 * Sewing.sewC ^ 2 * (1 + 6 * c) ^ 12 * (1 + K) ^ 12 := by
  sorry

end PNNet

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- **HDEPTH from the init maps' Hölder bound** (P137 (1), κ = 0): for ANY training history whose layers have the
    alpha = 1/2 gains on the event (`Gs`, k² L = O(1), L (sA + tA + sB + tB) = O(1)), a bounded input and a constant K of
    (7) on the event with E[(1 + K)^12] = O(1), the scaled prop prefix sums have k² E[1_E ms(Σ_(l<j) db_l,P)] ≤ R(N) =
    O(1). K constrains the init maps only; the history may depend on every init matrix. -/
theorem hdepth_of_flow {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO)
    (heps : 0 < M.eps) (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx) (huS0 : uS ≤ 0)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0)
    (K : ∀ N, Ω N → ℝ) (hK0 : ∀ N ω, 0 ≤ K N ω) (hKF : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, M.InitHolder Lb N ω (K N ω))
    (hKi : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => (1 + K N ω) ^ 12))
    (hKm : UB (fun N => ∫ ω, (1 + K N ω) ^ 12) 0) : PNHDepth M Lb E := by
  sorry

variable {A : Finset String} {r : String → ℝ}

/-- **alpha = 1/2, the trained stack with HDEPTH derived**: `prenorm_trained_half` with HDEPTH replaced by the init
    maps' Hölder bound (7) with a constant K of bounded twelfth moment (`hdepth_of_flow`), for ANY Adam history. -/
theorem prenorm_trained_half_flow (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (hmeas : PNMeas M)
    (horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
    (hEm : ∀ N, MeasurableSet (E N))
    (K : ∀ N, Ω N → ℝ) (hK0 : ∀ N ω, 0 ≤ K N ω) (hKF : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, M.InitHolder Lb N ω (K N ω))
    (hKi : ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => (1 + K N ω) ^ 12))
    (hKm : UB (fun N => ∫ ω, (1 + K N ω) ^ 12) 0) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_trained_half_of hr H fun _ _ _ _ _ _ _ _ _ _ _ _ _ G huS0 hk hLU =>
    ⟨⟨hmeas, horth, hdepth_of_flow G H.heps H.hX huS0 hk hLU K hK0 hKF hKi hKm⟩, hEm⟩

end TensorEngine.Rules.TrainedDeep
