/- Proof of `moe_topk_sgd_two_scale_identity` (`tensor_engine/claims/topk_limit.py`): the transfer from a Gaussian
   fluctuation field to the executed history, applied to B6's field. -/
import TensorEngine.Proofs.TopKLimit.RouteLexHistoryTransfer
import TensorEngine.Proofs.TopKLimit.NoReachableSplitIff
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine
open TopKLimit

variable {T B N n : ℕ}

/-- Strictly increasing scores leave the sort comparator (including ties) unchanged. -/
private theorem routeSel_strictMono (φ : ℝ → ℝ) (hφ : StrictMono φ) (s : Fin N → ℝ) (k : ℕ) :
    Ops.routeSel (fun e => φ (s e)) k none = Ops.routeSel s k none := by
  simp only [Ops.routeSel, Ops.routeIndices, add_zero, hφ.lt_iff_lt]

/-- A frozen run needs only the already executed decisions to recover the current weights. -/
private theorem frozen_eq_run
    (act dact φ dφ : ℝ → ℝ) (k : ℕ) (c η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (θ : MoeW N n) (A : Hist (T + 1) B N) (m : ℕ) (hm : m ≤ T + 1)
    (hA : ∀ (t : Fin (T + 1)), (t : ℕ) < m → ∀ b,
      A t b = moeSgdHist act dact φ dφ k c η dl xs (fun _ => none) θ t b) :
    moeSgdFrozen act dact φ dφ c η dl xs A θ m =
      moeSgdRun act dact φ dφ k c η dl xs (fun _ => none) θ m := by
  induction m with
  | zero => rfl
  | succ m ih =>
      have hm' : m < T + 1 := hm
      rw [moeSgdFrozen, moeSgdRun, ih hm'.le (fun t ht => hA t (Nat.lt_succ_of_lt ht))]
      simp only [dite_eq_left hm']
      congr 1
      funext b
      exact hA ⟨m, hm'⟩ (Nat.lt_succ_self m) b

/-- The causal history computed from frozen logits is the executed SGD history. -/
private theorem histRec_frozenLogit
    (act dact φ dφ : ℝ → ℝ) (hφ : StrictMono φ) (k : ℕ)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (θ : MoeW N n) :
    histRec (fun (A : Hist (T + 1) B N) t b =>
        Ops.routeSel (fun e => frozenLogit act dact φ dφ η dl xs θ (A, t, b, e)) k none) =
      moeSgdHist act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ := by
  let D (A : Hist (T + 1) B N) t b :=
    Ops.routeSel (fun e => frozenLogit act dact φ dφ η dl xs θ (A, t, b, e)) k none
  let H : Hist (T + 1) B N := moeSgdHist act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ
  have aux (m : ℕ) : ∀ (t : Fin (T + 1)), (t : ℕ) < m → ∀ b, histUpTo D m t b = H t b := by
    induction m with
    | zero =>
        intro t ht
        exact (Nat.not_lt_zero _ ht).elim
    | succ m ih =>
        intro t ht b
        by_cases hlt : (t : ℕ) < m
        · simpa only [histUpTo, ite_eq_left hlt] using ih t hlt b
        · have he : (t : ℕ) = m := by omega
          simp only [histUpTo, ite_eq_right hlt, ite_eq_left he]
          have hr := frozen_eq_run act dact φ dφ k (1 / (n : ℝ)) η dl xs θ
            (histUpTo D m) (t : ℕ) t.isLt.le (fun s hs => ih s (he ▸ hs))
          change Ops.routeSel (fun e => frozenLogit act dact φ dφ η dl xs θ
            (histUpTo D m, t, b, e)) k none = H t b
          simp only [frozenLogit, hr, H, moeSgdHist, moeSel, routeSel_strictMono φ hφ]
  funext t b
  exact aux (T + 1) t t.isLt b

/-- The executed SGD history converges in law to the lexicographic history of any Gaussian fluctuation field of the
    frozen logits whose L² classes are never split on a reachable prefix. -/
theorem moe_topk_sgd_two_scale_of_clt (act dact φ dφ : ℝ → ℝ) (hφ : StrictMono φ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)
    (hCLT : MoeGaussianCLT act dact φ dφ η dl xs a R) (hsplit : NoReachableSplit k a R) (H : Hist (T + 1) B N) :
    Tendsto (fun n => moeLaw N n
      {θ | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun _ => none) θ = H})
      atTop (𝓝 (gaussLaw R {x | lexHist k a x = H})) := by
  -- Only the eventual positive widths need to recover the original logits.
  let δ (n : ℕ) : ℝ := if n = 0 then 1 else (Real.sqrt n)⁻¹
  have sqrt_pos_of_ne_zero (n : ℕ) (hn : n ≠ 0) : 0 < Real.sqrt (n : ℝ) :=
    Real.sqrt_pos.2 (by exact_mod_cast Nat.pos_of_ne_zero hn)
  have hδ (n : ℕ) : 0 < δ n := by
    by_cases hn : n = 0
    · simp [δ, hn]
    · simpa [δ, hn] using (inv_pos.mpr (sqrt_pos_of_ne_zero n hn))
  have hevent : ∀ᶠ n : ℕ in atTop, n ≠ 0 :=
    (eventually_ge_atTop 1).mono fun n hn => by omega
  have hδ0 : Tendsto δ atTop (𝓝 0) := by
    refine (tendsto_inv_atTop_zero.comp
      (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)).congr' ?_
    filter_upwards [hevent] with n hn
    simp [δ, hn, Function.comp_def]
  have (n : ℕ) : IsProbabilityMeasure (moeLaw N n) := by
    unfold moeLaw
    infer_instance
  have : IsProbabilityMeasure (gaussLaw R) := by
    unfold gaussLaw
    infer_instance
  have hs := (no_reachable_split_iff_identity_holds k hk a R).mp hsplit
  -- Only the history part of the transfer is needed, so take a constant readout.
  have hL (A : Hist (T + 1) B N) :
      InProbTo (moeLaw N) (fun n (_ : MoeW N n) => 0) 0 := by
    intro ε hε
    simp [not_le_of_gt hε]
  have h := (route_lex_history_transfer_identity_holds k hk (moeLaw N) a δ hδ hδ0
    (fluctField act dact φ dφ η dl xs a) (gaussLaw R) hCLT hs
    (fun _ _ _ => 0) (fun _ _ => aemeasurable_const) (fun _ => 0) hL).1 H
  refine h.congr' ?_
  filter_upwards [hevent] with n hn
  have hroot := ne_of_gt (sqrt_pos_of_ne_zero n hn)
  have hkey (θ : MoeW N n) (A : Hist (T + 1) B N) (t : Fin (T + 1)) (b : Fin B) (e : Fin N) :
      a A t b e + δ n * fluctField act dact φ dφ η dl xs a n θ (A, t, b, e) =
        frozenLogit act dact φ dφ η dl xs θ (A, t, b, e) := by
    simp [δ, hn, fluctField, hroot]
  congr 1
  ext θ
  simp only [Set.mem_ofPred_eq, hkey, histRec_frozenLogit act dact φ dφ hφ]

/-- B5: B6's Gaussian field, then the transfer above. -/
theorem moe_topk_sgd_two_scale_identity_holds : moe_topk_sgd_two_scale_identity := by
  intro T B N act dact ddact φ dφ ddφ hsm k hk η dl ddl hdl xs
  obtain ⟨a, R, hCLT, -⟩ :=
    moe_frozen_gaussian_clt_identity_holds (T := T) (N := N) act dact ddact φ dφ ddφ hsm η dl ddl hdl xs
  exact ⟨a, R, hCLT, fun hsplit H => moe_topk_sgd_two_scale_of_clt act dact φ dφ hsm.φ_mono k hk η dl xs a R hCLT
    hsplit H⟩

end TensorEngine
