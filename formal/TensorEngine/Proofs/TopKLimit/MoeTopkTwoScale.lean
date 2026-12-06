/- B5: transfer the frozen-field CLT to the executed history of a regular update map. -/
import TensorEngine.Proofs.TopKLimit.NoReachableSplitIff
import TensorEngine.Proofs.TopKLimit.RouteLexHistoryTransfer
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine
open TopKLimit

variable {T B N n : ℕ}

/-- Strictly increasing scores leave the sort comparator (including ties) unchanged. -/
private theorem routeSel_strictMono (φ : ℝ → ℝ) (hφ : StrictMono φ) (s : Fin N → ℝ) (k : ℕ) :
    Ops.routeSel (fun e => φ (s e)) k none = Ops.routeSel s k none := by
  simp only [Ops.routeSel, Ops.routeIndices, add_zero, hφ.lt_iff_lt]

/-- A longer path stores the same earlier state as the path ending at that state. -/
private lemma path_eq_at (act dact φ dφ : ℝ → ℝ) (c : ℝ) (o : MoeOpt)
    (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (S : ℕ → MoeW N n → Fin B → Finset (Fin N))
    (θ : MoeW N n) {t s : ℕ} (hs : s ≤ t) :
    moeOptPath act dact φ dφ c o dl xs S θ t s = moeOptAt act dact φ dφ c o dl xs S θ s := by
  induction t with
  | zero =>
    have h : s = 0 := by omega
    subst s
    rfl
  | succ t ih =>
    by_cases h : s ≤ t
    · simpa only [moeOptPath, ite_eq_left h] using ih h
    · have he : s = t + 1 := by omega
      subst s
      rfl

/-- A frozen run needs only the already executed decisions to recover the current weights. -/
private theorem frozen_eq_run
    (act dact φ dφ : ℝ → ℝ) (k : ℕ) (c : ℝ) (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (θ : MoeW N n) (A : Hist (T + 1) B N) (m : ℕ) (hm : m ≤ T + 1)
    (hA : ∀ (t : Fin (T + 1)), (t : ℕ) < m → ∀ b,
      A t b = moeOptHist act dact φ dφ k c o dl xs (fun _ => none) θ t b) :
    moeOptFrozen act dact φ dφ c o dl xs A θ m =
      moeOptRun act dact φ dφ k c o dl xs (fun _ => none) θ m := by
  induction m using Nat.strong_induction_on with
  | h m ih =>
    cases m with
    | zero => rfl
    | succ t =>
      have he (s : ℕ) (hs : s ≤ t) :
          moeOptFrozen act dact φ dφ c o dl xs A θ s =
            moeOptRun act dact φ dφ k c o dl xs (fun _ => none) θ s :=
        ih s (by omega) (by omega) fun r hr => hA r (by omega)
      let F (s : ℕ) (_ : MoeW N n) (b : Fin B) := if h : s < T + 1 then A ⟨s, h⟩ b else ∅
      let E (_ : ℕ) (w : MoeW N n) (b : Fin B) := moeSel act φ k c none w (xs b)
      have hp (s : ℕ) (hs : s ≤ t) :
          moeOptPath act dact φ dφ c o dl xs F θ t s =
            moeOptPath act dact φ dφ c o dl xs E θ t s := by
        rw [path_eq_at act dact φ dφ c o dl xs F θ hs, path_eq_at act dact φ dφ c o dl xs E θ hs]
        exact he s hs
      change moeOptAt act dact φ dφ c o dl xs F θ (t + 1) =
        moeOptAt act dact φ dφ c o dl xs E θ (t + 1)
      simp only [moeOptAt, moeOptPath, ite_eq_right (Nat.not_succ_le_self t)]
      rw [hp t le_rfl]
      congr 1
      funext s
      have hs : (s : ℕ) ≤ t := Nat.le_of_lt_succ s.isLt
      have hsT : (s : ℕ) < T + 1 := by omega
      rw [hp s hs]
      congr 1
      funext b
      change (if h : (s : ℕ) < T + 1 then A ⟨s, h⟩ b else ∅) = _
      rw [dite_eq_left hsT, path_eq_at act dact φ dφ c o dl xs E θ hs]
      exact hA ⟨s, hsT⟩ s.isLt b

/-- The causal history computed from frozen logits is the executed optimizer history. -/
private theorem histRec_frozenLogit
    (act dact φ dφ : ℝ → ℝ) (hφ : StrictMono φ) (k : ℕ)
    (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (θ : MoeW N n) :
    histRec (fun (A : Hist (T + 1) B N) t b =>
        Ops.routeSel (fun e => frozenLogit act dact φ dφ o dl xs θ (A, t, b, e)) k none) =
      moeOptHist act dact φ dφ k (1 / (n : ℝ)) o dl xs (fun _ => none) θ := by
  let D (A : Hist (T + 1) B N) t b :=
    Ops.routeSel (fun e => frozenLogit act dact φ dφ o dl xs θ (A, t, b, e)) k none
  let H : Hist (T + 1) B N := moeOptHist act dact φ dφ k (1 / (n : ℝ)) o dl xs (fun _ => none) θ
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
          have hr := frozen_eq_run act dact φ dφ k (1 / (n : ℝ)) o dl xs θ
            (histUpTo D m) (t : ℕ) t.isLt.le (fun s hs => ih s (he ▸ hs))
          change Ops.routeSel (fun e => frozenLogit act dact φ dφ o dl xs θ
            (histUpTo D m, t, b, e)) k none = H t b
          simp only [frozenLogit, hr, H, moeOptHist, moeSel, routeSel_strictMono φ hφ]
  funext t b
  exact aux (T + 1) t t.isLt b

/-- The executed optimizer history converges in law to the lexicographic history of any Gaussian fluctuation field of the
    frozen logits whose L² classes are never split on a reachable prefix. -/
theorem moe_topk_two_scale_of_clt (act dact φ dφ : ℝ → ℝ) (hφ : StrictMono φ) (k : ℕ) (hk : k ≤ N)
    (o : MoeOpt) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ)
    (hCLT : MoeGaussianCLT act dact φ dφ o dl xs a R) (hsplit : NoReachableSplit k a R) (H : Hist (T + 1) B N) :
    Tendsto (fun n => moeLaw N n
      {θ | moeOptHist (T := T) act dact φ dφ k (1 / (n : ℝ)) o dl xs (fun _ => none) θ = H})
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
  have hs := (no_reachable_split_iff_identity_holds k hk a R).mp hsplit
  -- Only the history part of the transfer is needed, so take a constant readout.
  have hL (A : Hist (T + 1) B N) :
      Programs.CvP (moeLaw N) (fun n (_ : MoeW N n) => 0) 0 := by
    intro ε hε
    simp [not_le_of_gt hε]
  have h := (route_lex_history_transfer_identity_holds k hk (moeLaw N) a δ hδ hδ0
    (fluctField act dact φ dφ o dl xs a) (gaussLaw R) hCLT hs
    (fun _ _ _ => 0) (fun _ _ => aemeasurable_const) (fun _ => 0) hL).1 H
  refine h.congr' ?_
  filter_upwards [hevent] with n hn
  have hroot := ne_of_gt (sqrt_pos_of_ne_zero n hn)
  have hkey (θ : MoeW N n) (A : Hist (T + 1) B N) (t : Fin (T + 1)) (b : Fin B) (e : Fin N) :
      a A t b e + δ n * fluctField act dact φ dφ o dl xs a n θ (A, t, b, e) =
        frozenLogit act dact φ dφ o dl xs θ (A, t, b, e) := by
    simp [δ, hn, fluctField, hroot]
  congr 1
  ext θ
  simp only [Set.mem_ofPred_eq, hkey, histRec_frozenLogit act dact φ dφ hφ]

/-- B5: B6's Gaussian field, then the transfer above. -/
theorem moe_topk_two_scale_identity_holds : moe_topk_two_scale_identity := by
  intro T B N o ho act dact ddact φ dφ ddφ hsm hφ k hk dl ddl hdl xs
  obtain ⟨a, R, hCLT⟩ :=
    moe_frozen_gaussian_clt_identity_holds (T := T) (N := N) o ho act dact ddact φ dφ ddφ hsm dl ddl hdl xs
  exact ⟨a, R, hCLT, fun hsplit H => moe_topk_two_scale_of_clt act dact φ dφ hφ k hk o dl xs a R hCLT
    hsplit H⟩

end TensorEngine
