/- Frozen-program stability with a sample-dependent external scalar parameter. -/
import TensorEngine.Proofs.Programs.Degenerate.Frozen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX Programs.Stab

private lemma cvp_cons {M k : ℕ} {P : ∀ n, Measure (Idx M n → ℝ)} {η : ∀ n, (Idx M n → ℝ) → ℝ}
    {η0 : ℝ} {m : ∀ n, (Idx M n → ℝ) → Fin k → ℝ} {m0 : Fin k → ℝ}
    (hη : CvP P η η0) (hm : ∀ c, CvP P (fun n Ws => m n Ws c) (m0 c)) :
    ∀ c : Fin (k + 1), CvP P
      (fun n Ws => Fin.cons (α := fun _ => ℝ) (η n Ws) (m n Ws) c)
      (Fin.cons (α := fun _ => ℝ) η0 m0 c) := by
  intro c
  refine Fin.cases ?_ (fun c => ?_) c
  · simpa using hη
  · simpa using hm c

lemma msStab_external_slice {k : ℕ} {φ : ℝ → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    {η0 : ℝ} {m0 : Fin k → ℝ}
    (h : MsStab (fun q u => φ (q 0) (fun j => q j.succ) u) (Fin.cons η0 m0)) :
    MsStab (φ η0) m0 := by
  refine ⟨by simpa using h.1, ?_⟩
  intro M j P _ G Z hG G' m hcols hm
  have hq := cvp_cons (η0 := η0) (CvP.const η0) hm
  simpa using h.2 G Z hG G' (fun n Ws => Fin.cons η0 (m n Ws)) hcols hq

lemma avgStab_external_slice {k : ℕ} {ψ : ℝ → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    {η0 : ℝ} {m0 : Fin k → ℝ}
    (h : AvgStab (fun q u => ψ (q 0) (fun j => q j.succ) u) (Fin.cons η0 m0)) :
    AvgStab (ψ η0) m0 := by
  refine ⟨by simpa using h.1, ?_⟩
  intro M j P _ G Z hG G' m hcols hm
  have hq := cvp_cons (η0 := η0) (CvP.const η0) hm
  simpa using h.2 G Z hG G' (fun n Ws => Fin.cons η0 (m n Ws)) hcols hq

section AdaptivePrograms

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (X X' : ∀ n, (Idx M n → ℝ) → InMap)

lemma adaptive_cols_restrict {k K : ℕ} (hk : k ≤ K)
    (hs : ∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n K Ws i s - gvarsT mat tr (X' n Ws) n K Ws i s)) :
    ∀ c : Fin k, MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n k Ws i c - gvarsT mat tr (X' n Ws) n k Ws i c) := by
  intro c
  have he : (fun n (Ws : Idx M n → ℝ) i =>
      gvarsT mat tr (X n Ws) n k Ws i c - gvarsT mat tr (X' n Ws) n k Ws i c) =
      (fun n Ws i => gvarsT mat tr (X n Ws) n K Ws i (Fin.castLE hk c) -
        gvarsT mat tr (X' n Ws) n K Ws i (Fin.castLE hk c)) := by
    funext n Ws i
    rw [← congrFun (congrFun (gvars_restrict mat tr (X n Ws) Ws hk) i) c,
      ← congrFun (congrFun (gvars_restrict mat tr (X' n Ws) Ws hk) i) c]
  rw [he]
  exact hs _ c.isLt

private lemma adaptive_gvar_step {K k : ℕ} (hk : k < K)
    (hx : MsToZero (fun n Ws => xin (X n Ws) (gvarsT mat tr (X n Ws) n k Ws) k -
      xin (X' n Ws) (gvarsT mat tr (X' n Ws) n k Ws) k)) :
    MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n K Ws i ⟨k, hk⟩ - gvarsT mat tr (X' n Ws) n K Ws i ⟨k, hk⟩) := by
  intro ε hε
  refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_)
    (opNormBoundC_eight M (mat k)) (hx (ε / 64) (by positivity))
  by_cases hW : OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) 8
  · right
    have hbound : ms (fun i => gvarsT mat tr (X n Ws) n K Ws i ⟨k, hk⟩ -
        gvarsT mat tr (X' n Ws) n K Ws i ⟨k, hk⟩) ≤
        64 * ms (xin (X n Ws) (gvarsT mat tr (X n Ws) n k Ws) k -
          xin (X' n Ws) (gvarsT mat tr (X' n Ws) n k Ws) k) := by
      simp only [gvars_col mat tr (X n Ws) Ws hk, gvars_col mat tr (X' n Ws) Ws hk]
      simpa only [show (8 : ℝ) ^ 2 = 64 by norm_num] using
        ms_op_sub_le (tr k) (blk Ws (mat k))
          (xin (X n Ws) (gvarsT mat tr (X n Ws) n k Ws) k)
          (xin (X' n Ws) (gvarsT mat tr (X' n Ws) n k Ws) k) hW
    change ε / 64 ≤ _
    have hw' : ε ≤ _ := hw
    linarith
  · exact Or.inl hW

/-- Shared Gaussian matrix bounds also control input maps selected after seeing all matrices. -/
theorem adaptive_gvars_msClose (K : ℕ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n K Ws i s - gvarsT mat tr (X' n Ws) n K Ws i s)) →
      MsToZero (fun n Ws => xin (X n Ws) (gvarsT mat tr (X n Ws) n k Ws) k -
        xin (X' n Ws) (gvarsT mat tr (X' n Ws) n k Ws) k)) :
    ∀ s : Fin K, MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n K Ws i s - gvarsT mat tr (X' n Ws) n K Ws i s) := by
  have h : ∀ k, ∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
      gvarsT mat tr (X n Ws) n K Ws i s - gvarsT mat tr (X' n Ws) n K Ws i s) := by
    intro k
    induction k with
    | zero =>
        intro s hs
        exact absurd hs (Nat.not_lt_zero _)
    | succ k ih =>
        intro s hs
        rcases (Nat.lt_succ_iff.mp hs).lt_or_eq with hlt | heq
        · exact ih s hlt
        · obtain ⟨s, hsK⟩ := s
          simp only at heq
          subst heq
          exact adaptive_gvar_step mat tr X X' hsK (hin s hsK ih)
  exact fun s => h (s + 1) s (Nat.lt_succ_self _)

end AdaptivePrograms

section Frozen

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : ℝ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (ηn : ∀ n, (Idx M n → ℝ) → ℝ) (η0 : ℝ)

/-- A random external parameter converging to η0 may be substituted into the
    executed program. No independence between the parameter and its matrices is needed. -/
theorem adaptive_frozen_moments {K : ℕ}
    (hη : CvP (matsLaw M) ηn η0)
    (hφ : ∀ k < K, MsStab (fun q u => φ (q 0) k (fun j => q j.succ) u)
      (Fin.cons η0 (fun c : Fin k => momStar mat tr σ (φ η0) (ψ η0) K c)))
    (hψ : ∀ b ≤ K, AvgStab (fun q u => ψ (q 0) b (fun j => q j.succ) u)
      (Fin.cons η0 (fun c : Fin b => momStar mat tr σ (φ η0) (ψ η0) K c))) :
    ∀ b ≤ K, CvP (matsLaw M)
      (fun n Ws => momF (ψ (ηn n Ws))
        (gvarsT mat tr (xM σ (φ (ηn n Ws)) (ψ (ηn n Ws))) n K Ws) b)
      (momStar mat tr σ (φ η0) (ψ η0) K b) := by
  let φ0 := φ η0
  let ψ0 := ψ η0
  let XF : InMap := xM σ (phiFrozen mat tr σ φ0 ψ0 K) ψ0
  let XP : ∀ n, (Idx M n → ℝ) → InMap :=
    fun n (Ws : Idx M n → ℝ) => xM σ (φ (ηn n Ws)) (ψ (ηn n Ws))
  have hφ0 : ∀ k < K, MsStab (φ0 k)
      (fun c : Fin k => momStar mat tr σ φ0 ψ0 K c) :=
    fun k hk => msStab_external_slice (φ := fun η => φ η k) (hφ k hk)
  have hψ0 : ∀ b ≤ K, AvgStab (ψ0 b)
      (fun c : Fin b => momStar mat tr σ φ0 ψ0 K c) :=
    fun b hb => avgStab_external_slice (ψ := fun η => ψ η b) (hψ b hb)
  have hGF : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr XF n k Ws)
      (zG mat tr σ φ0 k (thetaStarG mat tr σ φ0 ψ0 K k)) :=
    fun k hk => good_frozen mat tr σ hφ0 hψ0 hk
  have hψL : ∀ b ≤ K, CvP (matsLaw M)
      (fun n Ws => (∑ i, ψ0 b (fun c : Fin b => momStar mat tr σ φ0 ψ0 K c)
        (gvarsT mat tr XF n b Ws i)) / n) (momStar mat tr σ φ0 ψ0 K b) :=
    fun b hb => frozen_mom_lln mat tr σ (hGF b hb)
      (LocPL.of_pl (hψ0 b hb).1.choose_spec.choose_spec)
  have hmom : ∀ k ≤ K, (∀ c : Fin k, MsToZero (fun n Ws i =>
      gvarsT mat tr XF n k Ws i c - gvarsT mat tr (XP n Ws) n k Ws i c)) →
      ∀ b ≤ k, CvP (matsLaw M)
        (fun n Ws => momF (ψ (ηn n Ws)) (gvarsT mat tr (XP n Ws) n k Ws) b)
        (momStar mat tr σ φ0 ψ0 K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      have hrP : ∀ n (Ws : Idx M n → ℝ),
          (fun i (c : Fin b) => gvarsT mat tr (XP n Ws) n k Ws i (Fin.castLE hb c)) =
          gvarsT mat tr (XP n Ws) n b Ws :=
        fun n Ws => gvarsT_restrictD mat tr (XP n Ws) hb Ws
      have hrF : ∀ n (Ws : Idx M n → ℝ),
          (fun i (c : Fin b) => gvarsT mat tr XF n k Ws i (Fin.castLE hb c)) =
          gvarsT mat tr XF n b Ws := fun n Ws => gvarsT_restrictD mat tr XF hb Ws
      have colsb : ∀ c : Fin b, MsToZero (fun n Ws i =>
          gvarsT mat tr XF n b Ws i c - gvarsT mat tr (XP n Ws) n b Ws i c) := by
        intro c
        have he : (fun n (Ws : Idx M n → ℝ) i => gvarsT mat tr XF n b Ws i c -
            gvarsT mat tr (XP n Ws) n b Ws i c) =
            fun n Ws i => gvarsT mat tr XF n k Ws i (Fin.castLE hb c) -
              gvarsT mat tr (XP n Ws) n k Ws i (Fin.castLE hb c) := by
          funext n Ws i
          rw [← congrFun (congrFun (hrF n Ws) i) c, ← congrFun (congrFun (hrP n Ws) i) c]
        rw [he]
        exact hcols _
      have hm : ∀ c : Fin b, CvP (matsLaw M)
          (fun n Ws => momF (ψ (ηn n Ws)) (gvarsT mat tr (XP n Ws) n k Ws) c)
          (momStar mat tr σ φ0 ψ0 K c) := fun c => ih c c.isLt (c.isLt.le.trans hb)
      have hA := (hψ b (hb.trans hk)).2 _ _ (hGF b (hb.trans hk))
        (fun n Ws => gvarsT mat tr (XP n Ws) n b Ws)
        (fun n Ws => Fin.cons (ηn n Ws)
          (fun c : Fin b => momF (ψ (ηn n Ws)) (gvarsT mat tr (XP n Ws) n k Ws) c))
        colsb (cvp_cons hη hm)
      simp only [Fin.cons_zero, Fin.cons_succ] at hA
      refine CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => ?_) (hA.add (hψL b (hb.trans hk))))
      rw [sub_add_cancel, momF_eq, dite_eq_left hb]
      congr 1
      refine sum_congr rfl fun i _ => ?_
      rw [← congrFun (hrP n Ws) i]
  have hcl := adaptive_gvars_msClose mat tr (fun _ _ => XF) XP K (fun k hk hs => by
    have cols := adaptive_cols_restrict mat tr (fun _ _ => XF) XP hk.le hs
    have hm := hmom k hk.le cols
    have h := (hφ k hk).2 _ _ (hGF k hk.le)
      (fun n Ws => gvarsT mat tr (XP n Ws) n k Ws)
      (fun n Ws => Fin.cons (ηn n Ws)
        (fun c : Fin k => momF (ψ (ηn n Ws)) (gvarsT mat tr (XP n Ws) n k Ws) c))
      cols (cvp_cons hη (fun c => hm c c.isLt.le))
    simp only [Fin.cons_zero, Fin.cons_succ] at h
    refine msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) h
    unfold ms
    rw [mul_div_assoc', mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    have e1 : xin XF (gvarsT mat tr XF n k Ws) k j =
        σ k * φ0 k (fun c : Fin k => momStar mat tr σ φ0 ψ0 K c)
          (gvarsT mat tr XF n k Ws j) := by
      rw [xin_xM σ _ ψ0 _ le_rfl j]
      simp only [phiFrozen, ite_eq_left hk]
      rfl
    have e2 : xin (XP n Ws) (gvarsT mat tr (XP n Ws) n k Ws) k j =
        σ k * φ (ηn n Ws) k
          (fun c : Fin k => momF (ψ (ηn n Ws)) (gvarsT mat tr (XP n Ws) n k Ws) c)
          (gvarsT mat tr (XP n Ws) n k Ws j) := by
      rw [xin_xM σ (φ (ηn n Ws)) (ψ (ηn n Ws)) _ le_rfl j]
      rfl
    change (xin XF (gvarsT mat tr XF n k Ws) k -
      xin (XP n Ws) (gvarsT mat tr (XP n Ws) n k Ws) k) j ^ 2 = _
    rw [Pi.sub_apply, e1, e2]
    ring)
  exact fun b hb => hmom K le_rfl hcl b hb

end Frozen

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.adaptive_frozen_moments
