/- The infinite-width limit of T executed Adam steps of an AdamNet, for every network of the IR (the Tensor Programs
   IVb limit of `AttentionAdam.Prog.limits`, for the general IR).

   The closeness induction of `ContClose.lean` at the constant learning-rate sequence η ≡ 1 is about `net.scaleLr 1`,
   which is `net` (`scaleLr_one`): every executed event and row expression is close to the frozen ideal one
   (`CQ_ev`). Hence the executed moments converge to the limit moments (`mom_limit`), every degree-1
   pseudo-Lipschitz average of the executed row expressions to its expectation over the limit rows (`avg_limit`, by
   `exec_eq`), and the mean squares of the own updates of a matrix and of vector parameters to `ownStar` and `vownStar`
   (`own_limit`, `vown_limit`; the mean: `vown_mean_limit`). -/
import TensorEngine.Proofs.AdamNet.ContClose

open MeasureTheory Finset Filter

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec} {T : ℕ}

namespace Net

omit [Fintype Vec] [Fintype Mat] in
/-- A statement about `net.scaleLr 1` holds for `net`. -/
lemma of_scaleLr_one {P : Net Tag Mat Vec → Prop} (h : P (net.scaleLr 1)) : P net :=
  (scaleLr_one (net := net)) ▸ h

omit [Fintype Tag] [Fintype Vec] [Fintype Mat] in
lemma abs_one_le : |(1 : ℝ)| ≤ 1 := abs_one.le

/-- A row functional is close on the executed and the frozen ideal rows of `net` when, read through the learning rate
    1 at slot K, it is close along the constant sequence η ≡ 1. -/
lemma CQ_of_SC {q : RowFn} (q' : Net Tag Mat Vec → RowFn) (hq : ∀ u z, q u (net.putLr T 1 z) = q' (net.scaleLr 1) u z)
    (h : net.SC T (fun _ => 1) 1 q) : net.CQ T (net.Ostar T) (q' net) :=
  of_scaleLr_one (P := fun N => N.CQ T (N.Ostar T) (q' N))
    (close_of_eq (funext fun _ => funext fun _ => funext fun _ => (hq _ _).symm)
      (funext fun _ => funext fun _ => funext fun _ => (hq _ _).symm) h)

/-- The no-atom premise of `net` is that of `net.scaleLr 1`. -/
lemma noAtom_scaleLr_one (hno : net.NoAtom T (net.Ostar T)) :
    (net.scaleLr 1).NoAtom T (net.Of0 T 1) :=
  (congrArg (fun N : Net Tag Mat Vec => N.NoAtom T (N.Ostar T)) scaleLr_one).mpr hno

variable (hreg : net.RegPW) (hwf : net.WF) (hno : net.NoAtom T (net.Ostar T))
include hreg hwf hno

/-- The closeness induction at the constant sequence η ≡ 1. -/
lemma sgood_one : net.SGood T (fun _ => 1) 1 (net.K T) :=
  sgood_all (Λ := 1) hreg hwf (noAtom_scaleLr_one hno) tendsto_const_nhds (fun _ => abs_one_le) abs_one_le

/-- **Every executed event is close to the frozen ideal one.** -/
theorem CQ_ev {e : ℕ} (he : e < net.K T) : net.CQ T (net.Ostar T) fun _ z => z e :=
  CQ_of_SC (fun _ _ z => z e) (fun _ _ => putLr_lt he) ((sgood_one hreg hwf hno).ev e he)

/-- **The executed moments converge in probability** to the limit moments, for every instruction and every step
    t ≤ T. -/
theorem mom_limit {t : ℕ} (ht : t ≤ T) (a : Tag) :
    ToConst (M := net.nMat T) (fun _ Ws => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a)
      (net.momR (net.mStar T (net.Ostar T)) t a) := by
  have hexec : ∀ n (hn : 0 < n) (Ws : Idx (net.nMat T) n → ℝ),
      net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a = net.momR (net.aZ T Ws ⟨0, hn⟩) t a :=
    fun n hn Ws => (exec_eq hwf ht Ws ⟨0, hn⟩).2.1 a
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · refine toConst_congr (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr (X' := net.mE T (net.slot a t)) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
      exact aZ_mom T Ws hwf hi _
    · simp only [momR, hi]
      exact of_scaleLr_one (P := fun N => ToConst (N.mE T (net.slot a t)) (N.mStar T (N.Ostar T) (net.slot a t)))
        (mE_seq (Λ := 1) hreg hwf (noAtom_scaleLr_one hno) tendsto_const_nhds (fun _ => abs_one_le) abs_one_le
            (slot_lt_K ht a))

/-- **Every degree-1 pseudo-Lipschitz average of the executed network's row expressions converges in probability** to
    its expectation over the limit rows. -/
theorem avg_limit_sites {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ) (hsel : ∀ d, (sel d).1.RegPW net.Bdd ∧ (sel d).2 ≤ T)
    (hsite : ∀ d, (sel d).1.Sites (net.SiteNA T (net.Ostar T) (sel d).2))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d =>
        net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
      (∫ ξ, f (fun d => net.reR (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ) (sel d).2 (sel d).1)
        ∂(stdPi (net.K T))) := by
  have h := of_scaleLr_one (P := fun N => ToConst (M := N.nMat T)
      (fun n Ws => (∑ i, f fun d => N.reR (N.aA T Ws i) (N.aZ T Ws i) (sel d).2 (sel d).1) / n)
      (∫ ξ, f (fun d => N.reR (N.uStar T (N.Ostar T) ξ) (N.zStar T (N.Ostar T) ξ) (sel d).2 (sel d).1)
        ∂(stdPi (N.K T))))
    (avg_seq (Λ := 1) hreg hwf (noAtom_scaleLr_one hno) tendsto_const_nhds (fun _ => abs_one_le) abs_one_le sel hsel
      ((congrArg (fun N : Net Tag Mat Vec => ∀ d, (sel d).1.Sites (N.SiteNA T (N.Ostar T) (sel d).2))
        scaleLr_one).mpr hsite) hf)
  refine toConst_congr (fun n _ Ws => ?_) h
  simp only [reW_exRun hwf (hsel _).2]

omit hreg hwf hno in
/-- The kernel sites of a regular expression with step-free kernels have no atom. -/
lemma sites_na_of_reg {e : RE Tag Vec} (he : e.Reg net.Bdd) (Of : net.OuterFns) (t : ℕ) :
    e.Sites (net.SiteNA T Of t) :=
  RE.RegWith.sites (fun p _ _ hp => NonSmooth.PExpr.noKinkAtom_of_stepFree _ _ p hp) e he

theorem avg_limit {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ) (hsel : ∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d =>
        net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
      (∫ ξ, f (fun d => net.reR (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ) (sel d).2 (sel d).1)
        ∂(stdPi (net.K T))) :=
  avg_limit_sites hreg hwf hno sel (fun d => ⟨(hsel d).1.pw, (hsel d).2⟩) (fun d => sites_na_of_reg (hsel d).1 _ _) hf

/-- **The own-update limit.** For a forward use e of matrix k (by instruction a), the mean square of the executed own
    update ΔW row_(t+1)(e)/√n of Adam step t + 1 converges in probability to `ownStar` (`own_seq` at η ≡ 1). -/
theorem own_limit {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec} (ha : net.ins a = .fwd k e) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, (Ops.linear (1 / Real.sqrt n)
        (fun i j => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j)
        (net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i) ^ 2) / n) (net.ownStar T k e t) := by
  have h := of_scaleLr_one (P := fun N => ToConst (M := N.nMat T)
      (fun n Ws => (∑ i, (net.mlr k * ((∑ j, N.oQL k t (N.oRow k false e (t + 1) (N.aA T Ws i) (N.aZ T Ws i))
        (N.oRow k false e (t + 1) (N.aA T Ws j) (N.aZ T Ws j))) / n)) ^ 2) / n)
      (∫ ξ, (net.mlr k * N.ownLim T k e t
        (N.oRow k false e (t + 1) (N.uStar T (N.Ostar T) ξ) (N.zStar T (N.Ostar T) ξ))) ^ 2 ∂(stdPi (N.K T))))
    (own_seq (Λ := 1) hreg hwf (noAtom_scaleLr_one hno) tendsto_const_nhds (fun _ => abs_one_le) abs_one_le ht ha)
  refine toConst_congr (fun n hn Ws => ?_) h
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [own_eq hwf ht k e i]
  ring

/-- The average of a degree-1 pseudo-Lipschitz function of a vector own update converges (`vdir_seq` at η ≡ 1). -/
lemma vown_avg {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) {f : (Fin 1 → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun _ => ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
        net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i) / n)
      (∫ ξ, f (fun _ => net.vownQ vs rs t (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ))
        ∂(stdPi (net.K T))) := by
  have h := of_scaleLr_one (P := fun N => ToConst (M := N.nMat T)
      (fun n Ws => (∑ i, f fun _ => N.vownQ vs rs t (N.aA T Ws i) (N.aZ T Ws i)) / n)
      (∫ ξ, f (fun _ => N.vownQ vs rs t (N.uStar T (N.Ostar T) ξ) (N.zStar T (N.Ostar T) ξ)) ∂(stdPi (N.K T))))
    (by
      simp only [vownQ_scaleLr, one_mul]
      exact vdir_seq (Λ := 1) hreg hwf (noAtom_scaleLr_one hno) tendsto_const_nhds (fun _ => abs_one_le) abs_one_le ht
          vs hrs hf)
  refine toConst_congr (fun n _ Ws => ?_) h
  simp only [vown_eq hwf ht vs rs Ws]

/-- **The vector own-update limit (mean square).** The mean square over i of Σ_d Δw_(v_d) row_(t+1)(r_d), the change
    of Adam step t + 1 of the vector parameters v_d times regular rows at the step's input, converges to `vownStar`. -/
theorem vown_limit {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, (∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
        net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i) ^ 2) / n)
      (net.vownStar T vs rs t) :=
  vown_avg hreg hwf hno ht vs hrs (f := fun x => x 0 ^ 2) pl_coord_sq.choose_spec

/-- **The vector own-update limit (mean).** The mean over i of Σ_d Δw_(v_d) row_(t+1)(r_d) converges to `vownMean`
    (the readout's own update, an average over its input). -/
theorem vown_mean_limit {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
        net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i) / n)
      (net.vownMean T vs rs t) :=
  vown_avg hreg hwf hno ht vs hrs (f := fun x => x 0) pl_coord_one

end Net

end TensorEngine.Programs.AdamNet
