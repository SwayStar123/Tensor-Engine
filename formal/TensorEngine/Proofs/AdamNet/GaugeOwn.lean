/- The moment and vector-own limits are row tests. Matrix own updates
   also correlate two rows; apply the outer LLN to the change in the
   matrix entry, INCLUDING the term in the original draw from decay. -/
import TensorEngine.Proofs.AdamNet.GaugeLimit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX InProb
open TensorEngine.Programs.Outer (matM trM sigM ordM ket exRows)

open private plx_cols plx_events pln_pair from TensorEngine.Proofs.AdamNet.ProductRows

private lemma ms_transfer {M : ℕ} {X Y : RVec M} {c : ℝ} (h : Close X Y)
    (hy : CvP (matsLaw M) (fun n W => Stab.ms (Y n W)) c) :
    CvP (matsLaw M) (fun n W => Stab.ms (X n W)) c := by
  have hb : MsBdd Y := hy.bdd
  refine (((avg_mul_close h h hb hb).add hy).congr fun n W => ?_).congr_lim (zero_add c)
  simp only [Stab.ms, sq]
  ring

private lemma good_ms {M k j : ℕ} {R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {Z : (Fin j → ℝ) → Fin k → ℝ} (hg : GenX.Good R Z)
    (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    CvP (matsLaw M) (fun n W => Stab.ms fun i => f (R n W i))
      (∫ ξ, f (Z ξ) ^ 2 ∂stdPi j) := by
  unfold Stab.ms
  exact hg.2 (fun x => f x ^ 2) _ _ hf.sq

private lemma outer_ms {M k j : ℕ} {R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {Z : (Fin j → ℝ) → Fin k → ℝ} (hg : GenX.Good R Z)
    {q : (Fin k → ℝ) × (Fin 1 → Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hpl : Limits.PLn q L p) :
    let F (x : Fin k → ℝ) := Programs.Outer.vlim Z 1 (fun w => q (x,w))
    CvP (matsLaw M)
      (fun n W => Stab.ms fun i => Programs.Outer.vstat (fun w => q (R n W i,w)) (R n W))
      (∫ ξ, F (Z ξ) ^ 2 ∂stdPi j) := by
  intro F
  have hR : Programs.Outer.LawConv (matsLaw M) R Z := hg.2
  obtain ⟨A,hA⟩ := Programs.Outer.vlim_pl hg.1 1 hpl
  have hf : Limits.PseudoLipschitz F A p := hA
  refine ms_transfer (Y := fun n W i => F (R n W i)) ?_ ?_
  · exact Programs.Outer.ms_vstat hg.1 hR hpl
  · exact good_ms hg F hf

private theorem pair_energy {M k j : ℕ} {R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {Z : (Fin j → ℝ) → Fin k → ℝ} (hg : GenX.Good R Z)
    (Q : (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (hp : Plx fun x : Fin (k+k) → ℝ => Q (fun i => x (Fin.castAdd k i)) (fun i => x (Fin.natAdd k i))) :
    CvP (matsLaw M) (fun n W => Stab.ms fun i => (∑ l, Q (R n W i) (R n W l)) / n)
      (∫ ξ, (∫ ζ, Q (Z ξ) (Z ζ) ∂stdPi j) ^ 2 ∂stdPi j) := by
  obtain ⟨L,p,hpl⟩ := pln_pair (0 : Fin 1) Q hp
  have h := outer_ms hg hpl
  simp only [Programs.Outer.vstat_succ, Programs.Outer.vstat_zero, Programs.Outer.vlim,
    Fin.cons_zero] at h
  exact h

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec]
  (net : Net Tag Mat Vec) (s : Schedule Mat Vec)

def ownPair (k : Mat) (a : Tag) (e : RE Tag Vec) (t : ℕ) (x y : Tape) :=
  let D := (s.mat k).retain (net.mlr k)
  (D (t+1) - D t) * x.1 (net.slot a (t+1)) -
    net.mlr k * ((net.shiftW s k (t+1) x y - net.shiftW s k t x y) * net.readW s y (t+1) e)

variable {net} {T t : ℕ} (hwf : net.WF)
include hwf

private lemma ownPair_eq (ht : t+1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) {n : ℕ} (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :
    let R := net.beforeW s T W _ le_rfl
    (∑ j, net.ownPair s k a e t (R i) (R j)) / n =
      Ops.linear (1 / Real.sqrt n) (fun i j =>
        (net.executedW s T W (t+1)).W k i j - (net.executedW s T W t).W k i j)
        (net.trainedW s T W (t+1) e) i := by
  intro R
  let D := (s.mat k).retain (net.mlr k)
  let Y := fun i j => (net.executedW s T W (t+1)).W k i j - (net.executedW s T W t).W k i j
  let Q := fun i j => net.shiftW s k (t+1) (R i) (R j) - net.shiftW s k t (R i) (R j)
  have he (i j) : Y i j = (D (t+1) - D t) * net.W0 T W k i j - net.mlr k / Real.sqrt n * Q i j := by
    unfold Y
    rw [entryW hwf s ht, entryW hwf s (Nat.le_of_succ_le ht)]
    unfold Q D R
    ring
  have hr (j) : net.readW s (R j) (t+1) e = net.trainedW s T W (t+1) e j :=
    decodeW_exec hwf s ht W e j
  have hd : (R i).1 (net.slot a (t+1)) =
      Ops.linear (1 / Real.sqrt n) (net.W0 T W k) (net.trainedW s T W (t+1) e) i :=
    bare_col hwf s ht ha W i
  have hn := (Nat.cast_ne_zero.mpr (Fin.pos i).ne' : (n : ℝ) ≠ 0)
  rw [Ops.linear_apply, act_of_entry _ he]
  simp only [ownPair, hd, hr, Ops.linear_apply, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum, Q, D, mul_assoc]
  rw [sub_div, mul_div_cancel_left₀ _ hn]
  ring

variable (hp : net.Poly)
include hp

/-- Limit of the whole matrix change acting on its NEW input. No
    non-erasure condition, even on the last retention factor. -/
theorem own_limitW (ht : t+1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec} (ha : net.ins a = .fwd k e) :
    let K := 2 * net.K T
    let Z := ket (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM (net.kernelW s) K K
    CvP (matsLaw (net.nMat T)) (fun n W => Stab.ms (Ops.linear (1 / Real.sqrt n)
      (fun i j => (net.executedW s T W (t+1)).W k i j - (net.executedW s T W t).W k i j)
      (net.trainedW s T W (t+1) e)))
      (∫ ξ, (∫ ζ, net.ownPair s k a e t (tape K (Z ξ)) (tape K (Z ζ)) ∂stdPi K) ^ 2 ∂stdPi K) := by
  intro K Z
  let R := exRows (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) ordM (net.kernelW s) K
  let Q := fun x y => net.ownPair s k a e t (tape K x) (tape K y)
  have hg : GenX.Good R Z := (Programs.Outer.master_xO (hp.kernelW s) K).2.2
  have he : e.Poly := by
    have h := hp.ins a
    rw [ha] at h
    exact h
  have hpl : Plx fun x : Fin (K+K+(K+K)) → ℝ =>
      Q (fun i => x (Fin.castAdd (K+K) i)) (fun i => x (Fin.natAdd (K+K) i)) := by
    let U := fun x : Fin (K+K+(K+K)) → ℝ => fun i : Fin (K+K) => x (Fin.castAdd (K+K) i)
    let V := fun x : Fin (K+K+(K+K)) → ℝ => fun i : Fin (K+K) => x (Fin.natAdd (K+K) i)
    have hu : ∀ i, Plx fun x => U x i := fun _ => plx_coord _
    have hv : ∀ i, Plx fun x => V x i := fun _ => plx_coord _
    have hs := shift_pl hp s (plx_cols hu) (plx_events hu) (plx_cols hv) (plx_events hv) k
    exact ((plx_const _).mul (plx_cols hu _)).sub ((plx_const _).mul
      (((hs (t+1)).sub (hs t)).mul (hp.readW s (t+1) he _ _ _ (plx_cols hv) (plx_events hv))))
  refine CvP.congr_pos ?_ (pair_energy hg Q hpl)
  intro n _ W
  exact congrArg Stab.ms (funext fun i => (ownPair_eq s hwf ht ha W i).symm)

/-- The limit for every actual moment instruction. -/
theorem mom_limitW (ht : t ≤ T) {a : Tag} {e f : RE Tag Vec} (ha : net.ins a = .mom e f) :
    CvP (matsLaw (net.nMat T)) (fun _ W =>
      net.momW (net.executedW s T W t).W (net.executedW s T W t).w a)
      (∫ ξ, net.limitW s T t e ξ * net.limitW s T t f ξ ∂stdPi (2 * net.K T)) := by
  have he : e.Poly ∧ f.Poly := by
    have h := hp.ins a
    rw [ha] at h
    exact h
  have h := (avg_limitW s hp hwf (T := T) (D := 1) (fun _ => (e.prod f, t))
    (fun _ => ⟨he.1.prod he.2, ht⟩) (Programs.pseudoLipschitz_coord 0)).empirical
  simp_rw [momW_mom _ _ hwf ha]
  simpa only [trainedW, reW, ev, limitW, decodeW, readW, RE.eval_prod] using h

/-- PL tests on the summed changes of vector parameters multiplied by
    their new inputs. In particular take f(x)=x₀ or x₀². -/
theorem vown_avgW (ht : t+1 ≤ T) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Poly) {f : (Fin 1 → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    RowStats (M := net.nMat T) (fun _ W i => f fun _ =>
      ∑ d, ((net.executedW s T W (t+1)).w (vs d) i - (net.executedW s T W t).w (vs d) i) *
        net.trainedW s T W (t+1) (rs d) i)
      (∫ ξ, f (fun _ => ∑ d, (net.limitW s T (t+1) (.vpar (vs d)) ξ -
        net.limitW s T t (.vpar (vs d)) ξ) * net.limitW s T (t+1) (rs d) ξ) ∂stdPi (2 * net.K T)) := by
  let sel : Fin (D+(D+D)) → RE Tag Vec × ℕ := Fin.append (fun d => (.vpar (vs d), t+1))
    (Fin.append (fun d => (.vpar (vs d), t)) (fun d => (rs d, t+1)))
  have hs : ∀ d, (sel d).1.Poly ∧ (sel d).2 ≤ T := by
    intro d
    refine Fin.addCases (fun i => ?_) (fun i => ?_) d
    · simp only [sel, Fin.append_left]
      exact ⟨trivial, ht⟩
    · refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · simp only [sel, Fin.append_right, Fin.append_left]
        exact ⟨trivial, Nat.le_of_succ_le ht⟩
      · simp only [sel, Fin.append_right]
        exact ⟨hrs j, ht⟩
  let F (x : Fin (D+(D+D)) → ℝ) := f fun _ =>
    ∑ d : Fin D, (x (Fin.castAdd (D+D) d) - x (Fin.natAdd D (Fin.castAdd D d))) *
      x (Fin.natAdd D (Fin.natAdd D d))
  have hF : Plx F := by
    refine AdamMlp.Plx.comp_vec hf (P := fun x _ =>
      ∑ d : Fin D, (x (Fin.castAdd (D+D) d) - x (Fin.natAdd D (Fin.castAdd D d))) *
        x (Fin.natAdd D (Fin.natAdd D d))) fun _ => ?_
    exact AdamMlp.Plx.sum univ (f := fun d x =>
      (x (Fin.castAdd (D+D) d) - x (Fin.natAdd D (Fin.castAdd D d))) * x (Fin.natAdd D (Fin.natAdd D d)))
      fun _ _ => ((plx_coord _).sub (plx_coord _)).mul (plx_coord _)
  obtain ⟨_,_,hl⟩ := hF.pl
  simpa only [F, sel, Fin.append_left, Fin.append_right, trainedW, reW, ev, RE.eval] using
    avg_limitW s hp hwf sel hs hl

end TensorEngine.Programs.AdamNet.Net
