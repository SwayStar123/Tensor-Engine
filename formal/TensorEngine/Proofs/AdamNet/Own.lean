/- The own-update limit of an AdamNet: the parameter change of one Adam step, read at the step's own input.

   Matrix k, forward use e at step t + 1: the difference of two accumulated Adam updates is the single last term
   (`kern_succ`), so the executed own update (ΔW row_(t+1)(e) / √n)_i is −lr_k times the outer average
   (1/n) Σ_j oQL(R_i, R_j) of the kernel `oQL` (the last Adam term times the input, `own_eq`). Its mean square converges
   to `ownStar`, the same average over the frozen ideal program: the outer-LLN route of `Limit.lean`
   (`RowsLLN.outer_close_vec`, `own_limit`).

   Vector parameters: the change w_(t+1) − w_t is bounded and close (a row functional), so ms and the mean over i of
   Σ_d Δw_(v_d) · row_(t+1)(r_d) converge (`vown_limit`, `vown_mean_limit`). With r_d = c_d (constant) this is a linear
   map of the parameter change (embedding), with r a norm scale the gain's own update, with r the readout input the
   readout's. -/
import TensorEngine.Proofs.AdamNet.Limit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.RowsLLN

open Stab InProb NonSmooth
open Limits (PseudoLipschitz)

variable {M : ℕ} {P : RowFn → Prop} {A Z A' Z' : Rows M} {K : ℕ} {U Zs : (Fin K → ℝ) → ℕ → ℝ}
  (h : RowsLLN P A' Z' U Zs)
include h

/-- An outer average of close rows (the executed one) is close to its limit F(R'_i) at the second rows (the proof of
    `outer_close` without the event). -/
theorem outer_close_vec {D : ℕ} {R : Fin D → RowFn} (hRP : ∀ d, P (R d)) (hR : ∀ d, RowClose A Z A' Z' (R d))
    {Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ} (hQ : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT Q L B)
    (hreg : ∃ B L, 0 ≤ L ∧ Outer.Regular Q B L) :
    Close (fun n Ws i => (∑ j, Q (fun d => R d (A n Ws i) (Z n Ws i)) (fun d => R d (A n Ws j) (Z n Ws j))) / n)
      (fun n Ws i => Outer.outerLim (stdPi K) (fun ξ d => R d (U ξ) (Zs ξ)) Q
        (fun d => R d (A' n Ws i) (Z' n Ws i))) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := hQ
  obtain ⟨B', L', -, hreg⟩ := hreg
  have h1 := close_outer (R := fun n Ws i d => R d (A n Ws i) (Z n Ws i))
    (R' := fun n Ws i d => R d (A' n Ws i) (Z' n Ws i)) hL hB hQ hR fun d => h.msBdd (hRP d)
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := fun ξ d => R d (U ξ) (Zs ξ)) fun d => h.pb _ (hRP d)
  exact h1.trans (Outer.outer_lln (stdPi K) (fun ξ d => R d (U ξ) (Zs ξ)) hmeas.aemeasurable hmom
    (fun n Ws i d => R d (A' n Ws i) (Z' n Ws i)) (fun f Lf hf ε hε => h.lln R hRP f hf ε hε) Q hreg)

/-- **Degree-1 averages of vectors close to the second rows' row functionals converge to the limit** (`avg_transfer`
    for an arbitrary close first array). -/
theorem avg_transfer_of_close {D : ℕ} {q : Fin D → RowFn} (hq : ∀ d, P (q d))
    {X : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin D → ℝ}
    (hc : ∀ d, Close (fun n Ws i => X n Ws i d) (fun n Ws i => q d (A' n Ws i) (Z' n Ws i)))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (fun n Ws => (∑ i, f (X n Ws i)) / n) (∫ ξ, f (fun d => q d (U ξ) (Zs ξ)) ∂(stdPi K)) :=
  avg_limit_transfer (fun n Ws i d => q d (A' n Ws i) (Z' n Ws i)) X (fun d => msToZero_comm.1 (hc d)) _
    (h.lln q hq (fun v => ‖v‖ ^ 2) pseudoLipschitz_normSq) hf _ (h.lln q hq f hf)

end TensorEngine.Programs.GenX.RowsLLN

namespace TensorEngine.Programs.AdamNet

open GenX InProb Stab NonSmooth
open Limits (PseudoLipschitz)


variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] (net : Net Tag Mat Vec)

lemma accUpd_succ (c : AdamMlp.Cfg) (t : ℕ) (g : ℕ → ℝ) :
    accUpd c (t + 1) g = accUpd c t g + AdamMlp.adS c fun r : Fin (t + 1) => g r := by
  unfold accUpd
  rw [Fin.sum_univ_castSucc]
  rfl

/-- Adam's update at step t + 1 of the history Σ_p g(r, p), g flattened by `finProdFinEquiv`. -/
def adLast (c : AdamMlp.Cfg) (t P : ℕ) (g : Fin ((t + 1) * P) → ℝ) : ℝ :=
  AdamMlp.adS c fun r : Fin (t + 1) => ∑ p : Fin P, g (finProdFinEquiv (r, p))

namespace Net

/-- The last term of the accumulated Adam update of an entry: the step-(t + 1) update. -/
def kernStep (k : Mat) (t : ℕ) (u z u' z' : ℕ → ℝ) : ℝ :=
  AdamMlp.adS (net.acfg (net.meps k)) fun r : Fin (t + 1) => net.mOuterR k r u z u' z'

/-- The outer kernel of the own update at step t + 1: the last Adam term, own ⊙ other factors, times the input. -/
def oQL (k : Mat) (t : ℕ) (x y : Fin ((t + 1) * net.oP k + (t + 1) * net.oP k + 1) → ℝ) : ℝ :=
  adLast (net.acfg (net.meps k)) t (net.oP k)
    (fun s => x (Fin.castAdd 1 (Fin.castAdd ((t + 1) * net.oP k) s)) *
      y (Fin.castAdd 1 (Fin.natAdd ((t + 1) * net.oP k) s))) * y (iC (t + 1) (net.oP k))

variable {net}

omit [Fintype Mat] in
lemma kern_succ (k : Mat) (t : ℕ) (u z u' z' : ℕ → ℝ) :
    net.kern k (t + 1) u z u' z' = net.kern k t u z u' z' + net.kernStep k t u z u' z' :=
  accUpd_succ _ t _

omit [Fintype Mat] in
/-- A forward use: row i = (u, z) is the left factor of the entry, row j = (u', z') the input. -/
lemma oQL_fwd (k : Mat) (e : RE Tag Vec) (t : ℕ) (u z u' z' : ℕ → ℝ) :
    net.oQL k t (net.oRow k false e (t + 1) u z) (net.oRow k false e (t + 1) u' z') =
      net.kernStep k t u z u' z' * net.reR u' z' (t + 1) e := by
  have hA : ∀ (r : Fin (t + 1)) p, net.oRow k false e (t + 1) u z
      (Fin.castAdd 1 (Fin.castAdd ((t + 1) * net.oP k) (finProdFinEquiv (r, p)))) =
        net.reR u z r ((net.mgrad k).l p) := fun r p => (oRow_iA k e (t + 1) u z false r p).trans (by simp)
  have hB : ∀ (r : Fin (t + 1)) p, net.oRow k false e (t + 1) u' z'
      (Fin.castAdd 1 (Fin.natAdd ((t + 1) * net.oP k) (finProdFinEquiv (r, p)))) =
        net.reR u' z' r ((net.mgrad k).r p) := fun r p => (oRow_iB k e (t + 1) u' z' false r p).trans (by simp)
  unfold oQL adLast kernStep
  rw [oRow_iC]
  simp only [hA, hB, mOuterR]

/-! ### The exact identity -/

variable {T : ℕ} {n : ℕ} {Ws : Idx (net.nMat T) n → ℝ}

/-- **The executed own update is an outer average of the program rows**: (ΔW row_(t+1)(e)/√n)_i =
    −lr_k (1/n) Σ_j oQL(R_i, R_j). -/
theorem own_eq (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) (k : Mat) (e : RE Tag Vec) (i : Fin n) :
    Ops.linear (1 / Real.sqrt n) (fun i j => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j)
      (net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i =
    -net.mlr k * ((∑ j, net.oQL k t (net.oRow k false e (t + 1) (net.aA T Ws i) (net.aZ T Ws i))
      (net.oRow k false e (t + 1) (net.aA T Ws j) (net.aZ T Ws j))) / n) := by
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
  have hs0 : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hn).ne'
  have hΔ : ∀ j, (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j =
      -(net.mlr k / Real.sqrt n) * net.kernStep k t (net.aA T Ws i) (net.aZ T Ws i) (net.aA T Ws j) (net.aZ T Ws j) :=
    fun j => by
    rw [execAt_W (fun r hr => execAt_all hwf r (by omega)) k i j, execAt_W (fun r hr => execAt_all hwf r (by omega)) k i j,
      kern_succ]
    ring
  simp only [Ops.linear_apply, hΔ, reW_exRun hwf ht, oQL_fwd, mul_assoc, ← Finset.mul_sum]
  field_simp
  rw [Real.sq_sqrt hn.le]
  ring

/-! ### The kernel is regular -/

omit [Fintype Vec] [Fintype Mat] in
/-- **The own-update kernel is a bounded Lipschitz Adam map of the products of the own and other factors, times the
    input**: of Lipschitz type (stability) and `Outer.Regular` (the limit law). -/
theorem oQL_regular (hreg : net.Reg) (k : Mat) (t : ℕ) :
    (∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (net.oQL k t) L B) ∧ ∃ B L, 0 ≤ L ∧ Outer.Regular (net.oQL k t) B L := by
  obtain ⟨B, hB0, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.meps k)) hreg.β₂pos hreg.β₂lt (hreg.meps k) (t + 1)
  obtain ⟨L, hL0, hL⟩ := AdamMlp.adS_lip (c := net.acfg (net.meps k)) hreg.β₂pos hreg.β₂lt (hreg.meps k) (t + 1)
  have hLP : 0 ≤ L * net.oP k := mul_nonneg hL0 (Nat.cast_nonneg _)
  have hUL : ∀ g g' : Fin ((t + 1) * net.oP k) → ℝ, |adLast (net.acfg (net.meps k)) t (net.oP k) g -
      adLast (net.acfg (net.meps k)) t (net.oP k) g'| ≤ L * net.oP k * ‖g - g'‖ := fun g g' => by
    refine (hL (fun r : Fin (t + 1) => ∑ p : Fin (net.oP k), g (finProdFinEquiv (r, p)))
      (fun r : Fin (t + 1) => ∑ p : Fin (net.oP k), g' (finProdFinEquiv (r, p)))).trans ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (norm_stepSum_sub_le (Fin.last t) g g') hL0
  have e : net.oQL k t = fun x y => adLast (net.acfg (net.meps k)) t (net.oP k)
      (fun s => x (Fin.castAdd 1 (Fin.castAdd ((t + 1) * net.oP k) s)) *
        y (Fin.castAdd 1 (Fin.natAdd ((t + 1) * net.oP k) s))) * y (iC (t + 1) (net.oP k)) := rfl
  rw [e]
  refine ⟨⟨L * net.oP k, B, hLP, hB0, ?_⟩, ⟨B, L * net.oP k, hLP, ?_⟩⟩
  · exact AdamMlp.adam_lipT (adLast (net.acfg (net.meps k)) t (net.oP k)) hLP hB0 (fun g => hB _) hUL
      (fun s => Fin.castAdd 1 (Fin.castAdd ((t + 1) * net.oP k) s))
      (fun s => Fin.castAdd 1 (Fin.natAdd ((t + 1) * net.oP k) s)) (iC (t + 1) (net.oP k))
  · exact Outer.elementwise_form_regular (adLast (net.acfg (net.meps k)) t (net.oP k)) hLP (fun g => hB _) hUL
      (fun s => Fin.castAdd 1 (Fin.castAdd ((t + 1) * net.oP k) s))
      (fun s => Fin.castAdd 1 (Fin.natAdd ((t + 1) * net.oP k) s)) (iC (t + 1) (net.oP k))

/-! ### The limit -/

section Limit

variable (net T)

/-- The limit of the outer average of the own update at the own factors x: E oQL(x, R*) over the frozen ideal rows. -/
def ownLim (k : Mat) (e : RE Tag Vec) (t : ℕ) :
    (Fin ((t + 1) * net.oP k + (t + 1) * net.oP k + 1) → ℝ) → ℝ :=
  Outer.outerLim (stdPi (net.K T))
    (fun ξ => net.oRow k false e (t + 1) (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ)) (net.oQL k t)

/-- **The limit of the mean square of the own update** of matrix k at its forward use e, step t + 1: E (lr_k F(R*))²
    with F the limit outer average of the kernel `oQL` at the ideal row R*. -/
def ownStar (k : Mat) (e : RE Tag Vec) (t : ℕ) : ℝ :=
  ∫ ξ, (net.mlr k * net.ownLim T k e t
    (net.oRow k false e (t + 1) (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ))) ^ 2 ∂(stdPi (net.K T))

variable {net T}

lemma ownLim_pl (hreg : net.Reg) (k : Mat) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ) :
    ∃ L, PseudoLipschitz (net.ownLim T k e t) L 0 := by
  have hO := outerPL_star T hreg
  obtain ⟨hcont, hmom⟩ := Outer.gauss_row_regular
    (fun ξ => net.oRow k false e (t + 1) (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ))
    fun c => (net.genPL_oRow hreg k false he (t + 1) c _ _ _ (plx_uStar hreg T hO) (plx_zStar hreg T hO)).pl
  obtain ⟨B, L, -, hQ⟩ := (oQL_regular hreg k t).2
  exact ⟨_, Outer.outerLim_pl (stdPi (net.K T)) _ hcont.measurable.aemeasurable hmom hQ⟩

lemma genPL_ownLim (hreg : net.Reg) (k : Mat) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ) :
    GenPL fun u z => net.ownLim T k e t (net.oRow k false e (t + 1) u z) := fun m U Zs hU hZ => by
  obtain ⟨L, hL⟩ := ownLim_pl (T := T) hreg k he t
  exact AdamMlp.Plx.comp_vec hL fun c => net.genPL_oRow hreg k false he (t + 1) c m U Zs hU hZ

omit [Fintype Tag] [Fintype Vec] [Fintype Mat] in
lemma pl_coord_sq : ∃ L, PseudoLipschitz (fun x : Fin 1 → ℝ => x 0 ^ 2) L 1 :=
  ⟨_, (pseudoLipschitz_coord (0 : Fin 1)).sq⟩

/-- **The own-update limit.** For a forward use e of matrix k (by instruction a), the mean square of the executed own
    update ΔW row_(t+1)(e)/√n of Adam step t + 1 converges in probability to `ownStar`: the executed outer average is
    close to the same average over the ideal rows (`outer_close_vec`), whose mean square converges by the LLN. -/
theorem own_limit (hreg : net.Reg) (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, (Ops.linear (1 / Real.sqrt n)
        (fun i j => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j)
        (net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i) ^ 2) / n) (net.ownStar T k e t) := by
  have hO := outerPL_star T hreg
  have hG := good_all hreg hwf hO (consistent_star T hwf)
  have he := hreg.ins a
  have hR := hwf a
  rw [ha] at he hR
  have hClose := (rowsLLN hreg hO).outer_close_vec (R := fun d u z => net.oRow k false e (t + 1) u z d)
    (fun d => net.genPL_oRow hreg k false he (t + 1) d)
    (fun d => CQ_oRow hreg hwf hO hG (slot_lt_K ht a).le k false he hR d) (oQL_regular hreg k t).1
    (oQL_regular hreg k t).2
  obtain ⟨L, hL⟩ := pl_coord_sq
  have h := (rowsLLN hreg hO).avg_transfer_of_close (D := 1)
    (q := fun _ u z => net.mlr k * net.ownLim T k e t (net.oRow k false e (t + 1) u z))
    (fun _ => genPL_mul (genPL_const _) (genPL_ownLim hreg k he t))
    (X := fun n Ws i _ => net.mlr k * ((∑ j, net.oQL k t (net.oRow k false e (t + 1) (net.aA T Ws i) (net.aZ T Ws i))
      (net.oRow k false e (t + 1) (net.aA T Ws j) (net.aZ T Ws j))) / n))
    (fun _ => close_const_mul hClose (net.mlr k)) hL
  refine toConst_congr_pos (fun n hn Ws => ?_) h
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [own_eq hwf ht k e i]
  ring

end Limit

/-! ### Vector parameters -/

section Vec

variable (net T)

/-- The row functional of a vector own update: Σ_d Δw_(v_d) · row_(t+1)(r_d), Δw the change of Adam step t + 1. -/
def vownQ {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (u z : ℕ → ℝ) : ℝ :=
  ∑ d, (net.vparR u z (vs d) (t + 1) - net.vparR u z (vs d) t) * net.reR u z (t + 1) (rs d)

/-- **The limit of the mean square of a vector own update**: E (vownQ at the ideal row)². -/
def vownStar {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) : ℝ :=
  ∫ ξ, (net.vownQ vs rs t (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ)) ^ 2 ∂(stdPi (net.K T))

/-- **The limit of the mean of a vector own update**: E vownQ at the ideal row. -/
def vownMean {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) : ℝ :=
  ∫ ξ, net.vownQ vs rs t (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ) ∂(stdPi (net.K T))

variable {net T}

omit [Fintype Mat] in
/-- A step of Adam moves a vector parameter by at most lr times the bound of Adam's update. -/
lemma vstep_bdd (hreg : net.Reg) (v : Vec) (t : ℕ) :
    ∃ B, 0 ≤ B ∧ ∀ u z, |net.vparR u z v (t + 1) - net.vparR u z v t| ≤ B := by
  obtain ⟨B, hB0, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (t + 1)
  refine ⟨|net.vlr v| * B, mul_nonneg (abs_nonneg _) hB0, fun u z => ?_⟩
  have e : net.vparR u z v (t + 1) - net.vparR u z v t =
      -net.vlr v * AdamMlp.adS (net.acfg (net.veps v)) fun r : Fin (t + 1) => net.vOuterR u z v r := by
    rw [net.vparR_eq u z v (t + 1), net.vparR_eq u z v t, accUpd_succ]
    ring
  rw [e, abs_mul, abs_neg]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

omit [Fintype Mat] in
lemma genPL_vownQ (hreg : net.Reg) {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec}
    (hrs : ∀ d, (rs d).Reg net.Bdd) (t : ℕ) : GenPL (net.vownQ vs rs t) :=
  GenPL.fsum univ fun d _ => genPL_mul ((genPL_vparR hreg (vs d) (t + 1)).sub (genPL_vparR hreg (vs d) t))
    (net.genPL_reR hreg (t + 1) (hrs d))

/-- The vector own functional is close on the executed and the ideal rows. -/
lemma close_vownQ (hreg : net.Reg) (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) :
    net.CQ T (net.Ostar T) (net.vownQ vs rs t) := by
  have hO := outerPL_star T hreg
  have hG := good_all hreg hwf hO (consistent_star T hwf)
  refine rowClose_sum fun d => ?_
  obtain ⟨B, hB0, hB⟩ := vstep_bdd hreg (vs d) t
  have hv : ∀ s, s ≤ t + 1 → net.CQ T (net.Ostar T) fun u z => net.vparR u z (vs d) s := fun s hs =>
    CQ_vparR hreg hwf hO hG (fun b r hr => slot_lt_K (by omega) b) (fun v => vslot_lt_K T v) (vs d)
  have e : (fun u z => (net.vparR u z (vs d) (t + 1) - net.vparR u z (vs d) t) * net.reR u z (t + 1) (rs d)) =
      fun u z => net.reR u z (t + 1) (rs d) * (net.vparR u z (vs d) (t + 1) - net.vparR u z (vs d) t) :=
    funext fun u => funext fun z => mul_comm _ _
  rw [e]
  exact (rowsLLN hreg hO).rowClose_mul_bdd (CQ_reR_all hreg hwf hO hG (fun b => slot_lt_K ht b)
    (fun v => vslot_lt_K T v) (hrs d)) (rowClose_sub (hv _ le_rfl) (hv _ (by omega))) (net.genPL_reR hreg (t + 1) (hrs d))
    hB0 hB

/-- The executed vector own update at coordinate i is the program's. -/
lemma vown_eq (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec)
    {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (i : Fin n) :
    ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
      net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i =
    net.vownQ vs rs t (net.aA T Ws i) (net.aZ T Ws i) := by
  refine sum_congr rfl fun d _ => ?_
  rw [(exec_eq hwf ht Ws i).2.2, (exec_eq hwf (by omega : t ≤ T) Ws i).2.2, reW_exRun hwf ht]

lemma pl_coord_one : PseudoLipschitz (fun x : Fin 1 → ℝ => x 0) 1 1 := fun x y => by
  have h := pseudoLipschitz_coord (0 : Fin 1) x y
  simp only [pow_zero, mul_one, one_mul, pow_one] at h ⊢
  nlinarith [norm_nonneg x, norm_nonneg y, norm_nonneg (x - y)]

/-- **The vector own-update limit (mean square).** The mean square over i of Σ_d Δw_(v_d) row_(t+1)(r_d), the change
    of Adam step t + 1 of the vector parameters v_d times regular rows at the step's input, converges to `vownStar`. -/
theorem vown_limit (hreg : net.Reg) (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, (∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
        net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i) ^ 2) / n)
      (net.vownStar T vs rs t) := by
  obtain ⟨L, hL⟩ := pl_coord_sq
  have h := (rowsLLN hreg (outerPL_star T hreg)).avg_transfer (D := 1) (q := fun _ => net.vownQ vs rs t)
    (fun _ => genPL_vownQ hreg vs hrs t) (fun _ => close_vownQ hreg hwf ht vs hrs) hL
  refine toConst_congr_pos (fun n hn Ws => ?_) h
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [vown_eq hwf ht vs rs Ws i]

/-- **The vector own-update limit (mean).** The mean over i of Σ_d Δw_(v_d) row_(t+1)(r_d) converges to `vownMean`
    (the readout's own update, an average over its input). -/
theorem vown_mean_limit (hreg : net.Reg) (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i - (net.exRun T Ws t).w (vs d) i) *
        net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i) / n)
      (net.vownMean T vs rs t) := by
  have h := (rowsLLN hreg (outerPL_star T hreg)).avg_transfer (D := 1) (q := fun _ => net.vownQ vs rs t)
    (fun _ => genPL_vownQ hreg vs hrs t) (fun _ => close_vownQ hreg hwf ht vs hrs) pl_coord_one
  refine toConst_congr_pos (fun n hn Ws => ?_) h
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [vown_eq hwf ht vs rs Ws i]

/-- **The parameter change itself**: the mean square of w_(t+1) − w_t of one vector parameter converges. -/
theorem vchange_limit (hreg : net.Reg) (hwf : net.WF) {t : ℕ} (ht : t + 1 ≤ T) (v : Vec) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, ((net.exRun T Ws (t + 1)).w v i - (net.exRun T Ws t).w v i) ^ 2) / n)
      (net.vownStar T (fun _ : Fin 1 => v) (fun _ => RE.cst 1) t) := by
  refine toConst_congr_pos (fun n hn Ws => ?_) (vown_limit hreg hwf ht (fun _ : Fin 1 => v) (rs := fun _ => RE.cst 1)
    fun _ => trivial)
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  simp [reW, ev, RE.eval]

end Vec

end Net

end TensorEngine.Programs.AdamNet
