/- The NormAdam limit from the generic AdamNet limit of `net c e`: the executed output and the trained averages
   converge to their limits over the limit rows of `uStar c T Fstar Gstar`. The program's arrays (`Idx (K T + 1) n`)
   are read into the net's by `res`; the net's run from them (`progRun`) is the executed run wherever the program's
   scale is the executed one at the states of the run (`toIR_run`). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.NormAdam.Layout
import TensorEngine.Proofs.NormAdam.NetBridge
import TensorEngine.Proofs.NormAdam.Network

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open AdamNet GenX InProb AsNet AttentionAdam
open Limits (PseudoLipschitz)

/-- The trained row quantities: 0 = h1_t, 1 = x1_t (normalised activation), 2 = h2_t, 3 = v_t, 4 = δh2_t,
    5 = the gain g_t. -/
def trainQ (c : Cfg) (k : Fin 6) (t : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t, fun u z => x1 c u z t, fun u z => h2 c u z t, fun u z => vv c u z t,
    fun u z => dd c u z t, fun u z => gm c u z t] k

/-- The trained quantities of a network state at neuron i: netH1, the executed RMSNorm output, h2, the readout
    weight, δh2, the gain. -/
def stateQ (c : NormAdam.Cfg) {n : ℕ} (S : Net n) (k : Fin 6) (i : Fin n) : ℝ :=
  ![netH1 S.U x0 i, NormAdam.x1N c S i, NormAdam.h2N c S i, S.v i, NormAdam.delta2N c S i, S.g i] k

/-- The executed network's trained quantities after t steps from the program's arrays. -/
def netQ (c : NormAdam.Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (k : Fin 6) (t : ℕ) (i : Fin n) : ℝ :=
  stateQ c (run c (init c T Ws) t) k i

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE {c : Cfg} {T : ℕ} (Fs Gs : OuterFns) : KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  ⟨fun _ _ => AdamMlp.noKink_fnE _, fun _ _ => AdamMlp.noKink_fnE _⟩

namespace AsNet

variable {c : Cfg} {e : NonSmooth.PExpr 1} {T : ℕ} {n : ℕ}

/-- The program's array read from the net's. -/
abbrev res (c : Cfg) (e : NonSmooth.PExpr 1) (T : ℕ) (Ws : Idx ((net c e).nMat T) n → ℝ) : Idx (K T + 1) n → ℝ :=
  AdamNet.Net.embedArr (K_eq (c := c) (e := e) T) Ws

/-- The net's run from the program's arrays. -/
def progRun (c : Cfg) (e : NonSmooth.PExpr 1) (T : ℕ) (Ws : Idx (K T + 1) n → ℝ) (t : ℕ) : AdamNet.State Unit Vc n :=
  (net c e).run (fun _ => (initUWv T Ws).2.1) (initV (c := c) (initUWv T Ws).1 (initUWv T Ws).2.2) t

lemma initVec_res (Ws : Idx ((net c e).nMat T) n → ℝ) :
    (net c e).initVec (initV (c := c) (initUWv T (res c e T Ws)).1 (initUWv T (res c e T Ws)).2.2) =
      (net c e).initVec ((net c e).g0 T Ws) := by
  funext w
  have hn (w : Vc) (h : w ≠ gP) : (net c e).vinit w = none := by simp [net, h]
  rcases vc_cases w with rfl | rfl | rfl
  · have hf := AdamNet.Net.embedMat_succ (K_eq (c := c) (e := e) T) (k := 0) (by unfold K; omega)
    simp only [AdamNet.Net.initVec, hn _ uP_ne_gP, initV, ite_true, AdamNet.Net.g0, vslot_u, initUWv]
    rw [← hf]
    rfl
  · have hf := AdamNet.Net.embedMat_succ (K_eq (c := c) (e := e) T) (k := 1) (by unfold K; omega)
    simp only [AdamNet.Net.initVec, hn _ vP_ne_gP, initV, uP_ne_vP.symm, ite_true, ite_false, AdamNet.Net.g0, vslot_v,
      initUWv]
    rw [← hf]
    rfl
  · simp [AdamNet.Net.initVec, net]

lemma init_res (Ws : Idx ((net c e).nMat T) n → ℝ) :
    (net c e).init (fun _ => (initUWv T (res c e T Ws)).2.1)
      (initV (c := c) (initUWv T (res c e T Ws)).1 (initUWv T (res c e T Ws)).2.2) =
      (net c e).init ((net c e).W0 T Ws) ((net c e).g0 T Ws) := by
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun w => ?_)
  · show matrixInit (blk (res c e T Ws) 0) = matrixInit (blk Ws ((net c e).matIdx T ()))
    rw [← AdamNet.Net.embedMat_zero (K_eq (c := c) (e := e) T)]
    rfl
  · exact congrArg (fun g => matrixInit fun i (_ : Fin 1) => g i) (congrFun (initVec_res Ws) w)

/-- The net's run from the program's arrays (`res`) is its executed run. -/
lemma progRun_res (Ws : Idx ((net c e).nMat T) n → ℝ) (t : ℕ) :
    progRun c e T (res c e T Ws) t = (net c e).exRun T Ws t := by
  induction t with
  | zero => exact init_res Ws
  | succ t ih => exact congrArg ((net c e).step t) ih

/-! ### The program's quantities -/

/-- The row expression of the trained quantity k. -/
def selRE (c : Cfg) (e : NonSmooth.PExpr 1) (k : Fin 6) : RE Tg Vc :=
  ![.vpar uP, X1 c, .row .h2, .vpar vP, DD c e, .vpar gP] k

/-- The output moment of the net's run from the program's arrays. -/
def progOut (c : Cfg) (e : NonSmooth.PExpr 1) (T : ℕ) (Ws : Idx (K T + 1) n → ℝ) (t : ℕ) : ℝ :=
  (net c e).momW (progRun c e T Ws t).W (progRun c e T Ws t).w .f

/-- The trained quantity k at neuron i of the net's run from the program's arrays. -/
def progQ (c : Cfg) (e : NonSmooth.PExpr 1) (T : ℕ) (Ws : Idx (K T + 1) n → ℝ) (k : Fin 6) (t : ℕ) (i : Fin n) : ℝ :=
  (net c e).reW (progRun c e T Ws t).W (progRun c e T Ws t).w (selRE c e k) i

lemma reR_sel (he : ∀ x, e.eval ![x] = c.dact x) (u z : ℕ → ℝ) (t : ℕ) (k : Fin 6) :
    (net c e).reR u z t (selRE c e k) = trainQ c k t u (zs z) := by
  fin_cases k
  · exact (vparR_ug u z he t).1
  · exact reR_X1 u z he t
  · exact reR_row_h2 u z t
  · exact vparR_v u z t
  · exact reR_DD u z he t
  · exact (vparR_ug u z he t).2

/-- Where the program's scale is the executed one at the states of the run, the executed run is the net's. -/
lemma toIR_progRun (he : ∀ x, e.eval ![x] = c.dact x) (Ws : Idx (K T + 1) n → ℝ) (t : ℕ)
    (hs : ∀ s < t, ScaleOK c (run c.toCfg (init c.toCfg T Ws) s)) :
    toIR (run c.toCfg (init c.toCfg T Ws) t) = progRun c e T Ws t :=
  toIR_run he _ _ _ t hs

/-- The u-parameter row of a state is its h1. -/
lemma reW_h1 (S : NormAdam.Net n) (i : Fin n) :
    (net c e).reW (toIR S).W (toIR S).w (selRE c e 0) i = netH1 S.U x0 i :=
  (w_u S i).trans (h1_x0 S i).symm

lemma reW_sel (he : ∀ x, e.eval ![x] = c.dact x) (S : NormAdam.Net n) (hs : ScaleOK c S) (k : Fin 6) (i : Fin n) :
    (net c e).reW (toIR S).W (toIR S).w (selRE c e k) i = stateQ c.toCfg S k i := by
  fin_cases k
  · exact reW_h1 S i
  · exact reW_x1 S hs i
  · exact congrFun (reW_h2 S hs) i
  · exact w_v S i
  · exact reW_dd S hs he i
  · exact w_g S i

/-- The program's trained quantity of the net's run is the trained quantity of the program row of its executed
    arrays. -/
lemma progQ_res (he : ∀ x, e.eval ![x] = c.dact x) {t : ℕ} (ht : t ≤ T) (Ws : Idx ((net c e).nMat T) n → ℝ)
    (k : Fin 6) (i : Fin n) :
    progQ c e T (res c e T Ws) k t i = trainQ c k t ((net c e).aA T Ws i) (zs ((net c e).aZ T Ws i)) := by
  rw [progQ, progRun_res, AdamNet.Net.reW_exRun net_wf ht, reR_sel he]

/-- The executed h1 is the program's wherever the program's scale is the executed one at the earlier states. -/
lemma netH1_prog (he : ∀ x, e.eval ![x] = c.dact x) (Ws : Idx (K T + 1) n → ℝ) (t : ℕ)
    (hs : ∀ s < t, ScaleOK c (run c.toCfg (init c.toCfg T Ws) s)) (i : Fin n) :
    netH1 (run c.toCfg (init c.toCfg T Ws) t).U x0 i = progQ c e T Ws 0 t i := by
  rw [progQ, ← toIR_progRun he Ws t hs]
  exact (reW_h1 _ i).symm

/-- The moment of the activations of a net state is the average of the squares of its h1 row's activations. -/
lemma momW_mu_prog (R : AdamNet.State Unit Vc n) :
    (net c e).momW R.W R.w .mu = (∑ i, c.act ((net c e).reW R.W R.w (selRE c e 0) i) ^ 2) / n := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .mu) (e := A1 c) (e' := A1 c) rfl]
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  show c.act (R.w uP i) * c.act (R.w uP i) = _
  rw [sq]
  rfl

section Limit

variable (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x)
  (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hdb hl hde

omit hk in
lemma reg_net : (net c e).RegPW := net_reg hc hl.wf (kerPW_of hdb hl hde)

lemma regSel (k : Fin 6) : (selRE c e k).RegPW (net c e).Bdd := by
  fin_cases k
  · trivial
  · exact regX1 hc
  · trivial
  · trivial
  · exact regDD hc hl.wf (kerPW_of hdb hl hde)
  · trivial

include hk

omit hc hdb hl in
lemma noAtom_star : (net c e).NoAtom T ((net c e).Ostar T) := by
  rw [← ofPair_star hde T]
  exact noAtom_ab hde T _ _ hk

omit hc hdb hl hk in
/-- The limit rows of the net are the program's. -/
lemma star_ab (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K T) → ℝ) (hξ : eg ξ = eg ξ') :
    (net c e).uStar T ((net c e).Ostar T) ξ = uStar c T (Fstar c T) (Gstar c T) ξ' ∧
      zs ((net c e).zStar T ((net c e).Ostar T) ξ) = zStar c T (Fstar c T) (Gstar c T) ξ' := by
  rw [← ofPair_star hde T]
  exact ⟨(limit_ab hde T _ _ ξ ξ' hξ).1, zStar_ab hde T _ _ ξ ξ' hξ⟩

omit hc hdb hl hk in
lemma mStar_eq : (net c e).mStar T ((net c e).Ostar T) = mStar c T (Fstar c T) (Gstar c T) := by
  rw [← ofPair_star hde T]
  exact (limit_ab hde T (Fstar c T) (Gstar c T) (fun _ => 0) (fun _ => 0) (funext fun b => by simp [eg])).2

omit hk in
/-- The net's stored limit moment of instruction j is E[ψ_j] over the program's limit rows. -/
lemma mStar_net {j : ℕ} (hj : j < K T) :
    (net c e).mStar T ((net c e).Ostar T) j =
      ∫ ξ, psiRow c j (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) ∂(stdPi (K T)) := by
  have hreg := reg_net hc hdb hl hde
  have hj' : j < (net c e).K T := by
    rw [K_eq (e := e) T]
    exact hj
  rw [AdamNet.Net.mStar_int net_wf hreg (AdamNet.Net.outerPL_star T hreg) hj']
  refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
  obtain ⟨hu, hz⟩ := star_ab hde ξ ξ' hξ
  rw [psiR_eq _ _ hde, hu, hz]

omit hk in
/-- **The stored limit moment of instruction j** is E[ψ_j] over the program's limit rows. -/
lemma mStar_psi {j : ℕ} (hj : j < K T) :
    mStar c T (Fstar c T) (Gstar c T) j =
      ∫ ξ, psiRow c j (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) ∂(stdPi (K T)) := by
  rw [← mStar_eq hde, mStar_net hc hdb hl hde hj]

omit hk in
/-- The stored limit moment of the output instruction is E[v*_t act(h2*_t)]. -/
lemma mStar_out {t : ℕ} (ht : t ≤ T) :
    mStar c T (Fstar c T) (Gstar c T) (oI t) =
      ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T)) := by
  rw [mStar_psi hc hdb hl hde (oI_lt_K ht)]
  simp_rw [psiRow_oI]

omit hk in
/-- The stored limit moment μ*_t (what the limit program's scale reads) is E[act(h1*_t)²]. -/
lemma mStar_mu {t : ℕ} (ht : t ≤ T) :
    mStar c T (Fstar c T) (Gstar c T) (muI t)
      = ∫ ξ, aa c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t ^ 2 ∂(stdPi (K T)) := by
  rw [mStar_psi hc hdb hl hde (muI_lt_K ht)]
  simp_rw [psiRow_muI]

/-- **The program's moment of instruction b after t ≤ T steps converges in probability** to its stored limit. -/
theorem prog_mom_limit {t : ℕ} (ht : t ≤ T) (b : Tg) :
    CvP (matsLaw (K T + 1)) (fun _ Ws => (net c e).momW (progRun c e T Ws t).W (progRun c e T Ws t).w b)
      ((net c e).momR ((net c e).mStar T ((net c e).Ostar T)) t b) := by
  have hreg := reg_net hc hdb hl hde
  have hno := noAtom_star hde hk
  refine toConst_reindex (AdamNet.Net.embedMat_injective (K_eq (e := e) T)) (fun n Ws => ?_)
    (fun n => AdamNet.Net.measurable_exMom hreg T t b) (AdamNet.Net.mom_limit hreg net_wf hno ht b)
  show (net c e).momW (progRun c e T (res c e T Ws) t).W (progRun c e T (res c e T Ws) t).w b = _
  rw [progRun_res]

/-- **The program's output after t ≤ T steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem prog_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    CvP (matsLaw (K T + 1)) (fun _ Ws => progOut c e T Ws t)
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  rw [← mStar_out hc hdb hl hde ht, ← mStar_eq hde]
  simpa only [AdamNet.Net.momR, ins_f, slot_f, progOut] using prog_mom_limit hc hdb hl hde hk ht .f

/-- **The program's activation moment μ_t (t ≤ T) converges in probability** to the stored limit moment μ*_t. -/
theorem prog_mu_limit {t : ℕ} (ht : t ≤ T) :
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, c.act (progQ c e T Ws 0 t i) ^ 2) / n)
      (mStar c T (Fstar c T) (Gstar c T) (muI t)) := by
  rw [← mStar_eq hde]
  simpa only [AdamNet.Net.momR, ins_mu, slot_mu, momW_mu_prog, progQ] using prog_mom_limit hc hdb hl hde hk ht .mu

omit hc hdb hl in
lemma sitesSel {t : ℕ} (ht : t ≤ T) (k : Fin 6) :
    (selRE c e k).Sites ((net c e).SiteNA T ((net c e).Ostar T) t) := by
  have h2s := siteNA_h2 hde hk ht
  rw [ofPair_star hde T] at h2s
  fin_cases k
  all_goals trivial

/-- **Every degree-1 pseudo-Lipschitz average of the program's trained quantities (t ≤ T) converges in probability**
    to its expectation over the limit rows. -/
theorem prog_pw_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    CvP (matsLaw (K T + 1))
      (fun n Ws => (∑ i, f fun d => progQ c e T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  have hreg := reg_net hc hdb hl hde
  have hno := noAtom_star hde hk
  let sel' : Fin D → RE Tg Vc × ℕ := fun d => (selRE c e (sel d).1, (sel d).2)
  have hlim := AdamNet.Net.avg_limit_sites hreg net_wf hno sel' (fun d => ⟨regSel hc hdb hl hde _, hsel d⟩)
    (fun d => sitesSel hde hk (hsel d) _) hf
  rw [integral_stdPi_cast (K_eq (e := e) T) _ (fun ξ' => f fun d => trainQ c (sel d).1 (sel d).2
      (uStar c T (Fstar c T) (Gstar c T) ξ') (zStar c T (Fstar c T) (Gstar c T) ξ')) (fun ξ ξ' hξ => ?_)] at hlim
  · refine toConst_reindex (AdamNet.Net.embedMat_injective (K_eq (e := e) T)) (fun n Ws => ?_)
      (fun n => ?_) hlim
    · refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => congrArg f (funext fun d => ?_))
      show (net c e).reW (progRun c e T (res c e T Ws) (sel d).2).W (progRun c e T (res c e T Ws) (sel d).2).w
        (selRE c e (sel d).1) i = (net c e).reW ((net c e).exRun T Ws (sel d).2).W ((net c e).exRun T Ws (sel d).2).w
          (selRE c e (sel d).1) i
      rw [progRun_res]
    · exact (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp (measurable_pi_iff.2 fun d =>
        AdamNet.Net.measurable_exRow hreg T (sel' d).2 (regSel hc hdb hl hde _) i)).div_const _
  · obtain ⟨hu, hz⟩ := star_ab hde ξ ξ' hξ
    refine congrArg f (funext fun d => ?_)
    rw [reR_sel hde, hu, hz]

end Limit

section Outer

lemma norm_ext {t : ℕ} (a : Fin t → ℝ) : ‖ext (c := c) (e := e) a‖ = ‖a‖ :=
  le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg a)).2 fun i => norm_le_pi_norm a _)
    ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun r =>
      norm_le_pi_norm (ext (c := c) (e := e) a) ⟨r, lt_of_lt_of_eq r.isLt (by rw [oP_eq, Nat.mul_one])⟩)

lemma pl_ext {t : ℕ} {f : (Fin (t * (net c e).oP ()) → ℝ) → ℝ} {L : ℝ} (h : PseudoLipschitz f L 0) :
    PseudoLipschitz (fun a : Fin t → ℝ => f (ext a)) L 0 := fun a b => by
  have := h (ext a) (ext b)
  have hn : ‖(ext a : Fin (t * (net c e).oP ()) → ℝ) - ext b‖ = ‖a - b‖ := norm_ext (a - b)
  simpa only [pow_zero, mul_one, hn] using this

lemma pl_own {t : ℕ} {g : (Fin t → ℝ) → ℝ} {L : ℝ} (h : PseudoLipschitz g L 0) :
    PseudoLipschitz (fun x : Fin (t * (net c e).oP ()) → ℝ => g (own x)) L 0 := fun x x' => by
  have := h (own x) (own x')
  have hn : ‖own x - own x'‖ = ‖x - x'‖ := (norm_ext (c := c) (e := e) (own x - own x')).symm
  simpa only [pow_zero, mul_one, hn] using this

/-- **The limit outer functions are Lipschitz**, for act' a well-formed piecewise expression e (act' may be
    unbounded): `AdamNet.Net.outerPL_star` on the network's net. -/
theorem outerPL_star (hc : RegA c) (hw : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) :
    AdamMlp.OuterPL (Fstar c T) ∧ AdamMlp.OuterPL (Gstar c T) := by
  have hO := AdamNet.Net.outerPL_star T (net_reg (ker := fun _ => True) hc hw trivial)
  have hx := ofPair_star hde T
  refine ⟨fun t => ?_, fun t => ?_⟩
  · obtain ⟨L, hL⟩ := hO .h2 () t
    refine ⟨L, ?_⟩
    have : Fstar c T t = fun a => (net c e).Ostar T .h2 () t (ext a) := funext fun a => by
      rw [← hx]
      rfl
    rw [this]
    exact pl_ext hL
  · obtain ⟨L, hL⟩ := hO .d1 () t
    refine ⟨L, ?_⟩
    have : Gstar c T t = fun a => (net c e).Ostar T .d1 () t (ext a) := funext fun a => by
      rw [← hx]
      rfl
    rw [this]
    exact pl_ext hL

end Outer

/-- The net's outer functions of a Lipschitz pair are Lipschitz. -/
lemma outerPL_ofPair {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs) :
    (net c e).OuterPL (ofPair Fs Gs) := fun a k t => by
  cases k
  obtain ⟨LF, hLF⟩ := hF t
  obtain ⟨LG, hLG⟩ := hG t
  cases a
  all_goals first
    | exact ⟨LF, pl_own hLF⟩
    | exact ⟨LG, pl_own hLG⟩
    | exact ⟨0, fun x x' => by simp [ofPair]⟩

end AsNet

section Ideal

variable {c : Cfg}

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row): the net's
    (`AdamNet.Net.jointPL_idealPhi`, act' the step-free expression `fnE act' (var 0)`). -/
theorem jointPL_idealPhi (hc : Reg c) {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs) :
    JointPL (idealPhi c Fs Gs) := by
  have hreg : (net c (NonSmooth.fnE c.dact (.var 0))).Reg := net_reg hc.regA
    (AdamMlp.lipWF_fnE hc.dact).wf ⟨AdamNet.kerPW_of hc.dactB (AdamMlp.lipWF_fnE hc.dact) (fun _ => rfl),
      fun i => by fin_cases i; exact trivial⟩
  have hφ : (net c (NonSmooth.fnE c.dact (.var 0))).idealPhi (ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (idealPhi_ab (fun _ => rfl) Fs Gs)
  exact hφ ▸ AdamNet.Net.jointPL_idealPhi hreg (outerPL_ofPair hF hG)

end Ideal

/-! ### The network -/

section Net

variable {c : NormAdam.Cfg} {T : ℕ} {n : ℕ} {e : NonSmooth.PExpr 1}

/-- The executed network's trained quantities are the program's, where the program's scale is the executed one at
    the states up to t. -/
lemma netQ_prog {p : Cfg} (he : ∀ x, e.eval ![x] = p.dact x) (Ws : Idx (K T + 1) n → ℝ) (k : Fin 6) (t : ℕ) (i : Fin n)
    (hs : ∀ s ≤ t, AsNet.ScaleOK p (run p.toCfg (init p.toCfg T Ws) s)) :
    netQ p.toCfg T Ws k t i = AsNet.progQ p e T Ws k t i := by
  have h := AsNet.toIR_progRun (c := p) (e := e) he Ws t fun s hst => hs s hst.le
  rw [AsNet.progQ, ← h]
  exact (AsNet.reW_sel he _ (hs t le_rfl) k i).symm

lemma outN_prog {p : Cfg} (he : ∀ x, e.eval ![x] = p.dact x) (Ws : Idx (K T + 1) n → ℝ) (t : ℕ)
    (hs : ∀ s ≤ t, AsNet.ScaleOK p (run p.toCfg (init p.toCfg T Ws) s)) :
    NormAdam.outN p.toCfg (run p.toCfg (init p.toCfg T Ws) t) = AsNet.progOut p e T Ws t := by
  have h := AsNet.toIR_progRun (c := p) (e := e) he Ws t fun s hst => hs s hst.le
  rw [AsNet.progOut, ← h]
  exact (AsNet.momW_f _ (hs t le_rfl)).symm

variable (hc : AdamMlp.RegA c.adam) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hd : Lip c.dact) (hεN : 0 < c.εNorm)
  (hk : KinkFree (c : Cfg) T e (Fstar c T) (Gstar c T))
include hc hb he hde hεN hk

/-- **The executed output after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_t)]. -/
theorem norm_adam_pw_out_limit {t : ℕ} (ht : t ≤ T) :
    CvP (matsLaw (K T + 1)) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) := by
  have h := AsNet.prog_pw_out_limit (regA_ofNet hc hεN) hb he hde hk ht
  have hf : (fun (n : ℕ) (Ws : Idx (K T + 1) n → ℝ) => NormAdam.outN c (run c (init c T Ws) t)) =
      fun _ Ws => AsNet.progOut (c : Cfg) e T Ws t :=
    funext fun n => funext fun Ws => outN_prog (p := (c : Cfg)) hde Ws t fun s _ => scaleOK_ofNet c _
  rw [hf]
  exact h

/-- **Every degree-1 pseudo-Lipschitz average of the network's trained quantities after t ≤ T executed Adam steps
    converges in probability** to its expectation over the limit rows. -/
theorem norm_adam_pw_net_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) := by
  have h := AsNet.prog_pw_avg_limit (regA_ofNet hc hεN) hb he hde hk sel hsel hf
  have hf' : (fun (n : ℕ) (Ws : Idx (K T + 1) n → ℝ) =>
        (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n) =
      fun (n : ℕ) (Ws : Idx (K T + 1) n → ℝ) =>
        (∑ i, f fun d => AsNet.progQ (c : Cfg) e T Ws (sel d).1 (sel d).2 i) / n :=
    funext fun n => funext fun Ws => congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => congrArg f (funext fun d =>
      netQ_prog (p := (c : Cfg)) hde Ws _ _ i fun s _ => scaleOK_ofNet c _))
  rw [hf']
  exact h

omit he hde hk
include hd

/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem norm_adam_out_limit {t : ℕ} (ht : t ≤ T) :
    CvP (matsLaw (K T + 1)) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))) :=
  norm_adam_pw_out_limit hc hb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) hεN (kinkFree_fnE _ _) ht

/-- **A Lipschitz act'**: every degree-1 pseudo-Lipschitz average of the network's trained quantities converges. -/
theorem norm_adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))) :=
  norm_adam_pw_net_avg_limit hc hb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) hεN (kinkFree_fnE _ _) sel hsel hf

end Net

end TensorEngine.Programs.NormAdamExec
