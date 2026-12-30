/- The batch Adam limit, from the generic AdamNet limit of the encoding: the executed output and the trained
   averages converge to their limits over the limit rows of `uStar c T Fstar Gstar`. -/
import TensorEngine.Proofs.AdamBatch.NetRun
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.NetLaw.Transport

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open AdamNet GenX InProb AsNet
open Limits (PseudoLipschitz)

variable {d : ℕ}

/-- The trained row quantities of slot (t, b): 0 = h1_(t,b), 1 = x1_(t,b), 2 = h2_(t,b), 3 = v_t (any b),
    4 = δh2_(t,b). -/
def trainQ (c : Cfg d) (k : Fin 5) (t b : ℕ) : (ℕ → ℝ) → (ℕ → ℝ) → ℝ :=
  ![fun u z => h1 c u z t b, fun u z => x1 c u z t b, fun u z => h2 c u z t b, fun u z => vv c u z t,
    fun u z => dd c u z t b] k

/-- A selectable trained quantity of a network state on sample `b`. -/
def netQState (c : Cfg d) {n : ℕ} (S : Net n d) (k : Fin 5) (b : ℕ) (i : Fin n) : ℝ :=
  ![BatchLimit.netH1 S.U (c.xs b) i, c.act (BatchLimit.netH1 S.U (c.xs b) i),
    BatchLimit.netH2 c.act S.W S.U (c.xs b) i, S.v i,
    BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i] k

/-- The executed network's trained quantities after t steps on x_b, at neuron i. -/
def netQ (c : Cfg d) (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ) (k : Fin 5) (t b : ℕ) (i : Fin n) : ℝ :=
  netQState c (run c (init c T Ws) t) k b i

/-- A Lipschitz act' as an expression has no kink. -/
lemma kinkFree_fnE {c : Cfg d} {T : ℕ} (Fs Gs : OuterFns c.B) :
    KinkFree c T (NonSmooth.fnE c.dact (.var 0)) Fs Gs :=
  fun _ _ => ⟨fun _ _ => AdamMlp.noKink_fnE _, fun _ _ => AdamMlp.noKink_fnE _⟩

/-- The row expression of the trained quantity k on sample b. -/
def selRE (c : Cfg d) (e : NonSmooth.PExpr 1) (k : Fin 5) (b : Fin c.B) : RE (Tg c) (Vc d) :=
  ![H1 c b, .lip c.act (H1 c b), .row (h2T c b), .vpar rdV, DD c e b] k

variable {c : Cfg d} {e : NonSmooth.PExpr 1} {T : ℕ}

lemma reW_sel {n : ℕ} (he : ∀ x, e.eval ![x] = c.dact x) (S : Net n d) (k : Fin 5) (b : Fin c.B) (i : Fin n) :
    (net c e).reW (toIR S).W (toIR S).w (selRE c e k b) i = netQState c S k b i := by
  fin_cases k
  · exact reW_h1 S b i
  · exact congrArg c.act (reW_h1 S b i)
  · exact congrFun (reW_h2 S b) i
  · exact w_rd S i
  · exact reW_dd S he b i

lemma reR_sel (he : ∀ x, e.eval ![x] = c.dact x) (u z : ℕ → ℝ) (t : ℕ) (k : Fin 5) (b : Fin c.B) :
    (net c e).reR u z t (selRE c e k b) = trainQ c k t b u (zs d z) := by
  fin_cases k
  · simp [selRE, trainQ, reR_h1, h1, vparR_col he]
  · exact reR_x1 u z t he b
  · exact reR_row_h2 u z t b
  · exact vparR_rd u z t
  · exact reR_dd u z t he b

section Outer

private lemma pl_div {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} (hL : PseudoLipschitz f L 0) {r : ℝ} (hr : 0 < r) :
    PseudoLipschitz (fun x => f fun i => x i / r) (L / r) 0 := by
  intro u u'
  have h := hL (fun i => u i / r) (fun i => u' i / r)
  have hn : ‖(fun i => u i / r) - fun i => u' i / r‖ = ‖u - u'‖ / r := by
    rw [show ((fun i => u i / r) - fun i => u' i / r) = r⁻¹ • (u - u') from by
      ext i
      simp [div_eq_inv_mul, mul_sub], norm_smul, norm_inv, Real.norm_eq_abs, abs_of_pos hr]
    ring
  simp only [pow_zero, mul_one, hn] at h ⊢
  have h' : L * (‖u - u'‖ / r) = L / r * ‖u - u'‖ := by ring
  linarith [h]

/-- **The limit outer functions are Lipschitz**, for act' a well-formed piecewise expression e (act' may be
    unbounded): `AdamNet.Net.outerPL_star` on the batch net. -/
theorem outerPL_star (hc : RegA c) (hw : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) :
    OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have hO := AdamNet.Net.outerPL_star T (net_reg (ker := fun _ => True) hc hw trivial)
  have hB : (0 : ℝ) < c.B := Nat.cast_pos.2 c.Bpos
  refine ⟨fun t b hb => ?_, fun t b hb => ?_⟩
  · obtain ⟨L, hL⟩ := hO (h2T c ⟨b, hb⟩) () t
    rw [← ofPair_star hde T] at hL
    have hF : Fstar c T t b = ofPair (e := e) (Fstar c T) (Gstar c T) (h2T c ⟨b, hb⟩) () t :=
      funext fun x => (ofPair_h2 (e := e) (Fstar c T) (Gstar c T) ⟨b, hb⟩ t x).symm
    exact ⟨L, by
      rw [hF]
      exact hL⟩
  · obtain ⟨L, hL⟩ := hO (d1T c ⟨b, hb⟩) () t
    rw [← ofPair_star hde T] at hL
    have hG : Gstar c T t b = fun x => ofPair (e := e) (Fstar c T) (Gstar c T) (d1T c ⟨b, hb⟩) () t
        (fun i => x i / c.B) := funext fun x => by
      have := ofPair_d1 (e := e) (Fstar c T) (Gstar c T) ⟨b, hb⟩ t (fun i => x i / c.B)
      have hx : (fun i => x i / c.B * c.B) = x := funext fun i => div_mul_cancel₀ _ hB.ne'
      rw [hx] at this
      exact this.symm
    exact ⟨L / c.B, by
      rw [hG]
      exact pl_div hL hB⟩

end Outer

section Limit

variable (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x)
  (hk : KinkFree c T e (Fstar c T) (Gstar c T))
include hc hdb hl hde hk

omit hk in
lemma reg_net : (net c e).RegPW := net_reg hc hl.wf (kerPW_of hdb hl hde)

omit hk in
lemma regSel (k : Fin 5) (b : Fin c.B) : (selRE c e k b).RegPW (net c e).Bdd := by
  fin_cases k
  · exact regH1 b
  · exact ⟨hc.act, regH1 b⟩
  · trivial
  · trivial
  · exact regDD hc hl.wf (kerPW_of hdb hl hde) b

omit hc hdb hl in
lemma noAtom_star : (net c e).NoAtom T ((net c e).Ostar T) := by
  rw [← ofPair_star hde T]
  exact noAtom_ab hde T _ _ hk

omit hc hdb hl hk in
/-- The limit rows of the net are AdamBatch's. -/
lemma star_ab (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K c.B d T) → ℝ) (hξ : eg ξ = eg ξ') :
    (net c e).uStar T ((net c e).Ostar T) ξ = uStar c T (Fstar c T) (Gstar c T) ξ' ∧
      zs d ((net c e).zStar T ((net c e).Ostar T) ξ) = zStar c T (Fstar c T) (Gstar c T) ξ' := by
  rw [← ofPair_star hde T]
  exact ⟨(limit_ab hde T _ _ ξ ξ' hξ).1, zStar_ab hde T _ _ ξ ξ' hξ⟩

/-- **The executed output on x_b after t ≤ T μP Adam steps converges in probability** to E[v*_t act(h2*_(t,b))]. -/
theorem adam_pw_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) := by
  have hreg := reg_net hc hdb hl hde
  have hno := noAtom_star hde hk
  have hO := AdamNet.Net.outerPL_star T hreg
  let b' : Fin c.B := ⟨b, hb⟩
  have hL : (net c e).momR ((net c e).mStar T ((net c e).Ostar T)) t (oT c b') =
      ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T)) := by
    have hj : oI c.B d t b' < (net c e).K T := by
      rw [K_eq (e := e) T]
      exact oI_lt_K ht hb
    simp only [AdamNet.Net.momR, ins_o, slot_o]
    rw [AdamNet.Net.mStar_int net_wf hreg hO hj]
    refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
    obtain ⟨hu, hz⟩ := star_ab hde ξ ξ' hξ
    rw [psiR_eq, hu, hz, psiRow_oI c hb]
  rw [← hL]
  refine toConst_reindex (AdamNet.Net.embedMat_injective (K_eq (e := e) T)) (fun n Ws => ?_)
    (fun n => AdamNet.Net.measurable_exMom hreg T t (oT c b')) (AdamNet.Net.mom_limit hreg net_wf hno ht (oT c b'))
  show BatchLimit.netOut c.act (run c (init c T (res c e T Ws)) t).W _ _ _ = _
  rw [← run_toIR hde Ws t]
  exact (momW_o _ b').symm

omit hc hdb hl in
lemma sitesSel {t : ℕ} (ht : t ≤ T) (k : Fin 5) (b : Fin c.B) :
    (selRE c e k b).Sites ((net c e).SiteNA T ((net c e).Ostar T) t) := by
  have h2s := siteNA_h2 hde hk ht b
  rw [ofPair_star hde T] at h2s
  fin_cases k
  · exact fun _ => trivial
  · exact fun _ => trivial
  all_goals first | trivial | exact ⟨h2s, trivial, trivial⟩

/-- **The network's own trained quantities**: every degree-1 pseudo-Lipschitz average of BatchLimit.netH1,
    act(BatchLimit.netH1), BatchLimit.netH2, v, BatchLimit.netDelta2 (on the training inputs x_b) after t ≤ T executed
    Adam steps converges in probability to its expectation over the limit rows. -/
theorem adam_pw_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) := by
  have hreg := reg_net hc hdb hl hde
  have hno := noAtom_star hde hk
  let bb : Fin D → Fin c.B := fun e' => ⟨(sel e').2.2, hselB e'⟩
  let sel' : Fin D → RE (Tg c) (Vc d) × ℕ := fun e' => (selRE c e (sel e').1 (bb e'), (sel e').2.1)
  have hlim := AdamNet.Net.avg_limit_sites hreg net_wf hno sel' (fun e' => ⟨regSel hc hdb hl hde _ _, hsel e'⟩)
    (fun e' => sitesSel hde hk (hsel e') _ _) hf
  rw [integral_stdPi_cast (K_eq (e := e) T) _ (fun ξ' => f fun e' => trainQ c (sel e').1 (sel e').2.1 (sel e').2.2
      (uStar c T (Fstar c T) (Gstar c T) ξ') (zStar c T (Fstar c T) (Gstar c T) ξ')) (fun ξ ξ' hξ => ?_)] at hlim
  · refine toConst_reindex (AdamNet.Net.embedMat_injective (K_eq (e := e) T)) (fun n Ws => ?_)
      (fun n => ?_) hlim
    · refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => congrArg f (funext fun e' => ?_))
      show netQState c (run c (init c T (res c e T Ws)) (sel e').2.1) (sel e').1 (sel e').2.2 i =
        (net c e).reW ((net c e).exRun T Ws (sel e').2.1).W ((net c e).exRun T Ws (sel e').2.1).w
          (selRE c e (sel e').1 (bb e')) i
      rw [← run_toIR hde Ws (sel e').2.1]
      exact (reW_sel hde _ _ (bb e') i).symm
    · exact (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp (measurable_pi_iff.2 fun e' =>
        AdamNet.Net.measurable_exRow hreg T (sel' e').2 (regSel hc hdb hl hde _ _) i)).div_const _
  · obtain ⟨hu, hz⟩ := star_ab hde ξ ξ' hξ
    refine congrArg f (funext fun e' => ?_)
    rw [reR_sel hde, hu, hz]

omit hk hl hde

variable (hd : Lip c.dact)
include hd

/-- **A Lipschitz act'**: the executed output converges (act need not be bounded). -/
theorem adam_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) :
    ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))) :=
  adam_pw_out_limit hc hdb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) ht hb

/-- **A Lipschitz act'**: every degree-1 pseudo-Lipschitz average of the network's trained quantities converges. -/
theorem adam_net_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))) :=
  adam_pw_net_avg_limit hc hdb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) (kinkFree_fnE _ _) sel hsel hselB hf

end Limit

/-- `outerPL_star` for a Lipschitz act' (the step-free expression `fnE act' (var 0)`). -/
theorem Reg.outerPL_star (hc : Reg c) (T : ℕ) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) :=
  AdamBatch.outerPL_star (e := NonSmooth.fnE c.dact (.var 0)) hc.regA (AdamMlp.lipWF_fnE hc.dact).wf
    (fun _ => rfl) (T := T)

end TensorEngine.Programs.AdamBatch
