/- The executed batch Adam run is the net's executed run (`run_toIR`), through `toIR`: U's columns and v are the net's
   vector parameters, W its matrix. The net is regular (`net_reg`), so the batch ideal program is jointly
   pseudo-Lipschitz (`jointPL_idealPhi`, the net's through `idealPhi_ab`). -/
import TensorEngine.Proofs.AdamBatch.NetBridge

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX AttentionAdam
open Limits (PseudoLipschitz)

variable {d : ℕ} {c : Cfg d} {e : NonSmooth.PExpr 1} {n : ℕ}

/-- The network's Adam state as the net's. -/
def toIR (S : AdamBatch.Net n d) : AdamNet.State Unit (Vc d) n where
  mat := fun _ => ⟨S.W, S.mW, S.wW⟩
  vec := fun v => if h : (Fintype.equivFin (Vc d) v : ℕ) < d then
      ⟨fun i _ => S.U i ⟨_, h⟩, fun i _ => S.mU i ⟨_, h⟩, fun i _ => S.wU i ⟨_, h⟩⟩
    else ⟨fun i _ => S.v i, fun i _ => S.mv i, fun i _ => S.wv i⟩

variable (S : AdamBatch.Net n d)

lemma w_col (j : Fin d) (i : Fin n) : (toIR S).w (colV j) i = S.U i j := by
  have h : (Fintype.equivFin (Vc d) (colV j) : ℕ) < d := by simp [colV]
  simp [toIR, AdamNet.State.w, h, colV]

lemma w_rd (i : Fin n) : (toIR S).w (rdV (d := d)) i = S.v i := by
  have h : ¬ (Fintype.equivFin (Vc d) (rdV (d := d)) : ℕ) < d := by simp [rdV]
  simp [toIR, AdamNet.State.w, h]

local notation "ℛ" => AdamNet.Net.reW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))

lemma reW_h1 (b : Fin c.B) (i : Fin n) : ℛ (H1 c b) i = BatchLimit.netH1 S.U (c.xs b) i := by
  show (net c e).reW _ _ (.sum _) i = _
  rw [AdamNet.Net.reW_sum]
  simp only [BatchLimit.netH1, Ops.linear_apply, mul_one]
  exact Finset.sum_congr rfl fun j _ => by
    show c.xs b j * (toIR S).w (colV j) i = _
    rw [w_col, mul_comm]

lemma reW_h2 (b : Fin c.B) : ℛ (.row (h2T c b)) = BatchLimit.netH2 c.act S.W S.U (c.xs b) := by
  rw [AdamNet.Net.reW_row_fwd _ _ net_wf (a := h2T c b) (k := ()) (ins_h2 b)]
  refine congrArg (Ops.linear (1 / Real.sqrt n) S.W) (funext fun j => ?_)
  exact congrArg c.act (reW_h1 S b j)

lemma momW_o (b : Fin c.B) :
    AdamNet.Net.momW (net c e) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) (oT c b) =
      BatchLimit.netOut c.act S.W S.U S.v (c.xs b) := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (ins_o b)]
  have h2 : ∀ i, ℛ (.lip c.act (.row (h2T c b))) i = c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) :=
    fun i => congrArg c.act (congrFun (reW_h2 S b) i)
  simp only [BatchLimit.netOut, Ops.linear_apply]
  show (∑ i, (toIR S).w rdV i * ℛ (.lip c.act (.row (h2T c b))) i) / n = _
  simp only [h2, w_rd]
  rw [div_eq_mul_inv, one_div]

variable (he : ∀ x, e.eval ![x] = c.dact x)
include he

lemma reW_dd (b : Fin c.B) (i : Fin n) :
    ℛ (DD c e b) i = BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i := by
  show e.eval ![ℛ (.row (h2T c b)) i] * (c.dl b (AdamNet.Net.momW (net c e) _ _ (oT c b)) *
    (toIR S).w rdV i) = _
  rw [he, momW_o, congrFun (reW_h2 S b) i, w_rd]
  simp only [BatchLimit.netDelta2]
  ring

lemma reW_d1 (b : Fin c.B) :
    ℛ (.row (d1T c b)) = BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) := by
  rw [AdamNet.Net.reW_row_bwd _ _ net_wf (a := d1T c b) (k := ()) (ins_d1 b)]
  exact congrArg (Ops.linearT (1 / Real.sqrt n) S.W) (funext (reW_dd S he b))

omit he in
lemma vOuterW_eq {v : Vc d} {g : Outer (Tg c) (Vc d)} (h : (net c e).vgrad v = g) (i : Fin n) :
    (net c e).vOuterW (toIR S).W (toIR S).w v i = ∑ p : Fin g.P, ℛ (g.l p) i * ℛ (g.r p) i := by
  subst h
  rfl

lemma gradW_eq (i j : Fin n) :
    (net c e).mOuterW (toIR S).W (toIR S).w () i j / (n * Real.sqrt n) =
      gradW c.act c.dact c.B c.xs c.dl S.W S.U S.v i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  have hB := B_ne c
  have h : (net c e).mOuterW (toIR S).W (toIR S).w () i j =
      ∑ b ∈ range c.B, (BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i *
        (1 / (c.B : ℝ) * c.act (BatchLimit.netH1 S.U (c.xs b) j))) := by
    rw [Finset.sum_range (fun b => BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i *
        (1 / (c.B : ℝ) * c.act (BatchLimit.netH1 S.U (c.xs b) j)))]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← reW_dd S he b i, ← reW_h1 S b j]
    rfl
  rw [h, gradW, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradW]
  field_simp

lemma gradU_eq (i : Fin n) (j : Fin d) :
    (net c e).vOuterW (toIR S).W (toIR S).w (colV j) i / n = gradU c.act c.dact c.B c.xs c.dl S.W S.U S.v i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hB := B_ne c
  have h : (net c e).vOuterW (toIR S).W (toIR S).w (colV j) i =
      ∑ b ∈ range c.B, (c.dact (BatchLimit.netH1 S.U (c.xs b) i) *
        BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i * (c.xs b j / c.B)) := by
    rw [vOuterW_eq S (vgrad_col j), Finset.sum_range (fun b => c.dact (BatchLimit.netH1 S.U (c.xs b) i) *
        BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i * (c.xs b j / c.B))]
    refine Finset.sum_congr rfl fun b _ => ?_
    show e.eval ![ℛ (H1 c b) i] * ℛ (.row (d1T c b)) i * (c.xs b j / c.B) = _
    rw [he, reW_d1 S he b, reW_h1 S b i]
  rw [h, gradU, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradU]
  field_simp

omit he in
lemma gradV_eq (i : Fin n) :
    (net c e).vOuterW (toIR S).W (toIR S).w rdV i / n = gradV c.act c.B c.xs c.dl S.W S.U S.v i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hB := B_ne c
  have h : (net c e).vOuterW (toIR S).W (toIR S).w rdV i =
      ∑ b ∈ range c.B, (c.dl b (BatchLimit.netOut c.act S.W S.U S.v (c.xs b)) *
        c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) * (1 / (c.B : ℝ))) := by
    rw [vOuterW_eq S vgrad_rd, Finset.sum_range (fun b => c.dl b (BatchLimit.netOut c.act S.W S.U S.v (c.xs b)) *
        c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) * (1 / (c.B : ℝ)))]
    refine Finset.sum_congr rfl fun b _ => ?_
    show c.dl b (AdamNet.Net.momW (net c e) _ _ (oT c b)) * c.act (ℛ (.row (h2T c b)) i) * (1 / (c.B : ℝ)) = _
    rw [momW_o, congrFun (reW_h2 S b) i]
  rw [h, gradV, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradV]
  field_simp

omit he in
lemma vc_cases (v : Vc d) : (∃ j : Fin d, v = colV j) ∨ v = rdV := by
  by_cases h : (Fintype.equivFin (Vc d) v : ℕ) < d
  · exact Or.inl ⟨⟨_, h⟩, by simp [colV]⟩
  · refine Or.inr ((Fintype.equivFin (Vc d)).injective (Fin.ext ?_))
    have : (Fintype.equivFin (Vc d) v : ℕ) < d + 1 := by simpa [Vc] using (Fintype.equivFin (Vc d) v).isLt
    simp [rdV]
    omega

include he in
/-- **One executed batch Adam step is one step of the net.** -/
theorem toIR_step (t : ℕ) : toIR (AdamBatch.step c S t) = (net c e).step t (toIR S) := by
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
  · have hg : (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) =
        gradW c.act c.dact c.B c.xs c.dl S.W S.U S.v := funext fun i => funext fun j => gradW_eq S he i j
    show _ = matrixStep _ _ t (fun i j => (net c e).mOuterW (toIR S).W (toIR S).w k i j / (n * Real.sqrt n)) _
    rw [hg]
    rfl
  · rcases vc_cases v with ⟨j, rfl⟩ | rfl
    · have hg : (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w (colV j) i / n) =
          fun i _ => gradU c.act c.dact c.B c.xs c.dl S.W S.U S.v i j :=
        funext fun i => funext fun _ => gradU_eq S he i j
      have hc : (Fintype.equivFin (Vc d) (colV j) : ℕ) < d := by simp [colV]
      show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w (colV j) i / n) _
      rw [hg]
      have hj : (⟨(Fintype.equivFin (Vc d) (colV j) : ℕ), hc⟩ : Fin d) = j := Fin.ext (by simp [colV])
      simp only [toIR, hc, hj, ↓reduceDIte]
      rfl
    · have hg : (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w rdV i / n) =
          fun i _ => gradV c.act c.B c.xs c.dl S.W S.U S.v i := funext fun i => funext fun _ => gradV_eq S i
      have hc : ¬ (Fintype.equivFin (Vc d) (rdV (d := d)) : ℕ) < d := by simp [rdV]
      show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c e).vOuterW (toIR S).W (toIR S).w rdV i / n) _
      rw [hg]
      simp only [toIR, hc, ↓reduceDIte]
      rfl

/-! ### The initial state -/

/-- Matrix w of the program is the net's matrix w. -/
abbrev ι (c : Cfg d) (e : NonSmooth.PExpr 1) (T : ℕ) : Fin (K c.B d T + 1) → Fin ((net c e).nMat T) :=
  AdamNet.Net.embedMat (K_eq (c := c) (e := e) T)

/-- The program's array read from the net's. -/
abbrev res (c : Cfg d) (e : NonSmooth.PExpr 1) (T : ℕ) (Ws : Idx ((net c e).nMat T) n → ℝ) :
    Idx (K c.B d T + 1) n → ℝ :=
  AdamNet.Net.embedArr (K_eq (c := c) (e := e) T) Ws

omit he in
theorem toIR_init (Ws : Idx ((net c e).nMat T) n → ℝ) :
    toIR (init c T (res c e T Ws)) = (net c e).init ((net c e).W0 T Ws) ((net c e).g0 T Ws) := by
  refine congrArg₂ AdamNet.State.mk (funext fun _ => ?_) (funext fun v => ?_)
  · show (⟨blk (res c e T Ws) 0, 0, 0⟩ : MatrixState n n) = matrixInit (blk Ws ((net c e).matIdx T ()))
    rw [← AdamNet.Net.embedMat_zero (K_eq (c := c) (e := e) T)]
    rfl
  · rcases vc_cases v with ⟨j, rfl⟩ | rfl
    · have hc : (Fintype.equivFin (Vc d) (colV j) : ℕ) < d := by simp [colV]
      have hj : (⟨(Fintype.equivFin (Vc d) (colV j) : ℕ), hc⟩ : Fin d) = j := Fin.ext (by simp [colV])
      have hf : ι c e T ⟨j + 1, by
        have := j.isLt
        unfold K
        omega⟩ = (net c e).freshIdx T ((net c e).vslot (colV j)) := by
        rw [vslot_col]
        exact AdamNet.Net.embedMat_succ _ _
      simp only [toIR, hc, hj, ↓reduceDIte, AdamNet.Net.init, AdamNet.Net.initVec, net]
      show _ = matrixInit fun i _ => Ops.linear (1 / Real.sqrt n)
        (blk Ws ((net c e).freshIdx T ((net c e).vslot (colV j)))) (fun _ => 1) i
      rw [← hf]
      rfl
    · have hc : ¬ (Fintype.equivFin (Vc d) (rdV (d := d)) : ℕ) < d := by simp [rdV]
      have hf : ι c e T ⟨d + 1, by
        unfold K
        omega⟩ = (net c e).freshIdx T ((net c e).vslot rdV) := by
        rw [vslot_rd]
        exact AdamNet.Net.embedMat_succ _ _
      simp only [toIR, hc, ↓reduceDIte, AdamNet.Net.init, AdamNet.Net.initVec, net]
      show _ = matrixInit fun i _ => Ops.linear (1 / Real.sqrt n)
        (blk Ws ((net c e).freshIdx T ((net c e).vslot rdV))) (fun _ => 1) i
      rw [← hf]
      rfl

omit he in
/-- **The executed batch run from the net's arrays is the net's executed run**, at every step and width. -/
theorem run_toIR (he : ∀ x, e.eval ![x] = c.dact x) (Ws : Idx ((net c e).nMat T) n → ℝ) :
    ∀ t, toIR (run c (init c T (res c e T Ws)) t) = (net c e).exRun T Ws t
  | 0 => toIR_init Ws
  | t + 1 => by
      rw [AdamBatch.run, toIR_step _ he, run_toIR he Ws t]
      rfl

/-! ### Regularity -/

omit he in
lemma pl_dl {g : ℝ → ℝ} (hg : Lip g) : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => g (u 0)) L p := by
  obtain ⟨K, hKn, hK⟩ := hg
  refine ⟨K, 0, fun u u' => ?_⟩
  rw [pow_zero, mul_one]
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0
  exact (hK _ _).trans (mul_le_mul_of_nonneg_left h0 hKn)

omit he

section Reg

variable {ker : NonSmooth.PExpr 1 → Prop}

lemma regH1 (b : Fin c.B) : (H1 (d := d) c b).RegWith ker (net c e).Bdd := fun _ => ⟨lip_const_mul _, trivial⟩

variable (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hk : ker e)
  (hde : ∀ x, e.eval ![x] = c.dact x)
include hc hdb hl hk hde

lemma regDD (b : Fin c.B) : (DD c e b).RegWith ker (net c e).Bdd := by
  obtain ⟨B, hB⟩ := hdb
  exact ⟨⟨B, fun x => by
    rw [hde]
    exact hB x⟩, hl, hk, trivial, pl_dl (hc.dl b b.isLt), trivial⟩

/-- **The net is regular.** -/
theorem net_reg : (net c e).RegWith ker where
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps _ := hc.εpos
  veps _ := hc.εpos
  ins a := by
    rcases tg_cases (c := c) a with ⟨b, rfl⟩ | ⟨b, rfl⟩ | ⟨b, rfl⟩
    · rw [ins_h2]
      exact ⟨hc.act, regH1 b⟩
    · rw [ins_o]
      exact ⟨trivial, hc.act, trivial⟩
    · rw [ins_d1]
      exact regDD hc hdb hl hk hde b
  mgrad _ := fun p => ⟨regDD hc hdb hl hk hde p, lip_const_mul _, hc.act, regH1 p⟩
  vgrad v := by
    show (vgrad c e v).RegWith _ _
    unfold vgrad
    split_ifs
    · exact fun p => ⟨⟨⟨hdb.choose, fun x => by
        rw [hde]
        exact hdb.choose_spec x⟩, hl, hk, regH1 p, trivial⟩, trivial⟩
    · exact fun p => ⟨⟨pl_dl (hc.dl p p.isLt), hc.act, trivial⟩, trivial⟩

end Reg

/-- Rescaling the coordinates of the argument keeps a function pseudo-Lipschitz (a diagonal `mv`). -/
lemma pl_scale {D p : ℕ} {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L p) (s : Fin D → ℝ) :
    ∃ L', PseudoLipschitz (fun q => f fun e => s e * q e) L' p := by
  have e : (fun q => f (mv (fun a b => if a = b then s a else 0) q)) = fun q => f fun e => s e * q e := by
    funext q
    congr 1
    funext a
    simp [mv]
  exact ⟨_, e ▸ Programs.PseudoLipschitz.comp_mv hf (fun a b => if a = b then s a else 0)⟩

/-- The net's outer functions of a Lipschitz pair are Lipschitz. -/
lemma outerPL_ofPair {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs) :
    (net c e).OuterPL (ofPair Fs Gs) := fun a k t => by
  cases k
  by_cases h0 : a.val % 3 = 0
  · obtain ⟨L, hL⟩ := hF t (bT c a) (bT c a).isLt
    refine ⟨L, fun x x' => ?_⟩
    simp only [ofPair, h0, ↓reduceIte]
    exact hL x x'
  by_cases h2 : a.val % 3 = 2
  · obtain ⟨L, hL⟩ := hG t (bT c a) (bT c a).isLt
    obtain ⟨L', hL'⟩ := pl_scale hL fun _ => (c.B : ℝ)
    refine ⟨L', fun x x' => ?_⟩
    simp only [ofPair, h0, h2, ↓reduceIte, mul_comm _ (c.B : ℝ)]
    exact hL' x x'
  · exact ⟨0, fun x x' => by simp [ofPair, h0, h2]⟩

end TensorEngine.Programs.AdamBatch.AsNet

namespace TensorEngine.Programs.AdamBatch

open AsNet GenX

variable {d : ℕ} {c : Cfg d}

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row): the net's
    (`AdamNet.Net.jointPL_idealPhi`, act' the step-free expression `fnE act' (var 0)`). -/
theorem jointPL_idealPhi (hc : Reg c) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs) :
    JointPL (idealPhi c Fs Gs) := by
  have hreg : (net c (NonSmooth.fnE c.dact (.var 0))).Reg := net_reg hc.regA hc.dactB
    (AdamMlp.lipWF_fnE hc.dact) (fun i => by fin_cases i; exact trivial) (fun _ => rfl)
  have hφ : (net c (NonSmooth.fnE c.dact (.var 0))).idealPhi (ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (idealPhi_ab (fun _ => rfl) Fs Gs)
  exact hφ ▸ AdamNet.Net.jointPL_idealPhi hreg (outerPL_ofPair hF hG)

end TensorEngine.Programs.AdamBatch
