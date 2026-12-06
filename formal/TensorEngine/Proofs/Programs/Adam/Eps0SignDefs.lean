/- Adam at ε = 0, one step (T = 1): the executed network is a NETSOR⊤+ program with sign nonlinearities.

   From zero moments the first ε = 0 Adam step is the sign update (`adS_one_eps0`), and the W term factorises:
   sign(δh2_0,i x1_0,j) = sign δh2_0,i · sign x1_0,j, so the forward outer average of the first step is
   yF_1,i = sign(δh2_0,i) · M with the moment M = ⟨sign x1_0, x1_1⟩_n. The program (`sgPhi`, `sgPsi`, layout `aMat 1`,
   `aTr`, `K 1 = 7` instructions) reads (u = row, m = moments; m 3 = f_0, m 5 = M, m 6 = f_1):
     h1_1 = u0 − η sign(u4 act'(u0))                          (`sgH1`)
     δh2_0 = ℓ'(m3) u1 act'(u2),  v_1 = u1 − η sign(ℓ'(m3) act(u2))   (`sgD0`, `sgV1`)
     h2_1 = u5 − η sign(δh2_0) m5                              (`sgH2`)
   inputs act(u0) at 2 (W x1_0), δh2_0 at 4 (Wᵀ δh2_0), act(h1_1) at 5 (W x1_1), 1 otherwise; moments u1 act(u2) at 3
   (f_0), sign(act u0) act(h1_1) at 5 (M), v_1 act(h2_1) at 6 (f_1). The executed Adam program `Xexec` at ε = 0 has the
   same G-vars (`sg_gvars`), its events are those of the program (`sg_events`), so the network's output and trained
   quantities after t ≤ 1 steps are the program's moments and row functions (`sg_out`, `sg_netQ`). -/
import TensorEngine.Proofs.Programs.Adam.Eps0

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

lemma sign_mul' (a b : ℝ) : Real.sign (a * b) = Real.sign a * Real.sign b := by
  rcases lt_trichotomy a 0 with ha | rfl | ha
  · rcases lt_trichotomy b 0 with hb | rfl | hb
    · rw [Real.sign_of_pos (mul_pos_of_neg_of_neg ha hb), Real.sign_of_neg ha, Real.sign_of_neg hb]
      norm_num
    · simp
    · rw [Real.sign_of_neg (mul_neg_of_neg_of_pos ha hb), Real.sign_of_neg ha, Real.sign_of_pos hb]
      norm_num
  · simp
  · rcases lt_trichotomy b 0 with hb | rfl | hb
    · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg ha hb), Real.sign_of_pos ha, Real.sign_of_neg hb]
      norm_num
    · simp
    · rw [Real.sign_of_pos (mul_pos ha hb), Real.sign_of_pos ha, Real.sign_of_pos hb]
      norm_num

variable (c : Cfg)

/-! ### The program -/

/-- h1_1 = h1_0 − η sign(δx1_0 act'(h1_0)). -/
def sgH1 (u : ℕ → ℝ) : ℝ := u 0 - c.η * Real.sign (u 4 * c.dact (u 0))

/-- δh2_0 = ℓ'(f_0) v_0 act'(h2_0). -/
def sgD0 (u m : ℕ → ℝ) : ℝ := c.dl (m 3) * u 1 * c.dact (u 2)

/-- v_1 = v_0 − η sign(ℓ'(f_0) act(h2_0)). -/
def sgV1 (u m : ℕ → ℝ) : ℝ := u 1 - c.η * Real.sign (c.dl (m 3) * c.act (u 2))

/-- h2_1 = W_0 x1_1/√n − η sign(δh2_0) ⟨sign x1_0, x1_1⟩_n. -/
def sgH2 (u m : ℕ → ℝ) : ℝ := u 5 - c.η * (Real.sign (sgD0 c u m) * m 5)

/-- The events of a row: f_0 (1), the forward outer term sign(δh2_0) M (3), f_1 (4), 0 otherwise. -/
def sgZ (u m : ℕ → ℝ) (e : ℕ) : ℝ :=
  if e = 1 then m 3 else if e = 3 then Real.sign (sgD0 c u m) * m 5 else if e = 4 then m 6 else 0

/-- The inputs. -/
def sgPhi (k : ℕ) (m u : Fin k → ℝ) : ℝ :=
  if k = 2 then c.act (eg u 0) else if k = 4 then sgD0 c (eg u) (eg m)
  else if k = 5 then c.act (sgH1 c (eg u)) else 1

/-- The moment summands. -/
def sgPsi (k : ℕ) (m u : Fin k → ℝ) : ℝ :=
  if k = 3 then eg u 1 * c.act (eg u 2)
  else if k = 5 then Real.sign (c.act (eg u 0)) * c.act (sgH1 c (eg u))
  else if k = 6 then sgV1 c (eg u) (eg m) * c.act (sgH2 c (eg u) (eg m)) else 0

/-- The trained quantities after t ≤ 1 steps (k as in `trainQ`: h1, x1, h2, v, δh2). -/
def sgQ (k : Fin 5) (t : ℕ) (u m : ℕ → ℝ) : ℝ :=
  if t = 0 then ![u 0, c.act (u 0), u 2, u 1, sgD0 c u m] k
  else ![sgH1 c u, c.act (sgH1 c u), sgH2 c u m, sgV1 c u m, c.dl (m 6) * sgV1 c u m * c.dact (sgH2 c u m)] k

/-! ### ε = 0 rows -/

variable {c}

/-- **One ε = 0 Adam step from zero moments is the sign update.** -/
lemma adS_one_eps0 (hε : c.ε = 0) (hβ₁ : c.β₁ ≠ 1) (hβ₂ : c.β₂ ≠ 1) (g : Fin 1 → ℝ) :
    adS c g = Real.sign (g 0) := by
  unfold adS ema
  simp only [Fin.sum_univ_one, Fin.val_zero, Nat.sub_self, pow_zero, mul_one]
  rw [adamUpd_one hβ₁ hβ₂, hε, div_abs_eq_sign]

lemma vv_zero' (u z : ℕ → ℝ) : vv c u z 0 = u 1 := by
  simp [vv]

lemma h2_zero' {u z : ℕ → ℝ} (hz : z 0 = 0) : h2 c u z 0 = u 2 := by
  simp [h2, fI, hz]

lemma dd_zero' {u z : ℕ → ℝ} (hz : z 0 = 0) : dd c u z 0 = c.dl (z 1) * u 1 * c.dact (u 2) := by
  unfold dd
  rw [vv_zero', h2_zero' hz]

variable (hε : c.ε = 0) (hβ₁ : c.β₁ ≠ 1) (hβ₂ : c.β₂ ≠ 1)
include hε hβ₁ hβ₂

lemma h1_one {u z : ℕ → ℝ} (hz : z 2 = 0) : h1 c u z 1 = sgH1 c u := by
  rw [h1_succ, uCarry_adam, uDir_adam, adS_one_eps0 hε hβ₁ hβ₂, h1_zero]
  simp [d1, sgH1, bI, hz, h1_zero]

lemma vv_one {u z : ℕ → ℝ} (hz : z 0 = 0) :
    vv c u z 1 = u 1 - c.η * Real.sign (c.dl (z 1) * c.act (u 2)) := by
  simp only [vv, vCarry_adam, vDir_adam]
  rw [Fin.sum_univ_one, adS_one_eps0 hε hβ₁ hβ₂]
  simp [gV, h2_zero' hz]

/-- The trained quantities of a row whose events are `sgZ`. -/
lemma trainQ_sg (u m : ℕ → ℝ) (k : Fin 5) {t : ℕ} (ht : t ≤ 1) :
    trainQ c k t u (sgZ c u m) = sgQ c k t u m := by
  have z0 : sgZ c u m 0 = 0 := by simp [sgZ]
  have z2 : sgZ c u m 2 = 0 := by simp [sgZ]
  interval_cases t
  · fin_cases k
    · exact h1_zero c _ _
    · exact congrArg c.act (h1_zero c _ _)
    · exact h2_zero' z0
    · exact vv_zero' _ _
    · show dd c u (sgZ c u m) 0 = _
      rw [dd_zero' z0]
      simp [sgQ, sgD0, sgZ]
  · have hv := vv_one hε hβ₁ hβ₂ (u := u) z0
    have hh : h2 c u (sgZ c u m) 1 = sgH2 c u m := by simp [h2, fI, sgZ, sgH2]
    fin_cases k
    · exact h1_one hε hβ₁ hβ₂ z2
    · exact congrArg c.act (h1_one hε hβ₁ hβ₂ z2)
    · exact hh
    · show vv c u (sgZ c u m) 1 = _
      rw [hv]
      simp [sgQ, sgV1, sgZ]
    · show dd c u (sgZ c u m) 1 = _
      unfold dd
      rw [hv, hh]
      simp [sgQ, sgV1, sgZ]

/-! ### The executed events -/

section Exec

variable {n : ℕ} (A : Fin n → ℕ → ℝ)

omit hε hβ₁ hβ₂ in
lemma execZ_zero (i : Fin n) : execZ c A 0 i = 0 := by
  rw [execZ_eq]
  simp [evExec]

omit hε hβ₁ hβ₂ in
lemma execZ_two (i : Fin n) : execZ c A 2 i = 0 := by
  rw [execZ_eq]
  simp [evExec]

omit hε hβ₁ hβ₂ in
lemma execZ_one (i : Fin n) : execZ c A 1 i = (∑ l, A l 1 * c.act (A l 2)) / n := by
  rw [execZ_eq]
  unfold evExec
  rw [ite_eq_right (by norm_num), ite_eq_left (by norm_num), show (1 : ℕ) / 3 = 0 by norm_num]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [vv_zero', h2_zero' (execZ_zero A l)]

end Exec

/-! ### The moments of the program -/

section Mom

variable {n a : ℕ} (G : Fin n → Fin a → ℝ)

omit hε hβ₁ hβ₂

lemma mom3 (h : 3 ≤ a) : momF (sgPsi c) G 3 = (∑ i, eg (G i) 1 * c.act (eg (G i) 2)) / n := by
  rw [momF_eq, dite_eq_left h]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  simp only [sgPsi, ite_true]
  rw [eg_castLE' h _ (by norm_num), eg_castLE' h _ (by norm_num)]

lemma sgH1_restrict {b : ℕ} (h : b ≤ a) (hb : 5 ≤ b) (w : Fin a → ℝ) :
    sgH1 c (eg fun x : Fin b => w (Fin.castLE h x)) = sgH1 c (eg w) := by
  simp only [sgH1, eg_castLE' h w (show 0 < b by omega), eg_castLE' h w (show 4 < b by omega)]

lemma mom5 (h : 5 ≤ a) :
    momF (sgPsi c) G 5 = (∑ i, Real.sign (c.act (eg (G i) 0)) * c.act (sgH1 c (eg (G i)))) / n := by
  rw [momF_eq, dite_eq_left h]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  simp only [sgPsi, show (5 : ℕ) ≠ 3 by norm_num, ite_false, ite_true]
  rw [eg_castLE' h _ (by norm_num), sgH1_restrict h le_rfl]

lemma mom6 (h : 6 ≤ a) : momF (sgPsi c) G 6 = (∑ i, sgV1 c (eg (G i)) (fun b => momF (sgPsi c) G b)
    * c.act (sgH2 c (eg (G i)) (fun b => momF (sgPsi c) G b))) / n := by
  rw [momF_eq, dite_eq_left h]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  simp only [sgPsi, show (6 : ℕ) ≠ 3 by norm_num, show (6 : ℕ) ≠ 5 by norm_num, ite_false, ite_true]
  have e3 : eg (fun x : Fin 6 => momF (sgPsi c) G x) 3 = momF (sgPsi c) G 3 := eg_fin _ (by norm_num)
  have e5 : eg (fun x : Fin 6 => momF (sgPsi c) G x) 5 = momF (sgPsi c) G 5 := eg_fin _ (by norm_num)
  simp only [sgV1, sgH2, sgD0, e3, e5, eg_castLE' h (G i) (show 1 < 6 by norm_num),
    eg_castLE' h (G i) (show 2 < 6 by norm_num), eg_castLE' h (G i) (show 5 < 6 by norm_num)]

end Mom

/-! ### The executed program is the sign program -/

section Ident

include hε hβ₁ hβ₂

/-- **The executed ε = 0 input map is the sign program's**, on every array of fewer than 7 G-vars. -/
lemma sg_X {n a : ℕ} (ha : a < K 1) (G : Fin n → Fin a → ℝ) :
    Xexec c a G = xM (fun _ => 1) (sgPhi c) (sgPsi c) a G := by
  funext j
  set A : Fin n → ℕ → ℝ := fun i => eg (G i)
  show phiRow c a (A j) (fun e => execZ c A e j) = 1 * sgPhi c a (fun b : Fin a => momF (sgPsi c) G b) (G j)
  rw [one_mul]
  unfold K at ha
  interval_cases a
  · simp [phiRow, sgPhi]
  · simp [phiRow, sgPhi]
  · have h : phiRow c 2 (A j) (fun e => execZ c A e j) = x1 c (A j) (fun e => execZ c A e j) 0 :=
      phiRow_fI c 0 _ _
    rw [h]
    simp [x1, h1_zero, sgPhi, A]
  · simp [phiRow, sgPhi]
  · have h : phiRow c 4 (A j) (fun e => execZ c A e j) = dd c (A j) (fun e => execZ c A e j) 0 :=
      phiRow_bI c 0 _ _
    rw [h, dd_zero' (execZ_zero A j), execZ_one, ← mom3 G (by norm_num)]
    simp [sgPhi, sgD0, A, eg_fin _ (show 3 < 4 by norm_num)]
  · have h : phiRow c 5 (A j) (fun e => execZ c A e j) = x1 c (A j) (fun e => execZ c A e j) 1 :=
      phiRow_fI c 1 _ _
    rw [h, x1, h1_one hε hβ₁ hβ₂ (execZ_two A j)]
    simp [sgPhi, A]
  · simp [phiRow, sgPhi]

/-- **The executed ε = 0 program has the sign program's G-vars.** -/
theorem sg_gvars {n : ℕ} (Ws : Idx (K 1 + 1) n → ℝ) : ∀ k ≤ K 1,
    GenX.gvarsT (aMat 1) aTr (Xexec c) n k Ws = GenX.gvarsT (aMat 1) aTr (xM (fun _ => 1) (sgPhi c) (sgPsi c)) n k Ws
  | 0, _ => rfl
  | k + 1, hk => by
      have ih := sg_gvars Ws k (Nat.le_of_succ_le hk)
      have hx : GenX.xin (Xexec c) (GenX.gvarsT (aMat 1) aTr (Xexec c) n k Ws) k
          = GenX.xin (xM (fun _ => 1) (sgPhi c) (sgPsi c)) (GenX.gvarsT (aMat 1) aTr (Xexec c) n k Ws) k := by
        unfold GenX.xin
        rw [dite_eq_left le_rfl, dite_eq_left le_rfl]
        exact sg_X hε hβ₁ hβ₂ (Nat.lt_of_succ_le hk) _
      simp only [GenX.gvarsT]
      rw [hx, ih]

end Ident

/-! ### The executed network -/

section Net

/-- The sign program's G-vars at the horizon. -/
abbrev sgG (c : Cfg) {n : ℕ} (Ws : Idx (K 1 + 1) n → ℝ) : Fin n → Fin (K 1) → ℝ := GenX.gvarsT (aMat 1) aTr (xM (fun _ => 1) (sgPhi c) (sgPsi c)) n (K 1) Ws

/-- Its moments, by index. -/
abbrev sgMo (c : Cfg) {n : ℕ} (Ws : Idx (K 1 + 1) n → ℝ) : ℕ → ℝ := fun b => momF (sgPsi c) (sgG c Ws) b

variable {n : ℕ} (Ws : Idx (K 1 + 1) n → ℝ)
include hε hβ₁ hβ₂

lemma sg_aA (i : Fin n) : aA c 1 Ws i = eg (sgG c Ws i) := by
  show eg (GenX.gvarsT (aMat 1) aTr (Xexec c) n (K 1) Ws i) = _
  rw [sg_gvars hε hβ₁ hβ₂ Ws _ le_rfl]

lemma sg_out0 : (∑ l, vv c (aA c 1 Ws l) (aZ c 1 Ws l) 0 * c.act (h2 c (aA c 1 Ws l) (aZ c 1 Ws l) 0)) / n
    = sgMo c Ws 3 := by
  rw [sgMo, mom3 _ (by norm_num [K])]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [vv_zero', h2_zero' (execZ_zero _ l), sg_aA hε hβ₁ hβ₂]

lemma sg_z1 (i : Fin n) : aZ c 1 Ws i 1 = sgMo c Ws 3 := by
  rw [← sg_out0 hε hβ₁ hβ₂ Ws]
  exact aZ_out c 1 Ws i 0

lemma sg_d0 (i : Fin n) : dd c (aA c 1 Ws i) (aZ c 1 Ws i) 0 = sgD0 c (eg (sgG c Ws i)) (sgMo c Ws) := by
  rw [dd_zero' (execZ_zero _ i), sg_z1 hε hβ₁ hβ₂ Ws i, sg_aA hε hβ₁ hβ₂]
  rfl

lemma sg_z3 (i : Fin n) : aZ c 1 Ws i 3 = Real.sign (sgD0 c (eg (sgG c Ws i)) (sgMo c Ws)) * sgMo c Ws 5 := by
  have h5 : sgMo c Ws 5 = momF (sgPsi c) (sgG c Ws) 5 := rfl
  rw [show (3 : ℕ) = 3 * 1 from rfl, aZ_fwd, h5, mom5 _ (by norm_num [K]), mul_div_assoc', mul_sum]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  have hq : qW c (aA c 1 Ws) (aZ c 1 Ws) i j 0
      = Real.sign (sgD0 c (eg (sgG c Ws i)) (sgMo c Ws)) * Real.sign (c.act (eg (sgG c Ws j) 0)) := by
    simp only [qW, mDir_adam]
    rw [adS_one_eps0 hε hβ₁ hβ₂]
    show Real.sign (dd c (aA c 1 Ws i) (aZ c 1 Ws i) 0 * c.act (h1 c (aA c 1 Ws j) (aZ c 1 Ws j) 0)) = _
    rw [sign_mul', sg_d0 hε hβ₁ hβ₂ Ws i, h1_zero, sg_aA hε hβ₁ hβ₂]
  have hx : x1 c (aA c 1 Ws j) (aZ c 1 Ws j) 1 = c.act (sgH1 c (eg (sgG c Ws j))) := by
    unfold x1
    rw [h1_one hε hβ₁ hβ₂ (z := aZ c 1 Ws j) (execZ_two (aA c 1 Ws) j), sg_aA hε hβ₁ hβ₂]
  rw [Fin.sum_univ_one, show ((0 : Fin 1) : ℕ) = 0 from rfl, hq, hx]
  simp only [mCarry_adam, mul_assoc]

lemma sg_out1 : (∑ l, vv c (aA c 1 Ws l) (aZ c 1 Ws l) 1 * c.act (h2 c (aA c 1 Ws l) (aZ c 1 Ws l) 1)) / n
    = sgMo c Ws 6 := by
  have h6 : sgMo c Ws 6 = momF (sgPsi c) (sgG c Ws) 6 := rfl
  rw [h6, mom6 _ (by norm_num [K])]
  refine congrArg (fun x => x / (n : ℝ)) (sum_congr rfl fun l _ => ?_)
  have hv : vv c (aA c 1 Ws l) (aZ c 1 Ws l) 1 = sgV1 c (eg (sgG c Ws l)) (sgMo c Ws) := by
    rw [vv_one hε hβ₁ hβ₂ (execZ_zero _ l), sg_z1 hε hβ₁ hβ₂ Ws l, sg_aA hε hβ₁ hβ₂]
    unfold sgV1
    rfl
  have hh : h2 c (aA c 1 Ws l) (aZ c 1 Ws l) 1 = sgH2 c (eg (sgG c Ws l)) (sgMo c Ws) := by
    show aA c 1 Ws l 5 - c.η * aZ c 1 Ws l 3 = _
    rw [sg_z3 hε hβ₁ hβ₂ Ws l, sg_aA hε hβ₁ hβ₂]
    unfold sgH2
    rfl
  rw [hv, hh]

/-- **The executed events are those of the sign program** (events 0..4, every event of T = 1). -/
lemma sg_events (i : Fin n) {e : ℕ} (he : e ≤ 4) : aZ c 1 Ws i e = sgZ c (eg (sgG c Ws i)) (sgMo c Ws) e := by
  interval_cases e
  · simp [sgZ, execZ_zero]
  · simp [sgZ, sg_z1 hε hβ₁ hβ₂ Ws i]
  · simp [sgZ, execZ_two]
  · simp [sgZ, sg_z3 hε hβ₁ hβ₂ Ws i]
  · rw [show (4 : ℕ) = 3 * 1 + 1 from rfl, aZ_out, sg_out1 hε hβ₁ hβ₂ Ws]
    simp [sgZ]

/-- **The executed output after t ≤ 1 ε = 0 Adam steps is the moment f_t of the sign program.** -/
theorem sg_out {t : ℕ} (ht : t ≤ 1) :
    netOut c.act (run c (init c 1 Ws) t).W (run c (init c 1 Ws) t).U (run c (init c 1 Ws) t).v x0
      = sgMo c Ws (oI t) := by
  rw [(run_identity (c := c) (T := 1) (Ws := Ws) ht).1]
  interval_cases t
  · exact sg_out0 hε hβ₁ hβ₂ Ws
  · exact sg_out1 hε hβ₁ hβ₂ Ws

/-- **The network's trained quantities after t ≤ 1 ε = 0 Adam steps are the sign program's row functions.** -/
theorem sg_netQ {t : ℕ} (ht : t ≤ 1) (k : Fin 5) (i : Fin n) :
    netQ c 1 Ws k t i = sgQ c k t (eg (sgG c Ws i)) (sgMo c Ws) := by
  rw [netQ_eq Ws ht, ← trainQ_sg hε hβ₁ hβ₂ _ _ k ht, sg_aA hε hβ₁ hβ₂]
  have hz : ∀ e < 3 * t + 2, aZ c 1 Ws i e = sgZ c (eg (sgG c Ws i)) (sgMo c Ws) e :=
    fun e he => sg_events hε hβ₁ hβ₂ Ws i (by omega)
  have hu : ∀ b, eg (sgG c Ws i) b = eg (sgG c Ws i) b := fun _ => rfl
  fin_cases k
  · exact h1_congr _ _ _ _ t (fun b _ => hu b) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ t (fun b _ => hu b) fun e he => hz e (by omega)
  · exact h2_congr _ _ _ _ t (fun b _ => hu b) fun e he => hz e (by omega)
  · exact vv_congr _ _ _ _ t (fun b _ => hu b) fun e he => hz e (by omega)
  · exact dd_congr _ _ _ _ t (fun b _ => hu b) hz

end Net

end TensorEngine.Programs.AdamMlp
