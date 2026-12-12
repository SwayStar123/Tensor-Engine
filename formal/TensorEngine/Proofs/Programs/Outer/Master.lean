/- NE⊗OR⊤ master theorem given bounded G-var moments (P73 §5: executed versus integrated-frozen program), in
   probability, every test degree, outer nonlinearities of every order, any reuse and transposes, no rank hypothesis.

   By induction over the G-vars (`Stab.gvars_msClose`, the frozen program on the same matrices) and, inside, over the
   registers: if the rows of the first c lines are close in mean square to the frozen rows, they obey the master
   theorem (transfer from the frozen program, whose rows are good, with the tails of bounded moments), so register c,
   a V-statistic of those rows, is close to its integrated kernel F_c at the executed rows (`ms_vstat`), and F_c,
   pseudo-Lipschitz, moves to the frozen rows (`NoRank.msToZero_jointPL`); F_c at the frozen rows is the frozen
   register. -/
import TensorEngine.Proofs.Programs.NoRank.Close
import TensorEngine.Proofs.Programs.Outer.Frozen
import TensorEngine.Proofs.Programs.Outer.Moments

open MeasureTheory ProbabilityTheory Filter Topology Finset

open TensorEngine.Programs.GenX.NonSmooth (psi0)

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Kern r)

/-- The executed program (K lines). -/
abbrev exG (n K : ℕ) (Ws : Idx M n → ℝ) : Fin n → Fin K → ℝ := GenX.gvarsT mat tr (xO r ψ σ) n K Ws

/-- The frozen program (horizon K, c lines). -/
abbrev frG (K n c : ℕ) (Ws : Idx M n → ℝ) : Fin n → Fin c → ℝ :=
  GenX.gvarsT mat tr (GenX.xM σ (phiFz mat tr σ r ψ K) psi0) n c Ws

/-- The executed rows (g_α, h_α) of the first c lines. -/
def exRows (c n : ℕ) (Ws : Idx M n → ℝ) : Fin n → Fin (c + c) → ℝ := row r ψ (exG mat tr σ r ψ n c Ws) c le_rfl

/-- The frozen rows of the first c lines. -/
def frRows (K c n : ℕ) (Ws : Idx M n → ℝ) : Fin n → Fin (c + c) → ℝ :=
  fun α => rowF (frz mat tr σ r ψ K) c (frG mat tr σ r ψ K n c Ws α)

/-- The limit ket (Z, H(Z)) of the first c lines, Z = Z(ξ), ξ ~ N(0, I_c). -/
def ket (K c : ℕ) (ξ : Fin c → ℝ) : Fin (c + c) → ℝ :=
  rowF (frz mat tr σ r ψ K) c (zRow mat tr σ K c (frz mat tr σ r ψ K) ξ)

variable {mat tr σ r ψ}

lemma frRows_good (hψ : KernPL r ψ) {K c : ℕ} (hc : c ≤ K) :
    GenX.Good (frRows mat tr σ r ψ K c) (ket mat tr σ r ψ K c) := by
  have hR := coordPL_rowF (H := frz mat tr σ r ψ K) (b := c) fun a _ => frz_pl r ψ hψ K a
  refine ⟨?_, fun f L p hf ε hε => ?_⟩
  · show CoordPL fun ξ => rowF (frz mat tr σ r ψ K) c (zRow mat tr σ K c (frz mat tr σ r ψ K) ξ)
    exact CoordPL.comp hR (coordPL_zRow K fun a _ => frz_pl r ψ hψ K a)
  obtain ⟨L', p', h⟩ := StableDeg.pl_comp_Z hR hf
  exact (frozen_good hψ hc).2 (fun u => f (rowF (frz mat tr σ r ψ K) c u)) L' p' h ε hε

/-- Executed rows close to the frozen ones, with bounded moments, obey the master theorem at every degree. -/
lemma lawConv_exRows (hψ : KernPL r ψ) {K c : ℕ} (hc : c ≤ K)
    (hB : NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n c Ws)
    (hd : ∀ s, Stab.MsToZero fun n Ws α => frRows mat tr σ r ψ K c n Ws α s - exRows mat tr σ r ψ c n Ws α s) :
    LawConv (fun n => matsLaw M n) (exRows mat tr σ r ψ c) (ket mat tr σ r ψ K c) := fun f L p hf => by
  have hG := frRows_good (mat := mat) (tr := tr) (σ := σ) hψ hc
  have hBr := momBdd_rows hψ hB c le_rfl
  exact StableDeg.convDeg_of_weakTailUI hG.1 (fun f L hf ε hε => Stab.avg_limit_transfer _ _ hd _
    (hG.2 (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq) hf _ (hG.2 f L 1 hf) ε hε) p
    (NoRank.weakTailUI_of_momBdd hBr p) f L hf

/-- Register c is close to the frozen register once the rows of the first c lines are close. -/
lemma reg_close (hψ : KernPL r ψ) {K c : ℕ} (hc : c ≤ K)
    (hB : NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n c Ws)
    (hd : ∀ s, Stab.MsToZero fun n Ws α => frRows mat tr σ r ψ K c n Ws α s - exRows mat tr σ r ψ c n Ws α s) :
    Stab.MsToZero fun n Ws α => frz mat tr σ r ψ K c (frG mat tr σ r ψ K n c Ws α)
      - reg r ψ (exG mat tr σ r ψ n c Ws) c α := by
  have hG := frRows_good (mat := mat) (tr := tr) (σ := σ) hψ hc
  have hBr := momBdd_rows hψ hB c le_rfl
  have hlaw := lawConv_exRows hψ hc hB hd
  obtain ⟨L, p, hpl⟩ := hψ c
  obtain ⟨LF, hF⟩ := vlim_pl hG.1 (r c) hpl
  set F := fun u : Fin (c + c) → ℝ => vlim (ket mat tr σ r ψ K c) (r c) (fun w => ψ c u w)
  have h1 : Stab.MsToZero fun n Ws α => reg r ψ (exG mat tr σ r ψ n c Ws) c α
      - F (exRows mat tr σ r ψ c n Ws α) := fun ε hε => by
    refine (ms_vstat hG.1 hlaw hpl ε hε).mono fun n Ws hWs => ?_
    simpa only [reg_of_le r ψ _ le_rfl, exRows, vstat] using hWs
  obtain ⟨L', p', hst⟩ := StableDeg.pl_comp_Z (Z := fun (v : Fin ((c + c) + (c + c)) → ℝ) (d : Fin (c + c)) =>
    v (Fin.natAdd (c + c) d)) (fun d => ⟨1, 0, pl_coord _⟩) hF
  have h2 := NoRank.msToZero_jointPL (h := fun _ u => F u) hst hd (m := fun _ _ => 0) (m0 := 0)
    (fun b => CvP.const 0) (NoRank.weakTailUI_of_good hG (2 * p' + 1)) (NoRank.weakTailUI_of_momBdd hBr (2 * p' + 1))
  have e : ∀ n Ws α, frz mat tr σ r ψ K c (frG mat tr σ r ψ K n c Ws α) = F (frRows mat tr σ r ψ K c n Ws α) :=
    fun n Ws α => frz_eq r ψ K c _
  have := Stab.msToZero_add (Stab.msToZero_neg h2) (Stab.msToZero_neg h1)
  refine Stab.msToZero_of_le (c := 1) (fun n Ws => le_of_eq ?_) this
  rw [one_mul]
  congr 1
  funext α
  simp only [Pi.add_apply, Pi.neg_apply]
  rw [e]
  ring

/-- Rows of the first c lines are close once their G-vars and registers are. -/
lemma rows_close {K c : ℕ}
    (hcol : ∀ s : Fin c, Stab.MsToZero fun n Ws α => frG mat tr σ r ψ K n c Ws α s - exG mat tr σ r ψ n c Ws α s)
    (hreg : ∀ d < c, Stab.MsToZero fun n Ws α => frz mat tr σ r ψ K d (frG mat tr σ r ψ K n d Ws α)
      - reg r ψ (exG mat tr σ r ψ n d Ws) d α) :
    ∀ s, Stab.MsToZero fun n Ws α => frRows mat tr σ r ψ K c n Ws α s - exRows mat tr σ r ψ c n Ws α s := by
  intro s
  refine Fin.addCases (fun d => ?_) (fun d => ?_) s
  · have e1 : ∀ n Ws α, frRows mat tr σ r ψ K c n Ws α (Fin.castAdd c d) = frG mat tr σ r ψ K n c Ws α d :=
      fun n Ws α => by simp only [frRows, rowF, Fin.append_left]
    have e2 : ∀ n Ws α, exRows mat tr σ r ψ c n Ws α (Fin.castAdd c d) = exG mat tr σ r ψ n c Ws α d :=
      fun n Ws α => by
        simp only [exRows, row, Fin.append_left]
        rfl
    simpa only [e1, e2] using hcol d
  · have e1 : ∀ n Ws α, frRows mat tr σ r ψ K c n Ws α (Fin.natAdd c d)
        = frz mat tr σ r ψ K d (frG mat tr σ r ψ K n d Ws α) := fun n Ws α => by
      simp only [frRows, rowF, Fin.append_right]
      exact congrArg (frz mat tr σ r ψ K d) (congrFun (Stab.gvars_restrict mat tr _ Ws d.isLt.le) α)
    have e2 : ∀ n Ws α, exRows mat tr σ r ψ c n Ws α (Fin.natAdd c d) = reg r ψ (exG mat tr σ r ψ n d Ws) d α :=
      fun n Ws α => by
        simp only [exRows, row, Fin.append_right]
        rw [← reg_restrict _ d.isLt.le d le_rfl]
        exact congrArg (fun G => reg r ψ G d α) (Stab.gvars_restrict mat tr _ Ws d.isLt.le)
    simpa only [e1, e2] using hreg d d.isLt

/-- Column differences of stage-k programs are those of the stage-K programs. -/
lemma diff_restrict (X X' : GenX.InMap) {k K : ℕ} (h : k ≤ K) (s : Fin k) :
    (fun n (Ws : Idx M n → ℝ) α => GenX.gvarsT mat tr X n k Ws α s - GenX.gvarsT mat tr X' n k Ws α s)
      = fun n Ws α => GenX.gvarsT mat tr X n K Ws α (Fin.castLE h s)
        - GenX.gvarsT mat tr X' n K Ws α (Fin.castLE h s) := by
  funext n Ws α
  rw [← Stab.gvars_restrict mat tr X Ws h, ← Stab.gvars_restrict mat tr X' Ws h]

lemma ms_smul_sub {n : ℕ} (a : ℝ) (u v : Fin n → ℝ) :
    Stab.ms (fun j => a * u j - a * v j) = a ^ 2 * Stab.ms (fun j => u j - v j) := by
  unfold Stab.ms
  rw [mul_div_assoc', mul_sum]
  congr 1
  refine sum_congr rfl fun j _ => by ring

/-- **NE⊗OR⊤ master theorem given bounded G-var moments** (in probability, every degree, no rank hypothesis): the
    executed G-vars and registers stay close in mean square to the frozen ones, and every pseudo-Lipschitz average of
    the ket rows (g_α, h_α) of the K lines converges to its expectation under the limit ket (Z, H(Z)). -/
theorem master_of_momBdd (hψ : KernPL r ψ) {K : ℕ} (hB : NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n K Ws) :
    (∀ s : Fin K, Stab.MsToZero fun n Ws α => frG mat tr σ r ψ K n K Ws α s - exG mat tr σ r ψ n K Ws α s) ∧
    (∀ c < K, Stab.MsToZero fun n Ws α => frz mat tr σ r ψ K c (frG mat tr σ r ψ K n c Ws α)
      - reg r ψ (exG mat tr σ r ψ n c Ws) c α) ∧
    GenX.Good (exRows mat tr σ r ψ K) (ket mat tr σ r ψ K K) := by
  have hBc : ∀ c ≤ K, NoRank.MomBdd fun n Ws => exG mat tr σ r ψ n c Ws := fun c hc =>
    NoRank.momBdd_stage mat tr _ hc hB
  have hregs : ∀ k ≤ K, (∀ s : Fin k, Stab.MsToZero fun n Ws α =>
      frG mat tr σ r ψ K n k Ws α s - exG mat tr σ r ψ n k Ws α s) →
      ∀ c ≤ k, Stab.MsToZero fun n Ws α => frz mat tr σ r ψ K c (frG mat tr σ r ψ K n c Ws α)
        - reg r ψ (exG mat tr σ r ψ n c Ws) c α := by
    intro k hk hcol c
    induction c using Nat.strong_induction_on with
    | _ c ih =>
    intro hck
    have hcolc : ∀ s : Fin c, Stab.MsToZero fun n Ws α =>
        frG mat tr σ r ψ K n c Ws α s - exG mat tr σ r ψ n c Ws α s := fun s => by
      show Stab.MsToZero fun n Ws α => GenX.gvarsT mat tr (GenX.xM σ (phiFz mat tr σ r ψ K) psi0) n c Ws α s
        - GenX.gvarsT mat tr (xO r ψ σ) n c Ws α s
      rw [diff_restrict (mat := mat) (tr := tr) _ _ hck s]
      exact hcol (Fin.castLE hck s)
    exact reg_close hψ (hck.trans hk) (hBc c (hck.trans hk))
      (rows_close hcolc fun d hd => ih d hd (hd.le.trans hck))
  have hcol := Stab.gvars_msClose (Stab.opNormBound_holds M) mat tr (fun _ _ => GenX.xM σ (phiFz mat tr σ r ψ K) psi0)
    (fun _ _ => xO r ψ σ) K fun k hk hs => by
      have hcolk : ∀ s : Fin k, Stab.MsToZero fun n Ws α =>
          frG mat tr σ r ψ K n k Ws α s - exG mat tr σ r ψ n k Ws α s := fun s => by
        show Stab.MsToZero fun n Ws α => GenX.gvarsT mat tr (GenX.xM σ (phiFz mat tr σ r ψ K) psi0) n k Ws α s
          - GenX.gvarsT mat tr (xO r ψ σ) n k Ws α s
        rw [diff_restrict (mat := mat) (tr := tr) _ _ hk.le s]
        exact hs (Fin.castLE hk.le s) s.isLt
      have hr := hregs k hk.le hcolk k le_rfl
      refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) hr
      rw [← ms_smul_sub, xin_xO _ _ le_rfl]
      congr 1
      funext j
      rw [Pi.sub_apply, GenX.xin_xM σ _ psi0 _ le_rfl j]
      simp only [phiFz, phiMF, trunc, if_pos hk]
      rfl
  have hregK := hregs K le_rfl hcol
  exact ⟨hcol, fun c hc => hregK c hc.le, (frRows_good hψ le_rfl).1, lawConv_exRows hψ le_rfl hB
    (rows_close hcol fun d hd => hregK d hd.le)⟩

end TensorEngine.Programs.Outer
