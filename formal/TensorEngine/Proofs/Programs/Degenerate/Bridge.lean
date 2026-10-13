/- General NETSOR⊤ (`Programs.gvarsT`, `Programs.zG`, `Programs.thetaStarG`, round 2's stage-4 objects with
   4-slot parameter arrays) as the moment-free special case of NETSOR⊤+ (`GenX`, 5-slot arrays): with
   φ'_a(m; u) = φ_a(u) and no moments read, the executed programs coincide (`gvarsT_eq_genX`) and so do the limit row
   maps (`zG_eq_genX`, slots 0-3 of the limit parameters agree, `rel_thetaStarG`). Hence the general NETSOR⊤ master
   theorem holds WITHOUT any nondegeneracy hypothesis (`netsorGen_master_free`), by `rankStableG_of_momentFree`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.General.RowCvp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The moment-free NETSOR⊤+ nonlinearities of a general NETSOR⊤ program. -/
def phiMF : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => φ k u

/-- No moments. -/
def psi0 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

lemma momentFree_phiMF : GenX.MomentFree (phiMF φ) := fun _ _ _ _ => rfl

lemma jointPL_phiMF (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) : GenX.JointPL (phiMF φ) := by
  intro a
  obtain ⟨L, p, h⟩ := hφ a
  have : GenX.Plx fun v : Fin (a + a) → ℝ => φ a (fun c => v (Fin.natAdd a c)) :=
    LocPL.comp_pl h (F := fun c _ v => v (Fin.natAdd a c)) fun c => GenX.plx_coord _
  exact this.pl

lemma jointPL_psi0 : GenX.JointPL psi0 := fun a =>
  ⟨0, 0, fun u u' => by simp [psi0]⟩

/-! ### The executed programs coincide -/

theorem gvarsT_eq_genX (n : ℕ) : ∀ k, gvarsT mat tr σ φ n k = GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k
  | 0 => rfl
  | k + 1 => by
      funext Ws i
      have ih := gvarsT_eq_genX n k
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr σ φ n k Ws i) _ = Fin.snoc (α := fun _ => ℝ) _ _
      rw [ih]
      congr 1
      have hx : GenX.xin (GenX.xM σ (phiMF φ) psi0) (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws) k
          = fun j => σ k * φ k (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws j) := by
        funext j
        rw [GenX.xin_xM σ (phiMF φ) psi0 _ le_rfl j]
        rfl
      rw [hx]
      by_cases ht : tr k
      · simp only [ht, if_true, Ops.linearT_apply]
        rw [Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      · simp only [ht, Bool.false_eq_true, if_false, Ops.linear_apply]
        rw [Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring

/-! ### The limit row maps coincide -/

/-- Slots 0-3 of a 4-slot and a 5-slot parameter array agree. -/
def RelP {k : ℕ} (θ : ParG k) (θ' : GenX.ParG k) : Prop := ∀ s t (q : Fin 4), θ s t q = θ' s t (Fin.castSucc q)

variable {mat tr σ φ}

lemma RelP.pg_eq {k : ℕ} {θ : ParG k} {θ' : GenX.ParG k} (h : RelP θ θ') (q : Fin 4) (s t : ℕ) :
    Programs.pg θ q s t = GenX.pg θ' (Fin.castSucc q) s t := by
  unfold Programs.pg GenX.pg
  split_ifs <;> first | exact h _ _ q | rfl

lemma RelP.restP {k : ℕ} {θ : ParG (k + 1)} {θ' : GenX.ParG (k + 1)} (h : RelP θ θ') :
    RelP (Programs.restP θ) (GenX.restP θ') := fun s t q => h _ _ q

lemma RelP.growP {k : ℕ} {θ : ParG k} {θ' : GenX.ParG k} (h : RelP θ θ') (r : Fin (k + 1) → Fin 4 → ℝ)
    (r' : Fin (k + 1) → Fin 5 → ℝ) (hr : ∀ t (q : Fin 4), r t q = r' t (Fin.castSucc q)) :
    RelP (Programs.growP θ r) (GenX.growP θ' r') := by
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · simp only [Programs.growP, GenX.growP, Fin.snoc_last]
    exact hr t q
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp only [Programs.growP, GenX.growP, Fin.snoc_castSucc, Fin.snoc_last]
      rfl
    · simp only [Programs.growP, GenX.growP, Fin.snoc_castSucc]
      exact h s' t' q

section Rows

variable (mat tr σ φ)

lemma inp_eq_inpM {m : ℕ} (θ : GenX.ParG m) (k a : ℕ) (u : Fin k → ℝ) :
    inp σ φ k a u = GenX.inpM σ (phiMF φ) θ k a u := by
  unfold inp GenX.inpM
  rfl

variable {mat tr σ φ}

lemma aRow_rel {k m : ℕ} {θ : ParG m} {θ' : GenX.ParG m} (h : RelP θ θ') (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ)
    (s : ℕ) : aRow mat tr θ S e s = GenX.aRow mat tr θ' S e s := by
  unfold aRow GenX.aRow
  simp only [h.pg_eq 1]
  rfl

lemma gamRow_rel {k m : ℕ} {θ : ParG m} {θ' : GenX.ParG m} (h : RelP θ θ') (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ)
    (s : ℕ) : gamRow mat tr θ S e s = GenX.gamRow mat tr θ' S e s := by
  unfold gamRow GenX.gamRow
  rw [aRow_rel h]
  simp only [h.pg_eq 3, h.pg_eq 0, h.pg_eq 2]
  rfl

lemma newG_rel {k : ℕ} {θ : ParG (k + 1)} {θ' : GenX.ParG (k + 1)} (h : RelP θ θ') (S : Fin k → Fin 2 → ℝ)
    (e : ℕ → ℝ) : newG mat tr θ S e = GenX.newG mat tr θ' S e := by
  unfold newG GenX.newG
  simp only [gamRow_rel h, aRow_rel h, h.pg_eq 0, h.pg_eq 2]
  rfl

lemma newD_rel {k : ℕ} {θ : ParG (k + 1)} {θ' : GenX.ParG (k + 1)} (h : RelP θ θ') (S : Fin k → Fin 2 → ℝ) :
    newD mat tr σ φ θ S = GenX.newD mat tr σ (phiMF φ) θ' S := by
  unfold newD GenX.newD
  rw [inp_eq_inpM σ φ θ']
  simp only [h.pg_eq 3, h.pg_eq 0]
  rfl

theorem stG_rel : ∀ (k : ℕ) {θ : ParG k} {θ' : GenX.ParG k}, RelP θ θ' → ∀ e,
    stG mat tr σ φ k θ e = GenX.stG mat tr σ (phiMF φ) k θ' e
  | 0, _, _, _, _ => funext fun c => c.elim0
  | k + 1, θ, θ', h, e => by
      show Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ φ k (Programs.restP θ) (Fin.init e)) _
        = Fin.snoc (α := fun _ => Fin 2 → ℝ) (GenX.stG mat tr σ (phiMF φ) k (GenX.restP θ') (Fin.init e)) _
      rw [stG_rel k h.restP (Fin.init e), newG_rel h, newD_rel h]

lemma zG_rel {k : ℕ} {θ : ParG k} {θ' : GenX.ParG k} (h : RelP θ θ') (e : Fin k → ℝ) :
    zG mat tr σ φ k θ e = GenX.zG mat tr σ (phiMF φ) k θ' e := by
  unfold zG GenX.zG
  rw [stG_rel k h e]

lemma gramG_rel {k : ℕ} {θ : ParG k} {θ' : GenX.ParG k} (h : RelP θ θ') :
    gramG mat tr σ φ k θ = GenX.gramG mat tr σ (phiMF φ) k θ' := by
  funext a b
  unfold gramG GenX.gramG
  simp only [zG_rel h, inp_eq_inpM σ φ θ']

end Rows

variable (mat tr σ φ)

theorem rel_thetaStarG (K : ℕ) : ∀ k, RelP (thetaStarG mat tr σ φ K k) (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k)
  | 0 => fun s => s.elim0
  | k + 1 => by
      have ih := rel_thetaStarG K k
      refine RelP.growP ih _ _ fun t q => ?_
      fin_cases q
      · show cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ K k)) k t
          = cholRec (cls mat tr) (GenX.gramG mat tr σ (phiMF φ) k (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k)) k t
        rw [gramG_rel ih]
      · rfl
      · show (if cls mat tr t = oppClass mat tr k then
            (∫ ξ, aRow mat tr (thetaStarG mat tr σ φ K k) (stG mat tr σ φ k (thetaStarG mat tr σ φ K k) ξ) (eg ξ) t
                * inp σ φ k k (zG mat tr σ φ k (thetaStarG mat tr σ φ K k) ξ) ∂(stdPi k))
              - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
                  cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ K k)) k u
                  * ∫ ξ, aRow mat tr (thetaStarG mat tr σ φ K k) (stG mat tr σ φ k (thetaStarG mat tr σ φ K k) ξ)
                      (eg ξ) t * sg (stG mat tr σ φ k (thetaStarG mat tr σ φ K k) ξ) 1 u ∂(stdPi k)
                else 0
          else 0) = GenX.newRowStar mat tr σ (phiMF φ) psi0 K k (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k) t 2
        simp only [GenX.newRowStar]
        simp only [aRow_rel ih, stG_rel k ih, zG_rel ih, gramG_rel ih, inp_eq_inpM σ φ
          (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K k)]
        rfl
      · show (if (t : ℕ) = k ∧ usedLater mat K k then
            (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ K k)) k k)⁻¹ else 0) = _
        rw [gramG_rel ih]
        rfl

theorem zG_eq_genX (K : ℕ) :
    zG mat tr σ φ K (thetaStarG mat tr σ φ K K) = GenX.zG mat tr σ (phiMF φ) K (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K K) :=
  funext fun e => zG_rel (rel_thetaStarG mat tr σ φ K K) e

/-- **Master theorem for general NETSOR⊤ programs, no nondegeneracy hypothesis.** -/
theorem netsorGen_master_free (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (K : ℕ) :
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n
          - ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have hMF := momentFree_phiMF φ
  have hφ' := jointPL_phiMF φ hφ
  have hOK := GenX.pivotsOK_of_rankStable mat tr σ
    (GenX.rankStableG_of_momentFree mat tr σ hφ' jointPL_psi0 hMF K) K
  have h := GenX.netsorGenM_master_deg mat tr σ hφ' jointPL_psi0 le_rfl hOK ψ L p hψ ε hε
  simp_rw [gvarsT_eq_genX mat tr σ φ, zG_eq_genX mat tr σ φ K]
  exact h

end TensorEngine.Programs
