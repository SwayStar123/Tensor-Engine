/- Congruence of NETSOR⊤+ programs (same matrices, transposes, σ): two programs whose input and moment maps agree at
   the limit moments of the first have the same limit row map and limit parameters (`thetaStarG_congr_at`); two whose
   maps agree at the first's realised moments have the same G-vars and moments (`gvarsT_moment_congr`). Pure algebra
   on the definitions of `MDefs.lean`. -/
import TensorEngine.Proofs.Programs.General.X.MRowBase
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

section Limit

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ φ' ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- φ and φ' agree at the moments stored in θ, for the instructions a ≤ k. -/
def AgreeAt (φ φ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {m : ℕ} (θ : ParG m) (k : ℕ) : Prop :=
  ∀ a ≤ k, ∀ u : Fin a → ℝ, φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u

lemma inpM_congr_phi {m : ℕ} (θ : ParG m) {k : ℕ} (h : AgreeAt φ φ' θ k) (a : ℕ) (u : Fin k → ℝ) :
    inpM σ φ θ k a u = inpM σ φ' θ k a u := by
  unfold inpM
  split_ifs with ha
  · rw [h a ha]
  · rfl

lemma stG_congr_phi : ∀ (k : ℕ) (θ : ParG k), (∀ a < k, ∀ u : Fin a → ℝ,
    φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u) →
      stG mat tr σ φ k θ = stG mat tr σ φ' k θ
  | 0, _, _ => by funext e s; exact s.elim0
  | k + 1, θ, h => by
      have hr : stG mat tr σ φ k (restP θ) = stG mat tr σ φ' k (restP θ) :=
        stG_congr_phi k (restP θ) fun a ha u => by
          have hm : (fun b : Fin a => pg (restP θ) 4 b b) = fun b : Fin a => pg θ 4 b b :=
            funext fun b => pg_restP θ 4 (b.isLt.trans ha) (b.isLt.trans ha)
          rw [hm]
          exact h a (ha.trans (Nat.lt_succ_self k)) u
      funext e
      simp only [stG]
      rw [hr]
      congr 2
      unfold newD
      rw [inpM_congr_phi σ θ (k := k) (fun a ha u => h a (Nat.lt_succ_of_le ha) u)]

lemma zG_congr_phi {k : ℕ} (θ : ParG k) (h : ∀ a < k, ∀ u : Fin a → ℝ,
    φ a (fun b : Fin a => pg θ 4 b b) u = φ' a (fun b : Fin a => pg θ 4 b b) u) :
    zG mat tr σ φ k θ = zG mat tr σ φ' k θ := by
  unfold zG
  rw [stG_congr_phi mat tr σ k θ h]

lemma gramG_congr_phi {k : ℕ} (θ : ParG k) (h : AgreeAt φ φ' θ k) :
    gramG mat tr σ φ k θ = gramG mat tr σ φ' k θ := by
  funext a b
  unfold gramG
  rw [zG_congr_phi mat tr σ θ fun a ha u => h a ha.le u]
  simp only [inpM_congr_phi σ θ h]

lemma newRowStar_congr_at {K k : ℕ} (θ : ParG k) (h : AgreeAt φ φ' θ k)
    (hψ : ∀ u : Fin k → ℝ, ψ k (fun b : Fin k => pg θ 4 b b) u = ψ' k (fun b : Fin k => pg θ 4 b b) u) :
    newRowStar mat tr σ φ ψ K k θ = newRowStar mat tr σ φ' ψ' K k θ := by
  have hs : stG mat tr σ φ k θ = stG mat tr σ φ' k θ := stG_congr_phi mat tr σ k θ fun a ha u => h a ha.le u
  have hz : zG mat tr σ φ k θ = zG mat tr σ φ' k θ := zG_congr_phi mat tr σ θ fun a ha u => h a ha.le u
  have hg := gramG_congr_phi mat tr σ θ h
  funext t
  unfold newRowStar
  simp only [hs, hz, hg, inpM_congr_phi σ θ h, hψ]

/-- **Limit congruence.** If φ' and ψ' agree with φ and ψ at the limit moments of the first program at every stage
    a < k, the two programs have the same limit parameters at stage k. -/
theorem thetaStarG_congr_at (K : ℕ) : ∀ k, (∀ a < k, ∀ u : Fin a → ℝ,
      φ a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u
          = φ' a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u ∧
        ψ a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u
          = ψ' a (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b) u) →
    thetaStarG mat tr σ φ' ψ' K k = thetaStarG mat tr σ φ ψ K k
  | 0, _ => rfl
  | k + 1, h => by
      have ih := thetaStarG_congr_at K k fun a ha u => h a (ha.trans (Nat.lt_succ_self k)) u
      show growP (thetaStarG mat tr σ φ' ψ' K k) (newRowStar mat tr σ φ' ψ' K k (thetaStarG mat tr σ φ' ψ' K k))
        = growP (thetaStarG mat tr σ φ ψ K k) (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k))
      rw [ih]
      have hstage : ∀ a ≤ k, (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K k) 4 b b)
          = fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b := fun a ha =>
        funext fun b => pg_thetaStarGM_stage mat tr σ φ ψ ha 4 b.isLt b.isLt
      have hA : AgreeAt φ φ' (thetaStarG mat tr σ φ ψ K k) k := fun a ha u => by
        rw [hstage a ha]
        exact (h a (Nat.lt_succ_of_le ha) u).1
      have hN : newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k)
          = newRowStar mat tr σ φ' ψ' K k (thetaStarG mat tr σ φ ψ K k) :=
        newRowStar_congr_at (φ' := φ') (ψ' := ψ') mat tr σ (K := K) _ hA fun u => by
          rw [hstage k le_rfl]
          exact (h k (Nat.lt_succ_self k) u).2
      rw [hN]

end Limit

/-! ### Two NETSOR⊤+ programs that agree at the realised moments -/

section Congr

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ φ' ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n : ℕ} (K : ℕ) (Ws : Idx M n → ℝ)

/-- If the input and moment maps of a second program agree with the first's at the first program's realised
    moments (for every row), the two programs have the same G-vars and moments. -/
theorem gvarsT_moment_congr
    (h : ∀ k < K, ∀ u : Fin k → ℝ,
      φ k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u
          = φ' k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u ∧
        ψ k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u
          = ψ' k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u) :
    gvarsT mat tr (xM σ φ' ψ') n K Ws = gvarsT mat tr (xM σ φ ψ) n K Ws ∧
      ∀ b < K, momF ψ' (gvarsT mat tr (xM σ φ' ψ') n K Ws) b = momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b := by
  set G := gvarsT mat tr (xM σ φ ψ) n K Ws with hG
  have hmom : ∀ b < K, momF ψ' G b = momF ψ G b := by
    intro b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    rw [momF_eq, momF_eq, dif_pos hb.le, dif_pos hb.le]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have h1 : (fun c : Fin b => momF ψ' G c) = fun c : Fin b => momF ψ G c :=
      funext fun c => ih c c.isLt (c.isLt.trans hb)
    rw [h1]
    exact ((h b hb _).2).symm
  have hg : ∀ k ≤ K, gvarsT mat tr (xM σ φ' ψ') n k Ws = gvarsT mat tr (xM σ φ ψ) n k Ws := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
        intro hk
        have hk' : k < K := hk
        have ih' := ih hk'.le
        have hx : xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k
            = xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k := by
          rw [ih']
          funext j
          rw [xin_xM σ φ' ψ' _ le_rfl j, xin_xM σ φ ψ _ le_rfl j]
          have hres := gvarsT_restrict mat tr (xM σ φ ψ) Ws hk'.le
          have hm' : (fun b : Fin k => momF ψ' (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
              = fun b : Fin k => momF ψ G b := by
            funext b
            rw [← hres, momF_restrict ψ' G hk'.le b b.isLt.le, hmom b (b.isLt.trans hk')]
          have hm : (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
              = fun b : Fin k => momF ψ G b := by
            funext b
            rw [← hres, momF_restrict ψ G hk'.le b b.isLt.le]
          rw [hm', hm, (h k hk' _).1]
        show (fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr (xM σ φ' ψ') n k Ws i)
            ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k)
              else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k)) i)) Ws
          = (fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr (xM σ φ ψ) n k Ws i)
            ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k)
              else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k)) i)) Ws
        simp only
        rw [hx, ih']
  have hK := hg K le_rfl
  refine ⟨hK, fun b hb => ?_⟩
  rw [hK]
  exact hmom b hb

end Congr

end TensorEngine.Programs.GenX
