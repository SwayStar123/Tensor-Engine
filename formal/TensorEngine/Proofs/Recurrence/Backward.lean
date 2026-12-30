/- The delta rule's backward. One executed step X + (β k)(v - e Xᵀk)ᵀ, X = diag(α) S, pulls a state cotangent G back
   to diag(α)(G - e β k (Gᵀk)ᵀ) and gives the decay, write strength, key and value their shares (`rank_one`, the local
   rule behind the key / beta / decay claims); fed to `Chain.Reverse.gradient` it gives `scan`, the real derivative
   of the executed `Ops.deltaRuleScan` read against fixed output cotangents, carried by the post-write adjoint. -/
import Mathlib.Data.Matrix.Mul
import TensorEngine.Proofs.ChainReverse
import TensorEngine.Proofs.Recurrence.Step

noncomputable section

namespace TensorEngine.Chain.Reverse

open Finset Matrix TensorEngine.DeltaMemory

variable {n m : ℕ}

def rank (x : V n) (y : V m) : M n m := fun i j => x i * y j
def rows (a : V n) (S : M n m) : M n m := fun i j => a i * S i j
/-- Sᵀ k. -/
def probe (S : M n m) (k : V n) : V m := fun j => ∑ i, k i * S i j
/-- S v. -/
def proj (S : M n m) (v : V m) : V n := fun i => ∑ j, S i j * v j

def VJet (x : ℝ → V n) (d : V n) : Prop := ∀ i, HasDerivAt (fun z => x z i) (d i) 0

lemma vfixed (x : V n) : VJet (fun _ => x) 0 := fun _ => hasDerivAt_const _ _

lemma line (x u : V n) : VJet (fun z i => x i + z * u i) u := fun i => by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (u i)).const_add (x i)

lemma rank_probe (k : V n) (v : V m) (X : M n m) : pair (rank k v) X = v ⬝ᵥ probe X k := by
  simp only [rank, pair, dotProduct, probe, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

lemma rank_proj (k : V n) (v : V m) (X : M n m) : pair (rank k v) X = proj X v ⬝ᵥ k := by
  simp only [rank, pair, dotProduct, proj, sum_mul]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

lemma probe_proj (X : M n m) (x : V n) (v : V m) : v ⬝ᵥ probe X x = proj X v ⬝ᵥ x :=
  (rank_probe x v X).symm.trans (rank_proj x v X)

/-- One executed step with erasure switch `e`. -/
def step (e b : ℝ) (a k : V n) (v : V m) (S : M n m) : M n m := rows a S + rank (b • k) (v - e • probe (rows a S) k)

/-- The erasure's transpose G - e β k (Gᵀk)ᵀ. -/
def eraseT (e b : ℝ) (k : V n) (G : M n m) : M n m := G - (e * b) • rank k (probe G k)

def pullback (e b : ℝ) (a k : V n) (G : M n m) : M n m := rows a (eraseT e b k G)

/-- The step's parameter share: decay, write strength, value and key directions paired with their gradients. -/
def slots (e b : ℝ) (a k : V n) (v : V m) (db : ℝ) (da dk : V n) (dv : V m) (S G : M n m) : ℝ :=
  da ⬝ᵥ (fun i => S i ⬝ᵥ eraseT e b k G i) + db * (probe G k ⬝ᵥ (v - e • probe (rows a S) k)) +
    b • probe G k ⬝ᵥ dv + (b • proj G (v - e • probe (rows a S) k) - (e * b) • proj (rows a S) (probe G k)) ⬝ᵥ dk

lemma step_apply (e b : ℝ) (a k : V n) (v : V m) (S : M n m) (i : Fin n) (j : Fin m) :
    step e b a k v S i j = a i * S i j - e * b * k i * ∑ l, k l * (a l * S l j) + b * k i * v j := by
  simp only [step, Pi.add_apply, rows, rank, Pi.smul_apply, smul_eq_mul, Pi.sub_apply, probe]
  ring

lemma row_pull (H S D : M n m) (a da : V n) :
    pair H (rows da S + rows a D) = pair (rows a H) D + da ⬝ᵥ fun i => S i ⬝ᵥ H i := by
  rw [add_pair, add_comm]
  congr 1
  · exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by simp only [rows]; ring
  · simp only [dotProduct, pair, rows, mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

lemma erase_pull (e b : ℝ) (k : V n) (G Y : M n m) :
    pair (eraseT e b k G) Y = pair G Y - e * b * (probe G k ⬝ᵥ probe Y k) := by
  rw [← rank_probe]
  simp [pair, eraseT, sub_mul, mul_assoc, mul_sum, sum_sub_distrib]

/-- **The rank-one step's local derivative.** -/
theorem rank_one {a k : ℝ → V n} {v : ℝ → V m} {b : ℝ → ℝ} {da dk : V n} {dv : V m} {db : ℝ} (e : ℝ)
    (ha : VJet a da) (hk : VJet k dk) (hv : VJet v dv) (hb : HasDerivAt b db 0) :
    Pull (fun z => step e (b z) (a z) (k z) (v z)) (fun _ => pullback e (b 0) (a 0) (k 0))
      (slots e (b 0) (a 0) (k 0) (v 0) db da dk dv) := by
  intro S D hs
  set X := rows (a 0) (S 0)
  set Y := rows da (S 0) + rows (a 0) D
  set r := v 0 - e • probe X (k 0)
  have hx : Jet (fun z => rows (a z) (S z)) Y := fun i j => (ha i).fun_mul (hs i j)
  have hw : VJet (fun z => b z • k z) (db • k 0 + b 0 • dk) := fun i => hb.fun_mul (hk i)
  have hr : VJet (fun z => v z - e • probe (rows (a z) (S z)) (k z)) (dv - e • (probe X dk + probe Y (k 0))) :=
    fun j => (hv j).fun_sub (((HasDerivAt.fun_sum fun i _ => (hk i).fun_mul (hx i j)).congr_deriv
      (by simp [probe, X, sum_add_distrib])).const_mul e)
  refine ⟨Y + (rank (db • k 0 + b 0 • dk) r + rank (b 0 • k 0) (dv - e • (probe X dk + probe Y (k 0)))),
    fun i j => (hx i j).fun_add ((hw i).fun_mul (hr j)), fun G => ?_⟩
  have h : pair G Y - e * b 0 * (probe G (k 0) ⬝ᵥ probe Y (k 0)) =
      pair (pullback e (b 0) (a 0) (k 0) G) D + da ⬝ᵥ fun i => S 0 i ⬝ᵥ eraseT e (b 0) (k 0) G i := by
    rw [← erase_pull]
    exact row_pull _ (S 0) D (a 0) da
  have hp (x : V n) (c : ℝ) : probe G (c • x) = c • probe G x := by
    funext j
    simp [probe, mul_sum, mul_assoc]
  rw [add_pair G Y, add_pair G (rank _ r), pair_comm G (rank _ r), rank_proj, pair_comm G (rank _ (dv - _)), rank_probe,
    sub_eq_iff_eq_add.mp h, hp]
  simp only [slots, pullback, dotProduct_add, add_dotProduct, dotProduct_sub, sub_dotProduct, dotProduct_smul,
    smul_dotProduct, smul_eq_mul]
  rw [dotProduct_comm (probe X dk), probe_proj X dk, dotProduct_comm (probe Y (k 0)), dotProduct_comm dv,
    ← probe_proj G (k 0) r]
  simp only [X, r, sub_dotProduct, smul_dotProduct, smul_eq_mul, dotProduct_comm (probe G (k 0))]
  ring

/-- `rank_one` at a frozen state, entrywise (the claims' form of one step paired with G). -/
lemma frozen (S G : M n m) {a k : ℝ → V n} {v : ℝ → V m} {b : ℝ → ℝ} {da dk : V n} {dv : V m} {db : ℝ} (e : ℝ)
    (ha : VJet a da) (hk : VJet k dk) (hv : VJet v dv) (hb : HasDerivAt b db 0) :
    HasDerivAt (fun z => ∑ i, ∑ j, G i j *
        (a z i * S i j - e * b z * k z i * ∑ l, k z l * (a z l * S l j) + b z * k z i * v z j))
      (slots e (b 0) (a 0) (k 0) (v 0) db da dk dv S G) 0 := by
  simpa only [pair, step_apply] using (rank_one e ha hk hv hb).at_fixed S G

/-- Position-indexed curves restricted to the scan's `T` positions. -/
def clip {E : Type} (T : ℕ) (x : ℕ → ℝ → E) (z : ℝ) : Fin T → E := fun t => x t z

/-- **The executed scan's derivative.** All queries, keys, values, decays and write strengths move along curves
    differentiable at 0; the reads are paired with fixed cotangents `g`. The derivative is the reverse chain's:
    each position's query against S_{t+1} g_t and its step's share against the post-write adjoint G_t. -/
theorem scan (T : ℕ) (erase : Bool) (q k a : ℕ → ℝ → V n) (v : ℕ → ℝ → V m) (b : ℕ → ℝ → ℝ) (g : ℕ → V m)
    (dq dk da : ℕ → V n) (dv : ℕ → V m) (db : ℕ → ℝ) (hq : ∀ t < T, VJet (q t) (dq t))
    (hk : ∀ t < T, VJet (k t) (dk t)) (hv : ∀ t < T, VJet (v t) (dv t)) (ha : ∀ t < T, VJet (a t) (da t))
    (hb : ∀ t < T, HasDerivAt (b t) (db t) 0) :
    let e : ℝ := if erase then 1 else 0
    let S := fun t z => deltaRuleState erase (clip T k z) (clip T v z) (clip T a z) (clip T b z) 0 t
    let G := post T (fun t => pullback e (b t 0) (a t 0) (k t 0)) (fun t => rank (q t 0) (g t))
    HasDerivAt (fun z => ∑ t : Fin T, ∑ j, g t j *
        Ops.deltaRuleScan erase (clip T q z) (clip T k z) (clip T v z) (clip T a z) (clip T b z) t j)
      (∑ t ∈ range T, (proj (S (t + 1) 0) (g t) ⬝ᵥ dq t +
        slots e (b t 0) (a t 0) (k t 0) (v t 0) (db t) (da t) (dk t) (dv t) (S t 0) (G t))) 0 := by
  intro e S G
  have h0 : Jet (S 0) 0 := by simpa [S] using fixed (0 : M n m)
  have hs : ∀ t < T, S (t + 1) = fun z => step e (b t z) (a t z) (k t z) (v t z) (S t z) := fun t ht => by
    funext z i j
    simp only [S, deltaRuleState_succ _ _ _ _ _ _ ht, deltaRuleStep_apply_e, step_apply]
    rfl
  have h := gradient T S (fun t z => rank (q t z) (g t)) 0 (fun t => rank (dq t) (g t)) _
    (fun t _ => pullback e (b t 0) (a t 0) (k t 0)) _ h0
    (by funext i j; simp [pullback, rows, eraseT, rank, probe]) hs
    (fun t ht => rank_one e (ha t ht) (hk t ht) (hv t ht) (hb t ht))
    (fun t ht i j => (hq t ht i).mul_const (g t j))
  refine (h.congr_deriv (by simp [rank_proj]; rfl)).congr_of_eventuallyEq (Filter.Eventually.of_forall fun z => ?_)
  dsimp only
  rw [← Fin.sum_univ_eq_sum_range (fun t => pair (rank (q t z) (g t)) (S (t + 1) z)) T]
  refine sum_congr rfl fun t _ => ?_
  rw [rank_probe]
  simp only [deltaRuleScan_eq_state, dotProduct, probe, mul_sum]
  rfl

end TensorEngine.Chain.Reverse
