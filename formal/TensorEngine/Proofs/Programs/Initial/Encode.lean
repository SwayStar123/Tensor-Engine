/- The encoding of a program with initial vectors, exactly at every width and for every draw of the matrices: the
   first d G-vars of the encoding are ξ_ji = (1/√n) Σ_l W_(M+i) j l (`gvarsT_enc_init`), and the rest are the
   G-vars of the program with initial vectors v_j = μ + A ξ_j on the first M matrices (`gvarsT_enc`), with the
   same moments (`momF_enc`). -/
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.General.X.MMom

open MeasureTheory Finset Matrix

noncomputable section

namespace TensorEngine.Programs.IV

open GenX

variable {M d n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

lemma encPhi_add (K : ℕ) (m u : Fin (d + K) → ℝ) :
    encPhi μ A φ (d + K) m u = φ K (fun c => eg m (d + c)) (encRow μ A u K) := by
  unfold encPhi
  rw [if_pos (Nat.le_add_right d K)]
  have h := Nat.add_sub_cancel_left (n := d) (m := K)
  generalize d + K - d = x at h ⊢
  subst h
  rfl

lemma encPsi_add (K : ℕ) (m u : Fin (d + K) → ℝ) :
    encPsi μ A ψ (d + K) m u = ψ K (fun c => eg m (d + c)) (encRow μ A u K) := by
  unfold encPsi
  rw [if_pos (Nat.le_add_right d K)]
  have h := Nat.add_sub_cancel_left (n := d) (m := K)
  generalize d + K - d = x at h ⊢
  subst h
  rfl

/-- The row of the encoding read back: (ξ, g) ↦ (μ + A ξ, g). -/
lemma encRow_append {K : ℕ} (ξ : Fin d → ℝ) (g : Fin K → ℝ) :
    encRow μ A (Fin.append ξ g) K = Fin.append (μ + A *ᵥ ξ) g := by
  funext c
  refine Fin.addCases (fun i => ?_) (fun i => ?_) c
  · have hl : ∀ l : Fin d, eg (Fin.append ξ g) l = ξ l := fun l => by
      rw [eg, dif_pos (by omega)]
      exact Fin.append_left ξ g l
    simp only [encRow, Fin.val_castAdd, i.isLt, ↓reduceDIte, hl, Fin.append_left, Pi.add_apply, Matrix.mulVec,
      dotProduct]
  · have hr : eg (Fin.append ξ g) (d + i) = g i := by
      rw [eg, dif_pos (by omega)]
      exact Fin.append_right ξ g i
    simp only [encRow, Fin.val_natAdd, show ¬ d + (i : ℕ) < d by omega, ↓reduceDIte, hr, Fin.append_right]

lemma append_castLE {K b : ℕ} (x : Fin d → ℝ) (y : Fin K → ℝ) (h : d + b ≤ d + K) :
    (fun c : Fin (d + b) => Fin.append x y (Fin.castLE h c))
      = Fin.append x fun c : Fin b => y (Fin.castLE (by omega) c) := by
  funext c
  refine Fin.addCases (fun i => ?_) (fun i => ?_) c
  · rw [Fin.append_left]
    exact Fin.append_left x y i
  · rw [Fin.append_right]
    exact Fin.append_right x y (Fin.castLE (by omega) i)

/-- The moments of the encoding: the first d are 0, moment d + b is moment b of the program with initial
    vectors. -/
lemma momF_enc {K : ℕ} (ξ : Fin n → Fin d → ℝ) (g : Fin n → Fin K → ℝ) :
    ∀ b ≤ K, momF (encPsi μ A ψ) (fun j => Fin.append (ξ j) (g j)) (d + b)
      = momV ψ (fun j => μ + A *ᵥ ξ j) g b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  rw [momF_eq, momV, dif_pos (by omega), dif_pos hb]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  rw [encPsi_add, append_castLE, encRow_append]
  congr 1
  funext c
  rw [eg, dif_pos (by omega)]
  exact ih c c.isLt (by omega)

variable (K : ℕ)

/-- The encoded input map. -/
abbrev encX : InMap := xM (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ)

/-- The first d G-vars of the encoding are ξ. -/
lemma gvarsT_enc_init (Ws : Idx (M + d) n → ℝ) :
    ∀ k (hk : k ≤ d), gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n k Ws
      = fun j (c : Fin k) => xiOf Ws j (Fin.castLE hk c)
  | 0, _ => funext fun _ => funext fun c => c.elim0
  | k + 1, hk => by
      have ih := gvarsT_enc_init Ws k (by omega)
      have hx : GenX.xin (encX σ φ ψ μ A) (gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n k Ws) k
          = fun _ => 1 := by
        funext j
        rw [xin_xM _ _ _ _ le_rfl, encSig, encPhi, if_pos (by omega), if_neg (by omega), mul_one]
      have hm : encMat mat d k = Fin.natAdd M ⟨k, by omega⟩ := by
        rw [encMat, dif_pos (by omega)]
        rfl
      have ht : encTr tr d k = false := by rw [encTr, if_pos (by omega)]
      funext j c
      simp only [gvarsT, ht, hx, hm, Bool.false_eq_true, if_false]
      refine Fin.lastCases ?_ (fun c => ?_) c
      · rw [Fin.snoc_last]
        rfl
      · rw [Fin.snoc_castSucc, ih]
        rfl

/-- **The encoding, exactly.** The G-vars of the encoding are (ξ, the G-vars of the program with initial vectors
    v_j = μ + A ξ_j on the first M matrices). -/
lemma gvarsT_enc (Ws : Idx (M + d) n → ℝ) :
    ∀ K, gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n (d + K) Ws
      = fun j => Fin.append (xiOf Ws j) (gvarsV mat tr σ φ ψ n (vOf μ A Ws) K (restr Ws) j)
  | 0 => by
      funext j c
      exact (congrFun (congrFun (gvarsT_enc_init mat tr σ φ ψ μ A Ws d le_rfl) j) c).trans
        (Fin.append_left (xiOf Ws j) Fin.elim0 c).symm
  | K + 1 => by
      have ih := gvarsT_enc Ws K
      have hx : GenX.xin (encX σ φ ψ μ A) (gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n (d + K) Ws) (d + K)
          = inpV σ φ ψ (vOf μ A Ws) (gvarsV mat tr σ φ ψ n (vOf μ A Ws) K (restr Ws)) := by
        funext j
        rw [xin_xM _ _ _ _ le_rfl, encSig, if_neg (by omega), Nat.add_sub_cancel_left, encPhi_add, ih,
          inpV]
        congr 1
        congr 1
        · funext c
          rw [eg, dif_pos (by omega)]
          exact momF_enc ψ μ A (fun j => xiOf Ws j) _ c c.isLt.le
        · simp only [Fin.castLE_refl]
          exact encRow_append μ A _ _
      have hm : encMat mat d (d + K) = Fin.castAdd d (mat K) := by
        rw [encMat, dif_neg (by omega), Nat.add_sub_cancel_left]
      have ht : encTr tr d (d + K) = tr K := by rw [encTr, if_neg (by omega), Nat.add_sub_cancel_left]
      show gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n (d + K + 1) Ws = _
      funext j
      simp only [gvarsT, gvarsV, hx, hm, ht]
      rw [Fin.append_snoc, ih]
      rfl

/-- The test averages of the encoding are those of the program with initial vectors. -/
lemma avg_enc (f : (Fin (d + K) → ℝ) → ℝ) (Ws : Idx (M + d) n → ℝ) :
    (∑ j, f (encRow μ A (gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n (d + K) Ws j) K)) / n
      = (∑ j, f (Fin.append (vOf μ A Ws j) (gvarsV mat tr σ φ ψ n (vOf μ A Ws) K (restr Ws) j))) / n := by
  rw [gvarsT_enc]
  simp only [encRow_append]
  rfl

/-- The moments of the encoding are those of the program with initial vectors. -/
lemma mom_enc (Ws : Idx (M + d) n → ℝ) {b : ℕ} (hb : b ≤ K) :
    momF (encPsi μ A ψ) (gvarsT (encMat mat d) (encTr tr d) (encX σ φ ψ μ A) n (d + K) Ws) (d + b)
      = momV ψ (vOf μ A Ws) (gvarsV mat tr σ φ ψ n (vOf μ A Ws) K (restr Ws)) b := by
  rw [gvarsT_enc]
  exact momF_enc ψ μ A _ _ b hb

end TensorEngine.Programs.IV
