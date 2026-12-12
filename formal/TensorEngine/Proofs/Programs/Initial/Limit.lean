/- The limit of the initial vectors: the first d coordinates of the encoding's limit row map are the Gaussian row
   itself (`zG_enc_init`: a fresh matrix on the input 1 has limit pivot 1 and no other use of its classes), so
   the limit row of the initial vectors is μ + A ξ_(<d), ξ ~ N(0, I) (`zV_init`), and the limit row reads ξ_(<d)
   only through it (`zV_congr`). The terminal moment is E ψ_K(θ̊_(<K); Z) (`momLimV_top`, TP4 ZMoment). -/
import TensorEngine.Proofs.Programs.General.X.MRowBase
import TensorEngine.Proofs.Programs.Initial.Encode

open MeasureTheory Finset Matrix

noncomputable section

namespace TensorEngine.Programs.IV

open GenX

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-- An instruction t < k < d shares neither the class nor the opposite class of k. -/
lemma cls_enc_ne {t k : ℕ} (htk : t < k) (hk : k < d) :
    cls (encMat mat d) (encTr tr d) t ≠ cls (encMat mat d) (encTr tr d) k ∧
      cls (encMat mat d) (encTr tr d) t ≠ oppClass (encMat mat d) (encTr tr d) k := by
  have hm : ∀ s < d, ((encMat mat d s : Fin (M + d)) : ℕ) = M + s := fun s hs => by
    simp only [encMat, dif_pos hs]
  have ht : ∀ s < d, encTr tr d s = false := fun s hs => by simp only [encTr, if_pos hs]
  have hvt := hm t (by omega)
  have hvk := hm k hk
  have htt := ht t (by omega)
  have htk := ht k hk
  constructor
  · intro h
    have := congrArg Fin.val h
    simp only [cls, hvt, hvk, htt, htk, Bool.false_eq_true, if_false] at this
    omega
  · intro h
    have := congrArg Fin.val h
    simp only [cls, oppClass, bClass, hvt, hvk, htt, htk, Bool.false_eq_true, if_false] at this
    omega

/-- The coordinates s < d of the encoding's limit row map are the Gaussian row. -/
lemma zG_enc_init (K : ℕ) : ∀ k (e : Fin k → ℝ) (s : Fin k), (s : ℕ) < d →
    GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e s = e s
  | 0, _, s, _ => s.elim0
  | k + 1, e, s, hs => by
      have hθ : thetaV mat tr σ φ ψ μ A K (k + 1) = GenX.growP (thetaV mat tr σ φ ψ μ A K k)
          (GenX.newRowStar (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) k
            (thetaV mat tr σ φ ψ μ A K k)) := rfl
      induction s using Fin.lastCases with
      | cast s =>
        simp only [Fin.coe_castSucc] at hs
        have h := congrFun (GenX.init_zGM (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ)
          (thetaV mat tr σ φ ψ μ A K (k + 1)) e) s
        rw [hθ, GenX.restP_growP] at h
        simp only [Fin.init] at h
        rw [hθ, h, zG_enc_init K k (Fin.init e) s hs]
        rfl
      | last =>
        simp only [Fin.val_last] at hs
        have hne := fun t (htk : t < k) => cls_enc_ne mat tr htk hs
        have hpiv : GenX.pg (thetaV mat tr σ φ ψ μ A K (k + 1)) 0 k k = 1 := by
          rw [hθ, GenX.pg_growP_new _ _ 0 (Nat.lt_succ_self k)]
          simp only [GenX.newRowStar, Matrix.cons_val_zero]
          rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).1, sub_zero]
          have h1 : ∀ ξ : Fin k → ℝ, GenX.inpM (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K k) k k
              (GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) ξ)
              = 1 := fun ξ => by
            simp only [GenX.inpM, dif_pos le_rfl, encSig, encPhi, if_pos hs, if_neg (show ¬ d ≤ k by omega), mul_one]
          simp only [GenX.gramG, h1, mul_one, integral_const, probReal_univ, smul_eq_mul, Real.sqrt_one]
        simp only [GenX.zG, GenX.stG, Fin.snoc_last, Matrix.cons_val_zero, GenX.newG, GenX.aRow]
        rw [Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).1,
          Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).2,
          Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).2, hpiv, GenX.eg_last]
        ring

/-- **The limit of the initial vectors.** The limit row's first d coordinates are μ + A ξ_(<d). -/
theorem zV_init (K : ℕ) (ξ : Fin (d + K) → ℝ) (i : Fin d) :
    zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i) = μ i + ∑ l, A i l * ξ (Fin.castAdd K l) := by
  simp only [zV, encRow, Fin.val_castAdd, i.isLt, ↓reduceDIte]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [eg, dif_pos (by omega)]
  exact congrArg _ (zG_enc_init mat tr σ φ ψ μ A K (d + K) ξ ⟨l, by omega⟩ l.isLt)

/-- A fresh instruction s < d ≤ k does not share k's class. -/
lemma cls_fresh_ne {s k : ℕ} (hs : s < d) (hk : d ≤ k) :
    cls (encMat mat d) (encTr tr d) s ≠ cls (encMat mat d) (encTr tr d) k := by
  intro h
  have := congrArg Fin.val h
  have hs' : ((encMat mat d s : Fin (M + d)) : ℕ) = M + s := by simp only [encMat, dif_pos hs]
  have hk' : ((encMat mat d k : Fin (M + d)) : ℕ) < M := by
    simp only [encMat, dif_neg (show ¬ k < d by omega), Fin.val_castAdd]
    exact (mat (k - d)).isLt
  simp only [cls] at this
  split_ifs at this <;> omega

/-- The encoding's limit row map reads the Gaussian row's first d coordinates only through A ξ_(<d): the direction
    coordinates, and the G-var coordinates s ≥ d, agree for rows with equal ξ_(≥d) and A ξ_(<d). -/
lemma stG_enc_congr (K : ℕ) : ∀ k (e e' : Fin k → ℝ), (∀ s, d ≤ s → eg e s = eg e' s) →
    (d ≤ k → ∀ i : Fin d, ∑ l, A i l * eg e l = ∑ l, A i l * eg e' l) →
    (∀ t, sg (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e) 1 t
        = sg (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e') 1 t) ∧
    (∀ t, d ≤ t →
      sg (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e) 0 t
        = sg (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e') 0 t)
  | 0, _, _, _, _ => ⟨fun t => by simp [sg], fun t _ => by simp [sg]⟩
  | k + 1, e, e', he, hA => by
      have hres : GenX.restP (thetaV mat tr σ φ ψ μ A K (k + 1)) = thetaV mat tr σ φ ψ μ A K k :=
        GenX.restP_growP _ _
      have hi : ∀ s, d ≤ s → eg (Fin.init e) s = eg (Fin.init e') s := fun s hs => by
        by_cases hsk : s < k
        · rw [GenX.eg_init e hsk, GenX.eg_init e' hsk]
          exact he s hs
        · simp [eg, hsk]
      have hAi : d ≤ k → ∀ i : Fin d, ∑ l, A i l * eg (Fin.init e) l = ∑ l, A i l * eg (Fin.init e') l :=
        fun hk i => by
          have h1 : ∀ l : Fin d, eg (Fin.init e) l = eg e l := fun l => GenX.eg_init e (by omega)
          have h2 : ∀ l : Fin d, eg (Fin.init e') l = eg e' l := fun l => GenX.eg_init e' (by omega)
          simp only [h1, h2]
          exact hA (by omega) i
      obtain ⟨ih1, ih0⟩ := stG_enc_congr K k (Fin.init e) (Fin.init e') hi hAi
      set S := GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k)
        (Fin.init e)
      set S' := GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k)
        (Fin.init e')
      -- the first d G-var coordinates are the Gaussian row
      have hz : ∀ (x : Fin k → ℝ) (l : ℕ) (hl : l < k), l < d →
          GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) x
            ⟨l, hl⟩ 0 = eg x l := fun x l hl hld => by
        rw [eg, dif_pos hl]
        exact zG_enc_init mat tr σ φ ψ μ A K k x ⟨l, hl⟩ hld
      have hinp : GenX.inpM (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K (k + 1)) k k (fun s => S s 0)
          = GenX.inpM (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K (k + 1)) k k (fun s => S' s 0) := by
        unfold GenX.inpM
        rw [dif_pos le_rfl, dif_pos le_rfl]
        unfold encPhi
        by_cases hk : d ≤ k
        · rw [if_pos hk, if_pos hk]
          congr 2
          funext c
          unfold encRow
          by_cases hc : (c : ℕ) < d
          · rw [dif_pos hc, dif_pos hc]
            congr 1
            have h1 : ∀ l : Fin d, eg (fun c : Fin k => S (Fin.castLE le_rfl c) 0) l = eg (Fin.init e) l :=
              fun l => by
                rw [eg, dif_pos (by omega)]
                exact hz _ l (by omega) l.isLt
            have h1' : ∀ l : Fin d, eg (fun c : Fin k => S' (Fin.castLE le_rfl c) 0) l = eg (Fin.init e') l :=
              fun l => by
                rw [eg, dif_pos (by omega)]
                exact hz _ l (by omega) l.isLt
            simp only [h1, h1']
            exact hAi hk ⟨c, hc⟩
          · rw [dif_neg hc, dif_neg hc]
            unfold eg
            split_ifs with hck
            · have := ih0 c (by omega)
              simp only [sg, dif_pos hck] at this
              exact this
            · rfl
        · rw [if_neg hk, if_neg hk]
      have hnew1 : GenX.newD (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ)
          (thetaV mat tr σ φ ψ μ A K (k + 1)) S
          = GenX.newD (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K (k + 1)) S' := by
        unfold GenX.newD
        rw [hinp]
        simp only [ih1]
      have hnew0 : d ≤ k → GenX.newG (encMat mat d) (encTr tr d) (thetaV mat tr σ φ ψ μ A K (k + 1)) S (eg e)
          = GenX.newG (encMat mat d) (encTr tr d) (thetaV mat tr σ φ ψ μ A K (k + 1)) S' (eg e') := by
        intro hk
        unfold GenX.newG GenX.gamRow GenX.aRow
        simp only [ih1]
        rw [he k hk]
        congr 2
        refine Finset.sum_congr rfl fun s _ => ?_
        split_ifs with hc
        · rw [he s (by by_contra hs; exact cls_fresh_ne mat tr (by omega) hk hc)]
        · rfl
      have hst : ∀ x : Fin (k + 1) → ℝ, GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (k + 1)
          (thetaV mat tr σ φ ψ μ A K (k + 1)) x = Fin.snoc (α := fun _ => Fin 2 → ℝ)
            (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k)
              (Fin.init x))
            ![GenX.newG (encMat mat d) (encTr tr d) (thetaV mat tr σ φ ψ μ A K (k + 1))
                (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k)
                  (Fin.init x)) (eg x),
              GenX.newD (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K (k + 1))
                (GenX.stG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k)
                  (Fin.init x))] := fun x => by
        simp only [GenX.stG, hres]
      rw [hst e, hst e']
      refine ⟨fun t => ?_, fun t ht => ?_⟩
      · rcases lt_trichotomy t k with h | rfl | h
        · rw [GenX.sg_snoc_lt _ _ _ h, GenX.sg_snoc_lt _ _ _ h]
          exact ih1 t
        · rw [GenX.sg_snoc_last, GenX.sg_snoc_last]
          simpa using hnew1
        · simp [sg, show ¬ t < k + 1 by omega]
      · rcases lt_trichotomy t k with h | rfl | h
        · rw [GenX.sg_snoc_lt _ _ _ h, GenX.sg_snoc_lt _ _ _ h]
          exact ih0 t ht
        · rw [GenX.sg_snoc_last, GenX.sg_snoc_last]
          simpa using hnew0 ht
        · simp [sg, show ¬ t < k + 1 by omega]

/-- **The initial vectors enter the limit only through v = μ + A ξ_(<d)** (TP IV Def 7.3: Z^v is independent of every
    Ẑ): rows with equal ξ_(≥d) and equal A ξ_(<d) have equal limit rows. -/
theorem zV_congr (K : ℕ) (ξ ξ' : Fin (d + K) → ℝ) (h1 : ∀ i : Fin K, ξ (Fin.natAdd d i) = ξ' (Fin.natAdd d i))
    (h2 : A *ᵥ (fun l => ξ (Fin.castAdd K l)) = A *ᵥ (fun l => ξ' (Fin.castAdd K l))) :
    zV mat tr σ φ ψ μ A K ξ = zV mat tr σ φ ψ μ A K ξ' := by
  have he : ∀ s, d ≤ s → eg ξ s = eg ξ' s := fun s hs => by
    unfold eg
    split_ifs with h
    · have := h1 ⟨s - d, by omega⟩
      have e : (Fin.natAdd d ⟨s - d, by omega⟩ : Fin (d + K)) = ⟨s, h⟩ := Fin.ext (by simp; omega)
      rwa [e] at this
    · rfl
  have hA : ∀ i : Fin d, ∑ l, A i l * eg ξ l = ∑ l, A i l * eg ξ' l := fun i => by
    have := congrFun h2 i
    simp only [Matrix.mulVec, dotProduct] at this
    have hl : ∀ (x : Fin (d + K) → ℝ) (l : Fin d), eg x l = x (Fin.castAdd K l) := fun x l => by
      rw [eg, dif_pos (by omega)]
      rfl
    simp only [hl]
    exact this
  have h0 := (stG_enc_congr mat tr σ φ ψ μ A K (d + K) ξ ξ' he fun _ => hA).2
  have hz : ∀ (x : Fin (d + K) → ℝ) (l : Fin d), eg (GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ)
      (d + K) (thetaV mat tr σ φ ψ μ A K (d + K)) x) l = eg x l := fun x l => by
    rw [eg, eg, dif_pos (by omega), dif_pos (by omega)]
    exact zG_enc_init mat tr σ φ ψ μ A K (d + K) x _ l.isLt
  unfold zV
  funext c
  unfold encRow
  by_cases hc : (c : ℕ) < d
  · rw [dif_pos hc, dif_pos hc]
    simp only [hz]
    rw [hA ⟨c, hc⟩]
  · rw [dif_neg hc, dif_neg hc]
    unfold eg
    split_ifs with hck
    · have := h0 c (by omega)
      simp only [sg, dif_pos hck] at this
      exact this
    · rfl

/-- ZMoment at the horizon: θ̊_K = E ψ_K(θ̊_(<K); Z). -/
theorem momLimV_top (K : ℕ) :
    momLimV mat tr σ φ ψ μ A K K
      = ∫ ξ, ψ K (fun j : Fin K => momLimV mat tr σ φ ψ μ A K j) (zV mat tr σ φ ψ μ A K ξ) ∂(stdPi (d + K)) := by
  rw [momLimV]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  refine (encPsi_add (ψ := ψ) μ A K _ _).trans
    (congrArg (fun m => ψ K m (zV mat tr σ φ ψ μ A K ξ)) (funext fun j => ?_))
  rw [eg, dif_pos (by omega)]
  exact GenX.momStar_eq _ _ _ _ _ (by omega)

end TensorEngine.Programs.IV
