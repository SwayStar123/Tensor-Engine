/- The limit of a NETSOR⊤+ program reads its matrices only through which instructions share one, and its transposes
   and scales only below the horizon: two programs with the same values there (their matrices may range over different
   `Fin M`) give the same limit row map and limit parameters. Lives in `AdamNet/` because `Programs/` is read-only
   here; generic in the program. -/
import TensorEngine.Proofs.Programs.NonSmooth.Defs

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M M' : ℕ} {mat : ℕ → Fin M} {mat' : ℕ → Fin M'} {tr tr' : ℕ → Bool} {σ σ' : ℕ → ℝ}

/-- The matrix values, transposes and scales agree below k. -/
def MatAgree (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (mat' : ℕ → Fin M') (tr' : ℕ → Bool) (σ' : ℕ → ℝ)
    (k : ℕ) : Prop :=
  ∀ s < k, (mat s : ℕ) = mat' s ∧ tr s = tr' s ∧ σ s = σ' s

section Cls

variable {k s t : ℕ} (h : MatAgree mat tr σ mat' tr' σ' k)
include h

lemma MatAgree.mono {k' : ℕ} (hk : k' ≤ k) : MatAgree mat tr σ mat' tr' σ' k' := fun s hs => h s (by omega)

lemma MatAgree.cls_iff (hs : s < k) (ht : t < k) :
    cls mat tr s = cls mat tr t ↔ cls mat' tr' s = cls mat' tr' t := by
  simp only [cls, Fin.ext_iff, (h s hs).1, (h t ht).1, (h s hs).2.1, (h t ht).2.1]

lemma MatAgree.opp_iff (hs : s < k) (ht : t < k) :
    cls mat tr t = oppClass mat tr s ↔ cls mat' tr' t = oppClass mat' tr' s := by
  unfold oppClass
  rw [(h s hs).2.1]
  cases tr' s <;> simp [cls, fClass, bClass, Fin.ext_iff, (h s hs).1, (h t ht).1, (h t ht).2.1]

end Cls
/-- The Cholesky recursion reads its classes only through which instructions share one. -/
theorem cholRec_cls_congr {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (Γ : ℕ → ℕ → ℝ) {K : ℕ}
    (hc : ∀ s t, s < K → t < K → (c s = c t ↔ c' s = c' t)) :
    ∀ k s, k < K → s < K → cholRec c Γ k s = cholRec c' Γ k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  intro hk hs
  conv_lhs => rw [cholRec]
  conv_rhs => rw [cholRec]
  by_cases h : s < k
  · simp only [h, dite_true]
    by_cases hm : c s = c k
    · have hm' := (hc s k hs hk).1 hm
      simp only [hm, hm', ite_true]
      congr 1
      · congr 1
        refine Finset.sum_congr rfl fun t _ => ?_
        have ht : (t : ℕ) < s := t.isLt
        rw [if_congr (hc t k (by omega) hk) rfl rfl, ihk s h t (by omega) (by omega),
          ihs t ht hk (by omega)]
      · exact ihk s h s hs hs
    · have hm' : ¬ c' s = c' k := fun h' => hm ((hc s k hs hk).2 h')
      simp only [hm, hm', ite_false]
  · simp only [h, dite_false]
    by_cases h' : s = k
    · simp only [h', dite_true]
      subst h'
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      have ht : (t : ℕ) < s := t.isLt
      rw [if_congr (hc t s (by omega) hk) rfl rfl, ihs t ht hk (by omega)]
    · simp only [h', dite_false]

section Row

variable {m K : ℕ} (θ : ParG m) {j : ℕ}
  (S : Fin j → Fin 2 → ℝ) (e : ℕ → ℝ) (hK : MatAgree mat tr σ mat' tr' σ' K)
include hK

lemma aRow_val {s : ℕ} (hs : s < K) : aRow mat tr θ S e s = aRow mat' tr' θ S e s := by
  unfold aRow
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [if_congr (hK.opp_iff hs (lt_trans t.isLt hs)) rfl rfl]

lemma gamRow_val {s : ℕ} (hs : s < K) : gamRow mat tr θ S e s = gamRow mat' tr' θ S e s := by
  unfold gamRow
  rw [aRow_val θ S e hK hs]
  refine congrArg (fun x => pg θ 3 s s * (pg θ 0 s s * aRow mat' tr' θ S e s + x)) (Finset.sum_congr rfl fun t _ => ?_)
  rw [if_congr (hK.opp_iff hs (lt_trans t.isLt hs)) rfl rfl]

lemma inpM_val (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k a : ℕ} (hk : k < K) :
    inpM σ φ θ k a = inpM σ' φ θ k a := by
  funext u
  unfold inpM
  split_ifs with ha
  · rw [(hK a (by omega)).2.2]
  · rfl

end Row

variable {K : ℕ}

lemma newG_val {k : ℕ} (θ : ParG (k + 1)) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) (hK : MatAgree mat tr σ mat' tr' σ' K)
    (hk : k < K) : newG mat tr θ S e = newG mat' tr' θ S e := by
  unfold newG
  refine congrArg₂ _ (congrArg₂ _ ?_ ?_) ?_
  · refine Finset.sum_congr rfl fun s _ => ?_
    have hs : (s : ℕ) < K := lt_trans s.isLt hk
    rw [if_congr (hK.cls_iff hs hk) rfl rfl, gamRow_val θ S e hK hs]
  · rw [aRow_val θ S e hK hk]
  · refine Finset.sum_congr rfl fun t _ => ?_
    rw [if_congr (hK.opp_iff hk (lt_trans t.isLt hk)) rfl rfl]

lemma newD_val (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ} (θ : ParG (k + 1))
    (S : Fin k → Fin 2 → ℝ) (hK : MatAgree mat tr σ mat' tr' σ' K) (hk : k < K) :
    newD mat tr σ φ θ S = newD mat' tr' σ' φ θ S := by
  unfold newD
  rw [inpM_val θ hK φ hk]
  refine congrArg (fun x => pg θ 3 k k * (inpM σ' φ θ k k (fun s => S s 0) - x)) (Finset.sum_congr rfl fun u _ => ?_)
  rw [if_congr (hK.cls_iff (lt_trans u.isLt hk) hk) rfl rfl]

/-- The row map reads the matrices only through which instructions share one. -/
theorem stG_val (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) :
    ∀ (k : ℕ) (θ : ParG k) (e : Fin k → ℝ), MatAgree mat tr σ mat' tr' σ' k →
      stG mat tr σ φ k θ e = stG mat' tr' σ' φ k θ e
  | 0, _, _, _ => rfl
  | k + 1, θ, e, h => by
      have ih := stG_val φ k (restP θ) (Fin.init e) (h.mono (Nat.le_succ k))
      simp only [stG]
      rw [ih, newG_val θ _ _ h (Nat.lt_succ_self k), newD_val φ θ _ h (Nat.lt_succ_self k)]

lemma zG_val (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ} (θ : ParG k)
    (e : Fin k → ℝ) (h : MatAgree mat tr σ mat' tr' σ' k) : zG mat tr σ φ k θ e = zG mat' tr' σ' φ k θ e := by
  unfold zG
  rw [stG_val φ k θ e h]

variable (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma gramG_val {k : ℕ} (θ : ParG k) (h : MatAgree mat tr σ mat' tr' σ' (k + 1)) :
    gramG mat tr σ φ k θ = gramG mat' tr' σ' φ k θ := by
  funext a b
  unfold gramG
  simp only [zG_val φ θ _ (h.mono (Nat.le_succ k)), inpM_val θ h φ (Nat.lt_succ_self k)]

lemma usedLater_val (h : MatAgree mat tr σ mat' tr' σ' K) {k : ℕ} (hk : k < K) :
    usedLater mat K k ↔ usedLater mat' K k := by
  unfold usedLater
  refine exists_congr fun j => and_congr_right fun hj => ?_
  have hj' := (Finset.mem_Ioo.1 hj).2
  simp only [Fin.ext_iff, (h j hj').1, (h k hk).1]

lemma newRowStar_val {k : ℕ} (θ : ParG k) (h : MatAgree mat tr σ mat' tr' σ' K) (hk : k < K) :
    newRowStar mat tr σ φ ψ K k θ = newRowStar mat' tr' σ' φ ψ K k θ := by
  have hK : MatAgree mat tr σ mat' tr' σ' k := h.mono hk.le
  have hs : stG mat tr σ φ k θ = stG mat' tr' σ' φ k θ := funext fun e => stG_val φ k θ e hK
  have hz : zG mat tr σ φ k θ = zG mat' tr' σ' φ k θ := funext fun e => zG_val φ θ e hK
  have hg := gramG_val φ θ (h.mono hk)
  have hc : ∀ a b, a < K → b < K → (cls mat tr a = cls mat tr b ↔ cls mat' tr' a = cls mat' tr' b) :=
    fun a b ha hb => h.cls_iff ha hb
  funext t
  have ht : (t : ℕ) < K := lt_of_le_of_lt (Nat.lt_succ_iff.1 t.isLt) hk
  unfold newRowStar
  have hcr : ∀ a b, a ≤ k → b ≤ k → cholRec (cls mat tr) (gramG mat' tr' σ' φ k θ) a b =
      cholRec (cls mat' tr') (gramG mat' tr' σ' φ k θ) a b := fun a b ha hb =>
    cholRec_cls_congr _ _ _ hc a b (by omega) (by omega)
  have ha : ∀ {j : ℕ} (S : Fin j → Fin 2 → ℝ) (e : ℕ → ℝ), aRow mat tr θ S e t = aRow mat' tr' θ S e t :=
    fun S e => aRow_val θ S e h ht
  simp only [hz, hg, hs, ha, inpM_val θ h φ hk]
  have ht' : (t : ℕ) ≤ k := Nat.lt_succ_iff.1 t.isLt
  refine congrArg₂ Matrix.vecCons (hcr _ _ le_rfl ht') (congrArg₂ _ rfl (congrArg₂ _ ?_ (congrArg₂ _ ?_ (congrArg₂ _ ?_ rfl))))
  · refine if_congr (h.opp_iff hk ht) (congrArg₂ (· - ·) rfl (Finset.sum_congr rfl fun x _ => ?_)) rfl
    refine if_congr (h.cls_iff (lt_trans x.isLt hk) hk) ?_ rfl
    rw [hcr k x le_rfl (by omega)]
  · refine if_congr (and_congr_right fun _ => usedLater_val h hk) ?_ rfl
    rw [hcr k k le_rfl le_rfl]
  · rfl

/-- **The limit parameters read the matrices only through which instructions share one**, and the transposes and
    scales only below the horizon. -/
theorem thetaStarG_val (h : MatAgree mat tr σ mat' tr' σ' K) : ∀ k ≤ K,
    thetaStarG mat tr σ φ ψ K k = thetaStarG mat' tr' σ' φ ψ K k
  | 0, _ => rfl
  | k + 1, hk => by
      have ih := thetaStarG_val h k (by omega)
      show growP (thetaStarG mat tr σ φ ψ K k) _ = growP (thetaStarG mat' tr' σ' φ ψ K k) _
      rw [ih, newRowStar_val φ ψ _ h (by omega)]

/-- The limit row (by index) and the stored moments of programs whose matrices agree and whose horizons are equal. -/
theorem limit_val {K K' : ℕ} (hK : K = K') (h : MatAgree mat tr σ mat' tr' σ' K') (ξ : Fin K → ℝ) (ξ' : Fin K' → ℝ)
    (hξ : eg ξ = eg ξ') :
    eg (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) = eg (zG mat' tr' σ' φ K' (thetaStarG mat' tr' σ' φ ψ K' K') ξ') ∧
      ∀ b, pg (thetaStarG mat tr σ φ ψ K K) 4 b b = pg (thetaStarG mat' tr' σ' φ ψ K' K') 4 b b := by
  subst hK
  have hξ' : ξ = ξ' := funext fun i => by simpa [eg, i.isLt] using congrFun hξ i
  subst hξ'
  rw [thetaStarG_val φ ψ h K le_rfl, zG_val φ _ _ h]
  exact ⟨rfl, fun _ => rfl⟩

/-- Integrals over Gaussian rows of equal horizons, for functions that agree on the common coordinates. -/
lemma integral_stdPi_cast {K K' : ℕ} (hK : K = K') (f : (Fin K → ℝ) → ℝ) (g : (Fin K' → ℝ) → ℝ)
    (h : ∀ ξ ξ', eg ξ = eg ξ' → f ξ = g ξ') : ∫ ξ, f ξ ∂stdPi K = ∫ ξ, g ξ ∂stdPi K' := by
  subst hK
  exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => h ξ ξ rfl)

/-- A kernel site has no atom along a row read off the Gaussian rows of equal horizons. -/
lemma noKinkAtom_cast {K K' : ℕ} (hK : K = K') (u : (Fin K → ℝ) → Fin 1 → ℝ) (u' : (Fin K' → ℝ) → Fin 1 → ℝ)
    (h : ∀ ξ ξ', eg ξ = eg ξ' → u ξ = u' ξ') (p : NonSmooth.PExpr 1) :
    p.NoKinkAtom (stdPi K) u ↔ p.NoKinkAtom (stdPi K') u' := by
  subst hK
  obtain rfl : u = u' := funext fun ξ => h ξ ξ rfl
  rfl

end TensorEngine.Programs.GenX
