/- Local regularity of rows with jointly varying parameters and covariates. -/
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.Resampling.RowRegularity

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

/-- Present the covariate, stored moments and row as one finite vector. -/
def covStack {l a : ℕ}
    (f : (Fin l → ℝ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ) :
    (Fin (l + (a + a)) → ℝ) → ℝ :=
  fun x => stacked (f (fun j => x (Fin.castAdd (a + a) j))) (fun j => x (Fin.natAdd l j))

lemma covStack_append {l a : ℕ} (f : (Fin l → ℝ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ)
    (w₀ : Fin l → ℝ) (m u : Fin a → ℝ) :
    covStack f (Fin.append w₀ (Fin.append m u)) = f w₀ m u := by
  simp [covStack, stacked_append]

/-- Composition with a jointly regular scalar map of covariates, moments and rows. -/
lemma locReg_covApp {Θ : Type*} [SeminormedAddCommGroup Θ] {a l k : ℕ} {θ₀ : Θ}
    {f : (Fin l → ℝ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    {w : Θ → (Fin k → ℝ) → Fin l → ℝ} {m u : Θ → (Fin k → ℝ) → Fin a → ℝ}
    (hf : Measurable (covStack f))
    (hw : ∀ j, LocReg (fun θ ξ => w θ ξ j) θ₀)
    (hm : ∀ j, LocReg (fun θ ξ => m θ ξ j) θ₀)
    (hu : ∀ j, LocReg (fun θ ξ => u θ ξ j) θ₀)
    (hreg : RegAt (covStack f) (fun ξ => Fin.append (w θ₀ ξ) (Fin.append (m θ₀ ξ) (u θ₀ ξ)))) :
    LocReg (fun θ ξ => f (w θ ξ) (m θ ξ) (u θ ξ)) θ₀ := by
  obtain ⟨⟨C, q, _, hbound⟩, hc⟩ := hreg
  let F := fun (j : Fin (l + (a + a))) θ ξ =>
    (Fin.append (w θ ξ) (Fin.append (m θ ξ) (u θ ξ))) j
  have hF : ∀ j, LocReg (F j) θ₀ := by
    intro j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simpa only [F, Fin.append_left] using hw i
    · refine Fin.addCases (fun b => ?_) (fun b => ?_) i
      · simpa only [F, Fin.append_left, Fin.append_right] using hm b
      · simpa only [F, Fin.append_right] using hu b
  exact LocReg.congr (fun θ ξ => covStack_append f (w θ ξ) (m θ ξ) (u θ ξ))
    (LocReg.comp_cont hf (Cg := C) (q := q) hbound hF hc)

variable {M l : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (Fin l → ℝ) → (a : ℕ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ)

/-- Regularity of each input at its joint starred evaluation point. -/
def CovContAt (k : ℕ) (v₀ : ParG k × (Fin l → ℝ)) : Prop :=
  ∀ a (ha : a < k), RegAt (covStack (fun w => φ w a))
    (fun ξ => Fin.append v₀.2 (ptAtA mat tr σ (φ v₀.2) v₀.1 a ha.le ξ))

private lemma covContAt_rest {k : ℕ} {v₀ : ParG (k+1) × (Fin l → ℝ)}
    (h : CovContAt mat tr σ φ (k+1) v₀) : CovContAt mat tr σ φ k (restP v₀.1, v₀.2) := by
  intro a ha
  have h₁ := h a (ha.trans (Nat.lt_succ_self k))
  refine ⟨h₁.1, ae_of_ae_init ?_⟩
  filter_upwards [h₁.2] with ξ hξ
  rwa [ptAtA_restP (φ := φ v₀.2) mat tr σ v₀.1 a ha.le ξ] at hξ

private lemma cov_pg {k m : ℕ} (v₀ : ParG k × (Fin l → ℝ)) (q : Fin 5) (a b : ℕ) :
    LocReg (fun (v : ParG k × (Fin l → ℝ)) (_ : Fin m → ℝ) => pg v.1 q a b) v₀ :=
  LocReg.param fun v w => (pg_lipM q a b v.1 w.1).trans (norm_fst_le (v-w))

private lemma cov_coord {k m : ℕ} (v₀ : ParG k × (Fin l → ℝ)) (j : Fin l) :
    LocReg (fun (v : ParG k × (Fin l → ℝ)) (_ : Fin m → ℝ) => v.2 j) v₀ :=
  LocReg.param fun v w => (norm_le_pi_norm (v.2-w.2) j).trans (norm_snd_le (v-w))

set_option maxHeartbeats 1000000 in
/-- Carry the covariate unchanged through prefix restriction; `locReg_stGA` is the zero-dimensional-covariate corollary. -/
theorem locReg_stG_cov (hφ : ∀ a, Measurable (covStack (fun w => φ w a))) :
    ∀ k (v₀ : ParG k × (Fin l → ℝ)), CovContAt mat tr σ φ k v₀ → ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun v ξ => stG mat tr σ (φ v.2) k v.1 ξ s q) v₀
  | 0, _, _, s, _ => s.elim0
  | k+1, v₀, hC, s, q => by
    let cut : ParG (k+1) × (Fin l → ℝ) → ParG k × (Fin l → ℝ) := fun v => (restP v.1, v.2)
    have hcut (v w : ParG (k+1) × (Fin l → ℝ)) : ‖cut v - cut w‖ ≤ ‖v - w‖ := by
      change max ‖restP v.1 - restP w.1‖ ‖v.2 - w.2‖ ≤ max ‖v.1 - w.1‖ ‖v.2 - w.2‖
      exact max_le_max (restP_lipM v.1 w.1) le_rfl
    have hS : ∀ (s : Fin k) (q : Fin 2), LocReg
        (fun (v : ParG (k+1) × (Fin l → ℝ)) (ξ : Fin (k+1) → ℝ) =>
          stG mat tr σ (φ v.2) k (restP v.1) (Fin.init ξ) s q) v₀ := fun s q =>
      (locReg_stG_cov hφ k (restP v₀.1, v₀.2) (covContAt_rest mat tr σ φ hC) s q).comp_map
        (g := cut) rfl hcut
        (r := Fin.init) (measurable_init k) norm_init_le (stdPi_map_init k)
    have hP := fun q a b => cov_pg (m := k+1) v₀ q a b
    refine Fin.lastCases ?_ (fun s' => ?_) s
    · have hG := locReg_newGM mat tr (P := Prod.fst) hP hS
        (ev := fun _ ξ => eg ξ) (fun a => locReg_eg a)
      let S := fun (v : ParG (k+1) × (Fin l → ℝ)) (ξ : Fin (k+1) → ℝ) =>
        stG mat tr σ (φ v.2) k (restP v.1) (Fin.init ξ)
      have heq : (fun ξ => Fin.append v₀.2 (ptAtA mat tr σ (φ v₀.2) v₀.1 k
          (Nat.le_succ k) ξ)) = fun ξ => Fin.append v₀.2 (Fin.append
            (fun b : Fin k => pg v₀.1 4 b b) (fun c : Fin k => S v₀ ξ c 0)) := by
        funext ξ
        rw [ptAtA_restP mat tr σ v₀.1 k le_rfl ξ]
        unfold ptAtA
        have hm : (fun b : Fin k => pg (restP v₀.1) 4 b b) = fun b : Fin k => pg v₀.1 4 b b :=
          funext fun b => pg_restP v₀.1 4 b.isLt b.isLt
        rw [hm]
        simp only [Fin.castLE_refl, zG, S]
      have hreg := hC k (Nat.lt_succ_self k)
      rw [heq] at hreg
      have hf := locReg_covApp (hφ k) (fun j => cov_coord v₀ j)
        (fun j : Fin k => hP 4 j j) (fun j => hS j 0) hreg
      have hD : LocReg (fun v ξ => newD mat tr σ (φ v.2) v.1 (S v ξ)) v₀ := by
        unfold newD
        simp only [inpM, dite_eq_left le_rfl, Fin.castLE_refl]
        refine (hP 3 k k).mul (((LocReg.const (σ k)).mul hf).sub
          (LocReg.finset_sum (F := fun (j : Fin k) v ξ =>
            if cls mat tr j = cls mat tr k then pg v.1 0 k j * sg (S v ξ) 1 j else 0) _ fun j _ => ?_))
        exact LocReg.ite_const _ ((hP 0 k j).mul (locReg_sg hS 1 j))
      refine LocReg.congr (fun v ξ => ?_)
        ((LocReg.ite_const (q = 0) hG).add (LocReg.ite_const (q = 1) hD))
      simp only [stG, Fin.snoc_last]
      fin_cases q <;> simp [S]
    · refine LocReg.congr (fun v ξ => ?_) (hS s' q)
      simp only [stG, Fin.snoc_castSucc]

/-- A jointly regular map of the covariate, packed moments and a row prefix is LocReg. -/
lemma locReg_covRow_apply
    (hφ : ∀ a, Measurable (covStack (fun w => φ w a)))
    {k a : ℕ} {v₀ : ParG k × (Fin l → ℝ)} (hC : CovContAt mat tr σ φ k v₀)
    (ha : a ≤ k) {f : (Fin l → ℝ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    (hf : Measurable (covStack f))
    (hreg : RegAt (covStack f)
      (fun ξ => Fin.append v₀.2 (ptAtA mat tr σ (φ v₀.2) v₀.1 a ha ξ))) :
    LocReg (fun v ξ => f v.2 (fun j => pg v.1 4 j j)
      (fun j => zG mat tr σ (φ v.2) k v.1 ξ (Fin.castLE ha j))) v₀ := by
  exact locReg_covApp hf (fun j => cov_coord v₀ j) (fun j => cov_pg v₀ 4 j j)
    (fun j => locReg_stG_cov mat tr σ φ hφ k v₀ hC (Fin.castLE ha j) 0) hreg

/-- Joint continuity at a prefix lifts to a longer starred row, with the covariate fixed at its center. -/
lemma covRegAt_lift {ψ : (a : ℕ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    {K a k : ℕ} (ha : a ≤ k) (w₀ : Fin l → ℝ)
    {f : (Fin l → ℝ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    (h : RegAt (covStack f) (fun ξ => Fin.append w₀
      (ptAtA mat tr σ (φ w₀) (thetaStarG mat tr σ (φ w₀) ψ K a) a le_rfl ξ))) :
    RegAt (covStack f) (fun ξ => Fin.append w₀
      (ptAtA mat tr σ (φ w₀) (thetaStarG mat tr σ (φ w₀) ψ K k) a ha ξ)) := by
  refine ⟨h.1, ?_⟩
  have h' := h.2
  rw [← stdPi_map_restr ha] at h'
  filter_upwards [ae_of_ae_map (measurable_restrRow ha).aemeasurable h'] with ξ hξ
  have heq : ptAtA mat tr σ (φ w₀) (thetaStarG mat tr σ (φ w₀) ψ K k) a ha ξ =
      ptAtA mat tr σ (φ w₀) (thetaStarG mat tr σ (φ w₀) ψ K a) a le_rfl (restrRow ha ξ) := by
    unfold ptAtA
    congr 1
    · funext b
      exact pg_thetaStarGM_stage mat tr σ (φ w₀) ψ ha 4 b.isLt b.isLt
    · funext b
      exact zG_stage mat tr σ (φ w₀) ψ ha ξ b
  simpa only [heq] using hξ

#print axioms locReg_stG_cov

end TensorEngine.Programs.GenX.ParamControlled

namespace TensorEngine.Programs.GenX.NonSmooth

open ParamControlled

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-- Without an external parameter, use the joint row at the unique zero-dimensional covariate. -/
theorem locReg_stGA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    (k : ℕ) (θ₀ : ParG k) (hC : ContAt mat tr σ φ k θ₀) (s : Fin k) (q : Fin 2) :
    LocReg (fun θ e => stG mat tr σ φ k θ e s q) θ₀ := by
  let tail (a : ℕ) (v : Fin (0 + (a + a)) → ℝ) := fun j : Fin (a + a) => v (Fin.natAdd 0 j)
  have ht (a : ℕ) : Continuous (tail a) := continuous_pi fun _ => continuous_apply _
  have hm : ∀ a, Measurable (covStack (fun _ : Fin 0 → ℝ => φ a)) :=
    fun a => (hφ a).comp (ht a).measurable
  have hc : CovContAt mat tr σ (fun _ : Fin 0 → ℝ => φ) k (θ₀, 0) := by
    intro a ha
    obtain ⟨⟨C, p, hC₀, hb⟩, h⟩ := hC a ha
    refine ⟨⟨C, p, hC₀, fun v => (hb (tail a v)).trans ?_⟩, ?_⟩
    · have hnorm : ‖tail a v‖ ≤ ‖v‖ :=
        (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (Fin.natAdd 0 j)
      gcongr
    · filter_upwards [h] with ξ hξ
      refine hξ.comp_of_eq (ht a).continuousAt ?_
      funext i
      simp only [Fin.append_right]
  exact (locReg_stG_cov mat tr σ (fun _ => φ) hm k _ hc s q).comp_map
    (g := fun θ => (θ, 0)) rfl (fun x y => by
      change max ‖x - y‖ ‖(0 : Fin 0 → ℝ) - 0‖ ≤ ‖x - y‖
      rw [sub_self, norm_zero, max_eq_left (norm_nonneg _)])
    (r := id) measurable_id (fun _ => le_rfl) Measure.map_id

/-- **Every coordinate of the row map is LocReg** at θ₀ when the kinks of the inputs of the first k instructions
    have no atom on the stage-k row map at θ₀ (piecewise corollary of `locReg_stGA`). -/
theorem locReg_stGM {eφ : (a : ℕ) → PExpr (a + a)} (hφ : PWF eφ) :
    ∀ (k : ℕ) (θ₀ : ParG k), KinkAt mat tr σ eφ k θ₀ → ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ (pwFun eφ) k θ e s q) θ₀ :=
  fun k θ₀ hK => locReg_stGA mat tr σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a))
    k θ₀
    (fun a ha => by
      rw [stacked_pwFun]
      exact PExpr.regAt_eval (eφ a) (hφ a) (hK a ha))

end TensorEngine.Programs.GenX.NonSmooth
