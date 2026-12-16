/- The step-1 backward rows of the trained tape (T = 2). The trained tape extends the init tape, so its limit agrees
   with the init tape's below the init horizon (`Spec.Prefix`): only the scales of the init stages whose matrix the
   init tape does not use again change. -/
import TensorEngine.Proofs.AdamNet.Horizon
import TensorEngine.Proofs.Core.NetsorBackward
import TensorEngine.Proofs.Core.NetsorRepeat
import TensorEngine.Proofs.Programs.General.X.Congr

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

/-! ### A layout extending another -/

section Prefix

variable {M : ℕ} {S S' : Spec M}

/-- S' extends S: a longer horizon, with the same layout and maps below S's. -/
def Spec.Prefix (S S' : Spec M) : Prop :=
  S.K ≤ S'.K ∧ ∀ a < S.K, S.mat a = S'.mat a ∧ S.tr a = S'.tr a ∧ S.σ a = S'.σ a ∧ S.φ a = S'.φ a ∧ S.ψ a = S'.ψ a

theorem usedLater_mono {mat : ℕ → Fin M} {K K' s : ℕ} (hK : K ≤ K') (h : usedLater mat K s) : usedLater mat K' s :=
  let ⟨j, hj, hm⟩ := h
  ⟨j, Finset.mem_Ioo.2 ⟨(Finset.mem_Ioo.1 hj).1, (Finset.mem_Ioo.1 hj).2.trans_le hK⟩, hm⟩

/-- The extension's layout, at the shorter horizon, has the shorter layout's limit parameters. -/
theorem Spec.Prefix.star_short (h : S.Prefix S') {k : ℕ} (hk : k ≤ S.K) :
    thetaStarG S'.mat S'.tr S'.σ S'.φ S'.ψ S.K k = S.star k := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ S.K := fun a ha =>
    ⟨congrArg Fin.val (h.2 a ha).1.symm, (h.2 a ha).2.1.symm, (h.2 a ha).2.2.1.symm⟩
  rw [thetaStarG_val S'.φ S'.ψ hm k hk]
  exact thetaStarG_congr_at S.mat S.tr S.σ S.K k fun a ha u => by
    rw [(h.2 a (ha.trans_le hk)).2.2.2.1, (h.2 a (ha.trans_le hk)).2.2.2.2]
    exact ⟨rfl, rfl⟩

/-- **The extension's limit parameters below the shorter horizon** are the shorter layout's, except at the scales of
    the stages whose matrix the shorter horizon does not use again. -/
theorem Spec.Prefix.star (h : S.Prefix S') {k : ℕ} (hk : k ≤ S.K) :
    AgreeP (fun k0 => ¬ usedLater S'.mat S.K k0) (S.star k) (S'.star k) := by
  rw [← h.star_short hk]
  exact thetaStarG_horizon S'.σ S'.φ S'.ψ k ((quiet_unused S.K).mono hk) fun j _ hD =>
    ⟨usedLater_mono h.1, fun _ => not_not.1 hD⟩

/-- The extension's limit Gram matrices below the shorter horizon are the shorter layout's. -/
theorem Spec.Prefix.gram (h : S.Prefix S') {a : ℕ} (ha : a < S.K) :
    gramG S'.mat S'.tr S'.σ S'.φ a (S'.star a) = gramG S.mat S.tr S.σ S.φ a (S.star a) := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ (a + 1) := fun b hb =>
    ⟨congrArg Fin.val (h.2 b (by omega)).1.symm, (h.2 b (by omega)).2.1.symm, (h.2 b (by omega)).2.2.1.symm⟩
  rw [← gram_quiet S'.σ S'.φ (h.star ha.le) ((quiet_unused S.K).mono ha.le), gramG_val S'.φ _ hm]
  exact gramG_congr_phi S.mat S.tr S.σ _ fun b hb u => by rw [(h.2 b (by omega)).2.2.2.1]

/-- The extension's limit pivots below the shorter horizon are the shorter layout's. -/
theorem Spec.Prefix.pivotStar (h : S.Prefix S') {a : ℕ} (ha : a < S.K) : S'.pivotStar a = S.pivotStar a := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ S.K := fun b hb =>
    ⟨congrArg Fin.val (h.2 b hb).1.symm, (h.2 b hb).2.1.symm, (h.2 b hb).2.2.1.symm⟩
  show cholRec _ _ a a = cholRec _ _ a a
  rw [h.gram ha]
  exact cholRec_cls_congr _ _ _ (fun s t hs ht => hm.cls_iff hs ht) a a ha ha

/-- The extension's limit row at any later stage reads the shorter layout's limit row on the common coordinates. -/
theorem Spec.Prefix.row (h : S.Prefix S') {m : ℕ} (hm : S.K ≤ m) (ξ : Fin m → ℝ) (c : Fin S.K) :
    S'.row m ξ (Fin.castLE hm c) = S.row S.K (fun i => ξ (Fin.castLE hm i)) c := by
  have hc : (c : ℕ) + 1 ≤ S.K := c.isLt
  have hagree : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ (c + 1) := fun b hb =>
    ⟨congrArg Fin.val (h.2 b (by omega)).1.symm, (h.2 b (by omega)).2.1.symm, (h.2 b (by omega)).2.2.1.symm⟩
  have h1 := zG_stage S'.mat S'.tr S'.σ S'.φ S'.ψ (K := S'.K) (hc.trans hm) ξ ⟨c, Nat.lt_succ_self c⟩
  have h2 := zG_stage S.mat S.tr S.σ S.φ S.ψ (K := S.K) hc (fun i => ξ (Fin.castLE hm i)) ⟨c, Nat.lt_succ_self c⟩
  have hq := stG_quiet (tr := S'.tr) S'.σ S'.φ (c + 1) (h.star hc) ((quiet_unused S.K).mono hc)
    (fun i => ξ (Fin.castLE (hc.trans hm) i)) ⟨c, Nat.lt_succ_self c⟩ 0 (Or.inr rfl)
  change zG _ _ _ _ m _ ξ (Fin.castLE (hc.trans hm) ⟨c, Nat.lt_succ_self c⟩) =
    zG _ _ _ _ S.K _ _ (Fin.castLE hc ⟨c, Nat.lt_succ_self c⟩)
  rw [h1, h2]
  refine hq.symm.trans ?_
  show zG S'.mat S'.tr S'.σ S'.φ (c + 1) _ _ _ = _
  rw [zG_val S'.φ _ _ hagree, zG_congr_phi (φ' := S.φ) S.mat S.tr S.σ _ fun b hb u => by
    rw [(h.2 b (by omega)).2.2.2.1]]
  rfl

end Prefix

end TensorEngine.Programs.GenX.ParamControlled

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

/-- The trained tape extends the init tape. -/
theorem Prog.train_prefix (T : ℕ) : (p.denote μ).Prefix ((p.train μ.dOut T).denote μ) := by
  have hl : (p.tape μ.dOut).stages.length ≤ (p.train μ.dOut T).stages.length := by simp [Prog.train]
  refine ⟨hl, fun a ha => ?_⟩
  have h := p.train_pre μ.dOut T (a := a) ha
  refine ⟨Fin.ext ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Prog.denote, Tape.denote, h]
  rfl

end TensorEngine.Core.Netsor
