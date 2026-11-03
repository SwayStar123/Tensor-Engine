import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Gates
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.q2Ch
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.beta2Ch
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.alphaCh
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.chiCh
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.lo_col1
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.lo_row
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.lo_col2
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.lo_fin
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.hi_col1
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.hi_row
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.hi_col2
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.hi_fin
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.J_col1
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.J_row
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.J_col2
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Cert.J_fin

/-! `TwoStepBounds` from the certificate data (`Cert`, written by `tools/order_one_cert/two_step_cert.py --write`):
its gates pass (`cert_gates`) and its channels are certified (their `_ok` theorems), so `check_sound` applies to the
checks at s = 7/5, s = 7/4 and every s ∈ J. -/

open Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- The base moments from their channels. -/
def base : Base := baseOf q2Ch.total beta2Ch.total alphaCh.total chiCh.total

/-- A check's first column, first row and second column at S from its channels. -/
def stages (S : Ival) (c1 r : Channel) (c2 : Channel2) : Col1 × Row × Col2 :=
  let c := col1Of base S c1.total
  let rr := rowOf base S c r.total
  (c, rr, col2Of base S c rr c2.total)

/-- The gates of a check. -/
def checkAt (S : Ival) (c1 r : Channel) (c2 : Channel2) (B1 B2 B3 B4 : List Ival) : Bool :=
  checkGates base S (stages S c1 r c2).1 (stages S c1 r c2).2.1 (stages S c1 r c2).2.2 B1 B2 B3 B4

/-- The f₂ enclosure of a check. -/
def f2At (S : Ival) (c1 r : Channel) (c2 f : Channel2) : Ival :=
  f2Of (stages S c1 r c2).1 (stages S c1 r c2).2.1 (stages S c1 r c2).2.2 f.total

/-- The checks' s-enclosures (`two_step.CHECKS`). -/
def sLo : Ival := Ival.ofRat (7 / 5) (7 / 5)

def sHi : Ival := Ival.ofRat (7 / 4) (7 / 4)

def sJ : Ival := Ival.ofRat (1250 / 979) (10000 / 7829)

/-- Every gate of the certificate. -/
def certGates : Bool :=
  baseBoxes base q2Ch_box beta2Ch_box alphaCh_box chiCh_box && kGates base.K &&
    checkAt sLo lo_col1 lo_row lo_col2 lo_col1_box lo_row_box lo_col2_box lo_fin_box &&
    checkAt sHi hi_col1 hi_row hi_col2 hi_col1_box hi_row_box hi_col2_box hi_fin_box &&
    checkAt sJ J_col1 J_row J_col2 J_col1_box J_row_box J_col2_box J_fin_box &&
    outGates (f2At sLo lo_col1 lo_row lo_col2 lo_fin) (f2At sHi hi_col1 hi_row hi_col2 hi_fin)
      (f2At sJ J_col1 J_row J_col2 J_fin)

theorem cert_gates : certGates = true := by decide +kernel

/-- `TwoStepBounds` from the soundness of the channel checks. -/
theorem two_step_bounds_of_sound (hS : ChannelSound) (hS2 : Channel2Sound) : TwoStepBounds := by
  have h := cert_gates
  simp only [certGates, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hB, hK⟩, hlo⟩, hhi⟩, hJ⟩, hout⟩ := h
  have hb := base_sound hS q2Ch_ok beta2Ch_ok alphaCh_ok chiCh_ok hB
  refine bounds_of_checks hb hK
    (check_sound hS hS2 hb lo_col1_ok lo_row_ok lo_col2_ok lo_fin_ok rfl rfl rfl hlo
      (by simpa [sLo] using Ival.mem_rat (7 / 5)))
    (check_sound hS hS2 hb hi_col1_ok hi_row_ok hi_col2_ok hi_fin_ok rfl rfl rfl hhi
      (by simpa [sHi] using Ival.mem_rat (7 / 4)))
    (fun s hs => check_sound hS hS2 hb J_col1_ok J_row_ok J_col2_ok J_fin_ok rfl rfl rfl hJ
      (Ival.mem_ofRat ((by norm_num : ((1250 / 979 : ℚ) : ℝ) = 1250 / 979).trans_le hs.1)
        (hs.2.trans_eq (by norm_num)))) hout

/-- The two-step certificate's bounds. -/
theorem two_step_bounds : TwoStepBounds := two_step_bounds_of_sound channelSound channel2Sound

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

#print axioms TensorEngine.LearningRateTransfer.Instance.TwoStep.Check.two_step_bounds
