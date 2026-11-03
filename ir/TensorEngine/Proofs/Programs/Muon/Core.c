// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Muon.Core
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.LinearAlgebra.Matrix.BilinearForm public import TensorEngine.OpsReal.Updates
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Matrix_transpose___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object*, lean_object*);
lean_object* l_Rat_ofScientific(lean_object*, uint8_t, lean_object*);
lean_object* lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_iterate___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__6(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__8(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__9(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__10(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__15(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__11(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__4(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_coreIter___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_coreIter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1_spec__4(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1_spec__4___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__0(lean_object* v_R_1_, lean_object* v_a_2_, lean_object* v_j_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_R_1_, v_j_3_, v_a_2_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__1(lean_object* v_P_5_, lean_object* v___y_6_, lean_object* v_j_7_){
_start:
{
lean_object* v___x_8_; 
v___x_8_ = lean_apply_2(v_P_5_, v_j_7_, v___y_6_);
return v___x_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__2(lean_object* v_R_9_, lean_object* v___y_10_, lean_object* v_j_11_){
_start:
{
lean_object* v___x_12_; 
v___x_12_ = lean_apply_2(v_R_9_, v___y_10_, v_j_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__3(lean_object* v_Q_13_, lean_object* v_j_14_, lean_object* v_j_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lean_apply_2(v_Q_13_, v_j_15_, v_j_14_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__4(lean_object* v_Q_17_, lean_object* v_K_18_, lean_object* v___f_19_, lean_object* v_j_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; 
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__3), 3, 2);
lean_closure_set(v___f_21_, 0, v_Q_17_);
lean_closure_set(v___f_21_, 1, v_j_20_);
v___x_22_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_18_, v___f_19_, v___f_21_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__5(lean_object* v_R_23_, lean_object* v_j_24_, lean_object* v_j_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_mathlib_Matrix_transpose___redArg(v_R_23_, v_j_25_, v_j_24_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__6(lean_object* v_R_27_, lean_object* v_K_28_, lean_object* v___f_29_, lean_object* v_j_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; 
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__5), 3, 2);
lean_closure_set(v___f_31_, 0, v_R_27_);
lean_closure_set(v___f_31_, 1, v_j_30_);
v___x_32_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_28_, v___f_29_, v___f_31_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__7(lean_object* v_P_33_, lean_object* v_R_34_, lean_object* v_Q_35_, lean_object* v_K_36_, lean_object* v___y_37_, lean_object* v___y_38_){
_start:
{
lean_object* v___f_39_; lean_object* v___f_40_; lean_object* v___f_41_; lean_object* v___f_42_; lean_object* v___x_43_; 
v___f_39_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__1), 3, 2);
lean_closure_set(v___f_39_, 0, v_P_33_);
lean_closure_set(v___f_39_, 1, v___y_38_);
lean_inc(v_R_34_);
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__2), 3, 2);
lean_closure_set(v___f_40_, 0, v_R_34_);
lean_closure_set(v___f_40_, 1, v___y_37_);
lean_inc_n(v_K_36_, 2);
v___f_41_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__4), 4, 3);
lean_closure_set(v___f_41_, 0, v_Q_35_);
lean_closure_set(v___f_41_, 1, v_K_36_);
lean_closure_set(v___f_41_, 2, v___f_40_);
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__6), 4, 3);
lean_closure_set(v___f_42_, 0, v_R_34_);
lean_closure_set(v___f_42_, 1, v_K_36_);
lean_closure_set(v___f_42_, 2, v___f_41_);
v___x_43_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_36_, v___f_42_, v___f_39_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__8(lean_object* v___f_44_, lean_object* v_a_45_, lean_object* v_c_46_, lean_object* v_j_47_){
_start:
{
lean_object* v___x_48_; lean_object* v___f_49_; 
v___x_48_ = lean_apply_2(v___f_44_, v_a_45_, v_j_47_);
v___f_49_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_49_, 0, v_c_46_);
lean_closure_set(v___f_49_, 1, v___x_48_);
return v___f_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__9(lean_object* v_P_50_, lean_object* v_j_51_, lean_object* v_j_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lean_apply_2(v_P_50_, v_j_52_, v_j_51_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__10(lean_object* v_R_54_, lean_object* v_j_55_, lean_object* v_j_56_){
_start:
{
lean_object* v___x_57_; 
v___x_57_ = lean_apply_2(v_R_54_, v_j_55_, v_j_56_);
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__15(lean_object* v_R_58_, lean_object* v_Q_59_, lean_object* v_K_60_, lean_object* v___f_61_, lean_object* v_j_62_){
_start:
{
lean_object* v___f_63_; lean_object* v___f_64_; lean_object* v___f_65_; lean_object* v___x_66_; 
lean_inc(v_R_58_);
v___f_63_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__10), 3, 2);
lean_closure_set(v___f_63_, 0, v_R_58_);
lean_closure_set(v___f_63_, 1, v_j_62_);
lean_inc_n(v_K_60_, 2);
v___f_64_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__4), 4, 3);
lean_closure_set(v___f_64_, 0, v_Q_59_);
lean_closure_set(v___f_64_, 1, v_K_60_);
lean_closure_set(v___f_64_, 2, v___f_63_);
v___f_65_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__6), 4, 3);
lean_closure_set(v___f_65_, 0, v_R_58_);
lean_closure_set(v___f_65_, 1, v_K_60_);
lean_closure_set(v___f_65_, 2, v___f_64_);
v___x_66_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_60_, v___f_65_, v___f_61_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__11(lean_object* v_P_67_, lean_object* v_R_68_, lean_object* v_Q_69_, lean_object* v_K_70_, lean_object* v___f_71_, lean_object* v_a_72_, lean_object* v_b_73_, lean_object* v___f_74_, lean_object* v_j_75_){
_start:
{
lean_object* v___f_76_; lean_object* v___f_77_; lean_object* v___x_78_; lean_object* v___f_79_; lean_object* v___x_80_; lean_object* v___f_81_; 
lean_inc(v_j_75_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__9), 3, 2);
lean_closure_set(v___f_76_, 0, v_P_67_);
lean_closure_set(v___f_76_, 1, v_j_75_);
lean_inc(v_K_70_);
v___f_77_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__15), 5, 4);
lean_closure_set(v___f_77_, 0, v_R_68_);
lean_closure_set(v___f_77_, 1, v_Q_69_);
lean_closure_set(v___f_77_, 2, v_K_70_);
lean_closure_set(v___f_77_, 3, v___f_76_);
v___x_78_ = lean_apply_2(v___f_71_, v_a_72_, v_j_75_);
v___f_79_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_79_, 0, v_b_73_);
lean_closure_set(v___f_79_, 1, v___x_78_);
v___x_80_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_70_, v___f_74_, v___f_77_);
v___f_81_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_81_, 0, v___f_79_);
lean_closure_set(v___f_81_, 1, v___x_80_);
return v___f_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore(lean_object* v_K_82_, lean_object* v_a_83_, lean_object* v_b_84_, lean_object* v_c_85_, lean_object* v_P_86_, lean_object* v_Q_87_, lean_object* v_R_88_, lean_object* v_a_89_, lean_object* v_a_90_){
_start:
{
lean_object* v___f_91_; lean_object* v___f_92_; lean_object* v___f_93_; lean_object* v___f_94_; lean_object* v___x_95_; lean_object* v___f_96_; lean_object* v___x_97_; lean_object* v___f_98_; 
lean_inc(v_a_90_);
lean_inc_n(v_R_88_, 3);
v___f_91_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__0), 3, 2);
lean_closure_set(v___f_91_, 0, v_R_88_);
lean_closure_set(v___f_91_, 1, v_a_90_);
lean_inc_n(v_K_82_, 2);
lean_inc(v_Q_87_);
lean_inc(v_P_86_);
v___f_92_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__7), 6, 4);
lean_closure_set(v___f_92_, 0, v_P_86_);
lean_closure_set(v___f_92_, 1, v_R_88_);
lean_closure_set(v___f_92_, 2, v_Q_87_);
lean_closure_set(v___f_92_, 3, v_K_82_);
lean_inc_n(v_a_89_, 2);
lean_inc_ref(v___f_92_);
v___f_93_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__8), 4, 3);
lean_closure_set(v___f_93_, 0, v___f_92_);
lean_closure_set(v___f_93_, 1, v_a_89_);
lean_closure_set(v___f_93_, 2, v_c_85_);
v___f_94_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__11), 9, 8);
lean_closure_set(v___f_94_, 0, v_P_86_);
lean_closure_set(v___f_94_, 1, v_R_88_);
lean_closure_set(v___f_94_, 2, v_Q_87_);
lean_closure_set(v___f_94_, 3, v_K_82_);
lean_closure_set(v___f_94_, 4, v___f_92_);
lean_closure_set(v___f_94_, 5, v_a_89_);
lean_closure_set(v___f_94_, 6, v_b_84_);
lean_closure_set(v___f_94_, 7, v___f_93_);
v___x_95_ = lean_apply_2(v_R_88_, v_a_89_, v_a_90_);
v___f_96_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_96_, 0, v_a_83_);
lean_closure_set(v___f_96_, 1, v___x_95_);
v___x_97_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_82_, v___f_94_, v___f_91_);
v___f_98_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_98_, 0, v___f_96_);
lean_closure_set(v___f_98_, 1, v___x_97_);
return v___f_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__0(lean_object* v_Q_99_, lean_object* v___y_100_, lean_object* v_j_101_){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lean_apply_2(v_Q_99_, v_j_101_, v___y_100_);
return v___x_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__1(lean_object* v_C_103_, lean_object* v___y_104_, lean_object* v_j_105_){
_start:
{
lean_object* v___x_106_; 
v___x_106_ = lp_mathlib_Matrix_transpose___redArg(v_C_103_, v___y_104_, v_j_105_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__3(lean_object* v_P_107_, lean_object* v_K_108_, lean_object* v___f_109_, lean_object* v_j_110_){
_start:
{
lean_object* v___f_111_; lean_object* v___x_112_; 
v___f_111_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore___lam__9), 3, 2);
lean_closure_set(v___f_111_, 0, v_P_107_);
lean_closure_set(v___f_111_, 1, v_j_110_);
v___x_112_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_108_, v___f_109_, v___f_111_);
return v___x_112_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__2(lean_object* v_C_113_, lean_object* v_j_114_, lean_object* v_j_115_){
_start:
{
lean_object* v___x_116_; 
v___x_116_ = lean_apply_2(v_C_113_, v_j_115_, v_j_114_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__4(lean_object* v_C_117_, lean_object* v_K_118_, lean_object* v___f_119_, lean_object* v_j_120_){
_start:
{
lean_object* v___f_121_; lean_object* v___x_122_; 
v___f_121_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__2), 3, 2);
lean_closure_set(v___f_121_, 0, v_C_117_);
lean_closure_set(v___f_121_, 1, v_j_120_);
v___x_122_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_118_, v___f_119_, v___f_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__5(lean_object* v_Q_123_, lean_object* v_C_124_, lean_object* v_P_125_, lean_object* v_K_126_, lean_object* v___y_127_, lean_object* v___y_128_){
_start:
{
lean_object* v___f_129_; lean_object* v___f_130_; lean_object* v___f_131_; lean_object* v___f_132_; lean_object* v___x_133_; 
v___f_129_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__0), 3, 2);
lean_closure_set(v___f_129_, 0, v_Q_123_);
lean_closure_set(v___f_129_, 1, v___y_128_);
lean_inc(v_C_124_);
v___f_130_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__1), 3, 2);
lean_closure_set(v___f_130_, 0, v_C_124_);
lean_closure_set(v___f_130_, 1, v___y_127_);
lean_inc_n(v_K_126_, 2);
v___f_131_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__3), 4, 3);
lean_closure_set(v___f_131_, 0, v_P_125_);
lean_closure_set(v___f_131_, 1, v_K_126_);
lean_closure_set(v___f_131_, 2, v___f_130_);
v___f_132_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__4), 4, 3);
lean_closure_set(v___f_132_, 0, v_C_124_);
lean_closure_set(v___f_132_, 1, v_K_126_);
lean_closure_set(v___f_132_, 2, v___f_131_);
v___x_133_ = lp_TensorEngine_dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0(v_K_126_, v___f_132_, v___f_129_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0___lam__0(lean_object* v_A_134_, lean_object* v_i_135_){
_start:
{
lean_object* v___x_136_; 
lean_inc(v_i_135_);
v___x_136_ = lean_apply_2(v_A_134_, v_i_135_, v_i_135_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0(lean_object* v_K_137_, lean_object* v_A_138_){
_start:
{
lean_object* v___f_139_; lean_object* v___x_140_; lean_object* v___x_141_; 
v___f_139_ = lean_alloc_closure((void*)(lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0___lam__0), 2, 1);
lean_closure_set(v___f_139_, 0, v_A_138_);
v___x_140_ = l_List_finRange(v_K_137_);
v___x_141_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_140_, v___f_139_);
return v___x_141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr(lean_object* v_K_142_, lean_object* v_P_143_, lean_object* v_Q_144_, lean_object* v_C_145_){
_start:
{
lean_object* v___f_146_; lean_object* v___x_147_; 
lean_inc(v_K_142_);
v___f_146_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr___lam__5), 6, 4);
lean_closure_set(v___f_146_, 0, v_Q_144_);
lean_closure_set(v___f_146_, 1, v_C_145_);
lean_closure_set(v___f_146_, 2, v_P_143_);
lean_closure_set(v___f_146_, 3, v_K_142_);
v___x_147_ = lp_TensorEngine_Matrix_trace___at___00TensorEngine_Programs_GenX_Muon_gramTr_spec__0(v_K_142_, v___f_146_);
return v___x_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_coreIter___lam__0(lean_object* v_C_148_, lean_object* v___x_149_, lean_object* v___y_150_, lean_object* v___y_151_){
_start:
{
lean_object* v___x_152_; lean_object* v___f_153_; 
v___x_152_ = lean_apply_2(v_C_148_, v___y_150_, v___y_151_);
v___f_153_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_153_, 0, v___x_149_);
lean_closure_set(v___f_153_, 1, v___x_152_);
return v___f_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1(lean_object* v_a_154_){
_start:
{
lean_object* v___f_155_; 
v___f_155_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_155_, 0, v_a_154_);
return v___f_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0(lean_object* v_a_156_){
_start:
{
lean_object* v___f_157_; 
v___f_157_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_157_, 0, v_a_156_);
return v___f_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0(void){
_start:
{
lean_object* v___x_158_; uint8_t v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; 
v___x_158_ = lean_unsigned_to_nat(4u);
v___x_159_ = 1;
v___x_160_ = lean_unsigned_to_nat(47750u);
v___x_161_ = l_Rat_ofScientific(v___x_160_, v___x_159_, v___x_158_);
return v___x_161_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1(void){
_start:
{
lean_object* v___x_162_; lean_object* v___f_163_; 
v___x_162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__0);
v___f_163_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_163_, 0, v___x_162_);
return v___f_163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2(void){
_start:
{
lean_object* v___f_164_; lean_object* v___f_165_; 
v___f_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__1);
v___f_165_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_165_, 0, v___f_164_);
return v___f_165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1(void){
_start:
{
lean_object* v___f_166_; 
v___f_166_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2, &lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1___closed__2);
return v___f_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0(void){
_start:
{
lean_object* v___x_167_; uint8_t v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; 
v___x_167_ = lean_unsigned_to_nat(4u);
v___x_168_ = 1;
v___x_169_ = lean_unsigned_to_nat(34445u);
v___x_170_ = l_Rat_ofScientific(v___x_169_, v___x_168_, v___x_167_);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1(void){
_start:
{
lean_object* v___x_171_; lean_object* v___f_172_; 
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__0);
v___f_172_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_172_, 0, v___x_171_);
return v___f_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0(void){
_start:
{
lean_object* v___f_173_; 
v___f_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1, &lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0___closed__1);
return v___f_173_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0(void){
_start:
{
lean_object* v___x_174_; uint8_t v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_174_ = lean_unsigned_to_nat(4u);
v___x_175_ = 1;
v___x_176_ = lean_unsigned_to_nat(20315u);
v___x_177_ = l_Rat_ofScientific(v___x_176_, v___x_175_, v___x_174_);
return v___x_177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1(void){
_start:
{
lean_object* v___x_178_; lean_object* v___f_179_; 
v___x_178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0, &lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__0);
v___f_179_ = lean_alloc_closure((void*)(lp_mathlib_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2__spec__2_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_179_, 0, v___x_178_);
return v___f_179_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2(void){
_start:
{
lean_object* v___f_180_; 
v___f_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1, &lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2___closed__1);
return v___f_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_Muon_coreIter(lean_object* v_K_181_, lean_object* v_steps_182_, lean_object* v_nz_183_, lean_object* v_P_184_, lean_object* v_Q_185_, lean_object* v_C_186_, lean_object* v_a_187_, lean_object* v_a_188_){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___f_195_; lean_object* v___x_18__overap_196_; lean_object* v___x_197_; 
v___x_189_ = lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0;
v___x_190_ = lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1;
v___x_191_ = lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2;
lean_inc(v_Q_185_);
lean_inc(v_P_184_);
lean_inc(v_K_181_);
v___x_192_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_nsCore), 9, 6);
lean_closure_set(v___x_192_, 0, v_K_181_);
lean_closure_set(v___x_192_, 1, v___x_189_);
lean_closure_set(v___x_192_, 2, v___x_190_);
lean_closure_set(v___x_192_, 3, v___x_191_);
lean_closure_set(v___x_192_, 4, v_P_184_);
lean_closure_set(v___x_192_, 5, v_Q_185_);
lean_inc(v_C_186_);
v___x_193_ = lp_TensorEngine_TensorEngine_Programs_GenX_Muon_gramTr(v_K_181_, v_P_184_, v_Q_185_, v_C_186_);
v___x_194_ = lean_apply_1(v_nz_183_, v___x_193_);
v___f_195_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_Muon_coreIter___lam__0), 4, 2);
lean_closure_set(v___f_195_, 0, v_C_186_);
lean_closure_set(v___f_195_, 1, v___x_194_);
v___x_18__overap_196_ = lp_mathlib_Nat_iterate___redArg(v___x_192_, v_steps_182_, v___f_195_);
v___x_197_ = lean_apply_2(v___x_18__overap_196_, v_a_187_, v_a_188_);
return v___x_197_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1_spec__4(lean_object* v_a_198_){
_start:
{
lean_inc_ref(v_a_198_);
return v_a_198_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1_spec__4___boxed(lean_object* v_a_199_){
_start:
{
lean_object* v_res_200_; 
v_res_200_ = lp_TensorEngine_NNRat_cast___at___00NNRat_cast___at___00NNRat_cast___at___00TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0_spec__0_spec__1_spec__4(v_a_199_);
lean_dec_ref(v_a_199_);
return v_res_200_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_LinearAlgebra_Matrix_BilinearForm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Updates(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Core(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_LinearAlgebra_Matrix_BilinearForm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Updates(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1 = _init_lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Ops_nsB___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__1);
lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0 = _init_lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Ops_nsA___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__0);
lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2 = _init_lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Ops_nsC___at___00TensorEngine_Programs_GenX_Muon_coreIter_spec__2);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
