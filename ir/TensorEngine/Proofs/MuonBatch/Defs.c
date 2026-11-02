// Lean compiler output
// Module: TensorEngine.Proofs.MuonBatch.Defs
// Imports: public import Init public meta import Init public import Mathlib.MeasureTheory.Integral.Bochner.Basic public import TensorEngine.Proofs.MuonBatch.Layout public import TensorEngine.Proofs.Programs.General.X.MDefs public import TensorEngine.Proofs.Programs.Muon.Core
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_ker___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_ker(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay(lean_object* v_C_1_){
_start:
{
lean_object* v_T_2_; lean_object* v_B_3_; lean_object* v_d_4_; lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v_T_2_ = lean_ctor_get(v_C_1_, 0);
v_B_3_ = lean_ctor_get(v_C_1_, 1);
v_d_4_ = lean_ctor_get(v_C_1_, 2);
v___x_5_ = lean_unsigned_to_nat(1u);
v___x_6_ = lean_nat_add(v_d_4_, v___x_5_);
v___x_7_ = lean_nat_mul(v_T_2_, v_B_3_);
v___x_8_ = lean_nat_add(v___x_7_, v_B_3_);
v___x_9_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_9_, 0, v___x_6_);
lean_ctor_set(v___x_9_, 1, v___x_7_);
lean_ctor_set(v___x_9_, 2, v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay___boxed(lean_object* v_C_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay(v_C_10_);
lean_dec_ref(v_C_10_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_ker___lam__0(lean_object* v_x_12_, lean_object* v_a_13_, lean_object* v_b_14_, lean_object* v_k_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___f_18_; 
lean_inc(v_x_12_);
lean_inc(v_k_15_);
v___x_16_ = lean_apply_2(v_x_12_, v_a_13_, v_k_15_);
v___x_17_ = lean_apply_2(v_x_12_, v_b_14_, v_k_15_);
v___f_18_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_18_, 0, v___x_16_);
lean_closure_set(v___f_18_, 1, v___x_17_);
return v___f_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_ker(lean_object* v_C_19_, lean_object* v_a_20_, lean_object* v_b_21_){
_start:
{
lean_object* v_d_22_; lean_object* v_x_23_; lean_object* v___f_24_; lean_object* v___x_25_; lean_object* v___x_26_; 
v_d_22_ = lean_ctor_get(v_C_19_, 2);
lean_inc(v_d_22_);
v_x_23_ = lean_ctor_get(v_C_19_, 3);
lean_inc(v_x_23_);
lean_dec_ref(v_C_19_);
v___f_24_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_ker___lam__0), 4, 3);
lean_closure_set(v___f_24_, 0, v_x_23_);
lean_closure_set(v___f_24_, 1, v_a_20_);
lean_closure_set(v___f_24_, 2, v_b_21_);
v___x_25_ = l_List_finRange(v_d_22_);
v___x_26_ = lp_TensorEngine_Finset_sum___at___00dotProduct___at___00TensorEngine_Ops_nsStepMatrix_spec__0_spec__0___redArg(v___x_25_, v___f_24_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0(lean_object* v_C_27_, lean_object* v_m_28_, lean_object* v_r_29_, lean_object* v_s_30_){
_start:
{
lean_object* v___x_31_; lean_object* v___y_33_; lean_object* v___y_34_; lean_object* v___y_38_; uint8_t v___x_40_; 
v___x_31_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay(v_C_27_);
v___x_40_ = lean_nat_dec_le(v_r_29_, v_s_30_);
if (v___x_40_ == 0)
{
v___y_38_ = v_s_30_;
goto v___jp_37_;
}
else
{
v___y_38_ = v_r_29_;
goto v___jp_37_;
}
v___jp_32_:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_pIdx(v___x_31_, v___y_33_, v___y_34_);
lean_dec_ref(v___x_31_);
v___x_36_ = lean_apply_1(v_m_28_, v___x_35_);
return v___x_36_;
}
v___jp_37_:
{
uint8_t v___x_39_; 
v___x_39_ = lean_nat_dec_le(v_r_29_, v_s_30_);
if (v___x_39_ == 0)
{
v___y_33_ = v___y_38_;
v___y_34_ = v_r_29_;
goto v___jp_32_;
}
else
{
v___y_33_ = v___y_38_;
v___y_34_ = v_s_30_;
goto v___jp_32_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0___boxed(lean_object* v_C_41_, lean_object* v_m_42_, lean_object* v_r_43_, lean_object* v_s_44_){
_start:
{
lean_object* v_res_45_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0(v_C_41_, v_m_42_, v_r_43_, v_s_44_);
lean_dec(v_s_44_);
lean_dec(v_r_43_);
lean_dec_ref(v_C_41_);
return v_res_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0(void){
_start:
{
lean_object* v___x_46_; 
v___x_46_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg(lean_object* v_C_47_, lean_object* v_m_48_, lean_object* v_a_49_, lean_object* v_a_50_){
_start:
{
lean_object* v___x_51_; lean_object* v_toFun_52_; lean_object* v___f_53_; lean_object* v___x_54_; 
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0);
v_toFun_52_ = lean_ctor_get(v___x_51_, 0);
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___lam__0___boxed), 4, 2);
lean_closure_set(v___f_53_, 0, v_C_47_);
lean_closure_set(v___f_53_, 1, v_m_48_);
lean_inc(v_toFun_52_);
v___x_54_ = lean_apply_3(v_toFun_52_, v___f_53_, v_a_49_, v_a_50_);
return v___x_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB(lean_object* v_C_55_, lean_object* v_m_56_, lean_object* v_N_57_, lean_object* v_a_58_, lean_object* v_a_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg(v_C_55_, v_m_56_, v_a_58_, v_a_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___boxed(lean_object* v_C_61_, lean_object* v_m_62_, lean_object* v_N_63_, lean_object* v_a_64_, lean_object* v_a_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB(v_C_61_, v_m_62_, v_N_63_, v_a_64_, v_a_65_);
lean_dec(v_N_63_);
return v_res_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0(lean_object* v_C_67_, lean_object* v_m_68_, lean_object* v_r_69_, lean_object* v_s_70_){
_start:
{
lean_object* v___x_71_; lean_object* v___y_73_; lean_object* v___y_74_; lean_object* v___y_78_; uint8_t v___x_80_; 
v___x_71_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Cfg_lay(v_C_67_);
v___x_80_ = lean_nat_dec_le(v_r_69_, v_s_70_);
if (v___x_80_ == 0)
{
v___y_78_ = v_s_70_;
goto v___jp_77_;
}
else
{
v___y_78_ = v_r_69_;
goto v___jp_77_;
}
v___jp_72_:
{
lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_75_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_Lay_qIdx(v___x_71_, v___y_73_, v___y_74_);
lean_dec_ref(v___x_71_);
v___x_76_ = lean_apply_1(v_m_68_, v___x_75_);
return v___x_76_;
}
v___jp_77_:
{
uint8_t v___x_79_; 
v___x_79_ = lean_nat_dec_le(v_r_69_, v_s_70_);
if (v___x_79_ == 0)
{
v___y_73_ = v___y_78_;
v___y_74_ = v_r_69_;
goto v___jp_72_;
}
else
{
v___y_73_ = v___y_78_;
v___y_74_ = v_s_70_;
goto v___jp_72_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0___boxed(lean_object* v_C_81_, lean_object* v_m_82_, lean_object* v_r_83_, lean_object* v_s_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0(v_C_81_, v_m_82_, v_r_83_, v_s_84_);
lean_dec(v_s_84_);
lean_dec(v_r_83_);
lean_dec_ref(v_C_81_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg(lean_object* v_C_86_, lean_object* v_m_87_, lean_object* v_a_88_, lean_object* v_a_89_){
_start:
{
lean_object* v___x_90_; lean_object* v_toFun_91_; lean_object* v___f_92_; lean_object* v___x_93_; 
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0, &lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gxB___redArg___closed__0);
v_toFun_91_ = lean_ctor_get(v___x_90_, 0);
v___f_92_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg___lam__0___boxed), 4, 2);
lean_closure_set(v___f_92_, 0, v_C_86_);
lean_closure_set(v___f_92_, 1, v_m_87_);
lean_inc(v_toFun_91_);
v___x_93_ = lean_apply_3(v_toFun_91_, v___f_92_, v_a_88_, v_a_89_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB(lean_object* v_C_94_, lean_object* v_m_95_, lean_object* v_N_96_, lean_object* v_a_97_, lean_object* v_a_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___redArg(v_C_94_, v_m_95_, v_a_97_, v_a_98_);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB___boxed(lean_object* v_C_100_, lean_object* v_m_101_, lean_object* v_N_102_, lean_object* v_a_103_, lean_object* v_a_104_){
_start:
{
lean_object* v_res_105_; 
v_res_105_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_gdB(v_C_100_, v_m_101_, v_N_102_, v_a_103_, v_a_104_);
lean_dec(v_N_102_);
return v_res_105_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Layout(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Core(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_MeasureTheory_Integral_Bochner_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Layout(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Core(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
