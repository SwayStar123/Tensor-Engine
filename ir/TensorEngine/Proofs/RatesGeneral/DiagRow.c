// Lean compiler output
// Module: TensorEngine.Proofs.RatesGeneral.DiagRow
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RatesGeneral.RowReg public import TensorEngine.Proofs.Programs.General.X.MRowAlg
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_cls___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_pg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_stG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_sg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_restP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_zG___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_inpM(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_growP(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(5u);
v___x_2_ = lean_unsigned_to_nat(0u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0(lean_object* v_mat_4_, lean_object* v_tr_5_, lean_object* v_k_6_, lean_object* v___x_7_, lean_object* v_00_u03b8_8_, lean_object* v_M_9_, lean_object* v_00_u03c3_10_, lean_object* v_00_u03c6_11_, lean_object* v___x_12_, lean_object* v_e_13_, lean_object* v___x_14_, lean_object* v_u_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; uint8_t v___x_18_; 
lean_inc(v_u_15_);
lean_inc_ref_n(v_tr_5_, 2);
lean_inc_ref_n(v_mat_4_, 2);
v___x_16_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_4_, v_tr_5_, v_u_15_);
lean_inc(v_k_6_);
v___x_17_ = lp_TensorEngine_TensorEngine_Programs_cls___redArg(v_mat_4_, v_tr_5_, v_k_6_);
v___x_18_ = lean_nat_dec_eq(v___x_16_, v___x_17_);
lean_dec(v___x_17_);
lean_dec(v___x_16_);
if (v___x_18_ == 0)
{
lean_object* v___x_19_; 
lean_dec(v_u_15_);
lean_dec(v_e_13_);
lean_dec(v___x_12_);
lean_dec(v_00_u03c6_11_);
lean_dec(v_00_u03c3_10_);
lean_dec(v_M_9_);
lean_dec(v_00_u03b8_8_);
lean_dec(v_k_6_);
lean_dec_ref(v_tr_5_);
lean_dec_ref(v_mat_4_);
v___x_19_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_19_;
}
else
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___f_26_; 
v___x_20_ = lean_unsigned_to_nat(2u);
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0, &lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0);
lean_inc(v_u_15_);
lean_inc_n(v_k_6_, 2);
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_GenX_pg(v___x_7_, v_00_u03b8_8_, v___x_21_, v_k_6_, v_u_15_);
v___x_23_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_stG___boxed), 10, 8);
lean_closure_set(v___x_23_, 0, v_M_9_);
lean_closure_set(v___x_23_, 1, v_mat_4_);
lean_closure_set(v___x_23_, 2, v_tr_5_);
lean_closure_set(v___x_23_, 3, v_00_u03c3_10_);
lean_closure_set(v___x_23_, 4, v_00_u03c6_11_);
lean_closure_set(v___x_23_, 5, v_k_6_);
lean_closure_set(v___x_23_, 6, v___x_12_);
lean_closure_set(v___x_23_, 7, v_e_13_);
v___x_24_ = lean_nat_mod(v___x_14_, v___x_20_);
v___x_25_ = lp_TensorEngine_TensorEngine_Programs_sg(v_k_6_, v___x_23_, v___x_24_, v_u_15_);
lean_dec(v_k_6_);
v___f_26_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_26_, 0, v___x_22_);
lean_closure_set(v___f_26_, 1, v___x_25_);
return v___f_26_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___boxed(lean_object* v_mat_27_, lean_object* v_tr_28_, lean_object* v_k_29_, lean_object* v___x_30_, lean_object* v_00_u03b8_31_, lean_object* v_M_32_, lean_object* v_00_u03c3_33_, lean_object* v_00_u03c6_34_, lean_object* v___x_35_, lean_object* v_e_36_, lean_object* v___x_37_, lean_object* v_u_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0(v_mat_27_, v_tr_28_, v_k_29_, v___x_30_, v_00_u03b8_31_, v_M_32_, v_00_u03c3_33_, v_00_u03c6_34_, v___x_35_, v_e_36_, v___x_37_, v_u_38_);
lean_dec(v___x_37_);
lean_dec(v___x_30_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_resK(lean_object* v_M_40_, lean_object* v_mat_41_, lean_object* v_tr_42_, lean_object* v_00_u03c3_43_, lean_object* v_00_u03c6_44_, lean_object* v_k_45_, lean_object* v_00_u03b8_46_, lean_object* v_e_47_){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___f_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___f_56_; lean_object* v___f_57_; 
v___x_48_ = lean_unsigned_to_nat(1u);
v___x_49_ = lean_nat_add(v_k_45_, v___x_48_);
lean_inc_n(v_00_u03b8_46_, 2);
lean_inc_n(v_k_45_, 4);
v___x_50_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_restP___boxed), 5, 2);
lean_closure_set(v___x_50_, 0, v_k_45_);
lean_closure_set(v___x_50_, 1, v_00_u03b8_46_);
lean_inc(v_e_47_);
lean_inc_ref(v___x_50_);
lean_inc_n(v_00_u03c6_44_, 2);
lean_inc_n(v_00_u03c3_43_, 2);
lean_inc(v_M_40_);
lean_inc(v___x_49_);
lean_inc_ref(v_tr_42_);
lean_inc_ref(v_mat_41_);
v___f_51_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___boxed), 12, 11);
lean_closure_set(v___f_51_, 0, v_mat_41_);
lean_closure_set(v___f_51_, 1, v_tr_42_);
lean_closure_set(v___f_51_, 2, v_k_45_);
lean_closure_set(v___f_51_, 3, v___x_49_);
lean_closure_set(v___f_51_, 4, v_00_u03b8_46_);
lean_closure_set(v___f_51_, 5, v_M_40_);
lean_closure_set(v___f_51_, 6, v_00_u03c3_43_);
lean_closure_set(v___f_51_, 7, v_00_u03c6_44_);
lean_closure_set(v___f_51_, 8, v___x_50_);
lean_closure_set(v___f_51_, 9, v_e_47_);
lean_closure_set(v___f_51_, 10, v___x_48_);
v___x_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_zG___boxed), 9, 8);
lean_closure_set(v___x_52_, 0, v_M_40_);
lean_closure_set(v___x_52_, 1, v_mat_41_);
lean_closure_set(v___x_52_, 2, v_tr_42_);
lean_closure_set(v___x_52_, 3, v_00_u03c3_43_);
lean_closure_set(v___x_52_, 4, v_00_u03c6_44_);
lean_closure_set(v___x_52_, 5, v_k_45_);
lean_closure_set(v___x_52_, 6, v___x_50_);
lean_closure_set(v___x_52_, 7, v_e_47_);
v___x_53_ = lp_TensorEngine_TensorEngine_Programs_GenX_inpM(v_00_u03c3_43_, v_00_u03c6_44_, v___x_49_, v_00_u03b8_46_, v_k_45_, v_k_45_, v___x_52_);
v___x_54_ = l_List_finRange(v_k_45_);
v___x_55_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_54_, v___f_51_);
v___f_56_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_56_, 0, v___x_55_);
v___f_57_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_57_, 0, v___x_53_);
lean_closure_set(v___f_57_, 1, v___f_56_);
return v___f_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0(lean_object* v_k_58_, lean_object* v_L_59_, lean_object* v_t_60_, lean_object* v_q_61_){
_start:
{
lean_object* v___x_62_; uint8_t v___x_63_; 
v___x_62_ = lean_obj_once(&lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0, &lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_RatesGen_resK___lam__0___closed__0);
v___x_63_ = lean_nat_dec_eq(v_q_61_, v___x_62_);
if (v___x_63_ == 0)
{
lean_object* v___x_64_; 
lean_dec(v_t_60_);
lean_dec(v_L_59_);
v___x_64_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_64_;
}
else
{
uint8_t v___x_65_; 
v___x_65_ = lean_nat_dec_lt(v_t_60_, v_k_58_);
if (v___x_65_ == 0)
{
lean_object* v___x_66_; 
lean_dec(v_t_60_);
lean_dec(v_L_59_);
v___x_66_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_66_;
}
else
{
lean_object* v___x_67_; 
v___x_67_ = lean_apply_1(v_L_59_, v_t_60_);
return v___x_67_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0___boxed(lean_object* v_k_68_, lean_object* v_L_69_, lean_object* v_t_70_, lean_object* v_q_71_){
_start:
{
lean_object* v_res_72_; 
v_res_72_ = lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0(v_k_68_, v_L_69_, v_t_70_, v_q_71_);
lean_dec(v_q_71_);
lean_dec(v_k_68_);
return v_res_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_RatesGen_thetaOff(lean_object* v_k_73_, lean_object* v_00_u03b8_74_, lean_object* v_L_75_, lean_object* v_a_76_, lean_object* v_a_77_, lean_object* v_a_78_){
_start:
{
lean_object* v___f_79_; lean_object* v___x_80_; 
lean_inc(v_k_73_);
v___f_79_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_RatesGen_thetaOff___lam__0___boxed), 4, 2);
lean_closure_set(v___f_79_, 0, v_k_73_);
lean_closure_set(v___f_79_, 1, v_L_75_);
v___x_80_ = lp_TensorEngine_TensorEngine_Programs_GenX_growP(v_k_73_, v_00_u03b8_74_, v___f_79_, v_a_76_, v_a_77_, v_a_78_);
lean_dec_ref(v___f_79_);
return v___x_80_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_RowReg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MRowAlg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_DiagRow(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RatesGeneral_RowReg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MRowAlg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
