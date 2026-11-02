// Lean compiler output
// Module: TensorEngine.Proofs.MuonBatch.Dedup
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.MuonBatch.Net public import TensorEngine.Proofs.MuonBatch.RowsProg public import TensorEngine.Proofs.Programs.Restrict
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_div(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg___lam__0(lean_object* v_s_1_, lean_object* v_00_u03c3_2_, lean_object* v_x_3_, lean_object* v_b_4_, lean_object* v_j_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___f_9_; 
lean_inc(v_b_4_);
v___x_6_ = lean_apply_1(v_s_1_, v_b_4_);
v___x_7_ = lean_apply_1(v_00_u03c3_2_, v_b_4_);
v___x_8_ = lean_apply_2(v_x_3_, v___x_7_, v_j_5_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_6_);
lean_closure_set(v___f_9_, 1, v___x_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg(lean_object* v_C_10_, lean_object* v_B_11_, lean_object* v_00_u03c3_12_, lean_object* v_s_13_){
_start:
{
lean_object* v_T_14_; lean_object* v_d_15_; lean_object* v_x_16_; lean_object* v___x_18_; uint8_t v_isShared_19_; uint8_t v_isSharedCheck_24_; 
v_T_14_ = lean_ctor_get(v_C_10_, 0);
v_d_15_ = lean_ctor_get(v_C_10_, 2);
v_x_16_ = lean_ctor_get(v_C_10_, 3);
v_isSharedCheck_24_ = !lean_is_exclusive(v_C_10_);
if (v_isSharedCheck_24_ == 0)
{
lean_object* v_unused_25_; 
v_unused_25_ = lean_ctor_get(v_C_10_, 1);
lean_dec(v_unused_25_);
v___x_18_ = v_C_10_;
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
else
{
lean_inc(v_x_16_);
lean_inc(v_d_15_);
lean_inc(v_T_14_);
lean_dec(v_C_10_);
v___x_18_ = lean_box(0);
v_isShared_19_ = v_isSharedCheck_24_;
goto v_resetjp_17_;
}
v_resetjp_17_:
{
lean_object* v___f_20_; lean_object* v___x_22_; 
v___f_20_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg___lam__0), 5, 3);
lean_closure_set(v___f_20_, 0, v_s_13_);
lean_closure_set(v___f_20_, 1, v_00_u03c3_12_);
lean_closure_set(v___f_20_, 2, v_x_16_);
if (v_isShared_19_ == 0)
{
lean_ctor_set(v___x_18_, 3, v___f_20_);
lean_ctor_set(v___x_18_, 1, v_B_11_);
v___x_22_ = v___x_18_;
goto v_reusejp_21_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v_T_14_);
lean_ctor_set(v_reuseFailAlloc_23_, 1, v_B_11_);
lean_ctor_set(v_reuseFailAlloc_23_, 2, v_d_15_);
lean_ctor_set(v_reuseFailAlloc_23_, 3, v___f_20_);
v___x_22_ = v_reuseFailAlloc_23_;
goto v_reusejp_21_;
}
v_reusejp_21_:
{
return v___x_22_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0(lean_object* v_m_26_, lean_object* v_x_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lean_nat_div(v_x_27_, v_m_26_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0___boxed(lean_object* v_m_29_, lean_object* v_x_30_){
_start:
{
lean_object* v_res_31_; 
v_res_31_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0(v_m_29_, v_x_30_);
lean_dec(v_x_30_);
lean_dec(v_m_29_);
return v_res_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1(lean_object* v_x_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1___boxed(lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__1(v_x_34_);
lean_dec(v_x_34_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg(lean_object* v_m_37_, lean_object* v_C_38_){
_start:
{
lean_object* v_B_39_; lean_object* v___f_40_; lean_object* v___f_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v_B_39_ = lean_ctor_get(v_C_38_, 1);
lean_inc(v_m_37_);
v___f_40_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_40_, 0, v_m_37_);
v___f_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_repCfg___closed__0));
v___x_42_ = lean_nat_mul(v_m_37_, v_B_39_);
lean_dec(v_m_37_);
v___x_43_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_expCfg(v_C_38_, v___x_42_, v___f_40_, v___f_41_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
lean_object* v_zero_47_; uint8_t v_isZero_48_; 
v_zero_47_ = lean_unsigned_to_nat(0u);
v_isZero_48_ = lean_nat_dec_eq(v_x_44_, v_zero_47_);
if (v_isZero_48_ == 1)
{
lean_object* v___x_49_; lean_object* v___x_50_; 
lean_dec(v_h__2_46_);
v___x_49_ = lean_box(0);
v___x_50_ = lean_apply_1(v_h__1_45_, v___x_49_);
return v___x_50_;
}
else
{
lean_object* v_one_51_; lean_object* v_n_52_; lean_object* v___x_53_; 
lean_dec(v_h__1_45_);
v_one_51_ = lean_unsigned_to_nat(1u);
v_n_52_ = lean_nat_sub(v_x_44_, v_one_51_);
v___x_53_ = lean_apply_1(v_h__2_46_, v_n_52_);
return v___x_53_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg___boxed(lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_){
_start:
{
lean_object* v_res_57_; 
v_res_57_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(v_x_54_, v_h__1_55_, v_h__2_56_);
lean_dec(v_x_54_);
return v_res_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(lean_object* v_motive_58_, lean_object* v_x_59_, lean_object* v_h__1_60_, lean_object* v_h__2_61_){
_start:
{
lean_object* v_zero_62_; uint8_t v_isZero_63_; 
v_zero_62_ = lean_unsigned_to_nat(0u);
v_isZero_63_ = lean_nat_dec_eq(v_x_59_, v_zero_62_);
if (v_isZero_63_ == 1)
{
lean_object* v___x_64_; lean_object* v___x_65_; 
lean_dec(v_h__2_61_);
v___x_64_ = lean_box(0);
v___x_65_ = lean_apply_1(v_h__1_60_, v___x_64_);
return v___x_65_;
}
else
{
lean_object* v_one_66_; lean_object* v_n_67_; lean_object* v___x_68_; 
lean_dec(v_h__1_60_);
v_one_66_ = lean_unsigned_to_nat(1u);
v_n_67_ = lean_nat_sub(v_x_59_, v_one_66_);
v___x_68_ = lean_apply_1(v_h__2_61_, v_n_67_);
return v___x_68_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___boxed(lean_object* v_motive_69_, lean_object* v_x_70_, lean_object* v_h__1_71_, lean_object* v_h__2_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Dedup_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(v_motive_69_, v_x_70_, v_h__1_71_, v_h__2_72_);
lean_dec(v_x_70_);
return v_res_73_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_RowsProg(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Restrict(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Dedup(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_RowsProg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Restrict(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
