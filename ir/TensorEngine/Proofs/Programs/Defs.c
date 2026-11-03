// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import TensorEngine.Ops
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
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_mv___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_mv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk___redArg(lean_object* v_Ws_1_, lean_object* v_w_2_, lean_object* v_i_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v_i_3_);
lean_ctor_set(v___x_5_, 1, v_j_4_);
v___x_6_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_6_, 0, v_w_2_);
lean_ctor_set(v___x_6_, 1, v___x_5_);
v___x_7_ = lean_apply_1(v_Ws_1_, v___x_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk(lean_object* v_M_8_, lean_object* v_n_9_, lean_object* v_Ws_10_, lean_object* v_w_11_, lean_object* v_i_12_, lean_object* v_j_13_){
_start:
{
lean_object* v___x_14_; 
v___x_14_ = lp_TensorEngine_TensorEngine_Programs_blk___redArg(v_Ws_10_, v_w_11_, v_i_12_, v_j_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_blk___boxed(lean_object* v_M_15_, lean_object* v_n_16_, lean_object* v_Ws_17_, lean_object* v_w_18_, lean_object* v_i_19_, lean_object* v_j_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_blk(v_M_15_, v_n_16_, v_Ws_17_, v_w_18_, v_i_19_, v_j_20_);
lean_dec(v_n_16_);
lean_dec(v_M_15_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_mv___lam__0(lean_object* v_A_22_, lean_object* v_a_23_, lean_object* v_u_24_, lean_object* v_b_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___f_28_; 
lean_inc(v_b_25_);
v___x_26_ = lean_apply_2(v_A_22_, v_a_23_, v_b_25_);
v___x_27_ = lean_apply_1(v_u_24_, v_b_25_);
v___f_28_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_28_, 0, v___x_26_);
lean_closure_set(v___f_28_, 1, v___x_27_);
return v___f_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0(lean_object* v_s_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___f_31_ = ((lean_object*)(lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0___closed__0));
v___x_32_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___x_33_ = l_List_foldrTR___redArg(v___f_31_, v___x_32_, v_s_30_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object* v_s_34_, lean_object* v_f_35_){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_36_ = lp_mathlib_Multiset_map___redArg(v_f_35_, v_s_34_);
v___x_37_ = lp_TensorEngine_Multiset_sum___at___00Finset_sum___at___00TensorEngine_Programs_mv_spec__0_spec__0(v___x_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_mv(lean_object* v_k_38_, lean_object* v_A_39_, lean_object* v_u_40_, lean_object* v_a_41_){
_start:
{
lean_object* v___f_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_mv___lam__0), 4, 3);
lean_closure_set(v___f_42_, 0, v_A_39_);
lean_closure_set(v___f_42_, 1, v_a_41_);
lean_closure_set(v___f_42_, 2, v_u_40_);
v___x_43_ = l_List_finRange(v_k_38_);
v___x_44_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_43_, v___f_42_);
return v___x_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0(lean_object* v_00_u03b9_45_, lean_object* v_s_46_, lean_object* v_f_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v_s_46_, v_f_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp___lam__0(lean_object* v_u_49_, lean_object* v_i_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lean_apply_1(v_u_49_, v_i_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp(lean_object* v_00_u03c3_52_, lean_object* v_00_u03c6_53_, lean_object* v_k_54_, lean_object* v_a_55_, lean_object* v_u_56_){
_start:
{
uint8_t v___x_57_; 
v___x_57_ = lean_nat_dec_le(v_a_55_, v_k_54_);
if (v___x_57_ == 0)
{
lean_object* v___x_58_; 
lean_dec(v_u_56_);
lean_dec(v_a_55_);
lean_dec(v_00_u03c6_53_);
lean_dec(v_00_u03c3_52_);
v___x_58_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_58_;
}
else
{
lean_object* v___f_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___f_62_; 
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_inp___lam__0), 2, 1);
lean_closure_set(v___f_59_, 0, v_u_56_);
lean_inc(v_a_55_);
v___x_60_ = lean_apply_1(v_00_u03c3_52_, v_a_55_);
v___x_61_ = lean_apply_2(v_00_u03c6_53_, v_a_55_, v___f_59_);
v___f_62_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_62_, 0, v___x_60_);
lean_closure_set(v___f_62_, 1, v___x_61_);
return v___f_62_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_inp___boxed(lean_object* v_00_u03c3_63_, lean_object* v_00_u03c6_64_, lean_object* v_k_65_, lean_object* v_a_66_, lean_object* v_u_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Programs_inp(v_00_u03c3_63_, v_00_u03c6_64_, v_k_65_, v_a_66_, v_u_67_);
lean_dec(v_k_65_);
return v_res_68_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Defs(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
