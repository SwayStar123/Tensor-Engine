// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TopKExpr
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.TopK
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mixE___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_mixE___lam__0, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mixE___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0(lean_object* v___y_1_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0___boxed(lean_object* v___y_2_){
_start:
{
lean_object* v_res_3_; 
v_res_3_ = lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__0(v___y_2_);
lean_dec(v___y_2_);
return v_res_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1(lean_object* v_L_u2082_4_, lean_object* v___f_5_, lean_object* v___y_6_){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = l_Fin_cases___redArg(v_L_u2082_4_, v___f_5_, v___y_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1___boxed(lean_object* v_L_u2082_8_, lean_object* v___f_9_, lean_object* v___y_10_){
_start:
{
lean_object* v_res_11_; 
v_res_11_ = lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1(v_L_u2082_8_, v___f_9_, v___y_10_);
lean_dec(v___y_10_);
lean_dec_ref(v_L_u2082_8_);
return v_res_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2(lean_object* v_L_u2081_12_, lean_object* v___f_13_, lean_object* v___y_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = l_Fin_cases___redArg(v_L_u2081_12_, v___f_13_, v___y_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2___boxed(lean_object* v_L_u2081_16_, lean_object* v___f_17_, lean_object* v___y_18_){
_start:
{
lean_object* v_res_19_; 
v_res_19_ = lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2(v_L_u2081_16_, v___f_17_, v___y_18_);
lean_dec(v___y_18_);
lean_dec_ref(v_L_u2081_16_);
return v_res_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0(void){
_start:
{
lean_object* v___x_20_; lean_object* v___f_21_; 
v___x_20_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_21_, 0, v___x_20_);
return v___f_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3(lean_object* v___x_22_, lean_object* v_x_23_){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___f_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___f_31_; lean_object* v___f_32_; 
v___x_24_ = lean_unsigned_to_nat(0u);
v___x_25_ = lean_nat_mod(v___x_24_, v___x_22_);
lean_inc(v_x_23_);
v___x_26_ = lean_apply_1(v_x_23_, v___x_25_);
v___f_27_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0, &lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___closed__0);
v___x_28_ = lean_unsigned_to_nat(1u);
v___x_29_ = lean_nat_mod(v___x_28_, v___x_22_);
v___x_30_ = lean_apply_1(v_x_23_, v___x_29_);
v___f_31_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_31_, 0, v___f_27_);
lean_closure_set(v___f_31_, 1, v___x_30_);
v___f_32_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_32_, 0, v___x_26_);
lean_closure_set(v___f_32_, 1, v___f_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3___boxed(lean_object* v___x_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__3(v___x_33_, v_x_34_);
lean_dec(v___x_33_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___redArg(lean_object* v_L_u2081_39_, lean_object* v_L_u2082_40_){
_start:
{
lean_object* v___f_41_; lean_object* v___f_42_; lean_object* v___f_43_; lean_object* v___x_44_; lean_object* v___f_45_; lean_object* v___x_46_; 
v___f_41_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__0));
v___f_42_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_42_, 0, v_L_u2082_40_);
lean_closure_set(v___f_42_, 1, v___f_41_);
v___f_43_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___lam__2___boxed), 3, 2);
lean_closure_set(v___f_43_, 0, v_L_u2081_39_);
lean_closure_set(v___f_43_, 1, v___f_42_);
v___x_44_ = lean_unsigned_to_nat(2u);
v___f_45_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_diffE___redArg___closed__1));
v___x_46_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_46_, 0, v___x_44_);
lean_ctor_set(v___x_46_, 1, v___f_45_);
lean_ctor_set(v___x_46_, 2, v___f_43_);
return v___x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE(lean_object* v_d_47_, lean_object* v_L_u2081_48_, lean_object* v_L_u2082_49_){
_start:
{
lean_object* v___x_50_; 
v___x_50_ = lp_TensorEngine_TensorEngine_Blocks_diffE___redArg(v_L_u2081_48_, v_L_u2082_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_diffE___boxed(lean_object* v_d_51_, lean_object* v_L_u2081_52_, lean_object* v_L_u2082_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine_TensorEngine_Blocks_diffE(v_d_51_, v_L_u2081_52_, v_L_u2082_53_);
lean_dec(v_d_51_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__0(lean_object* v_j_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_56_, 0, v_j_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1(lean_object* v_N_57_, lean_object* v_s_58_, lean_object* v___f_59_, lean_object* v___y_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = l_Fin_addCases___redArg(v_N_57_, v_s_58_, v___f_59_, v___y_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1___boxed(lean_object* v_N_62_, lean_object* v_s_63_, lean_object* v___f_64_, lean_object* v___y_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1(v_N_62_, v_s_63_, v___f_64_, v___y_65_);
lean_dec(v_N_62_);
return v_res_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE(lean_object* v_N_68_, lean_object* v_d_69_, lean_object* v_G_70_, lean_object* v_s_71_){
_start:
{
lean_object* v___f_72_; lean_object* v___f_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___f_72_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mixE___closed__0));
lean_inc(v_N_68_);
v___f_73_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mixE___lam__1___boxed), 4, 3);
lean_closure_set(v___f_73_, 0, v_N_68_);
lean_closure_set(v___f_73_, 1, v_s_71_);
lean_closure_set(v___f_73_, 2, v___f_72_);
v___x_74_ = lean_nat_add(v_N_68_, v_d_69_);
lean_dec(v_N_68_);
v___x_75_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_75_, 0, v___x_74_);
lean_ctor_set(v___x_75_, 1, v_G_70_);
lean_ctor_set(v___x_75_, 2, v___f_73_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mixE___boxed(lean_object* v_N_76_, lean_object* v_d_77_, lean_object* v_G_78_, lean_object* v_s_79_){
_start:
{
lean_object* v_res_80_; 
v_res_80_ = lp_TensorEngine_TensorEngine_Blocks_mixE(v_N_76_, v_d_77_, v_G_78_, v_s_79_);
lean_dec(v_d_77_);
return v_res_80_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopKExpr(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
