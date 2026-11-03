// Lean compiler output
// Module: TensorEngine.Proofs.Rates.UsedOnceOrtho
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Rates.Gaussian public import TensorEngine.Proofs.Rates.UsedOnceDefs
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg(lean_object* v_x_1_, lean_object* v_x_2_, lean_object* v_a_3_, lean_object* v_a_4_){
_start:
{
lean_object* v_zero_5_; uint8_t v_isZero_6_; lean_object* v_one_7_; lean_object* v_n_8_; uint8_t v___x_9_; 
v_zero_5_ = lean_unsigned_to_nat(0u);
v_isZero_6_ = lean_nat_dec_eq(v_x_1_, v_zero_5_);
v_one_7_ = lean_unsigned_to_nat(1u);
v_n_8_ = lean_nat_sub(v_x_1_, v_one_7_);
lean_dec(v_x_1_);
v___x_9_ = lean_nat_dec_eq(v_x_2_, v_n_8_);
if (v___x_9_ == 0)
{
lean_object* v_fst_10_; 
v_fst_10_ = lean_ctor_get(v_a_3_, 0);
lean_inc(v_fst_10_);
lean_dec(v_a_3_);
v_x_1_ = v_n_8_;
v_a_3_ = v_fst_10_;
goto _start;
}
else
{
lean_object* v_snd_12_; lean_object* v___x_13_; 
lean_dec(v_n_8_);
v_snd_12_ = lean_ctor_get(v_a_3_, 1);
lean_inc(v_snd_12_);
lean_dec(v_a_3_);
v___x_13_ = lean_apply_1(v_snd_12_, v_a_4_);
return v___x_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg___boxed(lean_object* v_x_14_, lean_object* v_x_15_, lean_object* v_a_16_, lean_object* v_a_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg(v_x_14_, v_x_15_, v_a_16_, v_a_17_);
lean_dec(v_x_15_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col(lean_object* v_n_19_, lean_object* v_x_20_, lean_object* v_x_21_, lean_object* v_a_22_, lean_object* v_a_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_TensorEngine_TensorEngine_Rates_XSpace_col___redArg(v_x_20_, v_x_21_, v_a_22_, v_a_23_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_col___boxed(lean_object* v_n_25_, lean_object* v_x_26_, lean_object* v_x_27_, lean_object* v_a_28_, lean_object* v_a_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine_TensorEngine_Rates_XSpace_col(v_n_25_, v_x_26_, v_x_27_, v_a_28_, v_a_29_);
lean_dec(v_x_27_);
lean_dec(v_n_25_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___redArg(lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_){
_start:
{
lean_object* v_zero_34_; uint8_t v_isZero_35_; lean_object* v_one_36_; lean_object* v_n_37_; lean_object* v___x_38_; 
v_zero_34_ = lean_unsigned_to_nat(0u);
v_isZero_35_ = lean_nat_dec_eq(v_x_31_, v_zero_34_);
v_one_36_ = lean_unsigned_to_nat(1u);
v_n_37_ = lean_nat_sub(v_x_31_, v_one_36_);
v___x_38_ = lean_apply_2(v_h__1_33_, v_n_37_, v_x_32_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___redArg___boxed(lean_object* v_x_39_, lean_object* v_x_40_, lean_object* v_h__1_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___redArg(v_x_39_, v_x_40_, v_h__1_41_);
lean_dec(v_x_39_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter(lean_object* v_motive_43_, lean_object* v_x_44_, lean_object* v_x_45_, lean_object* v_h__1_46_){
_start:
{
lean_object* v_zero_47_; uint8_t v_isZero_48_; lean_object* v_one_49_; lean_object* v_n_50_; lean_object* v___x_51_; 
v_zero_47_ = lean_unsigned_to_nat(0u);
v_isZero_48_ = lean_nat_dec_eq(v_x_44_, v_zero_47_);
v_one_49_ = lean_unsigned_to_nat(1u);
v_n_50_ = lean_nat_sub(v_x_44_, v_one_49_);
v___x_51_ = lean_apply_2(v_h__1_46_, v_n_50_, v_x_45_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter___boxed(lean_object* v_motive_52_, lean_object* v_x_53_, lean_object* v_x_54_, lean_object* v_h__1_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceOrtho_0__TensorEngine_Rates_XSpace_col_match__1_splitter(v_motive_52_, v_x_53_, v_x_54_, v_h__1_55_);
lean_dec(v_x_53_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0(lean_object* v_x_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0___boxed(lean_object* v_x_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___lam__0(v_x_59_);
lean_dec(v_x_59_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg(lean_object* v_00_u0394_62_, lean_object* v_00_u03be_63_){
_start:
{
lean_object* v___f_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___f_64_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg___closed__0));
v___x_65_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_65_, 0, v_00_u03be_63_);
lean_ctor_set(v___x_65_, 1, v___f_64_);
v___x_66_ = lean_apply_1(v_00_u0394_62_, v___x_65_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower(lean_object* v_n_67_, lean_object* v_k_68_, lean_object* v_00_u0394_69_, lean_object* v_00_u03be_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine_TensorEngine_Rates_XSpace_lower___redArg(v_00_u0394_69_, v_00_u03be_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_XSpace_lower___boxed(lean_object* v_n_72_, lean_object* v_k_73_, lean_object* v_00_u0394_74_, lean_object* v_00_u03be_75_){
_start:
{
lean_object* v_res_76_; 
v_res_76_ = lp_TensorEngine_TensorEngine_Rates_XSpace_lower(v_n_72_, v_k_73_, v_00_u0394_74_, v_00_u03be_75_);
lean_dec(v_k_73_);
lean_dec(v_n_72_);
return v_res_76_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceOrtho(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
