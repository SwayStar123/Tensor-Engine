// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.MatrixInvariant
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.OuterExec public import TensorEngine.Proofs.Programs.Adam.Exec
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0(lean_object* v_x_1_, lean_object* v___y_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0___boxed(lean_object* v_x_4_, lean_object* v___y_5_){
_start:
{
lean_object* v_res_6_; 
v_res_6_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___lam__0(v_x_4_, v___y_5_);
lean_dec(v___y_5_);
lean_dec(v_x_4_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(lean_object* v_W_u2080_8_){
_start:
{
lean_object* v___f_9_; lean_object* v___x_10_; 
v___f_9_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg___closed__0));
v___x_10_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_10_, 0, v_W_u2080_8_);
lean_ctor_set(v___x_10_, 1, v___f_9_);
lean_ctor_set(v___x_10_, 2, v___f_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit(lean_object* v_m_11_, lean_object* v_n_12_, lean_object* v_W_u2080_13_){
_start:
{
lean_object* v___x_14_; 
v___x_14_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_W_u2080_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___boxed(lean_object* v_m_15_, lean_object* v_n_16_, lean_object* v_W_u2080_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit(v_m_15_, v_n_16_, v_W_u2080_17_);
lean_dec(v_n_16_);
lean_dec(v_m_15_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___redArg(lean_object* v_x_19_, lean_object* v_h__1_20_, lean_object* v_h__2_21_){
_start:
{
lean_object* v_zero_22_; uint8_t v_isZero_23_; 
v_zero_22_ = lean_unsigned_to_nat(0u);
v_isZero_23_ = lean_nat_dec_eq(v_x_19_, v_zero_22_);
if (v_isZero_23_ == 1)
{
lean_object* v___x_24_; lean_object* v___x_25_; 
lean_dec(v_h__2_21_);
v___x_24_ = lean_box(0);
v___x_25_ = lean_apply_1(v_h__1_20_, v___x_24_);
return v___x_25_;
}
else
{
lean_object* v_one_26_; lean_object* v_n_27_; lean_object* v___x_28_; 
lean_dec(v_h__1_20_);
v_one_26_ = lean_unsigned_to_nat(1u);
v_n_27_ = lean_nat_sub(v_x_19_, v_one_26_);
v___x_28_ = lean_apply_1(v_h__2_21_, v_n_27_);
return v___x_28_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___redArg___boxed(lean_object* v_x_29_, lean_object* v_h__1_30_, lean_object* v_h__2_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___redArg(v_x_29_, v_h__1_30_, v_h__2_31_);
lean_dec(v_x_29_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter(lean_object* v_motive_33_, lean_object* v_x_34_, lean_object* v_h__1_35_, lean_object* v_h__2_36_){
_start:
{
lean_object* v_zero_37_; uint8_t v_isZero_38_; 
v_zero_37_ = lean_unsigned_to_nat(0u);
v_isZero_38_ = lean_nat_dec_eq(v_x_34_, v_zero_37_);
if (v_isZero_38_ == 1)
{
lean_object* v___x_39_; lean_object* v___x_40_; 
lean_dec(v_h__2_36_);
v___x_39_ = lean_box(0);
v___x_40_ = lean_apply_1(v_h__1_35_, v___x_39_);
return v___x_40_;
}
else
{
lean_object* v_one_41_; lean_object* v_n_42_; lean_object* v___x_43_; 
lean_dec(v_h__1_35_);
v_one_41_ = lean_unsigned_to_nat(1u);
v_n_42_ = lean_nat_sub(v_x_34_, v_one_41_);
v___x_43_ = lean_apply_1(v_h__2_36_, v_n_42_);
return v___x_43_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter___boxed(lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_MatrixInvariant_0__TensorEngine_Programs_AttentionAdam_matrixRun_match__1_splitter(v_motive_44_, v_x_45_, v_h__1_46_, v_h__2_47_);
lean_dec(v_x_45_);
return v_res_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OuterExec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Exec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_OuterExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Exec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
