// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Layered.Inputs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.PL public import TensorEngine.Proofs.Programs.Univ.Layered.Decomp public import TensorEngine.Proofs.Programs.Univ.Layered.Interp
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
lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_ext___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_inpFn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_inpFn___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_inpFn(lean_object* v_00_u03c3_1_, lean_object* v_00_u03c6_2_, lean_object* v_K0_3_, lean_object* v_b_4_, lean_object* v_r_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___f_10_; 
v___x_6_ = lean_nat_add(v_K0_3_, v_b_4_);
lean_inc_n(v___x_6_, 2);
v___x_7_ = lean_apply_1(v_00_u03c3_1_, v___x_6_);
v___x_8_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_ext___boxed), 4, 3);
lean_closure_set(v___x_8_, 0, v_K0_3_);
lean_closure_set(v___x_8_, 1, v___x_6_);
lean_closure_set(v___x_8_, 2, v_r_5_);
v___x_9_ = lean_apply_2(v_00_u03c6_2_, v___x_6_, v___x_8_);
v___f_10_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_10_, 0, v___x_7_);
lean_closure_set(v___f_10_, 1, v___x_9_);
return v___f_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_inpFn___boxed(lean_object* v_00_u03c3_11_, lean_object* v_00_u03c6_12_, lean_object* v_K0_13_, lean_object* v_b_14_, lean_object* v_r_15_){
_start:
{
lean_object* v_res_16_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Programs_Univ_inpFn(v_00_u03c3_11_, v_00_u03c6_12_, v_K0_13_, v_b_14_, v_r_15_);
lean_dec(v_b_14_);
return v_res_16_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PL(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Decomp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Interp(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Inputs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_PL(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Decomp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Layered_Interp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
