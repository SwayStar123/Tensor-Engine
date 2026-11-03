// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Lindeberg.EntrySwap
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Apriori.Update public import TensorEngine.Proofs.Programs.Univ.Lindeberg.EntryTaylor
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
lean_object* lp_mathlib_abs___at___00EReal_abs_spec__0(lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cubic(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cubic(lean_object* v_M_1_, lean_object* v_n_2_, lean_object* v_00_u03ba_3_, lean_object* v_S_4_, lean_object* v_00_u03b8_5_, lean_object* v_W_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___f_14_; 
lean_inc(v_W_6_);
lean_inc_ref(v_00_u03ba_3_);
v___x_7_ = lean_apply_1(v_W_6_, v_00_u03ba_3_);
v___x_8_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_7_);
v___x_9_ = lean_unsigned_to_nat(3u);
v___x_10_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_9_, v___x_8_);
v___x_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Univ_scaleAt), 6, 5);
lean_closure_set(v___x_11_, 0, v_M_1_);
lean_closure_set(v___x_11_, 1, v_n_2_);
lean_closure_set(v___x_11_, 2, v_00_u03ba_3_);
lean_closure_set(v___x_11_, 3, v_00_u03b8_5_);
lean_closure_set(v___x_11_, 4, v_W_6_);
v___x_12_ = lean_apply_1(v_S_4_, v___x_11_);
v___x_13_ = lp_mathlib_abs___at___00EReal_abs_spec__0(v___x_12_);
v___f_14_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_14_, 0, v___x_10_);
lean_closure_set(v___f_14_, 1, v___x_13_);
return v___f_14_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Update(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Lindeberg_EntryTaylor(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Lindeberg_EntrySwap(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Update(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Lindeberg_EntryTaylor(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
