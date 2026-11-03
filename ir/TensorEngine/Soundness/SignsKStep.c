// Lean compiler output
// Module: TensorEngine.Soundness.SignsKStep
// Imports: public import Init public meta import Init public import TensorEngine.Soundness.SignsK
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
lean_object* lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0(void){
_start:
{
lean_object* v___x_1_; lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_1_ = lean_unsigned_to_nat(7u);
v___x_2_ = lean_unsigned_to_nat(6u);
v___x_3_ = lean_nat_mod(v___x_2_, v___x_1_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_unsigned_to_nat(3u);
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = lean_nat_mod(v___x_5_, v___x_4_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg(lean_object* v_S_7_, lean_object* v_u_8_, lean_object* v_00_u03b8_9_, lean_object* v_w_10_){
_start:
{
lean_object* v_c_11_; lean_object* v___x_12_; uint8_t v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___f_21_; lean_object* v___f_22_; 
v_c_11_ = lean_ctor_get(v_S_7_, 3);
lean_inc(v_c_11_);
lean_dec_ref(v_S_7_);
v___x_12_ = lp_TensorEngine_TensorEngine_Soundness_hidL___redArg(v_u_8_);
v___x_13_ = 0;
v___x_14_ = lean_box(v___x_13_);
v___x_15_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_15_, 0, v___x_12_);
lean_ctor_set(v___x_15_, 1, v___x_14_);
v___x_16_ = lean_apply_1(v_c_11_, v___x_15_);
v___x_17_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0, &lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0_once, _init_lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__0);
v___x_18_ = lean_apply_1(v_00_u03b8_9_, v___x_17_);
v___x_19_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1, &lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___closed__1);
v___x_20_ = lean_apply_1(v_w_10_, v___x_19_);
v___f_21_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_21_, 0, v___x_18_);
lean_closure_set(v___f_21_, 1, v___x_20_);
v___f_22_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_22_, 0, v___x_16_);
lean_closure_set(v___f_22_, 1, v___f_21_);
return v___f_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg___boxed(lean_object* v_S_23_, lean_object* v_u_24_, lean_object* v_00_u03b8_25_, lean_object* v_w_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg(v_S_23_, v_u_24_, v_00_u03b8_25_, v_w_26_);
lean_dec(v_u_24_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp(lean_object* v_k_28_, lean_object* v_d_29_, lean_object* v_S_30_, lean_object* v_u_31_, lean_object* v_00_u03b8_32_, lean_object* v_w_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___redArg(v_S_30_, v_u_31_, v_00_u03b8_32_, v_w_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp___boxed(lean_object* v_k_35_, lean_object* v_d_36_, lean_object* v_S_37_, lean_object* v_u_38_, lean_object* v_00_u03b8_39_, lean_object* v_w_40_){
_start:
{
lean_object* v_res_41_; 
v_res_41_ = lp_TensorEngine___private_TensorEngine_Soundness_SignsKStep_0__TensorEngine_Soundness_zUp(v_k_35_, v_d_36_, v_S_37_, v_u_38_, v_00_u03b8_39_, v_w_40_);
lean_dec(v_u_38_);
lean_dec(v_d_36_);
lean_dec(v_k_35_);
return v_res_41_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_SignsK(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_SignsKStep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Soundness_SignsK(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
