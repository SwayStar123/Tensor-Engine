// Lean compiler output
// Module: TensorEngine.Proofs.AdamSde.Basic
// Imports: public import Init public meta import Init public import Mathlib.Probability.Distributions.Gaussian.Real public import Mathlib.Probability.HasLaw public import Mathlib.Probability.Independence.Integration public import Mathlib.Probability.Moments.IntegrableExpMul public import TensorEngine.Proofs.Limits.Gaussian public import TensorEngine.Proofs.UpdatesBasic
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
extern lean_object* lp_mathlib_Real_commRing;
lean_object* lp_mathlib_CommRing_toNonUnitalCommRing___redArg(lean_object*);
lean_object* lp_mathlib_NonUnitalNonAssocRing_toHasDistribNeg___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_refl(lean_object*);
lean_object* lp_mathlib_MeasurableEquiv_piCongrRight___redArg(lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_1_; 
v___x_1_ = lp_mathlib_Equiv_refl(lean_box(0));
return v___x_1_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lp_mathlib_Real_commRing;
v___x_3_ = lp_mathlib_CommRing_toNonUnitalCommRing___redArg(v___x_2_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1, &lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1_once, _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__1);
v___x_5_ = lp_mathlib_NonUnitalNonAssocRing_toHasDistribNeg___redArg(v___x_4_);
return v___x_5_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_6_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2, &lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2_once, _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__2);
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v___x_6_);
lean_ctor_set(v___x_7_, 1, v___x_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0(lean_object* v_inst_8_, lean_object* v_j_9_){
_start:
{
lean_object* v___x_10_; uint8_t v___x_11_; 
v___x_10_ = lean_apply_1(v_inst_8_, v_j_9_);
v___x_11_ = lean_unbox(v___x_10_);
if (v___x_11_ == 0)
{
lean_object* v___x_12_; 
v___x_12_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__0);
return v___x_12_;
}
else
{
lean_object* v___x_13_; 
v___x_13_ = lean_obj_once(&lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3, &lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3_once, _init_lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0___closed__3);
return v___x_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___redArg(lean_object* v_inst_14_){
_start:
{
lean_object* v___f_15_; lean_object* v___x_16_; 
v___f_15_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_AdamSde_flip___redArg___lam__0), 2, 1);
lean_closure_set(v___f_15_, 0, v_inst_14_);
v___x_16_ = lp_mathlib_MeasurableEquiv_piCongrRight___redArg(v___f_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip(lean_object* v_n_17_, lean_object* v_p_18_, lean_object* v_inst_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_AdamSde_flip___redArg(v_inst_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_flip___boxed(lean_object* v_n_21_, lean_object* v_p_22_, lean_object* v_inst_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_AdamSde_flip(v_n_21_, v_p_22_, v_inst_23_);
lean_dec(v_n_21_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv___redArg(lean_object* v_x_25_, lean_object* v_k_26_){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; 
v___x_27_ = lean_apply_1(v_x_25_, v_k_26_);
v___x_28_ = lean_unsigned_to_nat(2u);
v___x_29_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v___x_28_, v___x_27_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv(lean_object* v_n_30_, lean_object* v_x_31_, lean_object* v_k_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lp_TensorEngine_TensorEngine_AdamSde_sqv___redArg(v_x_31_, v_k_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_AdamSde_sqv___boxed(lean_object* v_n_34_, lean_object* v_x_35_, lean_object* v_k_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_AdamSde_sqv(v_n_34_, v_x_35_, v_k_36_);
lean_dec(v_n_34_);
return v_res_37_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Distributions_Gaussian_Real(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_HasLaw(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Independence_Integration(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_IntegrableExpMul(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UpdatesBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamSde_Basic(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_HasLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Independence_Integration(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_mathlib_Mathlib_Probability_Moments_IntegrableExpMul(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Limits_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_UpdatesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
