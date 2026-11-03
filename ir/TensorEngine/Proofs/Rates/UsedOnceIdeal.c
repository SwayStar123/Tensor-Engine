// Lean compiler output
// Module: TensorEngine.Proofs.Rates.UsedOnceIdeal
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.K4 public import TensorEngine.Proofs.Rates.Gaussian public import TensorEngine.Proofs.Rates.UsedOnceDefs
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
lean_object* lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___redArg___boxed(lean_object* v_x_1_, lean_object* v_a_2_, lean_object* v_a_3_, lean_object* v_a_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_Rates_xiRow___redArg(v_x_1_, v_a_2_, v_a_3_, v_a_4_);
lean_dec(v_x_1_);
return v_res_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___redArg(lean_object* v_x_6_, lean_object* v_a_7_, lean_object* v_a_8_, lean_object* v_a_9_){
_start:
{
lean_object* v_zero_10_; uint8_t v_isZero_11_; lean_object* v_fst_12_; lean_object* v_snd_13_; lean_object* v___x_15_; uint8_t v_isShared_16_; uint8_t v_isSharedCheck_24_; 
v_zero_10_ = lean_unsigned_to_nat(0u);
v_isZero_11_ = lean_nat_dec_eq(v_x_6_, v_zero_10_);
v_fst_12_ = lean_ctor_get(v_a_7_, 0);
v_snd_13_ = lean_ctor_get(v_a_7_, 1);
v_isSharedCheck_24_ = !lean_is_exclusive(v_a_7_);
if (v_isSharedCheck_24_ == 0)
{
v___x_15_ = v_a_7_;
v_isShared_16_ = v_isSharedCheck_24_;
goto v_resetjp_14_;
}
else
{
lean_inc(v_snd_13_);
lean_inc(v_fst_12_);
lean_dec(v_a_7_);
v___x_15_ = lean_box(0);
v_isShared_16_ = v_isSharedCheck_24_;
goto v_resetjp_14_;
}
v_resetjp_14_:
{
lean_object* v_one_17_; lean_object* v_n_18_; lean_object* v___x_19_; lean_object* v___x_21_; 
v_one_17_ = lean_unsigned_to_nat(1u);
v_n_18_ = lean_nat_sub(v_x_6_, v_one_17_);
lean_inc(v_n_18_);
v___x_19_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rates_xiRow___redArg___boxed), 4, 2);
lean_closure_set(v___x_19_, 0, v_n_18_);
lean_closure_set(v___x_19_, 1, v_fst_12_);
if (v_isShared_16_ == 0)
{
lean_ctor_set(v___x_15_, 0, v___x_19_);
v___x_21_ = v___x_15_;
goto v_reusejp_20_;
}
else
{
lean_object* v_reuseFailAlloc_23_; 
v_reuseFailAlloc_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_23_, 0, v___x_19_);
lean_ctor_set(v_reuseFailAlloc_23_, 1, v_snd_13_);
v___x_21_ = v_reuseFailAlloc_23_;
goto v_reusejp_20_;
}
v_reusejp_20_:
{
lean_object* v___x_22_; 
v___x_22_ = lp_TensorEngine_TensorEngine_Programs_snocCol___redArg(v_n_18_, v___x_21_, v_a_8_, v_a_9_);
lean_dec(v_n_18_);
return v___x_22_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow(lean_object* v_n_25_, lean_object* v_x_26_, lean_object* v_a_27_, lean_object* v_a_28_, lean_object* v_a_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lp_TensorEngine_TensorEngine_Rates_xiRow___redArg(v_x_26_, v_a_27_, v_a_28_, v_a_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rates_xiRow___boxed(lean_object* v_n_31_, lean_object* v_x_32_, lean_object* v_a_33_, lean_object* v_a_34_, lean_object* v_a_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Rates_xiRow(v_n_31_, v_x_32_, v_a_33_, v_a_34_, v_a_35_);
lean_dec(v_x_32_);
lean_dec(v_n_31_);
return v_res_36_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_K4(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceIdeal(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_K4(builtin);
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
