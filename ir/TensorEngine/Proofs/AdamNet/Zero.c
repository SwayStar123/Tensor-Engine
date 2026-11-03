// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Zero
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Align public import TensorEngine.Proofs.AdamNet.Consistent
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0(lean_object* v_b_1_, lean_object* v_x_2_){
_start:
{
lean_inc(v_b_1_);
return v_b_1_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0___boxed(lean_object* v_b_3_, lean_object* v_x_4_){
_start:
{
lean_object* v_res_5_; 
v_res_5_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0(v_b_3_, v_x_4_);
lean_dec(v_x_4_);
lean_dec(v_b_3_);
return v_res_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1(lean_object* v___x_6_, lean_object* v_m_7_){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = lean_nat_mod(v___x_8_, v___x_6_);
v___x_10_ = lean_apply_1(v_m_7_, v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1___boxed(lean_object* v___x_11_, lean_object* v_m_12_){
_start:
{
lean_object* v_res_13_; 
v_res_13_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__1(v___x_11_, v_m_12_);
lean_dec(v___x_11_);
return v_res_13_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_16_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_17_ = lean_alloc_ctor(2, 1, 0);
lean_ctor_set(v___x_17_, 0, v___x_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg(lean_object* v_b_18_){
_start:
{
lean_object* v___f_19_; lean_object* v___x_20_; lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; 
v___f_19_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_19_, 0, v_b_18_);
v___x_20_ = lean_unsigned_to_nat(1u);
v___f_21_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__0));
v___x_22_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1, &lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg___closed__1);
v___x_23_ = lean_alloc_ctor(4, 4, 0);
lean_ctor_set(v___x_23_, 0, v___x_20_);
lean_ctor_set(v___x_23_, 1, v___f_21_);
lean_ctor_set(v___x_23_, 2, v___f_19_);
lean_ctor_set(v___x_23_, 3, v___x_22_);
return v___x_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp(lean_object* v_Tag_24_, lean_object* v_Vec_25_, lean_object* v_b_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_momExp___redArg(v_b_26_);
return v___x_27_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Align(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Consistent(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Zero(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Align(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Consistent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
