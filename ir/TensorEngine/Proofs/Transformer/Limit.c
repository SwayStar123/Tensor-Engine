// Lean compiler output
// Module: TensorEngine.Proofs.Transformer.Limit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Limit public import TensorEngine.Proofs.AdamNet.Meas public import TensorEngine.Proofs.Transformer.ExecEq public import TensorEngine.Proofs.Transformer.Law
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_l_3_; lean_object* v_h_4_; lean_object* v___x_5_; 
v_l_3_ = lean_ctor_get(v_x_1_, 0);
v_h_4_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_4_);
lean_inc(v_l_3_);
v___x_5_ = lean_alloc_ctor(3, 3, 0);
lean_ctor_set(v___x_5_, 0, v_l_3_);
lean_ctor_set(v___x_5_, 1, v_h_4_);
lean_ctor_set(v___x_5_, 2, v_x_2_);
return v___x_5_;
}
case 1:
{
lean_object* v_l_6_; lean_object* v_h_7_; lean_object* v___x_8_; 
v_l_6_ = lean_ctor_get(v_x_1_, 0);
v_h_7_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_7_);
lean_inc(v_l_6_);
v___x_8_ = lean_alloc_ctor(4, 3, 0);
lean_ctor_set(v___x_8_, 0, v_l_6_);
lean_ctor_set(v___x_8_, 1, v_h_7_);
lean_ctor_set(v___x_8_, 2, v_x_2_);
return v___x_8_;
}
case 2:
{
lean_object* v_l_9_; lean_object* v_h_10_; lean_object* v___x_11_; 
v_l_9_ = lean_ctor_get(v_x_1_, 0);
v_h_10_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_10_);
lean_inc(v_l_9_);
v___x_11_ = lean_alloc_ctor(5, 3, 0);
lean_ctor_set(v___x_11_, 0, v_l_9_);
lean_ctor_set(v___x_11_, 1, v_h_10_);
lean_ctor_set(v___x_11_, 2, v_x_2_);
return v___x_11_;
}
case 3:
{
lean_object* v_l_12_; lean_object* v_h_13_; lean_object* v___x_14_; 
v_l_12_ = lean_ctor_get(v_x_1_, 0);
v_h_13_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_13_);
lean_inc(v_l_12_);
v___x_14_ = lean_alloc_ctor(8, 3, 0);
lean_ctor_set(v___x_14_, 0, v_l_12_);
lean_ctor_set(v___x_14_, 1, v_h_13_);
lean_ctor_set(v___x_14_, 2, v_x_2_);
return v___x_14_;
}
case 4:
{
lean_object* v_l_15_; lean_object* v___x_16_; 
v_l_15_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_15_);
v___x_16_ = lean_alloc_ctor(12, 2, 0);
lean_ctor_set(v___x_16_, 0, v_l_15_);
lean_ctor_set(v___x_16_, 1, v_x_2_);
return v___x_16_;
}
default: 
{
lean_object* v_l_17_; lean_object* v___x_18_; 
v_l_17_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_17_);
v___x_18_ = lean_alloc_ctor(13, 2, 0);
lean_ctor_set(v___x_18_, 0, v_l_17_);
lean_ctor_set(v___x_18_, 1, v_x_2_);
return v___x_18_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg___boxed(lean_object* v_x_19_, lean_object* v_x_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg(v_x_19_, v_x_20_);
lean_dec_ref(v_x_19_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag(lean_object* v_c_22_, lean_object* v_x_23_, lean_object* v_x_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___redArg(v_x_23_, v_x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_useTag___boxed(lean_object* v_c_26_, lean_object* v_x_27_, lean_object* v_x_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Programs_Transformer_useTag(v_c_26_, v_x_27_, v_x_28_);
lean_dec_ref(v_x_27_);
lean_dec_ref(v_c_26_);
return v_res_29_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Meas(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_ExecEq(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Law(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Limit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Meas(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_ExecEq(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_Law(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
