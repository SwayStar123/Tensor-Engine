// Lean compiler output
// Module: TensorEngine.Proofs.Transformer.ScaleLr
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Transformer.Limit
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_a_5_; lean_object* v___x_6_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_a_5_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_a_5_);
lean_dec_ref_known(v_x_1_, 1);
v___x_6_ = lean_apply_1(v_h__1_2_, v_a_5_);
return v___x_6_;
}
case 1:
{
lean_object* v_o_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_o_7_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_o_7_);
lean_dec_ref_known(v_x_1_, 1);
v___x_8_ = lean_apply_1(v_h__2_3_, v_o_7_);
return v___x_8_;
}
default: 
{
lean_object* v___x_9_; 
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v___x_9_ = lean_apply_3(v_h__3_4_, v_x_1_, lean_box(0), lean_box(0));
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter(lean_object* v_c_10_, lean_object* v_motive_11_, lean_object* v_x_12_, lean_object* v_h__1_13_, lean_object* v_h__2_14_, lean_object* v_h__3_15_){
_start:
{
switch(lean_obj_tag(v_x_12_))
{
case 0:
{
lean_object* v_a_16_; lean_object* v___x_17_; 
lean_dec(v_h__3_15_);
lean_dec(v_h__2_14_);
v_a_16_ = lean_ctor_get(v_x_12_, 0);
lean_inc(v_a_16_);
lean_dec_ref_known(v_x_12_, 1);
v___x_17_ = lean_apply_1(v_h__1_13_, v_a_16_);
return v___x_17_;
}
case 1:
{
lean_object* v_o_18_; lean_object* v___x_19_; 
lean_dec(v_h__3_15_);
lean_dec(v_h__1_13_);
v_o_18_ = lean_ctor_get(v_x_12_, 0);
lean_inc(v_o_18_);
lean_dec_ref_known(v_x_12_, 1);
v___x_19_ = lean_apply_1(v_h__2_14_, v_o_18_);
return v___x_19_;
}
default: 
{
lean_object* v___x_20_; 
lean_dec(v_h__2_14_);
lean_dec(v_h__1_13_);
v___x_20_ = lean_apply_3(v_h__3_15_, v_x_12_, lean_box(0), lean_box(0));
return v___x_20_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter___boxed(lean_object* v_c_21_, lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_, lean_object* v_h__3_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine___private_TensorEngine_Proofs_Transformer_ScaleLr_0__TensorEngine_Programs_Transformer_tfNet_match__1_splitter(v_c_21_, v_motive_22_, v_x_23_, v_h__1_24_, v_h__2_25_, v_h__3_26_);
lean_dec_ref(v_c_21_);
return v_res_27_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Limit(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_ScaleLr(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
