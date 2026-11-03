// Lean compiler output
// Module: TensorEngine.Proofs.Transformer.Law
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Exec public import TensorEngine.Proofs.NetLaw.Transport public import TensorEngine.Proofs.Transformer.Spec public import TensorEngine.Proofs.Transformer.Statement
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v_val_5_; lean_object* v_fst_6_; lean_object* v_snd_7_; lean_object* v___x_8_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_val_5_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_5_);
lean_dec_ref_known(v_x_1_, 1);
v_fst_6_ = lean_ctor_get(v_val_5_, 0);
lean_inc(v_fst_6_);
v_snd_7_ = lean_ctor_get(v_val_5_, 1);
lean_inc(v_snd_7_);
lean_dec(v_val_5_);
v___x_8_ = lean_apply_2(v_h__1_2_, v_fst_6_, v_snd_7_);
return v___x_8_;
}
else
{
lean_object* v_val_9_; 
lean_dec(v_h__1_2_);
v_val_9_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_9_);
lean_dec_ref_known(v_x_1_, 1);
if (lean_obj_tag(v_val_9_) == 0)
{
lean_object* v_val_10_; lean_object* v_snd_11_; lean_object* v_fst_12_; lean_object* v_fst_13_; lean_object* v_snd_14_; lean_object* v___x_15_; 
lean_dec(v_h__3_4_);
v_val_10_ = lean_ctor_get(v_val_9_, 0);
lean_inc(v_val_10_);
lean_dec_ref_known(v_val_9_, 1);
v_snd_11_ = lean_ctor_get(v_val_10_, 1);
lean_inc(v_snd_11_);
v_fst_12_ = lean_ctor_get(v_val_10_, 0);
lean_inc(v_fst_12_);
lean_dec(v_val_10_);
v_fst_13_ = lean_ctor_get(v_snd_11_, 0);
lean_inc(v_fst_13_);
v_snd_14_ = lean_ctor_get(v_snd_11_, 1);
lean_inc(v_snd_14_);
lean_dec(v_snd_11_);
v___x_15_ = lean_apply_3(v_h__2_3_, v_fst_12_, v_fst_13_, v_snd_14_);
return v___x_15_;
}
else
{
lean_object* v_val_16_; lean_object* v_fst_17_; lean_object* v_snd_18_; lean_object* v___x_19_; 
lean_dec(v_h__2_3_);
v_val_16_ = lean_ctor_get(v_val_9_, 0);
lean_inc(v_val_16_);
lean_dec_ref_known(v_val_9_, 1);
v_fst_17_ = lean_ctor_get(v_val_16_, 0);
lean_inc(v_fst_17_);
v_snd_18_ = lean_ctor_get(v_val_16_, 1);
lean_inc(v_snd_18_);
lean_dec(v_val_16_);
v___x_19_ = lean_apply_2(v_h__3_4_, v_fst_17_, v_snd_18_);
return v___x_19_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter(lean_object* v_c_20_, lean_object* v_n_21_, lean_object* v_motive_22_, lean_object* v_x_23_, lean_object* v_h__1_24_, lean_object* v_h__2_25_, lean_object* v_h__3_26_){
_start:
{
if (lean_obj_tag(v_x_23_) == 0)
{
lean_object* v_val_27_; lean_object* v_fst_28_; lean_object* v_snd_29_; lean_object* v___x_30_; 
lean_dec(v_h__3_26_);
lean_dec(v_h__2_25_);
v_val_27_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_val_27_);
lean_dec_ref_known(v_x_23_, 1);
v_fst_28_ = lean_ctor_get(v_val_27_, 0);
lean_inc(v_fst_28_);
v_snd_29_ = lean_ctor_get(v_val_27_, 1);
lean_inc(v_snd_29_);
lean_dec(v_val_27_);
v___x_30_ = lean_apply_2(v_h__1_24_, v_fst_28_, v_snd_29_);
return v___x_30_;
}
else
{
lean_object* v_val_31_; 
lean_dec(v_h__1_24_);
v_val_31_ = lean_ctor_get(v_x_23_, 0);
lean_inc(v_val_31_);
lean_dec_ref_known(v_x_23_, 1);
if (lean_obj_tag(v_val_31_) == 0)
{
lean_object* v_val_32_; lean_object* v_snd_33_; lean_object* v_fst_34_; lean_object* v_fst_35_; lean_object* v_snd_36_; lean_object* v___x_37_; 
lean_dec(v_h__3_26_);
v_val_32_ = lean_ctor_get(v_val_31_, 0);
lean_inc(v_val_32_);
lean_dec_ref_known(v_val_31_, 1);
v_snd_33_ = lean_ctor_get(v_val_32_, 1);
lean_inc(v_snd_33_);
v_fst_34_ = lean_ctor_get(v_val_32_, 0);
lean_inc(v_fst_34_);
lean_dec(v_val_32_);
v_fst_35_ = lean_ctor_get(v_snd_33_, 0);
lean_inc(v_fst_35_);
v_snd_36_ = lean_ctor_get(v_snd_33_, 1);
lean_inc(v_snd_36_);
lean_dec(v_snd_33_);
v___x_37_ = lean_apply_3(v_h__2_25_, v_fst_34_, v_fst_35_, v_snd_36_);
return v___x_37_;
}
else
{
lean_object* v_val_38_; lean_object* v_fst_39_; lean_object* v_snd_40_; lean_object* v___x_41_; 
lean_dec(v_h__2_25_);
v_val_38_ = lean_ctor_get(v_val_31_, 0);
lean_inc(v_val_38_);
lean_dec_ref_known(v_val_31_, 1);
v_fst_39_ = lean_ctor_get(v_val_38_, 0);
lean_inc(v_fst_39_);
v_snd_40_ = lean_ctor_get(v_val_38_, 1);
lean_inc(v_snd_40_);
lean_dec(v_val_38_);
v___x_41_ = lean_apply_2(v_h__3_26_, v_fst_39_, v_snd_40_);
return v___x_41_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter___boxed(lean_object* v_c_42_, lean_object* v_n_43_, lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_, lean_object* v_h__3_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine___private_TensorEngine_Proofs_Transformer_Law_0__TensorEngine_Programs_Transformer_readOff_match__1_splitter(v_c_42_, v_n_43_, v_motive_44_, v_x_45_, v_h__1_46_, v_h__2_47_, v_h__3_48_);
lean_dec(v_n_43_);
lean_dec_ref(v_c_42_);
return v_res_49_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Transport(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Spec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Statement(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Law(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NetLaw_Transport(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_Spec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_Statement(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
