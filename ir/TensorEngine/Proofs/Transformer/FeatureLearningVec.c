// Lean compiler output
// Module: TensorEngine.Proofs.Transformer.FeatureLearningVec
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.VecPos public import TensorEngine.Proofs.Transformer.InitBwd public import TensorEngine.Proofs.Transformer.ScaleLr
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_, lean_object* v_h__4_5_, lean_object* v_h__5_6_, lean_object* v_h__6_7_, lean_object* v_h__7_8_, lean_object* v_h__8_9_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 16:
{
lean_object* v_p_10_; lean_object* v___x_11_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_p_10_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_p_10_);
lean_dec_ref_known(v_x_1_, 1);
v___x_11_ = lean_apply_1(v_h__1_2_, v_p_10_);
return v___x_11_;
}
case 18:
{
lean_object* v_l_12_; lean_object* v_p_13_; lean_object* v___x_14_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_l_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_12_);
v_p_13_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_13_);
lean_dec_ref_known(v_x_1_, 2);
v___x_14_ = lean_apply_2(v_h__2_3_, v_l_12_, v_p_13_);
return v___x_14_;
}
case 20:
{
lean_object* v_l_15_; lean_object* v_p_16_; lean_object* v___x_17_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_15_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_15_);
v_p_16_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_16_);
lean_dec_ref_known(v_x_1_, 2);
v___x_17_ = lean_apply_2(v_h__3_4_, v_l_15_, v_p_16_);
return v___x_17_;
}
case 23:
{
lean_object* v_l_18_; lean_object* v_p_19_; lean_object* v___x_20_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_18_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_18_);
v_p_19_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_p_19_);
lean_dec_ref_known(v_x_1_, 2);
v___x_20_ = lean_apply_2(v_h__4_5_, v_l_18_, v_p_19_);
return v___x_20_;
}
case 26:
{
lean_object* v_l_21_; lean_object* v_h_22_; lean_object* v_p_23_; lean_object* v___x_24_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_21_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_21_);
v_h_22_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_22_);
v_p_23_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_23_);
lean_dec_ref_known(v_x_1_, 3);
v___x_24_ = lean_apply_3(v_h__5_6_, v_l_21_, v_h_22_, v_p_23_);
return v___x_24_;
}
case 27:
{
lean_object* v_l_25_; lean_object* v_h_26_; lean_object* v_p_27_; lean_object* v___x_28_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__7_8_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_25_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_25_);
v_h_26_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_26_);
v_p_27_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_27_);
lean_dec_ref_known(v_x_1_, 3);
v___x_28_ = lean_apply_3(v_h__6_7_, v_l_25_, v_h_26_, v_p_27_);
return v___x_28_;
}
case 28:
{
lean_object* v_l_29_; lean_object* v_h_30_; lean_object* v_p_31_; lean_object* v___x_32_; 
lean_dec(v_h__8_9_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_l_29_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_l_29_);
v_h_30_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_h_30_);
v_p_31_ = lean_ctor_get(v_x_1_, 2);
lean_inc(v_p_31_);
lean_dec_ref_known(v_x_1_, 3);
v___x_32_ = lean_apply_3(v_h__7_8_, v_l_29_, v_h_30_, v_p_31_);
return v___x_32_;
}
default: 
{
lean_object* v___x_33_; 
lean_dec(v_h__7_8_);
lean_dec(v_h__6_7_);
lean_dec(v_h__5_6_);
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v___x_33_ = lean_apply_8(v_h__8_9_, v_x_1_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_33_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter(lean_object* v_L_34_, lean_object* v_H_35_, lean_object* v_S_36_, lean_object* v_O_37_, lean_object* v_motive_38_, lean_object* v_x_39_, lean_object* v_h__1_40_, lean_object* v_h__2_41_, lean_object* v_h__3_42_, lean_object* v_h__4_43_, lean_object* v_h__5_44_, lean_object* v_h__6_45_, lean_object* v_h__7_46_, lean_object* v_h__8_47_){
_start:
{
switch(lean_obj_tag(v_x_39_))
{
case 16:
{
lean_object* v_p_48_; lean_object* v___x_49_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
v_p_48_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_p_48_);
lean_dec_ref_known(v_x_39_, 1);
v___x_49_ = lean_apply_1(v_h__1_40_, v_p_48_);
return v___x_49_;
}
case 18:
{
lean_object* v_l_50_; lean_object* v_p_51_; lean_object* v___x_52_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__1_40_);
v_l_50_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_50_);
v_p_51_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_51_);
lean_dec_ref_known(v_x_39_, 2);
v___x_52_ = lean_apply_2(v_h__2_41_, v_l_50_, v_p_51_);
return v___x_52_;
}
case 20:
{
lean_object* v_l_53_; lean_object* v_p_54_; lean_object* v___x_55_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v_l_53_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_53_);
v_p_54_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_54_);
lean_dec_ref_known(v_x_39_, 2);
v___x_55_ = lean_apply_2(v_h__3_42_, v_l_53_, v_p_54_);
return v___x_55_;
}
case 23:
{
lean_object* v_l_56_; lean_object* v_p_57_; lean_object* v___x_58_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v_l_56_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_56_);
v_p_57_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_p_57_);
lean_dec_ref_known(v_x_39_, 2);
v___x_58_ = lean_apply_2(v_h__4_43_, v_l_56_, v_p_57_);
return v___x_58_;
}
case 26:
{
lean_object* v_l_59_; lean_object* v_h_60_; lean_object* v_p_61_; lean_object* v___x_62_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v_l_59_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_59_);
v_h_60_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_h_60_);
v_p_61_ = lean_ctor_get(v_x_39_, 2);
lean_inc(v_p_61_);
lean_dec_ref_known(v_x_39_, 3);
v___x_62_ = lean_apply_3(v_h__5_44_, v_l_59_, v_h_60_, v_p_61_);
return v___x_62_;
}
case 27:
{
lean_object* v_l_63_; lean_object* v_h_64_; lean_object* v_p_65_; lean_object* v___x_66_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__7_46_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v_l_63_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_63_);
v_h_64_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_h_64_);
v_p_65_ = lean_ctor_get(v_x_39_, 2);
lean_inc(v_p_65_);
lean_dec_ref_known(v_x_39_, 3);
v___x_66_ = lean_apply_3(v_h__6_45_, v_l_63_, v_h_64_, v_p_65_);
return v___x_66_;
}
case 28:
{
lean_object* v_l_67_; lean_object* v_h_68_; lean_object* v_p_69_; lean_object* v___x_70_; 
lean_dec(v_h__8_47_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v_l_67_ = lean_ctor_get(v_x_39_, 0);
lean_inc(v_l_67_);
v_h_68_ = lean_ctor_get(v_x_39_, 1);
lean_inc(v_h_68_);
v_p_69_ = lean_ctor_get(v_x_39_, 2);
lean_inc(v_p_69_);
lean_dec_ref_known(v_x_39_, 3);
v___x_70_ = lean_apply_3(v_h__7_46_, v_l_67_, v_h_68_, v_p_69_);
return v___x_70_;
}
default: 
{
lean_object* v___x_71_; 
lean_dec(v_h__7_46_);
lean_dec(v_h__6_45_);
lean_dec(v_h__5_44_);
lean_dec(v_h__4_43_);
lean_dec(v_h__3_42_);
lean_dec(v_h__2_41_);
lean_dec(v_h__1_40_);
v___x_71_ = lean_apply_8(v_h__8_47_, v_x_39_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_71_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter___boxed(lean_object* v_L_72_, lean_object* v_H_73_, lean_object* v_S_74_, lean_object* v_O_75_, lean_object* v_motive_76_, lean_object* v_x_77_, lean_object* v_h__1_78_, lean_object* v_h__2_79_, lean_object* v_h__3_80_, lean_object* v_h__4_81_, lean_object* v_h__5_82_, lean_object* v_h__6_83_, lean_object* v_h__7_84_, lean_object* v_h__8_85_){
_start:
{
lean_object* v_res_86_; 
v_res_86_ = lp_TensorEngine___private_TensorEngine_Proofs_Transformer_FeatureLearningVec_0__TensorEngine_Programs_Transformer_Tag_Back_match__1_splitter(v_L_72_, v_H_73_, v_S_74_, v_O_75_, v_motive_76_, v_x_77_, v_h__1_78_, v_h__2_79_, v_h__3_80_, v_h__4_81_, v_h__5_82_, v_h__6_83_, v_h__7_84_, v_h__8_85_);
lean_dec(v_O_75_);
lean_dec(v_S_74_);
lean_dec(v_H_73_);
lean_dec(v_L_72_);
return v_res_86_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_VecPos(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_InitBwd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_ScaleLr(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_FeatureLearningVec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_VecPos(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_InitBwd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_ScaleLr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
