// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Support
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Zero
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_, lean_object* v_h__4_5_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v_k_6_; lean_object* v_e_7_; lean_object* v___x_8_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_k_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_6_);
v_e_7_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_7_);
lean_dec_ref_known(v_x_1_, 2);
v___x_8_ = lean_apply_2(v_h__3_4_, v_k_6_, v_e_7_);
return v___x_8_;
}
case 1:
{
lean_object* v_k_9_; lean_object* v_e_10_; lean_object* v___x_11_; 
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
lean_dec(v_h__1_2_);
v_k_9_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_k_9_);
v_e_10_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_10_);
lean_dec_ref_known(v_x_1_, 2);
v___x_11_ = lean_apply_2(v_h__4_5_, v_k_9_, v_e_10_);
return v___x_11_;
}
case 2:
{
lean_object* v_e_12_; lean_object* v___x_13_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__2_3_);
v_e_12_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_e_12_);
lean_dec_ref_known(v_x_1_, 1);
v___x_13_ = lean_apply_1(v_h__1_2_, v_e_12_);
return v___x_13_;
}
default: 
{
lean_object* v_e_14_; lean_object* v_e_x27_15_; lean_object* v___x_16_; 
lean_dec(v_h__4_5_);
lean_dec(v_h__3_4_);
lean_dec(v_h__1_2_);
v_e_14_ = lean_ctor_get(v_x_1_, 0);
lean_inc_ref(v_e_14_);
v_e_x27_15_ = lean_ctor_get(v_x_1_, 1);
lean_inc_ref(v_e_x27_15_);
lean_dec_ref_known(v_x_1_, 2);
v___x_16_ = lean_apply_2(v_h__2_3_, v_e_14_, v_e_x27_15_);
return v___x_16_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object* v_Tag_17_, lean_object* v_Mat_18_, lean_object* v_Vec_19_, lean_object* v_motive_20_, lean_object* v_x_21_, lean_object* v_h__1_22_, lean_object* v_h__2_23_, lean_object* v_h__3_24_, lean_object* v_h__4_25_){
_start:
{
switch(lean_obj_tag(v_x_21_))
{
case 0:
{
lean_object* v_k_26_; lean_object* v_e_27_; lean_object* v___x_28_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_k_26_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_26_);
v_e_27_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_27_);
lean_dec_ref_known(v_x_21_, 2);
v___x_28_ = lean_apply_2(v_h__3_24_, v_k_26_, v_e_27_);
return v___x_28_;
}
case 1:
{
lean_object* v_k_29_; lean_object* v_e_30_; lean_object* v___x_31_; 
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_k_29_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_29_);
v_e_30_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_30_);
lean_dec_ref_known(v_x_21_, 2);
v___x_31_ = lean_apply_2(v_h__4_25_, v_k_29_, v_e_30_);
return v___x_31_;
}
case 2:
{
lean_object* v_e_32_; lean_object* v___x_33_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
v_e_32_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_32_);
lean_dec_ref_known(v_x_21_, 1);
v___x_33_ = lean_apply_1(v_h__1_22_, v_e_32_);
return v___x_33_;
}
default: 
{
lean_object* v_e_34_; lean_object* v_e_x27_35_; lean_object* v___x_36_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__1_22_);
v_e_34_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_34_);
v_e_x27_35_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_x27_35_);
lean_dec_ref_known(v_x_21_, 2);
v___x_36_ = lean_apply_2(v_h__2_23_, v_e_34_, v_e_x27_35_);
return v___x_36_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_, lean_object* v_h__3_40_){
_start:
{
switch(lean_obj_tag(v_x_37_))
{
case 0:
{
lean_object* v_k_41_; lean_object* v_e_42_; lean_object* v___x_43_; 
lean_dec(v_h__3_40_);
lean_dec(v_h__2_39_);
v_k_41_ = lean_ctor_get(v_x_37_, 0);
lean_inc(v_k_41_);
v_e_42_ = lean_ctor_get(v_x_37_, 1);
lean_inc_ref(v_e_42_);
lean_dec_ref_known(v_x_37_, 2);
v___x_43_ = lean_apply_2(v_h__1_38_, v_k_41_, v_e_42_);
return v___x_43_;
}
case 1:
{
lean_object* v_k_44_; lean_object* v_e_45_; lean_object* v___x_46_; 
lean_dec(v_h__3_40_);
lean_dec(v_h__1_38_);
v_k_44_ = lean_ctor_get(v_x_37_, 0);
lean_inc(v_k_44_);
v_e_45_ = lean_ctor_get(v_x_37_, 1);
lean_inc_ref(v_e_45_);
lean_dec_ref_known(v_x_37_, 2);
v___x_46_ = lean_apply_2(v_h__2_39_, v_k_44_, v_e_45_);
return v___x_46_;
}
default: 
{
lean_object* v___x_47_; 
lean_dec(v_h__2_39_);
lean_dec(v_h__1_38_);
v___x_47_ = lean_apply_3(v_h__3_40_, v_x_37_, lean_box(0), lean_box(0));
return v___x_47_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object* v_Tag_48_, lean_object* v_Mat_49_, lean_object* v_Vec_50_, lean_object* v_motive_51_, lean_object* v_x_52_, lean_object* v_h__1_53_, lean_object* v_h__2_54_, lean_object* v_h__3_55_){
_start:
{
switch(lean_obj_tag(v_x_52_))
{
case 0:
{
lean_object* v_k_56_; lean_object* v_e_57_; lean_object* v___x_58_; 
lean_dec(v_h__3_55_);
lean_dec(v_h__2_54_);
v_k_56_ = lean_ctor_get(v_x_52_, 0);
lean_inc(v_k_56_);
v_e_57_ = lean_ctor_get(v_x_52_, 1);
lean_inc_ref(v_e_57_);
lean_dec_ref_known(v_x_52_, 2);
v___x_58_ = lean_apply_2(v_h__1_53_, v_k_56_, v_e_57_);
return v___x_58_;
}
case 1:
{
lean_object* v_k_59_; lean_object* v_e_60_; lean_object* v___x_61_; 
lean_dec(v_h__3_55_);
lean_dec(v_h__1_53_);
v_k_59_ = lean_ctor_get(v_x_52_, 0);
lean_inc(v_k_59_);
v_e_60_ = lean_ctor_get(v_x_52_, 1);
lean_inc_ref(v_e_60_);
lean_dec_ref_known(v_x_52_, 2);
v___x_61_ = lean_apply_2(v_h__2_54_, v_k_59_, v_e_60_);
return v___x_61_;
}
default: 
{
lean_object* v___x_62_; 
lean_dec(v_h__2_54_);
lean_dec(v_h__1_53_);
v___x_62_ = lean_apply_3(v_h__3_55_, v_x_52_, lean_box(0), lean_box(0));
return v___x_62_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object* v_x_63_, lean_object* v_h__1_64_, lean_object* v_h__2_65_){
_start:
{
if (lean_obj_tag(v_x_63_) == 3)
{
lean_object* v_e_66_; lean_object* v_e_x27_67_; lean_object* v___x_68_; 
lean_dec(v_h__2_65_);
v_e_66_ = lean_ctor_get(v_x_63_, 0);
lean_inc_ref(v_e_66_);
v_e_x27_67_ = lean_ctor_get(v_x_63_, 1);
lean_inc_ref(v_e_x27_67_);
lean_dec_ref_known(v_x_63_, 2);
v___x_68_ = lean_apply_2(v_h__1_64_, v_e_66_, v_e_x27_67_);
return v___x_68_;
}
else
{
lean_object* v___x_69_; 
lean_dec(v_h__1_64_);
v___x_69_ = lean_apply_2(v_h__2_65_, v_x_63_, lean_box(0));
return v___x_69_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object* v_Tag_70_, lean_object* v_Mat_71_, lean_object* v_Vec_72_, lean_object* v_motive_73_, lean_object* v_x_74_, lean_object* v_h__1_75_, lean_object* v_h__2_76_){
_start:
{
if (lean_obj_tag(v_x_74_) == 3)
{
lean_object* v_e_77_; lean_object* v_e_x27_78_; lean_object* v___x_79_; 
lean_dec(v_h__2_76_);
v_e_77_ = lean_ctor_get(v_x_74_, 0);
lean_inc_ref(v_e_77_);
v_e_x27_78_ = lean_ctor_get(v_x_74_, 1);
lean_inc_ref(v_e_x27_78_);
lean_dec_ref_known(v_x_74_, 2);
v___x_79_ = lean_apply_2(v_h__1_75_, v_e_77_, v_e_x27_78_);
return v___x_79_;
}
else
{
lean_object* v___x_80_; 
lean_dec(v_h__1_75_);
v___x_80_ = lean_apply_2(v_h__2_76_, v_x_74_, lean_box(0));
return v___x_80_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object* v_x_81_, lean_object* v_h__1_82_, lean_object* v_h__2_83_){
_start:
{
if (lean_obj_tag(v_x_81_) == 0)
{
lean_object* v___x_84_; lean_object* v___x_85_; 
lean_dec(v_h__1_82_);
v___x_84_ = lean_box(0);
v___x_85_ = lean_apply_1(v_h__2_83_, v___x_84_);
return v___x_85_;
}
else
{
lean_object* v_val_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_83_);
v_val_86_ = lean_ctor_get(v_x_81_, 0);
lean_inc(v_val_86_);
lean_dec_ref_known(v_x_81_, 1);
v___x_87_ = lean_apply_1(v_h__1_82_, v_val_86_);
return v___x_87_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Support_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object* v_motive_88_, lean_object* v_x_89_, lean_object* v_h__1_90_, lean_object* v_h__2_91_){
_start:
{
if (lean_obj_tag(v_x_89_) == 0)
{
lean_object* v___x_92_; lean_object* v___x_93_; 
lean_dec(v_h__1_90_);
v___x_92_ = lean_box(0);
v___x_93_ = lean_apply_1(v_h__2_91_, v___x_92_);
return v___x_93_;
}
else
{
lean_object* v_val_94_; lean_object* v___x_95_; 
lean_dec(v_h__2_91_);
v_val_94_ = lean_ctor_get(v_x_89_, 0);
lean_inc(v_val_94_);
lean_dec_ref_known(v_x_89_, 1);
v___x_95_ = lean_apply_1(v_h__1_90_, v_val_94_);
return v___x_95_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Zero(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Support(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Zero(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
