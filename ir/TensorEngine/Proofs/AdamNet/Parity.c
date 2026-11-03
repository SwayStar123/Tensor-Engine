// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Parity
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Limit public import TensorEngine.Proofs.AttentionLimit.Init public import TensorEngine.Proofs.Programs.Adam.Traj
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamNet_flipSign(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_flipSign___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_, lean_object* v_h__3_4_, lean_object* v_h__4_5_){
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_rowVal_match__1_splitter(lean_object* v_Tag_17_, lean_object* v_Mat_18_, lean_object* v_Vec_19_, lean_object* v_motive_20_, lean_object* v_x_21_, lean_object* v_h__1_22_, lean_object* v_h__2_23_, lean_object* v_h__3_24_, lean_object* v_h__4_25_){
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
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AdamNet_flipSign(uint8_t v_b_37_){
_start:
{
if (v_b_37_ == 0)
{
uint8_t v___x_38_; 
v___x_38_ = 2;
return v___x_38_;
}
else
{
uint8_t v___x_39_; 
v___x_39_ = 1;
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_flipSign___boxed(lean_object* v_b_40_){
_start:
{
uint8_t v_b_boxed_41_; uint8_t v_res_42_; lean_object* v_r_43_; 
v_b_boxed_41_ = lean_unbox(v_b_40_);
v_res_42_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_flipSign(v_b_boxed_41_);
v_r_43_ = lean_box(v_res_42_);
return v_r_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
if (lean_obj_tag(v_x_44_) == 3)
{
lean_object* v_e_47_; lean_object* v_e_x27_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_46_);
v_e_47_ = lean_ctor_get(v_x_44_, 0);
lean_inc_ref(v_e_47_);
v_e_x27_48_ = lean_ctor_get(v_x_44_, 1);
lean_inc_ref(v_e_x27_48_);
lean_dec_ref_known(v_x_44_, 2);
v___x_49_ = lean_apply_2(v_h__1_45_, v_e_47_, v_e_x27_48_);
return v___x_49_;
}
else
{
lean_object* v___x_50_; 
lean_dec(v_h__1_45_);
v___x_50_ = lean_apply_2(v_h__2_46_, v_x_44_, lean_box(0));
return v___x_50_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object* v_Tag_51_, lean_object* v_Mat_52_, lean_object* v_Vec_53_, lean_object* v_motive_54_, lean_object* v_x_55_, lean_object* v_h__1_56_, lean_object* v_h__2_57_){
_start:
{
if (lean_obj_tag(v_x_55_) == 3)
{
lean_object* v_e_58_; lean_object* v_e_x27_59_; lean_object* v___x_60_; 
lean_dec(v_h__2_57_);
v_e_58_ = lean_ctor_get(v_x_55_, 0);
lean_inc_ref(v_e_58_);
v_e_x27_59_ = lean_ctor_get(v_x_55_, 1);
lean_inc_ref(v_e_x27_59_);
lean_dec_ref_known(v_x_55_, 2);
v___x_60_ = lean_apply_2(v_h__1_56_, v_e_58_, v_e_x27_59_);
return v___x_60_;
}
else
{
lean_object* v___x_61_; 
lean_dec(v_h__1_56_);
v___x_61_ = lean_apply_2(v_h__2_57_, v_x_55_, lean_box(0));
return v___x_61_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter___redArg(lean_object* v_x_62_, lean_object* v_h__1_63_, lean_object* v_h__2_64_, lean_object* v_h__3_65_, lean_object* v_h__4_66_){
_start:
{
switch(lean_obj_tag(v_x_62_))
{
case 0:
{
lean_object* v_k_67_; lean_object* v_e_68_; lean_object* v___x_69_; 
lean_dec(v_h__4_66_);
lean_dec(v_h__3_65_);
lean_dec(v_h__2_64_);
v_k_67_ = lean_ctor_get(v_x_62_, 0);
lean_inc(v_k_67_);
v_e_68_ = lean_ctor_get(v_x_62_, 1);
lean_inc_ref(v_e_68_);
lean_dec_ref_known(v_x_62_, 2);
v___x_69_ = lean_apply_2(v_h__1_63_, v_k_67_, v_e_68_);
return v___x_69_;
}
case 1:
{
lean_object* v_k_70_; lean_object* v_e_71_; lean_object* v___x_72_; 
lean_dec(v_h__4_66_);
lean_dec(v_h__3_65_);
lean_dec(v_h__1_63_);
v_k_70_ = lean_ctor_get(v_x_62_, 0);
lean_inc(v_k_70_);
v_e_71_ = lean_ctor_get(v_x_62_, 1);
lean_inc_ref(v_e_71_);
lean_dec_ref_known(v_x_62_, 2);
v___x_72_ = lean_apply_2(v_h__2_64_, v_k_70_, v_e_71_);
return v___x_72_;
}
case 2:
{
lean_object* v_e_73_; lean_object* v___x_74_; 
lean_dec(v_h__4_66_);
lean_dec(v_h__2_64_);
lean_dec(v_h__1_63_);
v_e_73_ = lean_ctor_get(v_x_62_, 0);
lean_inc_ref(v_e_73_);
lean_dec_ref_known(v_x_62_, 1);
v___x_74_ = lean_apply_1(v_h__3_65_, v_e_73_);
return v___x_74_;
}
default: 
{
lean_object* v_e_75_; lean_object* v_e_x27_76_; lean_object* v___x_77_; 
lean_dec(v_h__3_65_);
lean_dec(v_h__2_64_);
lean_dec(v_h__1_63_);
v_e_75_ = lean_ctor_get(v_x_62_, 0);
lean_inc_ref(v_e_75_);
v_e_x27_76_ = lean_ctor_get(v_x_62_, 1);
lean_inc_ref(v_e_x27_76_);
lean_dec_ref_known(v_x_62_, 2);
v___x_77_ = lean_apply_2(v_h__4_66_, v_e_75_, v_e_x27_76_);
return v___x_77_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Parity_0__TensorEngine_Programs_AdamNet_Ins_Reads_match__1_splitter(lean_object* v_Tag_78_, lean_object* v_Mat_79_, lean_object* v_Vec_80_, lean_object* v_motive_81_, lean_object* v_x_82_, lean_object* v_h__1_83_, lean_object* v_h__2_84_, lean_object* v_h__3_85_, lean_object* v_h__4_86_){
_start:
{
switch(lean_obj_tag(v_x_82_))
{
case 0:
{
lean_object* v_k_87_; lean_object* v_e_88_; lean_object* v___x_89_; 
lean_dec(v_h__4_86_);
lean_dec(v_h__3_85_);
lean_dec(v_h__2_84_);
v_k_87_ = lean_ctor_get(v_x_82_, 0);
lean_inc(v_k_87_);
v_e_88_ = lean_ctor_get(v_x_82_, 1);
lean_inc_ref(v_e_88_);
lean_dec_ref_known(v_x_82_, 2);
v___x_89_ = lean_apply_2(v_h__1_83_, v_k_87_, v_e_88_);
return v___x_89_;
}
case 1:
{
lean_object* v_k_90_; lean_object* v_e_91_; lean_object* v___x_92_; 
lean_dec(v_h__4_86_);
lean_dec(v_h__3_85_);
lean_dec(v_h__1_83_);
v_k_90_ = lean_ctor_get(v_x_82_, 0);
lean_inc(v_k_90_);
v_e_91_ = lean_ctor_get(v_x_82_, 1);
lean_inc_ref(v_e_91_);
lean_dec_ref_known(v_x_82_, 2);
v___x_92_ = lean_apply_2(v_h__2_84_, v_k_90_, v_e_91_);
return v___x_92_;
}
case 2:
{
lean_object* v_e_93_; lean_object* v___x_94_; 
lean_dec(v_h__4_86_);
lean_dec(v_h__2_84_);
lean_dec(v_h__1_83_);
v_e_93_ = lean_ctor_get(v_x_82_, 0);
lean_inc_ref(v_e_93_);
lean_dec_ref_known(v_x_82_, 1);
v___x_94_ = lean_apply_1(v_h__3_85_, v_e_93_);
return v___x_94_;
}
default: 
{
lean_object* v_e_95_; lean_object* v_e_x27_96_; lean_object* v___x_97_; 
lean_dec(v_h__3_85_);
lean_dec(v_h__2_84_);
lean_dec(v_h__1_83_);
v_e_95_ = lean_ctor_get(v_x_82_, 0);
lean_inc_ref(v_e_95_);
v_e_x27_96_ = lean_ctor_get(v_x_82_, 1);
lean_inc_ref(v_e_x27_96_);
lean_dec_ref_known(v_x_82_, 2);
v___x_97_ = lean_apply_2(v_h__4_86_, v_e_95_, v_e_x27_96_);
return v___x_97_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Traj(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Parity(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Traj(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
