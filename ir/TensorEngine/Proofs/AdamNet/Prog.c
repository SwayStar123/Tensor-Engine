// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Prog
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Exec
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_evExec_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_evExec_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__1_2_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__2_3_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_val_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v___x_7_ = lean_apply_1(v_h__1_2_, v_val_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_initR_match__1_splitter(lean_object* v_motive_8_, lean_object* v_x_9_, lean_object* v_h__1_10_, lean_object* v_h__2_11_){
_start:
{
if (lean_obj_tag(v_x_9_) == 0)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_h__1_10_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__2_11_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_val_14_; lean_object* v___x_15_; 
lean_dec(v_h__2_11_);
v_val_14_ = lean_ctor_get(v_x_9_, 0);
lean_inc(v_val_14_);
lean_dec_ref_known(v_x_9_, 1);
v___x_15_ = lean_apply_1(v_h__1_10_, v_val_14_);
return v___x_15_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter___redArg(lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_, lean_object* v_h__3_19_){
_start:
{
switch(lean_obj_tag(v_x_16_))
{
case 0:
{
lean_object* v_k_20_; lean_object* v_e_21_; lean_object* v___x_22_; 
lean_dec(v_h__3_19_);
lean_dec(v_h__2_18_);
v_k_20_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_k_20_);
v_e_21_ = lean_ctor_get(v_x_16_, 1);
lean_inc_ref(v_e_21_);
lean_dec_ref_known(v_x_16_, 2);
v___x_22_ = lean_apply_2(v_h__1_17_, v_k_20_, v_e_21_);
return v___x_22_;
}
case 1:
{
lean_object* v_k_23_; lean_object* v_e_24_; lean_object* v___x_25_; 
lean_dec(v_h__3_19_);
lean_dec(v_h__1_17_);
v_k_23_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_k_23_);
v_e_24_ = lean_ctor_get(v_x_16_, 1);
lean_inc_ref(v_e_24_);
lean_dec_ref_known(v_x_16_, 2);
v___x_25_ = lean_apply_2(v_h__2_18_, v_k_23_, v_e_24_);
return v___x_25_;
}
default: 
{
lean_object* v___x_26_; 
lean_dec(v_h__2_18_);
lean_dec(v_h__1_17_);
v___x_26_ = lean_apply_3(v_h__3_19_, v_x_16_, lean_box(0), lean_box(0));
return v___x_26_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_fbR_match__1_splitter(lean_object* v_Tag_27_, lean_object* v_Mat_28_, lean_object* v_Vec_29_, lean_object* v_motive_30_, lean_object* v_x_31_, lean_object* v_h__1_32_, lean_object* v_h__2_33_, lean_object* v_h__3_34_){
_start:
{
switch(lean_obj_tag(v_x_31_))
{
case 0:
{
lean_object* v_k_35_; lean_object* v_e_36_; lean_object* v___x_37_; 
lean_dec(v_h__3_34_);
lean_dec(v_h__2_33_);
v_k_35_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_k_35_);
v_e_36_ = lean_ctor_get(v_x_31_, 1);
lean_inc_ref(v_e_36_);
lean_dec_ref_known(v_x_31_, 2);
v___x_37_ = lean_apply_2(v_h__1_32_, v_k_35_, v_e_36_);
return v___x_37_;
}
case 1:
{
lean_object* v_k_38_; lean_object* v_e_39_; lean_object* v___x_40_; 
lean_dec(v_h__3_34_);
lean_dec(v_h__1_32_);
v_k_38_ = lean_ctor_get(v_x_31_, 0);
lean_inc(v_k_38_);
v_e_39_ = lean_ctor_get(v_x_31_, 1);
lean_inc_ref(v_e_39_);
lean_dec_ref_known(v_x_31_, 2);
v___x_40_ = lean_apply_2(v_h__2_33_, v_k_38_, v_e_39_);
return v___x_40_;
}
default: 
{
lean_object* v___x_41_; 
lean_dec(v_h__2_33_);
lean_dec(v_h__1_32_);
v___x_41_ = lean_apply_3(v_h__3_34_, v_x_31_, lean_box(0), lean_box(0));
return v___x_41_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter___redArg(lean_object* v_x_42_, lean_object* v_h__1_43_, lean_object* v_h__2_44_){
_start:
{
if (lean_obj_tag(v_x_42_) == 3)
{
lean_object* v_e_45_; lean_object* v_e_x27_46_; lean_object* v___x_47_; 
lean_dec(v_h__2_44_);
v_e_45_ = lean_ctor_get(v_x_42_, 0);
lean_inc_ref(v_e_45_);
v_e_x27_46_ = lean_ctor_get(v_x_42_, 1);
lean_inc_ref(v_e_x27_46_);
lean_dec_ref_known(v_x_42_, 2);
v___x_47_ = lean_apply_2(v_h__1_43_, v_e_45_, v_e_x27_46_);
return v___x_47_;
}
else
{
lean_object* v___x_48_; 
lean_dec(v_h__1_43_);
v___x_48_ = lean_apply_2(v_h__2_44_, v_x_42_, lean_box(0));
return v___x_48_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_momR_match__1_splitter(lean_object* v_Tag_49_, lean_object* v_Mat_50_, lean_object* v_Vec_51_, lean_object* v_motive_52_, lean_object* v_x_53_, lean_object* v_h__1_54_, lean_object* v_h__2_55_){
_start:
{
if (lean_obj_tag(v_x_53_) == 3)
{
lean_object* v_e_56_; lean_object* v_e_x27_57_; lean_object* v___x_58_; 
lean_dec(v_h__2_55_);
v_e_56_ = lean_ctor_get(v_x_53_, 0);
lean_inc_ref(v_e_56_);
v_e_x27_57_ = lean_ctor_get(v_x_53_, 1);
lean_inc_ref(v_e_x27_57_);
lean_dec_ref_known(v_x_53_, 2);
v___x_58_ = lean_apply_2(v_h__1_54_, v_e_56_, v_e_x27_57_);
return v___x_58_;
}
else
{
lean_object* v___x_59_; 
lean_dec(v_h__1_54_);
v___x_59_ = lean_apply_2(v_h__2_55_, v_x_53_, lean_box(0));
return v___x_59_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_evExec_match__1_splitter___redArg(lean_object* v_x_60_, lean_object* v_h__1_61_, lean_object* v_h__2_62_, lean_object* v_h__3_63_, lean_object* v_h__4_64_){
_start:
{
switch(lean_obj_tag(v_x_60_))
{
case 0:
{
lean_object* v_k_65_; lean_object* v_e_66_; lean_object* v___x_67_; 
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
v_k_65_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_k_65_);
v_e_66_ = lean_ctor_get(v_x_60_, 1);
lean_inc_ref(v_e_66_);
lean_dec_ref_known(v_x_60_, 2);
v___x_67_ = lean_apply_2(v_h__1_61_, v_k_65_, v_e_66_);
return v___x_67_;
}
case 1:
{
lean_object* v_k_68_; lean_object* v_e_69_; lean_object* v___x_70_; 
lean_dec(v_h__4_64_);
lean_dec(v_h__3_63_);
lean_dec(v_h__1_61_);
v_k_68_ = lean_ctor_get(v_x_60_, 0);
lean_inc(v_k_68_);
v_e_69_ = lean_ctor_get(v_x_60_, 1);
lean_inc_ref(v_e_69_);
lean_dec_ref_known(v_x_60_, 2);
v___x_70_ = lean_apply_2(v_h__2_62_, v_k_68_, v_e_69_);
return v___x_70_;
}
case 2:
{
lean_object* v_e_71_; lean_object* v___x_72_; 
lean_dec(v_h__3_63_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_e_71_ = lean_ctor_get(v_x_60_, 0);
lean_inc_ref(v_e_71_);
lean_dec_ref_known(v_x_60_, 1);
v___x_72_ = lean_apply_1(v_h__4_64_, v_e_71_);
return v___x_72_;
}
default: 
{
lean_object* v_e_73_; lean_object* v_e_x27_74_; lean_object* v___x_75_; 
lean_dec(v_h__4_64_);
lean_dec(v_h__2_62_);
lean_dec(v_h__1_61_);
v_e_73_ = lean_ctor_get(v_x_60_, 0);
lean_inc_ref(v_e_73_);
v_e_x27_74_ = lean_ctor_get(v_x_60_, 1);
lean_inc_ref(v_e_x27_74_);
lean_dec_ref_known(v_x_60_, 2);
v___x_75_ = lean_apply_2(v_h__3_63_, v_e_73_, v_e_x27_74_);
return v___x_75_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Prog_0__TensorEngine_Programs_AdamNet_Net_evExec_match__1_splitter(lean_object* v_Tag_76_, lean_object* v_Mat_77_, lean_object* v_Vec_78_, lean_object* v_motive_79_, lean_object* v_x_80_, lean_object* v_h__1_81_, lean_object* v_h__2_82_, lean_object* v_h__3_83_, lean_object* v_h__4_84_){
_start:
{
switch(lean_obj_tag(v_x_80_))
{
case 0:
{
lean_object* v_k_85_; lean_object* v_e_86_; lean_object* v___x_87_; 
lean_dec(v_h__4_84_);
lean_dec(v_h__3_83_);
lean_dec(v_h__2_82_);
v_k_85_ = lean_ctor_get(v_x_80_, 0);
lean_inc(v_k_85_);
v_e_86_ = lean_ctor_get(v_x_80_, 1);
lean_inc_ref(v_e_86_);
lean_dec_ref_known(v_x_80_, 2);
v___x_87_ = lean_apply_2(v_h__1_81_, v_k_85_, v_e_86_);
return v___x_87_;
}
case 1:
{
lean_object* v_k_88_; lean_object* v_e_89_; lean_object* v___x_90_; 
lean_dec(v_h__4_84_);
lean_dec(v_h__3_83_);
lean_dec(v_h__1_81_);
v_k_88_ = lean_ctor_get(v_x_80_, 0);
lean_inc(v_k_88_);
v_e_89_ = lean_ctor_get(v_x_80_, 1);
lean_inc_ref(v_e_89_);
lean_dec_ref_known(v_x_80_, 2);
v___x_90_ = lean_apply_2(v_h__2_82_, v_k_88_, v_e_89_);
return v___x_90_;
}
case 2:
{
lean_object* v_e_91_; lean_object* v___x_92_; 
lean_dec(v_h__3_83_);
lean_dec(v_h__2_82_);
lean_dec(v_h__1_81_);
v_e_91_ = lean_ctor_get(v_x_80_, 0);
lean_inc_ref(v_e_91_);
lean_dec_ref_known(v_x_80_, 1);
v___x_92_ = lean_apply_1(v_h__4_84_, v_e_91_);
return v___x_92_;
}
default: 
{
lean_object* v_e_93_; lean_object* v_e_x27_94_; lean_object* v___x_95_; 
lean_dec(v_h__4_84_);
lean_dec(v_h__2_82_);
lean_dec(v_h__1_81_);
v_e_93_ = lean_ctor_get(v_x_80_, 0);
lean_inc_ref(v_e_93_);
v_e_x27_94_ = lean_ctor_get(v_x_80_, 1);
lean_inc_ref(v_e_x27_94_);
lean_dec_ref_known(v_x_80_, 2);
v___x_95_ = lean_apply_2(v_h__3_83_, v_e_93_, v_e_x27_94_);
return v___x_95_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Exec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Prog(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
