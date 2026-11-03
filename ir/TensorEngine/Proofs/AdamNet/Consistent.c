// Lean compiler output
// Module: TensorEngine.Proofs.AdamNet.Consistent
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamNet.Ideal public import TensorEngine.Proofs.Programs.Adam.OuterClose public import TensorEngine.Proofs.Programs.Adam.OuterRec public import TensorEngine.Proofs.Programs.Adam.ThetaCongr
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
extern lean_object* lp_mathlib_Nat_instLattice;
lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Finset_sup___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Consistent_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Consistent_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ofFam___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ofFam(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg(lean_object* v_m_1_, lean_object* v_x_2_, lean_object* v_c_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_c_3_, v_m_1_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; 
lean_dec(v_c_3_);
lean_dec(v_x_2_);
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_5_;
}
else
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_x_2_, v_c_3_);
return v___x_6_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg___boxed(lean_object* v_m_7_, lean_object* v_x_8_, lean_object* v_c_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg(v_m_7_, v_x_8_, v_c_9_);
lean_dec(v_m_7_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad(lean_object* v_m_11_, lean_object* v_m_x27_12_, lean_object* v_x_13_, lean_object* v_c_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___redArg(v_m_11_, v_x_13_, v_c_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___boxed(lean_object* v_m_16_, lean_object* v_m_x27_17_, lean_object* v_x_18_, lean_object* v_c_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_pad(v_m_16_, v_m_x27_17_, v_x_18_, v_c_19_);
lean_dec(v_m_x27_17_);
lean_dec(v_m_16_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Consistent_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter___redArg(lean_object* v_x_21_, lean_object* v_h__1_22_, lean_object* v_h__2_23_, lean_object* v_h__3_24_, lean_object* v_h__4_25_){
_start:
{
switch(lean_obj_tag(v_x_21_))
{
case 0:
{
lean_object* v_k_26_; lean_object* v_e_27_; lean_object* v___x_28_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
v_k_26_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_26_);
v_e_27_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_27_);
lean_dec_ref_known(v_x_21_, 2);
v___x_28_ = lean_apply_2(v_h__1_22_, v_k_26_, v_e_27_);
return v___x_28_;
}
case 1:
{
lean_object* v_k_29_; lean_object* v_e_30_; lean_object* v___x_31_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__3_24_);
lean_dec(v_h__1_22_);
v_k_29_ = lean_ctor_get(v_x_21_, 0);
lean_inc(v_k_29_);
v_e_30_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_30_);
lean_dec_ref_known(v_x_21_, 2);
v___x_31_ = lean_apply_2(v_h__2_23_, v_k_29_, v_e_30_);
return v___x_31_;
}
case 2:
{
lean_object* v_e_32_; lean_object* v___x_33_; 
lean_dec(v_h__3_24_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_e_32_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_32_);
lean_dec_ref_known(v_x_21_, 1);
v___x_33_ = lean_apply_1(v_h__4_25_, v_e_32_);
return v___x_33_;
}
default: 
{
lean_object* v_e_34_; lean_object* v_e_x27_35_; lean_object* v___x_36_; 
lean_dec(v_h__4_25_);
lean_dec(v_h__2_23_);
lean_dec(v_h__1_22_);
v_e_34_ = lean_ctor_get(v_x_21_, 0);
lean_inc_ref(v_e_34_);
v_e_x27_35_ = lean_ctor_get(v_x_21_, 1);
lean_inc_ref(v_e_x27_35_);
lean_dec_ref_known(v_x_21_, 2);
v___x_36_ = lean_apply_2(v_h__3_24_, v_e_34_, v_e_x27_35_);
return v___x_36_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AdamNet_Consistent_0__TensorEngine_Programs_AdamNet_Net_evIdeal_match__1_splitter(lean_object* v_Tag_37_, lean_object* v_Mat_38_, lean_object* v_Vec_39_, lean_object* v_motive_40_, lean_object* v_x_41_, lean_object* v_h__1_42_, lean_object* v_h__2_43_, lean_object* v_h__3_44_, lean_object* v_h__4_45_){
_start:
{
switch(lean_obj_tag(v_x_41_))
{
case 0:
{
lean_object* v_k_46_; lean_object* v_e_47_; lean_object* v___x_48_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
v_k_46_ = lean_ctor_get(v_x_41_, 0);
lean_inc(v_k_46_);
v_e_47_ = lean_ctor_get(v_x_41_, 1);
lean_inc_ref(v_e_47_);
lean_dec_ref_known(v_x_41_, 2);
v___x_48_ = lean_apply_2(v_h__1_42_, v_k_46_, v_e_47_);
return v___x_48_;
}
case 1:
{
lean_object* v_k_49_; lean_object* v_e_50_; lean_object* v___x_51_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__3_44_);
lean_dec(v_h__1_42_);
v_k_49_ = lean_ctor_get(v_x_41_, 0);
lean_inc(v_k_49_);
v_e_50_ = lean_ctor_get(v_x_41_, 1);
lean_inc_ref(v_e_50_);
lean_dec_ref_known(v_x_41_, 2);
v___x_51_ = lean_apply_2(v_h__2_43_, v_k_49_, v_e_50_);
return v___x_51_;
}
case 2:
{
lean_object* v_e_52_; lean_object* v___x_53_; 
lean_dec(v_h__3_44_);
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v_e_52_ = lean_ctor_get(v_x_41_, 0);
lean_inc_ref(v_e_52_);
lean_dec_ref_known(v_x_41_, 1);
v___x_53_ = lean_apply_1(v_h__4_45_, v_e_52_);
return v___x_53_;
}
default: 
{
lean_object* v_e_54_; lean_object* v_e_x27_55_; lean_object* v___x_56_; 
lean_dec(v_h__4_45_);
lean_dec(v_h__2_43_);
lean_dec(v_h__1_42_);
v_e_54_ = lean_ctor_get(v_x_41_, 0);
lean_inc_ref(v_e_54_);
v_e_x27_55_ = lean_ctor_get(v_x_41_, 1);
lean_inc_ref(v_e_x27_55_);
lean_dec_ref_known(v_x_41_, 2);
v___x_56_ = lean_apply_2(v_h__3_44_, v_e_54_, v_e_x27_55_);
return v___x_56_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm___redArg(lean_object* v_inst_57_, lean_object* v_net_58_, lean_object* v_inst_59_){
_start:
{
lean_object* v___x_60_; lean_object* v_toSemilatticeSup_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_60_ = lp_mathlib_Nat_instLattice;
v_toSemilatticeSup_61_ = lean_ctor_get(v___x_60_, 0);
v___x_62_ = lean_unsigned_to_nat(0u);
v___x_63_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_oP___boxed), 6, 5);
lean_closure_set(v___x_63_, 0, lean_box(0));
lean_closure_set(v___x_63_, 1, lean_box(0));
lean_closure_set(v___x_63_, 2, lean_box(0));
lean_closure_set(v___x_63_, 3, v_inst_57_);
lean_closure_set(v___x_63_, 4, v_net_58_);
lean_inc_ref(v_toSemilatticeSup_61_);
v___x_64_ = lp_mathlib_Finset_sup___redArg(v_toSemilatticeSup_61_, v___x_62_, v_inst_59_, v___x_63_);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm(lean_object* v_Tag_65_, lean_object* v_Mat_66_, lean_object* v_Vec_67_, lean_object* v_inst_68_, lean_object* v_net_69_, lean_object* v_inst_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm___redArg(v_inst_68_, v_net_69_, v_inst_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ofFam___redArg(lean_object* v_inst_72_, lean_object* v_net_73_, lean_object* v_inst_74_, lean_object* v_G_75_, lean_object* v_a_76_, lean_object* v_x_77_, lean_object* v_t_78_, lean_object* v_x_79_){
_start:
{
lean_object* v_mgrad_80_; lean_object* v___x_81_; lean_object* v_P_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v_mgrad_80_ = lean_ctor_get(v_net_73_, 2);
lean_inc_ref(v_mgrad_80_);
v___x_81_ = lean_apply_1(v_mgrad_80_, v_x_77_);
v_P_82_ = lean_ctor_get(v___x_81_, 0);
lean_inc(v_P_82_);
lean_dec_ref(v___x_81_);
v___x_83_ = lean_nat_mul(v_t_78_, v_P_82_);
lean_dec(v_P_82_);
v___x_84_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_Pm___redArg(v_inst_72_, v_net_73_, v_inst_74_);
v___x_85_ = lean_nat_mul(v_t_78_, v___x_84_);
lean_dec(v___x_84_);
v___x_86_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AdamNet_pad___boxed), 4, 3);
lean_closure_set(v___x_86_, 0, v___x_83_);
lean_closure_set(v___x_86_, 1, v___x_85_);
lean_closure_set(v___x_86_, 2, v_x_79_);
v___x_87_ = lean_apply_3(v_G_75_, v_a_76_, v_t_78_, v___x_86_);
return v___x_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ofFam(lean_object* v_Tag_88_, lean_object* v_Mat_89_, lean_object* v_Vec_90_, lean_object* v_inst_91_, lean_object* v_net_92_, lean_object* v_inst_93_, lean_object* v_G_94_, lean_object* v_a_95_, lean_object* v_x_96_, lean_object* v_t_97_, lean_object* v_x_98_){
_start:
{
lean_object* v___x_99_; 
v___x_99_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_ofFam___redArg(v_inst_91_, v_net_92_, v_inst_93_, v_G_94_, v_a_95_, v_x_96_, v_t_97_, v_x_98_);
return v___x_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim___redArg(lean_object* v_y_100_, lean_object* v_c_101_){
_start:
{
lean_object* v___x_102_; 
v___x_102_ = lean_apply_1(v_y_100_, v_c_101_);
return v___x_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim(lean_object* v_Tag_103_, lean_object* v_Mat_104_, lean_object* v_Vec_105_, lean_object* v_inst_106_, lean_object* v_net_107_, lean_object* v_inst_108_, lean_object* v_k_109_, lean_object* v_t_110_, lean_object* v_y_111_, lean_object* v_c_112_){
_start:
{
lean_object* v___x_113_; 
v___x_113_ = lean_apply_1(v_y_111_, v_c_112_);
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim___boxed(lean_object* v_Tag_114_, lean_object* v_Mat_115_, lean_object* v_Vec_116_, lean_object* v_inst_117_, lean_object* v_net_118_, lean_object* v_inst_119_, lean_object* v_k_120_, lean_object* v_t_121_, lean_object* v_y_122_, lean_object* v_c_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Programs_AdamNet_Net_trim(v_Tag_114_, v_Mat_115_, v_Vec_116_, v_inst_117_, v_net_118_, v_inst_119_, v_k_120_, v_t_121_, v_y_122_, v_c_123_);
lean_dec(v_t_121_);
lean_dec(v_k_120_);
lean_dec(v_inst_119_);
lean_dec_ref(v_net_118_);
lean_dec(v_inst_117_);
return v_res_124_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Ideal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterClose(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Consistent(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamNet_Ideal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterClose(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_OuterRec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_ThetaCongr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
