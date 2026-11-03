// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Init
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.AttentionLimit.Exec3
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArrE(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipE(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___redArg(lean_object* v_F_1_, lean_object* v_Ws_2_, lean_object* v_c_3_){
_start:
{
lean_object* v_fst_4_; lean_object* v___x_5_; uint8_t v___x_6_; 
v_fst_4_ = lean_ctor_get(v_c_3_, 0);
lean_inc(v_fst_4_);
v___x_5_ = lean_apply_1(v_F_1_, v_fst_4_);
v___x_6_ = lean_unbox(v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
v___x_7_ = lean_apply_1(v_Ws_2_, v_c_3_);
return v___x_7_;
}
else
{
lean_object* v___x_8_; lean_object* v___f_9_; 
v___x_8_ = lean_apply_1(v_Ws_2_, v_c_3_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_9_, 0, v___x_8_);
return v___f_9_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr(lean_object* v_M_10_, lean_object* v_n_11_, lean_object* v_F_12_, lean_object* v_Ws_13_, lean_object* v_c_14_){
_start:
{
lean_object* v___x_15_; 
v___x_15_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___redArg(v_F_12_, v_Ws_13_, v_c_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___boxed(lean_object* v_M_16_, lean_object* v_n_17_, lean_object* v_F_18_, lean_object* v_Ws_19_, lean_object* v_c_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr(v_M_16_, v_n_17_, v_F_18_, v_Ws_19_, v_c_20_);
lean_dec(v_n_17_);
lean_dec(v_M_16_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArrE(lean_object* v_M_22_, lean_object* v_n_23_, lean_object* v_F_24_){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_25_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___boxed), 5, 3);
lean_closure_set(v___x_25_, 0, v_M_22_);
lean_closure_set(v___x_25_, 1, v_n_23_);
lean_closure_set(v___x_25_, 2, v_F_24_);
lean_inc_ref(v___x_25_);
v___x_26_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_26_, 0, v___x_25_);
lean_ctor_set(v___x_26_, 1, v___x_25_);
return v___x_26_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0(lean_object* v_w_27_, lean_object* v_m_28_){
_start:
{
uint8_t v___x_29_; 
v___x_29_ = lean_nat_dec_eq(v_m_28_, v_w_27_);
return v___x_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0___boxed(lean_object* v_w_30_, lean_object* v_m_31_){
_start:
{
uint8_t v_res_32_; lean_object* v_r_33_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0(v_w_30_, v_m_31_);
lean_dec(v_m_31_);
lean_dec(v_w_30_);
v_r_33_ = lean_box(v_res_32_);
return v_r_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg(lean_object* v_w_34_, lean_object* v_Ws_35_, lean_object* v_a_36_){
_start:
{
lean_object* v___f_37_; lean_object* v___x_38_; 
v___f_37_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_37_, 0, v_w_34_);
v___x_38_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___redArg(v___f_37_, v_Ws_35_, v_a_36_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(lean_object* v_M_39_, lean_object* v_n_40_, lean_object* v_w_41_, lean_object* v_Ws_42_, lean_object* v_a_43_){
_start:
{
lean_object* v___f_44_; lean_object* v___x_45_; 
v___f_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_44_, 0, v_w_41_);
v___x_45_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArr___redArg(v___f_44_, v_Ws_42_, v_a_43_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___boxed(lean_object* v_M_46_, lean_object* v_n_47_, lean_object* v_w_48_, lean_object* v_Ws_49_, lean_object* v_a_50_){
_start:
{
lean_object* v_res_51_; 
v_res_51_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW(v_M_46_, v_n_47_, v_w_48_, v_Ws_49_, v_a_50_);
lean_dec(v_n_47_);
lean_dec(v_M_46_);
return v_res_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_flipE(lean_object* v_M_52_, lean_object* v_n_53_, lean_object* v_w_54_){
_start:
{
lean_object* v___f_55_; lean_object* v___x_56_; 
v___f_55_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_AttnNet_flipW___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_55_, 0, v_w_54_);
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_flipArrE(v_M_52_, v_n_53_, v___f_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(lean_object* v_T_57_){
_start:
{
lean_object* v___x_58_; 
v___x_58_ = lean_unsigned_to_nat(0u);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_t0___boxed(lean_object* v_T_59_){
_start:
{
lean_object* v_res_60_; 
v_res_60_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_t0(v_T_59_);
lean_dec(v_T_59_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(lean_object* v_S_61_, lean_object* v_d_62_, lean_object* v_T_63_){
_start:
{
lean_object* v___x_64_; 
v___x_64_ = lean_unsigned_to_nat(0u);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ___boxed(lean_object* v_S_65_, lean_object* v_d_66_, lean_object* v_T_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Programs_AttnNet_wQ(v_S_65_, v_d_66_, v_T_67_);
lean_dec(v_T_67_);
lean_dec(v_d_66_);
lean_dec(v_S_65_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___redArg(lean_object* v_x_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_, lean_object* v_h__3_72_, lean_object* v_h__4_73_, lean_object* v_h__5_74_, lean_object* v_h__6_75_){
_start:
{
switch(lean_obj_tag(v_x_69_))
{
case 3:
{
lean_object* v_p_76_; lean_object* v___x_77_; 
lean_dec(v_h__6_75_);
lean_dec(v_h__5_74_);
lean_dec(v_h__4_73_);
lean_dec(v_h__3_72_);
lean_dec(v_h__2_71_);
v_p_76_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_p_76_);
lean_dec_ref_known(v_x_69_, 1);
v___x_77_ = lean_apply_1(v_h__1_70_, v_p_76_);
return v___x_77_;
}
case 4:
{
lean_object* v_p_78_; lean_object* v___x_79_; 
lean_dec(v_h__6_75_);
lean_dec(v_h__5_74_);
lean_dec(v_h__4_73_);
lean_dec(v_h__3_72_);
lean_dec(v_h__1_70_);
v_p_78_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_p_78_);
lean_dec_ref_known(v_x_69_, 1);
v___x_79_ = lean_apply_1(v_h__2_71_, v_p_78_);
return v___x_79_;
}
case 5:
{
lean_object* v_p_80_; lean_object* v___x_81_; 
lean_dec(v_h__6_75_);
lean_dec(v_h__5_74_);
lean_dec(v_h__4_73_);
lean_dec(v_h__2_71_);
lean_dec(v_h__1_70_);
v_p_80_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_p_80_);
lean_dec_ref_known(v_x_69_, 1);
v___x_81_ = lean_apply_1(v_h__3_72_, v_p_80_);
return v___x_81_;
}
case 8:
{
lean_object* v_t_82_; lean_object* v_p_83_; lean_object* v___x_84_; 
lean_dec(v_h__6_75_);
lean_dec(v_h__5_74_);
lean_dec(v_h__3_72_);
lean_dec(v_h__2_71_);
lean_dec(v_h__1_70_);
v_t_82_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_t_82_);
v_p_83_ = lean_ctor_get(v_x_69_, 1);
lean_inc(v_p_83_);
lean_dec_ref_known(v_x_69_, 2);
v___x_84_ = lean_apply_2(v_h__4_73_, v_t_82_, v_p_83_);
return v___x_84_;
}
case 11:
{
lean_object* v_t_85_; lean_object* v_p_86_; lean_object* v___x_87_; 
lean_dec(v_h__6_75_);
lean_dec(v_h__4_73_);
lean_dec(v_h__3_72_);
lean_dec(v_h__2_71_);
lean_dec(v_h__1_70_);
v_t_85_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_t_85_);
v_p_86_ = lean_ctor_get(v_x_69_, 1);
lean_inc(v_p_86_);
lean_dec_ref_known(v_x_69_, 2);
v___x_87_ = lean_apply_2(v_h__5_74_, v_t_85_, v_p_86_);
return v___x_87_;
}
default: 
{
lean_object* v___x_88_; 
lean_dec(v_h__5_74_);
lean_dec(v_h__4_73_);
lean_dec(v_h__3_72_);
lean_dec(v_h__2_71_);
lean_dec(v_h__1_70_);
v___x_88_ = lean_apply_6(v_h__6_75_, v_x_69_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_88_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(lean_object* v_S_89_, lean_object* v_d_90_, lean_object* v_T_91_, lean_object* v_motive_92_, lean_object* v_x_93_, lean_object* v_h__1_94_, lean_object* v_h__2_95_, lean_object* v_h__3_96_, lean_object* v_h__4_97_, lean_object* v_h__5_98_, lean_object* v_h__6_99_){
_start:
{
switch(lean_obj_tag(v_x_93_))
{
case 3:
{
lean_object* v_p_100_; lean_object* v___x_101_; 
lean_dec(v_h__6_99_);
lean_dec(v_h__5_98_);
lean_dec(v_h__4_97_);
lean_dec(v_h__3_96_);
lean_dec(v_h__2_95_);
v_p_100_ = lean_ctor_get(v_x_93_, 0);
lean_inc(v_p_100_);
lean_dec_ref_known(v_x_93_, 1);
v___x_101_ = lean_apply_1(v_h__1_94_, v_p_100_);
return v___x_101_;
}
case 4:
{
lean_object* v_p_102_; lean_object* v___x_103_; 
lean_dec(v_h__6_99_);
lean_dec(v_h__5_98_);
lean_dec(v_h__4_97_);
lean_dec(v_h__3_96_);
lean_dec(v_h__1_94_);
v_p_102_ = lean_ctor_get(v_x_93_, 0);
lean_inc(v_p_102_);
lean_dec_ref_known(v_x_93_, 1);
v___x_103_ = lean_apply_1(v_h__2_95_, v_p_102_);
return v___x_103_;
}
case 5:
{
lean_object* v_p_104_; lean_object* v___x_105_; 
lean_dec(v_h__6_99_);
lean_dec(v_h__5_98_);
lean_dec(v_h__4_97_);
lean_dec(v_h__2_95_);
lean_dec(v_h__1_94_);
v_p_104_ = lean_ctor_get(v_x_93_, 0);
lean_inc(v_p_104_);
lean_dec_ref_known(v_x_93_, 1);
v___x_105_ = lean_apply_1(v_h__3_96_, v_p_104_);
return v___x_105_;
}
case 8:
{
lean_object* v_t_106_; lean_object* v_p_107_; lean_object* v___x_108_; 
lean_dec(v_h__6_99_);
lean_dec(v_h__5_98_);
lean_dec(v_h__3_96_);
lean_dec(v_h__2_95_);
lean_dec(v_h__1_94_);
v_t_106_ = lean_ctor_get(v_x_93_, 0);
lean_inc(v_t_106_);
v_p_107_ = lean_ctor_get(v_x_93_, 1);
lean_inc(v_p_107_);
lean_dec_ref_known(v_x_93_, 2);
v___x_108_ = lean_apply_2(v_h__4_97_, v_t_106_, v_p_107_);
return v___x_108_;
}
case 11:
{
lean_object* v_t_109_; lean_object* v_p_110_; lean_object* v___x_111_; 
lean_dec(v_h__6_99_);
lean_dec(v_h__4_97_);
lean_dec(v_h__3_96_);
lean_dec(v_h__2_95_);
lean_dec(v_h__1_94_);
v_t_109_ = lean_ctor_get(v_x_93_, 0);
lean_inc(v_t_109_);
v_p_110_ = lean_ctor_get(v_x_93_, 1);
lean_inc(v_p_110_);
lean_dec_ref_known(v_x_93_, 2);
v___x_111_ = lean_apply_2(v_h__5_98_, v_t_109_, v_p_110_);
return v___x_111_;
}
default: 
{
lean_object* v___x_112_; 
lean_dec(v_h__5_98_);
lean_dec(v_h__4_97_);
lean_dec(v_h__3_96_);
lean_dec(v_h__2_95_);
lean_dec(v_h__1_94_);
v___x_112_ = lean_apply_6(v_h__6_99_, v_x_93_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_112_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter___boxed(lean_object* v_S_113_, lean_object* v_d_114_, lean_object* v_T_115_, lean_object* v_motive_116_, lean_object* v_x_117_, lean_object* v_h__1_118_, lean_object* v_h__2_119_, lean_object* v_h__3_120_, lean_object* v_h__4_121_, lean_object* v_h__5_122_, lean_object* v_h__6_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Init_0__TensorEngine_Programs_AttnNet_attnUse_match__1_splitter(v_S_113_, v_d_114_, v_T_115_, v_motive_116_, v_x_117_, v_h__1_118_, v_h__2_119_, v_h__3_120_, v_h__4_121_, v_h__5_122_, v_h__6_123_);
lean_dec(v_T_115_);
lean_dec(v_d_114_);
lean_dec(v_S_113_);
return v_res_124_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Exec3(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Init(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Exec3(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
