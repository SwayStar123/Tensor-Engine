// Lean compiler output
// Module: TensorEngine.Proofs.UniformInTime.Law
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.UniformInTime.Tanh public import TensorEngine.Proofs.Programs.General.X.MlpTDefs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* l_Fin_cases___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_instMeasurableSpaceWeights(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_instMeasurableSpaceWeights___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__4(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg(lean_object* v_w_1_){
_start:
{
lean_object* v_U_2_; lean_object* v_W_3_; lean_object* v_v_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v_U_2_ = lean_ctor_get(v_w_1_, 0);
v_W_3_ = lean_ctor_get(v_w_1_, 1);
v_v_4_ = lean_ctor_get(v_w_1_, 2);
lean_inc(v_v_4_);
lean_inc(v_W_3_);
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v_W_3_);
lean_ctor_set(v___x_5_, 1, v_v_4_);
lean_inc(v_U_2_);
v___x_6_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_6_, 0, v_U_2_);
lean_ctor_set(v___x_6_, 1, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg___boxed(lean_object* v_w_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg(v_w_7_);
lean_dec_ref(v_w_7_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays(lean_object* v_n_9_, lean_object* v_w_10_){
_start:
{
lean_object* v___x_11_; 
v___x_11_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___redArg(v_w_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays___boxed(lean_object* v_n_12_, lean_object* v_w_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_weightArrays(v_n_12_, v_w_13_);
lean_dec_ref(v_w_13_);
lean_dec(v_n_12_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_instMeasurableSpaceWeights(lean_object* v_n_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lean_box(0);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_instMeasurableSpaceWeights___boxed(lean_object* v_n_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_instMeasurableSpaceWeights(v_n_17_);
lean_dec(v_n_17_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0(lean_object* v___y_19_){
_start:
{
lean_internal_panic_unreachable();
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0___boxed(lean_object* v___y_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__0(v___y_20_);
lean_dec(v___y_20_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1(lean_object* v___x_22_, lean_object* v___f_23_, lean_object* v___y_24_){
_start:
{
lean_object* v___x_25_; 
v___x_25_ = l_Fin_cases___redArg(v___x_22_, v___f_23_, v___y_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1___boxed(lean_object* v___x_26_, lean_object* v___f_27_, lean_object* v___y_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1(v___x_26_, v___f_27_, v___y_28_);
lean_dec(v___y_28_);
lean_dec(v___x_26_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2(lean_object* v_s_30_, lean_object* v___f_31_, lean_object* v_i_32_, lean_object* v___y_33_){
_start:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___f_37_; lean_object* v___x_38_; 
v___x_34_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_34_, 0, v_i_32_);
v___x_35_ = lean_apply_1(v_s_30_, v___x_34_);
v___x_36_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___f_37_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__1___boxed), 3, 2);
lean_closure_set(v___f_37_, 0, v___x_36_);
lean_closure_set(v___f_37_, 1, v___f_31_);
v___x_38_ = l_Fin_cases___redArg(v___x_35_, v___f_37_, v___y_33_);
lean_dec(v___x_35_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2___boxed(lean_object* v_s_39_, lean_object* v___f_40_, lean_object* v_i_41_, lean_object* v___y_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2(v_s_39_, v___f_40_, v_i_41_, v___y_42_);
lean_dec(v___y_42_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__3(lean_object* v_s_44_, lean_object* v_i_45_, lean_object* v_j_46_){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_47_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_47_, 0, v_i_45_);
lean_ctor_set(v___x_47_, 1, v_j_46_);
v___x_48_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_48_, 0, v___x_47_);
v___x_49_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_49_, 0, v___x_48_);
v___x_50_ = lean_apply_1(v_s_44_, v___x_49_);
return v___x_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__4(lean_object* v_s_51_, lean_object* v_i_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_53_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_53_, 0, v_i_52_);
v___x_54_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_54_, 0, v___x_53_);
v___x_55_ = lean_apply_1(v_s_51_, v___x_54_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg(lean_object* v_s_57_){
_start:
{
lean_object* v___f_58_; lean_object* v___f_59_; lean_object* v___f_60_; lean_object* v___f_61_; lean_object* v___x_62_; 
v___f_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___closed__0));
lean_inc_n(v_s_57_, 2);
v___f_59_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__2___boxed), 4, 2);
lean_closure_set(v___f_59_, 0, v_s_57_);
lean_closure_set(v___f_59_, 1, v___f_58_);
v___f_60_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__3), 3, 1);
lean_closure_set(v___f_60_, 0, v_s_57_);
v___f_61_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg___lam__4), 2, 1);
lean_closure_set(v___f_61_, 0, v_s_57_);
v___x_62_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_62_, 0, v___f_59_);
lean_ctor_set(v___x_62_, 1, v___f_60_);
lean_ctor_set(v___x_62_, 2, v___f_61_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed(lean_object* v_n_63_, lean_object* v_s_64_){
_start:
{
lean_object* v___x_65_; 
v___x_65_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___redArg(v_s_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed___boxed(lean_object* v_n_66_, lean_object* v_s_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_UniformInTime_Tanh_ofSeed(v_n_66_, v_s_67_);
lean_dec(v_n_66_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter___redArg(lean_object* v_s_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_, lean_object* v_h__3_72_){
_start:
{
if (lean_obj_tag(v_s_69_) == 0)
{
lean_object* v_val_73_; lean_object* v___x_74_; 
lean_dec(v_h__3_72_);
lean_dec(v_h__2_71_);
v_val_73_ = lean_ctor_get(v_s_69_, 0);
lean_inc(v_val_73_);
lean_dec_ref_known(v_s_69_, 1);
v___x_74_ = lean_apply_1(v_h__1_70_, v_val_73_);
return v___x_74_;
}
else
{
lean_object* v_val_75_; 
lean_dec(v_h__1_70_);
v_val_75_ = lean_ctor_get(v_s_69_, 0);
lean_inc(v_val_75_);
lean_dec_ref_known(v_s_69_, 1);
if (lean_obj_tag(v_val_75_) == 0)
{
lean_object* v_val_76_; lean_object* v___x_77_; 
lean_dec(v_h__3_72_);
v_val_76_ = lean_ctor_get(v_val_75_, 0);
lean_inc(v_val_76_);
lean_dec_ref_known(v_val_75_, 1);
v___x_77_ = lean_apply_1(v_h__2_71_, v_val_76_);
return v___x_77_;
}
else
{
lean_object* v_val_78_; lean_object* v___x_79_; 
lean_dec(v_h__2_71_);
v_val_78_ = lean_ctor_get(v_val_75_, 0);
lean_inc(v_val_78_);
lean_dec_ref_known(v_val_75_, 1);
v___x_79_ = lean_apply_1(v_h__3_72_, v_val_78_);
return v___x_79_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter(lean_object* v_n_80_, lean_object* v_motive_81_, lean_object* v_s_82_, lean_object* v_h__1_83_, lean_object* v_h__2_84_, lean_object* v_h__3_85_){
_start:
{
if (lean_obj_tag(v_s_82_) == 0)
{
lean_object* v_val_86_; lean_object* v___x_87_; 
lean_dec(v_h__3_85_);
lean_dec(v_h__2_84_);
v_val_86_ = lean_ctor_get(v_s_82_, 0);
lean_inc(v_val_86_);
lean_dec_ref_known(v_s_82_, 1);
v___x_87_ = lean_apply_1(v_h__1_83_, v_val_86_);
return v___x_87_;
}
else
{
lean_object* v_val_88_; 
lean_dec(v_h__1_83_);
v_val_88_ = lean_ctor_get(v_s_82_, 0);
lean_inc(v_val_88_);
lean_dec_ref_known(v_s_82_, 1);
if (lean_obj_tag(v_val_88_) == 0)
{
lean_object* v_val_89_; lean_object* v___x_90_; 
lean_dec(v_h__3_85_);
v_val_89_ = lean_ctor_get(v_val_88_, 0);
lean_inc(v_val_89_);
lean_dec_ref_known(v_val_88_, 1);
v___x_90_ = lean_apply_1(v_h__2_84_, v_val_89_);
return v___x_90_;
}
else
{
lean_object* v_val_91_; lean_object* v___x_92_; 
lean_dec(v_h__2_84_);
v_val_91_ = lean_ctor_get(v_val_88_, 0);
lean_inc(v_val_91_);
lean_dec_ref_known(v_val_88_, 1);
v___x_92_ = lean_apply_1(v_h__3_85_, v_val_91_);
return v___x_92_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter___boxed(lean_object* v_n_93_, lean_object* v_motive_94_, lean_object* v_s_95_, lean_object* v_h__1_96_, lean_object* v_h__2_97_, lean_object* v_h__3_98_){
_start:
{
lean_object* v_res_99_; 
v_res_99_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_UniformInTime_Tanh_initialCoeff_match__1_splitter(v_n_93_, v_motive_94_, v_s_95_, v_h__1_96_, v_h__2_97_, v_h__3_98_);
lean_dec(v_n_93_);
return v_res_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object* v_x_100_, lean_object* v_h__1_101_, lean_object* v_h__2_102_){
_start:
{
lean_object* v_zero_103_; uint8_t v_isZero_104_; 
v_zero_103_ = lean_unsigned_to_nat(0u);
v_isZero_104_ = lean_nat_dec_eq(v_x_100_, v_zero_103_);
if (v_isZero_104_ == 1)
{
lean_object* v___x_105_; lean_object* v___x_106_; 
lean_dec(v_h__2_102_);
v___x_105_ = lean_box(0);
v___x_106_ = lean_apply_1(v_h__1_101_, v___x_105_);
return v___x_106_;
}
else
{
lean_object* v_one_107_; lean_object* v_n_108_; lean_object* v___x_109_; 
lean_dec(v_h__1_101_);
v_one_107_ = lean_unsigned_to_nat(1u);
v_n_108_ = lean_nat_sub(v_x_100_, v_one_107_);
v___x_109_ = lean_apply_1(v_h__2_102_, v_n_108_);
return v___x_109_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_110_, lean_object* v_h__1_111_, lean_object* v_h__2_112_){
_start:
{
lean_object* v_res_113_; 
v_res_113_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(v_x_110_, v_h__1_111_, v_h__2_112_);
lean_dec(v_x_110_);
return v_res_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object* v_motive_114_, lean_object* v_x_115_, lean_object* v_h__1_116_, lean_object* v_h__2_117_){
_start:
{
lean_object* v_zero_118_; uint8_t v_isZero_119_; 
v_zero_118_ = lean_unsigned_to_nat(0u);
v_isZero_119_ = lean_nat_dec_eq(v_x_115_, v_zero_118_);
if (v_isZero_119_ == 1)
{
lean_object* v___x_120_; lean_object* v___x_121_; 
lean_dec(v_h__2_117_);
v___x_120_ = lean_box(0);
v___x_121_ = lean_apply_1(v_h__1_116_, v___x_120_);
return v___x_121_;
}
else
{
lean_object* v_one_122_; lean_object* v_n_123_; lean_object* v___x_124_; 
lean_dec(v_h__1_116_);
v_one_122_ = lean_unsigned_to_nat(1u);
v_n_123_ = lean_nat_sub(v_x_115_, v_one_122_);
v___x_124_ = lean_apply_1(v_h__2_117_, v_n_123_);
return v___x_124_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object* v_motive_125_, lean_object* v_x_126_, lean_object* v_h__1_127_, lean_object* v_h__2_128_){
_start:
{
lean_object* v_res_129_; 
v_res_129_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(v_motive_125_, v_x_126_, v_h__1_127_, v_h__2_128_);
lean_dec(v_x_126_);
return v_res_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(lean_object* v_x_130_, lean_object* v_h__1_131_, lean_object* v_h__2_132_){
_start:
{
lean_object* v_zero_133_; uint8_t v_isZero_134_; 
v_zero_133_ = lean_unsigned_to_nat(0u);
v_isZero_134_ = lean_nat_dec_eq(v_x_130_, v_zero_133_);
if (v_isZero_134_ == 1)
{
lean_object* v___x_135_; lean_object* v___x_136_; 
lean_dec(v_h__2_132_);
v___x_135_ = lean_box(0);
v___x_136_ = lean_apply_1(v_h__1_131_, v___x_135_);
return v___x_136_;
}
else
{
lean_object* v_one_137_; lean_object* v_n_138_; lean_object* v___x_139_; 
lean_dec(v_h__1_131_);
v_one_137_ = lean_unsigned_to_nat(1u);
v_n_138_ = lean_nat_sub(v_x_130_, v_one_137_);
v___x_139_ = lean_apply_1(v_h__2_132_, v_n_138_);
return v___x_139_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg___boxed(lean_object* v_x_140_, lean_object* v_h__1_141_, lean_object* v_h__2_142_){
_start:
{
lean_object* v_res_143_; 
v_res_143_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___redArg(v_x_140_, v_h__1_141_, v_h__2_142_);
lean_dec(v_x_140_);
return v_res_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(lean_object* v_motive_144_, lean_object* v_x_145_, lean_object* v_h__1_146_, lean_object* v_h__2_147_){
_start:
{
lean_object* v_zero_148_; uint8_t v_isZero_149_; 
v_zero_148_ = lean_unsigned_to_nat(0u);
v_isZero_149_ = lean_nat_dec_eq(v_x_145_, v_zero_148_);
if (v_isZero_149_ == 1)
{
lean_object* v___x_150_; lean_object* v___x_151_; 
lean_dec(v_h__2_147_);
v___x_150_ = lean_box(0);
v___x_151_ = lean_apply_1(v_h__1_146_, v___x_150_);
return v___x_151_;
}
else
{
lean_object* v_one_152_; lean_object* v_n_153_; lean_object* v___x_154_; 
lean_dec(v_h__1_146_);
v_one_152_ = lean_unsigned_to_nat(1u);
v_n_153_ = lean_nat_sub(v_x_145_, v_one_152_);
v___x_154_ = lean_apply_1(v_h__2_147_, v_n_153_);
return v___x_154_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter___boxed(lean_object* v_motive_155_, lean_object* v_x_156_, lean_object* v_h__1_157_, lean_object* v_h__2_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine___private_TensorEngine_Proofs_UniformInTime_Law_0__TensorEngine_Programs_GenX_h1F_match__1_splitter(v_motive_155_, v_x_156_, v_h__1_157_, v_h__2_158_);
lean_dec(v_x_156_);
return v_res_159_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Tanh(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Law(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_UniformInTime_Tanh(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpTDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
