// Lean compiler output
// Module: TensorEngine.Ops.Elementwise
// Imports: public import Init public meta import Init public import TensorEngine.Ops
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
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* l_List_foldl___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpX___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpX(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu___redArg(lean_object* v_inst_1_, lean_object* v_inst_2_, lean_object* v_x_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_inst_2_, v_x_3_, v_inst_1_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu(lean_object* v_00_u03b1_5_, lean_object* v_inst_6_, lean_object* v_inst_7_, lean_object* v_x_8_){
_start:
{
lean_object* v___x_9_; 
v___x_9_ = lean_apply_2(v_inst_7_, v_x_8_, v_inst_6_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg(lean_object* v_inst_10_, lean_object* v_inst_11_, lean_object* v_dy_12_, lean_object* v_x_13_){
_start:
{
lean_object* v___x_14_; uint8_t v___x_15_; 
lean_inc(v_inst_10_);
v___x_14_ = lean_apply_2(v_inst_11_, v_inst_10_, v_x_13_);
v___x_15_ = lean_unbox(v___x_14_);
if (v___x_15_ == 0)
{
return v_inst_10_;
}
else
{
lean_dec(v_inst_10_);
lean_inc(v_dy_12_);
return v_dy_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg___boxed(lean_object* v_inst_16_, lean_object* v_inst_17_, lean_object* v_dy_18_, lean_object* v_x_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg(v_inst_16_, v_inst_17_, v_dy_18_, v_x_19_);
lean_dec(v_dy_18_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp(lean_object* v_00_u03b1_21_, lean_object* v_inst_22_, lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_dy_25_, lean_object* v_x_26_){
_start:
{
lean_object* v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Ops_reluVjp___redArg(v_inst_22_, v_inst_24_, v_dy_25_, v_x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reluVjp___boxed(lean_object* v_00_u03b1_28_, lean_object* v_inst_29_, lean_object* v_inst_30_, lean_object* v_inst_31_, lean_object* v_dy_32_, lean_object* v_x_33_){
_start:
{
lean_object* v_res_34_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Ops_reluVjp(v_00_u03b1_28_, v_inst_29_, v_inst_30_, v_inst_31_, v_dy_32_, v_x_33_);
lean_dec(v_dy_32_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct___redArg(lean_object* v_inst_35_, lean_object* v_x_36_){
_start:
{
lean_object* v_tanh_37_; lean_object* v___x_38_; 
v_tanh_37_ = lean_ctor_get(v_inst_35_, 5);
lean_inc(v_tanh_37_);
lean_dec_ref(v_inst_35_);
v___x_38_ = lean_apply_1(v_tanh_37_, v_x_36_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhAct(lean_object* v_00_u03b1_39_, lean_object* v_inst_40_, lean_object* v_x_41_){
_start:
{
lean_object* v___x_42_; 
v___x_42_ = lp_TensorEngine_TensorEngine_Ops_tanhAct___redArg(v_inst_40_, v_x_41_);
return v___x_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp___redArg(lean_object* v_inst_43_, lean_object* v_inst_44_, lean_object* v_inst_45_, lean_object* v_inst_46_, lean_object* v_dy_47_, lean_object* v_x_48_){
_start:
{
lean_object* v_tanh_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v_tanh_49_ = lean_ctor_get(v_inst_46_, 5);
lean_inc(v_tanh_49_);
lean_dec_ref(v_inst_46_);
v___x_50_ = lean_apply_1(v_tanh_49_, v_x_48_);
lean_inc(v_inst_45_);
lean_inc(v___x_50_);
v___x_51_ = lean_apply_2(v_inst_45_, v___x_50_, v___x_50_);
v___x_52_ = lean_apply_2(v_inst_44_, v_inst_43_, v___x_51_);
v___x_53_ = lean_apply_2(v_inst_45_, v_dy_47_, v___x_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_tanhVjp(lean_object* v_00_u03b1_54_, lean_object* v_inst_55_, lean_object* v_inst_56_, lean_object* v_inst_57_, lean_object* v_inst_58_, lean_object* v_dy_59_, lean_object* v_x_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_TensorEngine_Ops_tanhVjp___redArg(v_inst_55_, v_inst_56_, v_inst_57_, v_inst_58_, v_dy_59_, v_x_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid___redArg(lean_object* v_inst_62_, lean_object* v_inst_63_, lean_object* v_inst_64_, lean_object* v_inst_65_, lean_object* v_inst_66_, lean_object* v_x_67_){
_start:
{
lean_object* v_exp_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v_exp_68_ = lean_ctor_get(v_inst_66_, 2);
lean_inc(v_exp_68_);
lean_dec_ref(v_inst_66_);
v___x_69_ = lean_apply_1(v_inst_64_, v_x_67_);
v___x_70_ = lean_apply_1(v_exp_68_, v___x_69_);
lean_inc(v_inst_62_);
v___x_71_ = lean_apply_2(v_inst_63_, v_inst_62_, v___x_70_);
v___x_72_ = lean_apply_2(v_inst_65_, v_inst_62_, v___x_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoid(lean_object* v_00_u03b1_73_, lean_object* v_inst_74_, lean_object* v_inst_75_, lean_object* v_inst_76_, lean_object* v_inst_77_, lean_object* v_inst_78_, lean_object* v_x_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___redArg(v_inst_74_, v_inst_75_, v_inst_76_, v_inst_77_, v_inst_78_, v_x_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___redArg(lean_object* v_inst_81_, lean_object* v_inst_82_, lean_object* v_inst_83_, lean_object* v_inst_84_, lean_object* v_inst_85_, lean_object* v_inst_86_, lean_object* v_inst_87_, lean_object* v_dy_88_, lean_object* v_x_89_){
_start:
{
lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
lean_inc(v_inst_81_);
v___x_90_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___redArg(v_inst_81_, v_inst_82_, v_inst_84_, v_inst_86_, v_inst_87_, v_x_89_);
lean_inc(v___x_90_);
v___x_91_ = lean_apply_2(v_inst_83_, v_inst_81_, v___x_90_);
lean_inc(v_inst_85_);
v___x_92_ = lean_apply_2(v_inst_85_, v_dy_88_, v___x_91_);
v___x_93_ = lean_apply_2(v_inst_85_, v___x_92_, v___x_90_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sigmoidVjp(lean_object* v_00_u03b1_94_, lean_object* v_inst_95_, lean_object* v_inst_96_, lean_object* v_inst_97_, lean_object* v_inst_98_, lean_object* v_inst_99_, lean_object* v_inst_100_, lean_object* v_inst_101_, lean_object* v_dy_102_, lean_object* v_x_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_TensorEngine_Ops_sigmoidVjp___redArg(v_inst_95_, v_inst_96_, v_inst_97_, v_inst_98_, v_inst_99_, v_inst_100_, v_inst_101_, v_dy_102_, v_x_103_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu___redArg(lean_object* v_inst_105_, lean_object* v_inst_106_, lean_object* v_inst_107_, lean_object* v_inst_108_, lean_object* v_inst_109_, lean_object* v_x_110_){
_start:
{
lean_object* v_exp_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; 
v_exp_111_ = lean_ctor_get(v_inst_109_, 2);
lean_inc(v_exp_111_);
lean_dec_ref(v_inst_109_);
lean_inc(v_x_110_);
v___x_112_ = lean_apply_1(v_inst_107_, v_x_110_);
v___x_113_ = lean_apply_1(v_exp_111_, v___x_112_);
v___x_114_ = lean_apply_2(v_inst_106_, v_inst_105_, v___x_113_);
v___x_115_ = lean_apply_2(v_inst_108_, v_x_110_, v___x_114_);
return v___x_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_silu(lean_object* v_00_u03b1_116_, lean_object* v_inst_117_, lean_object* v_inst_118_, lean_object* v_inst_119_, lean_object* v_inst_120_, lean_object* v_inst_121_, lean_object* v_x_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_Ops_silu___redArg(v_inst_117_, v_inst_118_, v_inst_119_, v_inst_120_, v_inst_121_, v_x_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp___redArg(lean_object* v_inst_124_, lean_object* v_inst_125_, lean_object* v_inst_126_, lean_object* v_inst_127_, lean_object* v_inst_128_, lean_object* v_inst_129_, lean_object* v_inst_130_, lean_object* v_dy_131_, lean_object* v_x_132_){
_start:
{
lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; 
lean_inc(v_x_132_);
lean_inc(v_inst_125_);
lean_inc_n(v_inst_124_, 2);
v___x_133_ = lp_TensorEngine_TensorEngine_Ops_sigmoid___redArg(v_inst_124_, v_inst_125_, v_inst_127_, v_inst_129_, v_inst_130_, v_x_132_);
lean_inc_n(v_inst_128_, 2);
lean_inc(v___x_133_);
v___x_134_ = lean_apply_2(v_inst_128_, v_dy_131_, v___x_133_);
v___x_135_ = lean_apply_2(v_inst_126_, v_inst_124_, v___x_133_);
v___x_136_ = lean_apply_2(v_inst_128_, v_x_132_, v___x_135_);
v___x_137_ = lean_apply_2(v_inst_125_, v_inst_124_, v___x_136_);
v___x_138_ = lean_apply_2(v_inst_128_, v___x_134_, v___x_137_);
return v___x_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_siluVjp(lean_object* v_00_u03b1_139_, lean_object* v_inst_140_, lean_object* v_inst_141_, lean_object* v_inst_142_, lean_object* v_inst_143_, lean_object* v_inst_144_, lean_object* v_inst_145_, lean_object* v_inst_146_, lean_object* v_dy_147_, lean_object* v_x_148_){
_start:
{
lean_object* v___x_149_; 
v___x_149_ = lp_TensorEngine_TensorEngine_Ops_siluVjp___redArg(v_inst_140_, v_inst_141_, v_inst_142_, v_inst_143_, v_inst_144_, v_inst_145_, v_inst_146_, v_dy_147_, v_x_148_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid___redArg(lean_object* v_inst_150_, lean_object* v_inst_151_, lean_object* v_inst_152_, lean_object* v_inst_153_, lean_object* v_inst_154_, lean_object* v_inst_155_, lean_object* v_inst_156_, lean_object* v_x_157_){
_start:
{
lean_object* v_ofNat_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; 
v_ofNat_158_ = lean_ctor_get(v_inst_156_, 0);
lean_inc_n(v_ofNat_158_, 2);
lean_dec_ref(v_inst_156_);
v___x_159_ = lean_unsigned_to_nat(6u);
v___x_160_ = lean_apply_1(v_ofNat_158_, v___x_159_);
lean_inc(v_inst_153_);
v___x_161_ = lean_apply_2(v_inst_153_, v_x_157_, v___x_160_);
v___x_162_ = lean_unsigned_to_nat(2u);
v___x_163_ = lean_apply_1(v_ofNat_158_, v___x_162_);
lean_inc(v_inst_151_);
v___x_164_ = lean_apply_2(v_inst_153_, v_inst_151_, v___x_163_);
v___x_165_ = lean_apply_2(v_inst_152_, v___x_161_, v___x_164_);
v___x_166_ = lean_apply_2(v_inst_155_, v___x_165_, v_inst_150_);
v___x_167_ = lean_apply_2(v_inst_154_, v___x_166_, v_inst_151_);
return v___x_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoid(lean_object* v_00_u03b1_168_, lean_object* v_inst_169_, lean_object* v_inst_170_, lean_object* v_inst_171_, lean_object* v_inst_172_, lean_object* v_inst_173_, lean_object* v_inst_174_, lean_object* v_inst_175_, lean_object* v_x_176_){
_start:
{
lean_object* v___x_177_; 
v___x_177_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoid___redArg(v_inst_169_, v_inst_170_, v_inst_171_, v_inst_172_, v_inst_173_, v_inst_174_, v_inst_175_, v_x_176_);
return v___x_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg(lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_inst_180_, lean_object* v_inst_181_, lean_object* v_inst_182_, lean_object* v_inst_183_, lean_object* v_dy_184_, lean_object* v_x_185_){
_start:
{
lean_object* v_ofNat_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; uint8_t v___x_191_; 
v_ofNat_186_ = lean_ctor_get(v_inst_183_, 0);
lean_inc_n(v_ofNat_186_, 2);
lean_dec_ref(v_inst_183_);
v___x_187_ = lean_unsigned_to_nat(3u);
v___x_188_ = lean_apply_1(v_ofNat_186_, v___x_187_);
lean_inc(v___x_188_);
v___x_189_ = lean_apply_1(v_inst_179_, v___x_188_);
lean_inc_ref(v_inst_182_);
lean_inc(v_x_185_);
v___x_190_ = lean_apply_2(v_inst_182_, v___x_189_, v_x_185_);
v___x_191_ = lean_unbox(v___x_190_);
if (v___x_191_ == 0)
{
lean_dec(v___x_188_);
lean_dec(v_ofNat_186_);
lean_dec(v_x_185_);
lean_dec(v_dy_184_);
lean_dec_ref(v_inst_182_);
lean_dec(v_inst_181_);
lean_dec(v_inst_180_);
lean_inc(v_inst_178_);
return v_inst_178_;
}
else
{
lean_object* v___x_192_; uint8_t v___x_193_; 
v___x_192_ = lean_apply_2(v_inst_182_, v_x_185_, v___x_188_);
v___x_193_ = lean_unbox(v___x_192_);
if (v___x_193_ == 0)
{
lean_dec(v_ofNat_186_);
lean_dec(v_dy_184_);
lean_dec(v_inst_181_);
lean_dec(v_inst_180_);
lean_inc(v_inst_178_);
return v_inst_178_;
}
else
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_194_ = lean_unsigned_to_nat(11184811u);
lean_inc(v_ofNat_186_);
v___x_195_ = lean_apply_1(v_ofNat_186_, v___x_194_);
v___x_196_ = lean_unsigned_to_nat(67108864u);
v___x_197_ = lean_apply_1(v_ofNat_186_, v___x_196_);
v___x_198_ = lean_apply_2(v_inst_181_, v___x_195_, v___x_197_);
v___x_199_ = lean_apply_2(v_inst_180_, v_dy_184_, v___x_198_);
return v___x_199_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg___boxed(lean_object* v_inst_200_, lean_object* v_inst_201_, lean_object* v_inst_202_, lean_object* v_inst_203_, lean_object* v_inst_204_, lean_object* v_inst_205_, lean_object* v_dy_206_, lean_object* v_x_207_){
_start:
{
lean_object* v_res_208_; 
v_res_208_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg(v_inst_200_, v_inst_201_, v_inst_202_, v_inst_203_, v_inst_204_, v_inst_205_, v_dy_206_, v_x_207_);
lean_dec(v_inst_200_);
return v_res_208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp(lean_object* v_00_u03b1_209_, lean_object* v_inst_210_, lean_object* v_inst_211_, lean_object* v_inst_212_, lean_object* v_inst_213_, lean_object* v_inst_214_, lean_object* v_inst_215_, lean_object* v_inst_216_, lean_object* v_dy_217_, lean_object* v_x_218_){
_start:
{
lean_object* v___x_219_; 
v___x_219_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___redArg(v_inst_210_, v_inst_211_, v_inst_212_, v_inst_213_, v_inst_215_, v_inst_216_, v_dy_217_, v_x_218_);
return v___x_219_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp___boxed(lean_object* v_00_u03b1_220_, lean_object* v_inst_221_, lean_object* v_inst_222_, lean_object* v_inst_223_, lean_object* v_inst_224_, lean_object* v_inst_225_, lean_object* v_inst_226_, lean_object* v_inst_227_, lean_object* v_dy_228_, lean_object* v_x_229_){
_start:
{
lean_object* v_res_230_; 
v_res_230_ = lp_TensorEngine_TensorEngine_Ops_hardSigmoidVjp(v_00_u03b1_220_, v_inst_221_, v_inst_222_, v_inst_223_, v_inst_224_, v_inst_225_, v_inst_226_, v_inst_227_, v_dy_228_, v_x_229_);
lean_dec(v_inst_221_);
return v_res_230_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6___redArg(lean_object* v_inst_231_, lean_object* v_inst_232_, lean_object* v_inst_233_, lean_object* v_inst_234_, lean_object* v_x_235_){
_start:
{
lean_object* v_ofNat_236_; lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; lean_object* v___x_240_; 
v_ofNat_236_ = lean_ctor_get(v_inst_234_, 0);
lean_inc(v_ofNat_236_);
lean_dec_ref(v_inst_234_);
v___x_237_ = lean_apply_2(v_inst_233_, v_x_235_, v_inst_231_);
v___x_238_ = lean_unsigned_to_nat(6u);
v___x_239_ = lean_apply_1(v_ofNat_236_, v___x_238_);
v___x_240_ = lean_apply_2(v_inst_232_, v___x_237_, v___x_239_);
return v___x_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6(lean_object* v_00_u03b1_241_, lean_object* v_inst_242_, lean_object* v_inst_243_, lean_object* v_inst_244_, lean_object* v_inst_245_, lean_object* v_x_246_){
_start:
{
lean_object* v___x_247_; 
v___x_247_ = lp_TensorEngine_TensorEngine_Ops_relu6___redArg(v_inst_242_, v_inst_243_, v_inst_244_, v_inst_245_, v_x_246_);
return v___x_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg(lean_object* v_inst_248_, lean_object* v_inst_249_, lean_object* v_inst_250_, lean_object* v_dy_251_, lean_object* v_x_252_){
_start:
{
lean_object* v___x_253_; uint8_t v___x_254_; 
lean_inc_ref(v_inst_249_);
lean_inc(v_x_252_);
lean_inc(v_inst_248_);
v___x_253_ = lean_apply_2(v_inst_249_, v_inst_248_, v_x_252_);
v___x_254_ = lean_unbox(v___x_253_);
if (v___x_254_ == 0)
{
lean_dec(v_x_252_);
lean_dec_ref(v_inst_250_);
lean_dec_ref(v_inst_249_);
return v_inst_248_;
}
else
{
lean_object* v_ofNat_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; uint8_t v___x_259_; 
v_ofNat_255_ = lean_ctor_get(v_inst_250_, 0);
lean_inc(v_ofNat_255_);
lean_dec_ref(v_inst_250_);
v___x_256_ = lean_unsigned_to_nat(6u);
v___x_257_ = lean_apply_1(v_ofNat_255_, v___x_256_);
v___x_258_ = lean_apply_2(v_inst_249_, v_x_252_, v___x_257_);
v___x_259_ = lean_unbox(v___x_258_);
if (v___x_259_ == 0)
{
return v_inst_248_;
}
else
{
lean_dec(v_inst_248_);
lean_inc(v_dy_251_);
return v_dy_251_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg___boxed(lean_object* v_inst_260_, lean_object* v_inst_261_, lean_object* v_inst_262_, lean_object* v_dy_263_, lean_object* v_x_264_){
_start:
{
lean_object* v_res_265_; 
v_res_265_ = lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg(v_inst_260_, v_inst_261_, v_inst_262_, v_dy_263_, v_x_264_);
lean_dec(v_dy_263_);
return v_res_265_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp(lean_object* v_00_u03b1_266_, lean_object* v_inst_267_, lean_object* v_inst_268_, lean_object* v_inst_269_, lean_object* v_inst_270_, lean_object* v_dy_271_, lean_object* v_x_272_){
_start:
{
lean_object* v___x_273_; 
v___x_273_ = lp_TensorEngine_TensorEngine_Ops_relu6Vjp___redArg(v_inst_267_, v_inst_269_, v_inst_270_, v_dy_271_, v_x_272_);
return v___x_273_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_relu6Vjp___boxed(lean_object* v_00_u03b1_274_, lean_object* v_inst_275_, lean_object* v_inst_276_, lean_object* v_inst_277_, lean_object* v_inst_278_, lean_object* v_dy_279_, lean_object* v_x_280_){
_start:
{
lean_object* v_res_281_; 
v_res_281_ = lp_TensorEngine_TensorEngine_Ops_relu6Vjp(v_00_u03b1_274_, v_inst_275_, v_inst_276_, v_inst_277_, v_inst_278_, v_dy_279_, v_x_280_);
lean_dec(v_dy_279_);
return v_res_281_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd___redArg(lean_object* v_inst_282_, lean_object* v_x_283_, lean_object* v_b_284_){
_start:
{
lean_object* v___x_285_; 
v___x_285_ = lean_apply_2(v_inst_282_, v_x_283_, v_b_284_);
return v___x_285_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasAdd(lean_object* v_00_u03b1_286_, lean_object* v_inst_287_, lean_object* v_x_288_, lean_object* v_b_289_){
_start:
{
lean_object* v___x_290_; 
v___x_290_ = lean_apply_2(v_inst_287_, v_x_288_, v_b_289_);
return v___x_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul___redArg(lean_object* v_inst_291_, lean_object* v_x_292_, lean_object* v_w_293_){
_start:
{
lean_object* v___x_294_; 
v___x_294_ = lean_apply_2(v_inst_291_, v_x_292_, v_w_293_);
return v___x_294_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainMul(lean_object* v_00_u03b1_295_, lean_object* v_inst_296_, lean_object* v_x_297_, lean_object* v_w_298_){
_start:
{
lean_object* v___x_299_; 
v___x_299_ = lean_apply_2(v_inst_296_, v_x_297_, v_w_298_);
return v___x_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy___redArg(lean_object* v_inst_300_, lean_object* v_x_301_, lean_object* v_k_302_){
_start:
{
lean_object* v___x_303_; 
v___x_303_ = lean_apply_2(v_inst_300_, v_x_301_, v_k_302_);
return v___x_303_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scaleBy(lean_object* v_00_u03b1_304_, lean_object* v_inst_305_, lean_object* v_x_306_, lean_object* v_k_307_){
_start:
{
lean_object* v___x_308_; 
v___x_308_ = lean_apply_2(v_inst_305_, v_x_306_, v_k_307_);
return v___x_308_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem___redArg(lean_object* v_inst_309_, lean_object* v_a_310_, lean_object* v_b_311_){
_start:
{
lean_object* v___x_312_; 
v___x_312_ = lean_apply_2(v_inst_309_, v_a_310_, v_b_311_);
return v___x_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_mulElem(lean_object* v_00_u03b1_313_, lean_object* v_inst_314_, lean_object* v_a_315_, lean_object* v_b_316_){
_start:
{
lean_object* v___x_317_; 
v___x_317_ = lean_apply_2(v_inst_314_, v_a_315_, v_b_316_);
return v___x_317_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy___redArg(lean_object* v_inst_318_, lean_object* v_x_319_, lean_object* v_c_320_){
_start:
{
lean_object* v___x_321_; 
v___x_321_ = lean_apply_2(v_inst_318_, v_x_319_, v_c_320_);
return v___x_321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_offsetBy(lean_object* v_00_u03b1_322_, lean_object* v_inst_323_, lean_object* v_x_324_, lean_object* v_c_325_){
_start:
{
lean_object* v___x_326_; 
v___x_326_ = lean_apply_2(v_inst_323_, v_x_324_, v_c_325_);
return v___x_326_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd___redArg(lean_object* v_inst_327_, lean_object* v_inst_328_, lean_object* v_x_329_, lean_object* v_branch_330_, lean_object* v_factor_331_){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_332_ = lean_apply_2(v_inst_328_, v_factor_331_, v_branch_330_);
v___x_333_ = lean_apply_2(v_inst_327_, v_x_329_, v___x_332_);
return v___x_333_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualAdd(lean_object* v_00_u03b1_334_, lean_object* v_inst_335_, lean_object* v_inst_336_, lean_object* v_x_337_, lean_object* v_branch_338_, lean_object* v_factor_339_){
_start:
{
lean_object* v___x_340_; 
v___x_340_ = lp_TensorEngine_TensorEngine_Ops_residualAdd___redArg(v_inst_335_, v_inst_336_, v_x_337_, v_branch_338_, v_factor_339_);
return v___x_340_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___redArg___lam__0(lean_object* v_b_341_, lean_object* v_inst_342_, lean_object* v_inst_343_, lean_object* v_factor_344_, lean_object* v_h_345_, lean_object* v_l_346_){
_start:
{
lean_object* v___x_347_; lean_object* v___x_348_; 
v___x_347_ = lean_apply_1(v_b_341_, v_l_346_);
v___x_348_ = lp_TensorEngine_TensorEngine_Ops_residualAdd___redArg(v_inst_342_, v_inst_343_, v_h_345_, v___x_347_, v_factor_344_);
return v___x_348_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack___redArg(lean_object* v_inst_349_, lean_object* v_inst_350_, lean_object* v_L_351_, lean_object* v_factor_352_, lean_object* v_x0_353_, lean_object* v_b_354_){
_start:
{
lean_object* v___f_355_; lean_object* v___x_356_; lean_object* v___x_357_; 
v___f_355_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_residualStack___redArg___lam__0), 6, 4);
lean_closure_set(v___f_355_, 0, v_b_354_);
lean_closure_set(v___f_355_, 1, v_inst_349_);
lean_closure_set(v___f_355_, 2, v_inst_350_);
lean_closure_set(v___f_355_, 3, v_factor_352_);
v___x_356_ = l_List_finRange(v_L_351_);
v___x_357_ = l_List_foldl___redArg(v___f_355_, v_x0_353_, v___x_356_);
return v___x_357_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_residualStack(lean_object* v_00_u03b1_358_, lean_object* v_inst_359_, lean_object* v_inst_360_, lean_object* v_L_361_, lean_object* v_factor_362_, lean_object* v_x0_363_, lean_object* v_b_364_){
_start:
{
lean_object* v___x_365_; 
v___x_365_ = lp_TensorEngine_TensorEngine_Ops_residualStack___redArg(v_inst_359_, v_inst_360_, v_L_361_, v_factor_362_, v_x0_363_, v_b_364_);
return v___x_365_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix___redArg(lean_object* v_inst_366_, lean_object* v_inst_367_, lean_object* v_inst_368_, lean_object* v_inst_369_, lean_object* v_inst_370_, lean_object* v_inst_371_, lean_object* v_inst_372_, lean_object* v_inst_373_, lean_object* v_inst_374_, lean_object* v_a_375_, lean_object* v_b_376_, lean_object* v_w_377_){
_start:
{
lean_object* v_ofNat_378_; lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; uint8_t v___x_385_; 
v_ofNat_378_ = lean_ctor_get(v_inst_374_, 0);
lean_inc(v_ofNat_378_);
lean_dec_ref(v_inst_374_);
lean_inc_n(v_w_377_, 2);
v___x_379_ = lean_apply_1(v_inst_370_, v_w_377_);
v___x_380_ = lean_apply_2(v_inst_371_, v_w_377_, v___x_379_);
v___x_381_ = lean_unsigned_to_nat(2u);
v___x_382_ = lean_apply_1(v_ofNat_378_, v___x_381_);
lean_inc(v_inst_366_);
v___x_383_ = lean_apply_2(v_inst_369_, v_inst_366_, v___x_382_);
v___x_384_ = lean_apply_2(v_inst_372_, v___x_380_, v___x_383_);
v___x_385_ = lean_unbox(v___x_384_);
if (v___x_385_ == 0)
{
lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; lean_object* v___x_389_; 
lean_dec(v_inst_373_);
lean_inc_n(v_inst_367_, 2);
lean_inc(v_b_376_);
v___x_386_ = lean_apply_2(v_inst_367_, v_b_376_, v_a_375_);
v___x_387_ = lean_apply_2(v_inst_367_, v_inst_366_, v_w_377_);
v___x_388_ = lean_apply_2(v_inst_368_, v___x_386_, v___x_387_);
v___x_389_ = lean_apply_2(v_inst_367_, v_b_376_, v___x_388_);
return v___x_389_;
}
else
{
lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___x_392_; 
lean_dec(v_inst_366_);
lean_inc(v_a_375_);
v___x_390_ = lean_apply_2(v_inst_367_, v_b_376_, v_a_375_);
v___x_391_ = lean_apply_2(v_inst_368_, v_w_377_, v___x_390_);
v___x_392_ = lean_apply_2(v_inst_373_, v_a_375_, v___x_391_);
return v___x_392_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpMix(lean_object* v_00_u03b1_393_, lean_object* v_inst_394_, lean_object* v_inst_395_, lean_object* v_inst_396_, lean_object* v_inst_397_, lean_object* v_inst_398_, lean_object* v_inst_399_, lean_object* v_inst_400_, lean_object* v_inst_401_, lean_object* v_inst_402_, lean_object* v_inst_403_, lean_object* v_a_404_, lean_object* v_b_405_, lean_object* v_w_406_){
_start:
{
lean_object* v___x_407_; 
v___x_407_ = lp_TensorEngine_TensorEngine_Ops_lerpMix___redArg(v_inst_394_, v_inst_395_, v_inst_396_, v_inst_397_, v_inst_398_, v_inst_399_, v_inst_401_, v_inst_402_, v_inst_403_, v_a_404_, v_b_405_, v_w_406_);
return v___x_407_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA___redArg(lean_object* v_inst_408_, lean_object* v_inst_409_, lean_object* v_inst_410_, lean_object* v_dy_411_, lean_object* v_w_412_){
_start:
{
lean_object* v___x_413_; lean_object* v___x_414_; 
v___x_413_ = lean_apply_2(v_inst_409_, v_inst_408_, v_w_412_);
v___x_414_ = lean_apply_2(v_inst_410_, v_dy_411_, v___x_413_);
return v___x_414_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpA(lean_object* v_00_u03b1_415_, lean_object* v_inst_416_, lean_object* v_inst_417_, lean_object* v_inst_418_, lean_object* v_dy_419_, lean_object* v_w_420_){
_start:
{
lean_object* v___x_421_; 
v___x_421_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpA___redArg(v_inst_416_, v_inst_417_, v_inst_418_, v_dy_419_, v_w_420_);
return v___x_421_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB___redArg(lean_object* v_inst_422_, lean_object* v_dy_423_, lean_object* v_w_424_){
_start:
{
lean_object* v___x_425_; 
v___x_425_ = lean_apply_2(v_inst_422_, v_dy_423_, v_w_424_);
return v___x_425_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpB(lean_object* v_00_u03b1_426_, lean_object* v_inst_427_, lean_object* v_dy_428_, lean_object* v_w_429_){
_start:
{
lean_object* v___x_430_; 
v___x_430_ = lean_apply_2(v_inst_427_, v_dy_428_, v_w_429_);
return v___x_430_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW___redArg(lean_object* v_inst_431_, lean_object* v_inst_432_, lean_object* v_dy_433_, lean_object* v_a_434_, lean_object* v_b_435_){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; 
v___x_436_ = lean_apply_2(v_inst_431_, v_b_435_, v_a_434_);
v___x_437_ = lean_apply_2(v_inst_432_, v_dy_433_, v___x_436_);
return v___x_437_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_lerpVjpW(lean_object* v_00_u03b1_438_, lean_object* v_inst_439_, lean_object* v_inst_440_, lean_object* v_dy_441_, lean_object* v_a_442_, lean_object* v_b_443_){
_start:
{
lean_object* v___x_444_; 
v___x_444_ = lp_TensorEngine_TensorEngine_Ops_lerpVjpW___redArg(v_inst_439_, v_inst_440_, v_dy_441_, v_a_442_, v_b_443_);
return v___x_444_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___redArg(lean_object* v_inst_445_, lean_object* v_inst_446_, lean_object* v_inst_447_, lean_object* v_factor_448_, lean_object* v_step_449_, lean_object* v_x_450_, lean_object* v_branch_451_, lean_object* v_i_452_){
_start:
{
lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; lean_object* v___x_459_; 
lean_inc_n(v_i_452_, 2);
v___x_453_ = lean_apply_1(v_x_450_, v_i_452_);
v___x_454_ = lean_apply_1(v_step_449_, v_i_452_);
lean_inc(v_inst_447_);
v___x_455_ = lean_apply_2(v_inst_447_, v_factor_448_, v___x_454_);
v___x_456_ = lean_apply_1(v_branch_451_, v_i_452_);
lean_inc(v___x_453_);
v___x_457_ = lean_apply_2(v_inst_446_, v___x_456_, v___x_453_);
v___x_458_ = lean_apply_2(v_inst_447_, v___x_455_, v___x_457_);
v___x_459_ = lean_apply_2(v_inst_445_, v___x_453_, v___x_458_);
return v___x_459_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix(lean_object* v_00_u03b1_460_, lean_object* v_inst_461_, lean_object* v_inst_462_, lean_object* v_inst_463_, lean_object* v_n_464_, lean_object* v_factor_465_, lean_object* v_step_466_, lean_object* v_x_467_, lean_object* v_branch_468_, lean_object* v_i_469_){
_start:
{
lean_object* v___x_470_; 
v___x_470_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix___redArg(v_inst_461_, v_inst_462_, v_inst_463_, v_factor_465_, v_step_466_, v_x_467_, v_branch_468_, v_i_469_);
return v___x_470_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed(lean_object* v_00_u03b1_471_, lean_object* v_inst_472_, lean_object* v_inst_473_, lean_object* v_inst_474_, lean_object* v_n_475_, lean_object* v_factor_476_, lean_object* v_step_477_, lean_object* v_x_478_, lean_object* v_branch_479_, lean_object* v_i_480_){
_start:
{
lean_object* v_res_481_; 
v_res_481_ = lp_TensorEngine_TensorEngine_Ops_normResidualMix(v_00_u03b1_471_, v_inst_472_, v_inst_473_, v_inst_474_, v_n_475_, v_factor_476_, v_step_477_, v_x_478_, v_branch_479_, v_i_480_);
lean_dec(v_n_475_);
return v_res_481_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual___redArg(lean_object* v_inst_482_, lean_object* v_inst_483_, lean_object* v_inst_484_, lean_object* v_inst_485_, lean_object* v_inst_486_, lean_object* v_inst_487_, lean_object* v_inst_488_, lean_object* v_n_489_, lean_object* v_eps_490_, lean_object* v_factor_491_, lean_object* v_step_492_, lean_object* v_x_493_, lean_object* v_branch_494_, lean_object* v_a_495_){
_start:
{
lean_object* v___x_496_; lean_object* v___x_497_; 
lean_inc(v_n_489_);
lean_inc(v_inst_486_);
lean_inc(v_inst_484_);
v___x_496_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed), 10, 9);
lean_closure_set(v___x_496_, 0, lean_box(0));
lean_closure_set(v___x_496_, 1, v_inst_484_);
lean_closure_set(v___x_496_, 2, v_inst_485_);
lean_closure_set(v___x_496_, 3, v_inst_486_);
lean_closure_set(v___x_496_, 4, v_n_489_);
lean_closure_set(v___x_496_, 5, v_factor_491_);
lean_closure_set(v___x_496_, 6, v_step_492_);
lean_closure_set(v___x_496_, 7, v_x_493_);
lean_closure_set(v___x_496_, 8, v_branch_494_);
v___x_497_ = lp_TensorEngine_TensorEngine_Ops_rmsnorm___redArg(v_inst_482_, v_inst_483_, v_inst_484_, v_inst_486_, v_inst_487_, v_inst_488_, v_n_489_, v_eps_490_, v___x_496_, v_a_495_);
return v___x_497_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidual(lean_object* v_00_u03b1_498_, lean_object* v_inst_499_, lean_object* v_inst_500_, lean_object* v_inst_501_, lean_object* v_inst_502_, lean_object* v_inst_503_, lean_object* v_inst_504_, lean_object* v_inst_505_, lean_object* v_n_506_, lean_object* v_eps_507_, lean_object* v_factor_508_, lean_object* v_step_509_, lean_object* v_x_510_, lean_object* v_branch_511_, lean_object* v_a_512_){
_start:
{
lean_object* v___x_513_; 
v___x_513_ = lp_TensorEngine_TensorEngine_Ops_normResidual___redArg(v_inst_499_, v_inst_500_, v_inst_501_, v_inst_502_, v_inst_503_, v_inst_504_, v_inst_505_, v_n_506_, v_eps_507_, v_factor_508_, v_step_509_, v_x_510_, v_branch_511_, v_a_512_);
return v___x_513_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex___redArg(lean_object* v_00_u03c3_514_, lean_object* v_x_515_, lean_object* v_i_516_){
_start:
{
lean_object* v___x_517_; lean_object* v___x_518_; 
v___x_517_ = lean_apply_1(v_00_u03c3_514_, v_i_516_);
v___x_518_ = lean_apply_1(v_x_515_, v___x_517_);
return v___x_518_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex(lean_object* v_00_u03b1_519_, lean_object* v_m_520_, lean_object* v_n_521_, lean_object* v_00_u03c3_522_, lean_object* v_x_523_, lean_object* v_i_524_){
_start:
{
lean_object* v___x_525_; 
v___x_525_ = lp_TensorEngine_TensorEngine_Ops_reindex___redArg(v_00_u03c3_522_, v_x_523_, v_i_524_);
return v___x_525_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_reindex___boxed(lean_object* v_00_u03b1_526_, lean_object* v_m_527_, lean_object* v_n_528_, lean_object* v_00_u03c3_529_, lean_object* v_x_530_, lean_object* v_i_531_){
_start:
{
lean_object* v_res_532_; 
v_res_532_ = lp_TensorEngine_TensorEngine_Ops_reindex(v_00_u03b1_526_, v_m_527_, v_n_528_, v_00_u03c3_529_, v_x_530_, v_i_531_);
lean_dec(v_n_528_);
lean_dec(v_m_527_);
return v_res_532_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0(lean_object* v_00_u03c3_533_, lean_object* v_j_534_, lean_object* v_inst_535_, lean_object* v_x_536_, lean_object* v_i_537_){
_start:
{
lean_object* v___x_538_; uint8_t v___x_539_; 
lean_inc(v_i_537_);
v___x_538_ = lean_apply_1(v_00_u03c3_533_, v_i_537_);
v___x_539_ = lean_nat_dec_eq(v___x_538_, v_j_534_);
lean_dec(v___x_538_);
if (v___x_539_ == 0)
{
lean_dec(v_i_537_);
lean_dec(v_x_536_);
lean_inc(v_inst_535_);
return v_inst_535_;
}
else
{
lean_object* v___x_540_; 
v___x_540_ = lean_apply_1(v_x_536_, v_i_537_);
return v___x_540_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0___boxed(lean_object* v_00_u03c3_541_, lean_object* v_j_542_, lean_object* v_inst_543_, lean_object* v_x_544_, lean_object* v_i_545_){
_start:
{
lean_object* v_res_546_; 
v_res_546_ = lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0(v_00_u03c3_541_, v_j_542_, v_inst_543_, v_x_544_, v_i_545_);
lean_dec(v_inst_543_);
lean_dec(v_j_542_);
return v_res_546_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___redArg(lean_object* v_inst_547_, lean_object* v_inst_548_, lean_object* v_m_549_, lean_object* v_00_u03c3_550_, lean_object* v_x_551_, lean_object* v_j_552_){
_start:
{
lean_object* v___f_553_; lean_object* v___x_554_; 
lean_inc(v_inst_547_);
v___f_553_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_scatter___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_553_, 0, v_00_u03c3_550_);
lean_closure_set(v___f_553_, 1, v_j_552_);
lean_closure_set(v___f_553_, 2, v_inst_547_);
lean_closure_set(v___f_553_, 3, v_x_551_);
v___x_554_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_547_, v_inst_548_, v_m_549_, v___f_553_);
return v___x_554_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter(lean_object* v_00_u03b1_555_, lean_object* v_inst_556_, lean_object* v_inst_557_, lean_object* v_m_558_, lean_object* v_n_559_, lean_object* v_00_u03c3_560_, lean_object* v_x_561_, lean_object* v_j_562_){
_start:
{
lean_object* v___x_563_; 
v___x_563_ = lp_TensorEngine_TensorEngine_Ops_scatter___redArg(v_inst_556_, v_inst_557_, v_m_558_, v_00_u03c3_560_, v_x_561_, v_j_562_);
return v___x_563_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_scatter___boxed(lean_object* v_00_u03b1_564_, lean_object* v_inst_565_, lean_object* v_inst_566_, lean_object* v_m_567_, lean_object* v_n_568_, lean_object* v_00_u03c3_569_, lean_object* v_x_570_, lean_object* v_j_571_){
_start:
{
lean_object* v_res_572_; 
v_res_572_ = lp_TensorEngine_TensorEngine_Ops_scatter(v_00_u03b1_564_, v_inst_565_, v_inst_566_, v_m_567_, v_n_568_, v_00_u03c3_569_, v_x_570_, v_j_571_);
lean_dec(v_n_568_);
return v_res_572_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___redArg(lean_object* v_m_573_, lean_object* v_a_574_, lean_object* v_b_575_, lean_object* v_i_576_){
_start:
{
lean_object* v___x_577_; 
v___x_577_ = l_Fin_addCases___redArg(v_m_573_, v_a_574_, v_b_575_, v_i_576_);
return v___x_577_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___redArg___boxed(lean_object* v_m_578_, lean_object* v_a_579_, lean_object* v_b_580_, lean_object* v_i_581_){
_start:
{
lean_object* v_res_582_; 
v_res_582_ = lp_TensorEngine_TensorEngine_Ops_concat2___redArg(v_m_578_, v_a_579_, v_b_580_, v_i_581_);
lean_dec(v_m_578_);
return v_res_582_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2(lean_object* v_00_u03b1_583_, lean_object* v_m_584_, lean_object* v_n_585_, lean_object* v_a_586_, lean_object* v_b_587_, lean_object* v_i_588_){
_start:
{
lean_object* v___x_589_; 
v___x_589_ = l_Fin_addCases___redArg(v_m_584_, v_a_586_, v_b_587_, v_i_588_);
return v___x_589_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_concat2___boxed(lean_object* v_00_u03b1_590_, lean_object* v_m_591_, lean_object* v_n_592_, lean_object* v_a_593_, lean_object* v_b_594_, lean_object* v_i_595_){
_start:
{
lean_object* v_res_596_; 
v_res_596_ = lp_TensorEngine_TensorEngine_Ops_concat2(v_00_u03b1_590_, v_m_591_, v_n_592_, v_a_593_, v_b_594_, v_i_595_);
lean_dec(v_n_592_);
lean_dec(v_m_591_);
return v_res_596_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies___redArg(lean_object* v_x_597_, lean_object* v_j_598_){
_start:
{
lean_object* v___x_599_; 
v___x_599_ = lean_apply_1(v_x_597_, v_j_598_);
return v___x_599_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies(lean_object* v_00_u03b1_600_, lean_object* v_K_601_, lean_object* v_n_602_, lean_object* v_x_603_, lean_object* v_j_604_, lean_object* v_x_605_){
_start:
{
lean_object* v___x_606_; 
v___x_606_ = lean_apply_1(v_x_603_, v_j_604_);
return v___x_606_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandCopies___boxed(lean_object* v_00_u03b1_607_, lean_object* v_K_608_, lean_object* v_n_609_, lean_object* v_x_610_, lean_object* v_j_611_, lean_object* v_x_612_){
_start:
{
lean_object* v_res_613_; 
v_res_613_ = lp_TensorEngine_TensorEngine_Ops_expandCopies(v_00_u03b1_607_, v_K_608_, v_n_609_, v_x_610_, v_j_611_, v_x_612_);
lean_dec(v_x_612_);
lean_dec(v_n_609_);
lean_dec(v_K_608_);
return v_res_613_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg___lam__0(lean_object* v_dy_614_, lean_object* v_j_615_, lean_object* v_c_616_){
_start:
{
lean_object* v___x_617_; 
v___x_617_ = lean_apply_2(v_dy_614_, v_j_615_, v_c_616_);
return v___x_617_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg(lean_object* v_inst_618_, lean_object* v_inst_619_, lean_object* v_K_620_, lean_object* v_dy_621_, lean_object* v_j_622_){
_start:
{
lean_object* v___f_623_; lean_object* v___x_624_; 
v___f_623_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg___lam__0), 3, 2);
lean_closure_set(v___f_623_, 0, v_dy_621_);
lean_closure_set(v___f_623_, 1, v_j_622_);
v___x_624_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_618_, v_inst_619_, v_K_620_, v___f_623_);
return v___x_624_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp(lean_object* v_00_u03b1_625_, lean_object* v_inst_626_, lean_object* v_inst_627_, lean_object* v_n_628_, lean_object* v_K_629_, lean_object* v_dy_630_, lean_object* v_j_631_){
_start:
{
lean_object* v___x_632_; 
v___x_632_ = lp_TensorEngine_TensorEngine_Ops_expandVjp___redArg(v_inst_626_, v_inst_627_, v_K_629_, v_dy_630_, v_j_631_);
return v___x_632_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_expandVjp___boxed(lean_object* v_00_u03b1_633_, lean_object* v_inst_634_, lean_object* v_inst_635_, lean_object* v_n_636_, lean_object* v_K_637_, lean_object* v_dy_638_, lean_object* v_j_639_){
_start:
{
lean_object* v_res_640_; 
v_res_640_ = lp_TensorEngine_TensorEngine_Ops_expandVjp(v_00_u03b1_633_, v_inst_634_, v_inst_635_, v_n_636_, v_K_637_, v_dy_638_, v_j_639_);
lean_dec(v_n_636_);
return v_res_640_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg___lam__0(lean_object* v_dy_641_, lean_object* v_j_642_, lean_object* v_c_643_){
_start:
{
lean_object* v___x_644_; 
v___x_644_ = lean_apply_2(v_dy_641_, v_c_643_, v_j_642_);
return v___x_644_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg(lean_object* v_inst_645_, lean_object* v_inst_646_, lean_object* v_K_647_, lean_object* v_dy_648_, lean_object* v_j_649_){
_start:
{
lean_object* v___f_650_; lean_object* v___x_651_; 
v___f_650_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg___lam__0), 3, 2);
lean_closure_set(v___f_650_, 0, v_dy_648_);
lean_closure_set(v___f_650_, 1, v_j_649_);
v___x_651_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_645_, v_inst_646_, v_K_647_, v___f_650_);
return v___x_651_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB(lean_object* v_00_u03b1_652_, lean_object* v_inst_653_, lean_object* v_inst_654_, lean_object* v_K_655_, lean_object* v_n_656_, lean_object* v_dy_657_, lean_object* v_j_658_){
_start:
{
lean_object* v___x_659_; 
v___x_659_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB___redArg(v_inst_653_, v_inst_654_, v_K_655_, v_dy_657_, v_j_658_);
return v___x_659_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_biasVjpB___boxed(lean_object* v_00_u03b1_660_, lean_object* v_inst_661_, lean_object* v_inst_662_, lean_object* v_K_663_, lean_object* v_n_664_, lean_object* v_dy_665_, lean_object* v_j_666_){
_start:
{
lean_object* v_res_667_; 
v_res_667_ = lp_TensorEngine_TensorEngine_Ops_biasVjpB(v_00_u03b1_660_, v_inst_661_, v_inst_662_, v_K_663_, v_n_664_, v_dy_665_, v_j_666_);
lean_dec(v_n_664_);
return v_res_667_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg___lam__0(lean_object* v_dy_668_, lean_object* v_j_669_, lean_object* v_x_670_, lean_object* v_inst_671_, lean_object* v_c_672_){
_start:
{
lean_object* v___x_673_; lean_object* v___x_674_; lean_object* v___x_675_; 
lean_inc(v_j_669_);
lean_inc(v_c_672_);
v___x_673_ = lean_apply_2(v_dy_668_, v_c_672_, v_j_669_);
v___x_674_ = lean_apply_2(v_x_670_, v_c_672_, v_j_669_);
v___x_675_ = lean_apply_2(v_inst_671_, v___x_673_, v___x_674_);
return v___x_675_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg(lean_object* v_inst_676_, lean_object* v_inst_677_, lean_object* v_inst_678_, lean_object* v_K_679_, lean_object* v_dy_680_, lean_object* v_x_681_, lean_object* v_j_682_){
_start:
{
lean_object* v___f_683_; lean_object* v___x_684_; 
v___f_683_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg___lam__0), 5, 4);
lean_closure_set(v___f_683_, 0, v_dy_680_);
lean_closure_set(v___f_683_, 1, v_j_682_);
lean_closure_set(v___f_683_, 2, v_x_681_);
lean_closure_set(v___f_683_, 3, v_inst_678_);
v___x_684_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_676_, v_inst_677_, v_K_679_, v___f_683_);
return v___x_684_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW(lean_object* v_00_u03b1_685_, lean_object* v_inst_686_, lean_object* v_inst_687_, lean_object* v_inst_688_, lean_object* v_K_689_, lean_object* v_n_690_, lean_object* v_dy_691_, lean_object* v_x_692_, lean_object* v_j_693_){
_start:
{
lean_object* v___x_694_; 
v___x_694_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW___redArg(v_inst_686_, v_inst_687_, v_inst_688_, v_K_689_, v_dy_691_, v_x_692_, v_j_693_);
return v___x_694_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpW___boxed(lean_object* v_00_u03b1_695_, lean_object* v_inst_696_, lean_object* v_inst_697_, lean_object* v_inst_698_, lean_object* v_K_699_, lean_object* v_n_700_, lean_object* v_dy_701_, lean_object* v_x_702_, lean_object* v_j_703_){
_start:
{
lean_object* v_res_704_; 
v_res_704_ = lp_TensorEngine_TensorEngine_Ops_gainVjpW(v_00_u03b1_695_, v_inst_696_, v_inst_697_, v_inst_698_, v_K_699_, v_n_700_, v_dy_701_, v_x_702_, v_j_703_);
lean_dec(v_n_700_);
return v_res_704_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpX___redArg(lean_object* v_inst_705_, lean_object* v_dy_706_, lean_object* v_w_707_){
_start:
{
lean_object* v___x_708_; 
v___x_708_ = lean_apply_2(v_inst_705_, v_dy_706_, v_w_707_);
return v___x_708_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gainVjpX(lean_object* v_00_u03b1_709_, lean_object* v_inst_710_, lean_object* v_dy_711_, lean_object* v_w_712_){
_start:
{
lean_object* v___x_713_; 
v___x_713_ = lean_apply_2(v_inst_710_, v_dy_711_, v_w_712_);
return v___x_713_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
