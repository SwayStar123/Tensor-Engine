// Lean compiler output
// Module: TensorEngine.Proofs.AttentionAdam.Limit
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionAdam.CloseInd public import TensorEngine.Proofs.AttentionAdam.Exec public import TensorEngine.Proofs.AttentionAdam.MomLim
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter(lean_object*, lean_object*, lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___boxed(lean_object**);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorIdx(uint8_t v_x_1_){
_start:
{
switch(v_x_1_)
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
case 5:
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
case 6:
{
lean_object* v___x_8_; 
v___x_8_ = lean_unsigned_to_nat(6u);
return v___x_8_;
}
case 7:
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
case 8:
{
lean_object* v___x_10_; 
v___x_10_ = lean_unsigned_to_nat(8u);
return v___x_10_;
}
case 9:
{
lean_object* v___x_11_; 
v___x_11_ = lean_unsigned_to_nat(9u);
return v___x_11_;
}
default: 
{
lean_object* v___x_12_; 
v___x_12_ = lean_unsigned_to_nat(10u);
return v___x_12_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorIdx___boxed(lean_object* v_x_13_){
_start:
{
uint8_t v_x_boxed_14_; lean_object* v_res_15_; 
v_x_boxed_14_ = lean_unbox(v_x_13_);
v_res_15_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorIdx(v_x_boxed_14_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___redArg(lean_object* v_k_16_){
_start:
{
lean_inc(v_k_16_);
return v_k_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___redArg___boxed(lean_object* v_k_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___redArg(v_k_17_);
lean_dec(v_k_17_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim(lean_object* v_motive_19_, lean_object* v_ctorIdx_20_, uint8_t v_t_21_, lean_object* v_h_22_, lean_object* v_k_23_){
_start:
{
lean_inc(v_k_23_);
return v_k_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim___boxed(lean_object* v_motive_24_, lean_object* v_ctorIdx_25_, lean_object* v_t_26_, lean_object* v_h_27_, lean_object* v_k_28_){
_start:
{
uint8_t v_t_boxed_29_; lean_object* v_res_30_; 
v_t_boxed_29_ = lean_unbox(v_t_26_);
v_res_30_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_ctorElim(v_motive_24_, v_ctorIdx_25_, v_t_boxed_29_, v_h_27_, v_k_28_);
lean_dec(v_k_28_);
lean_dec(v_ctorIdx_25_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___redArg(lean_object* v_Q_31_){
_start:
{
lean_inc(v_Q_31_);
return v_Q_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___redArg___boxed(lean_object* v_Q_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___redArg(v_Q_32_);
lean_dec(v_Q_32_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim(lean_object* v_motive_34_, uint8_t v_t_35_, lean_object* v_h_36_, lean_object* v_Q_37_){
_start:
{
lean_inc(v_Q_37_);
return v_Q_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim___boxed(lean_object* v_motive_38_, lean_object* v_t_39_, lean_object* v_h_40_, lean_object* v_Q_41_){
_start:
{
uint8_t v_t_boxed_42_; lean_object* v_res_43_; 
v_t_boxed_42_ = lean_unbox(v_t_39_);
v_res_43_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Q_elim(v_motive_38_, v_t_boxed_42_, v_h_40_, v_Q_41_);
lean_dec(v_Q_41_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___redArg(lean_object* v_K_44_){
_start:
{
lean_inc(v_K_44_);
return v_K_44_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___redArg___boxed(lean_object* v_K_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___redArg(v_K_45_);
lean_dec(v_K_45_);
return v_res_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim(lean_object* v_motive_47_, uint8_t v_t_48_, lean_object* v_h_49_, lean_object* v_K_50_){
_start:
{
lean_inc(v_K_50_);
return v_K_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim___boxed(lean_object* v_motive_51_, lean_object* v_t_52_, lean_object* v_h_53_, lean_object* v_K_54_){
_start:
{
uint8_t v_t_boxed_55_; lean_object* v_res_56_; 
v_t_boxed_55_ = lean_unbox(v_t_52_);
v_res_56_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_K_elim(v_motive_51_, v_t_boxed_55_, v_h_53_, v_K_54_);
lean_dec(v_K_54_);
return v_res_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___redArg(lean_object* v_V_57_){
_start:
{
lean_inc(v_V_57_);
return v_V_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___redArg___boxed(lean_object* v_V_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___redArg(v_V_58_);
lean_dec(v_V_58_);
return v_res_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim(lean_object* v_motive_60_, uint8_t v_t_61_, lean_object* v_h_62_, lean_object* v_V_63_){
_start:
{
lean_inc(v_V_63_);
return v_V_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim___boxed(lean_object* v_motive_64_, lean_object* v_t_65_, lean_object* v_h_66_, lean_object* v_V_67_){
_start:
{
uint8_t v_t_boxed_68_; lean_object* v_res_69_; 
v_t_boxed_68_ = lean_unbox(v_t_65_);
v_res_69_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_V_elim(v_motive_64_, v_t_boxed_68_, v_h_66_, v_V_67_);
lean_dec(v_V_67_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___redArg(lean_object* v_A_70_){
_start:
{
lean_inc(v_A_70_);
return v_A_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___redArg___boxed(lean_object* v_A_71_){
_start:
{
lean_object* v_res_72_; 
v_res_72_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___redArg(v_A_71_);
lean_dec(v_A_71_);
return v_res_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim(lean_object* v_motive_73_, uint8_t v_t_74_, lean_object* v_h_75_, lean_object* v_A_76_){
_start:
{
lean_inc(v_A_76_);
return v_A_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim___boxed(lean_object* v_motive_77_, lean_object* v_t_78_, lean_object* v_h_79_, lean_object* v_A_80_){
_start:
{
uint8_t v_t_boxed_81_; lean_object* v_res_82_; 
v_t_boxed_81_ = lean_unbox(v_t_78_);
v_res_82_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_A_elim(v_motive_77_, v_t_boxed_81_, v_h_79_, v_A_80_);
lean_dec(v_A_80_);
return v_res_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___redArg(lean_object* v_Y_83_){
_start:
{
lean_inc(v_Y_83_);
return v_Y_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___redArg___boxed(lean_object* v_Y_84_){
_start:
{
lean_object* v_res_85_; 
v_res_85_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___redArg(v_Y_84_);
lean_dec(v_Y_84_);
return v_res_85_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim(lean_object* v_motive_86_, uint8_t v_t_87_, lean_object* v_h_88_, lean_object* v_Y_89_){
_start:
{
lean_inc(v_Y_89_);
return v_Y_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim___boxed(lean_object* v_motive_90_, lean_object* v_t_91_, lean_object* v_h_92_, lean_object* v_Y_93_){
_start:
{
uint8_t v_t_boxed_94_; lean_object* v_res_95_; 
v_t_boxed_94_ = lean_unbox(v_t_91_);
v_res_95_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_Y_elim(v_motive_90_, v_t_boxed_94_, v_h_92_, v_Y_93_);
lean_dec(v_Y_93_);
return v_res_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___redArg(lean_object* v_v_96_){
_start:
{
lean_inc(v_v_96_);
return v_v_96_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___redArg___boxed(lean_object* v_v_97_){
_start:
{
lean_object* v_res_98_; 
v_res_98_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___redArg(v_v_97_);
lean_dec(v_v_97_);
return v_res_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim(lean_object* v_motive_99_, uint8_t v_t_100_, lean_object* v_h_101_, lean_object* v_v_102_){
_start:
{
lean_inc(v_v_102_);
return v_v_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim___boxed(lean_object* v_motive_103_, lean_object* v_t_104_, lean_object* v_h_105_, lean_object* v_v_106_){
_start:
{
uint8_t v_t_boxed_107_; lean_object* v_res_108_; 
v_t_boxed_107_ = lean_unbox(v_t_104_);
v_res_108_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_v_elim(v_motive_103_, v_t_boxed_107_, v_h_105_, v_v_106_);
lean_dec(v_v_106_);
return v_res_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___redArg(lean_object* v_gY_109_){
_start:
{
lean_inc(v_gY_109_);
return v_gY_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___redArg___boxed(lean_object* v_gY_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___redArg(v_gY_110_);
lean_dec(v_gY_110_);
return v_res_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim(lean_object* v_motive_112_, uint8_t v_t_113_, lean_object* v_h_114_, lean_object* v_gY_115_){
_start:
{
lean_inc(v_gY_115_);
return v_gY_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim___boxed(lean_object* v_motive_116_, lean_object* v_t_117_, lean_object* v_h_118_, lean_object* v_gY_119_){
_start:
{
uint8_t v_t_boxed_120_; lean_object* v_res_121_; 
v_t_boxed_120_ = lean_unbox(v_t_117_);
v_res_121_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gY_elim(v_motive_116_, v_t_boxed_120_, v_h_118_, v_gY_119_);
lean_dec(v_gY_119_);
return v_res_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___redArg(lean_object* v_gA_122_){
_start:
{
lean_inc(v_gA_122_);
return v_gA_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___redArg___boxed(lean_object* v_gA_123_){
_start:
{
lean_object* v_res_124_; 
v_res_124_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___redArg(v_gA_123_);
lean_dec(v_gA_123_);
return v_res_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim(lean_object* v_motive_125_, uint8_t v_t_126_, lean_object* v_h_127_, lean_object* v_gA_128_){
_start:
{
lean_inc(v_gA_128_);
return v_gA_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim___boxed(lean_object* v_motive_129_, lean_object* v_t_130_, lean_object* v_h_131_, lean_object* v_gA_132_){
_start:
{
uint8_t v_t_boxed_133_; lean_object* v_res_134_; 
v_t_boxed_133_ = lean_unbox(v_t_130_);
v_res_134_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gA_elim(v_motive_129_, v_t_boxed_133_, v_h_131_, v_gA_132_);
lean_dec(v_gA_132_);
return v_res_134_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___redArg(lean_object* v_gV_135_){
_start:
{
lean_inc(v_gV_135_);
return v_gV_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___redArg___boxed(lean_object* v_gV_136_){
_start:
{
lean_object* v_res_137_; 
v_res_137_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___redArg(v_gV_136_);
lean_dec(v_gV_136_);
return v_res_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim(lean_object* v_motive_138_, uint8_t v_t_139_, lean_object* v_h_140_, lean_object* v_gV_141_){
_start:
{
lean_inc(v_gV_141_);
return v_gV_141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim___boxed(lean_object* v_motive_142_, lean_object* v_t_143_, lean_object* v_h_144_, lean_object* v_gV_145_){
_start:
{
uint8_t v_t_boxed_146_; lean_object* v_res_147_; 
v_t_boxed_146_ = lean_unbox(v_t_143_);
v_res_147_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gV_elim(v_motive_142_, v_t_boxed_146_, v_h_144_, v_gV_145_);
lean_dec(v_gV_145_);
return v_res_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___redArg(lean_object* v_gQ_148_){
_start:
{
lean_inc(v_gQ_148_);
return v_gQ_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___redArg___boxed(lean_object* v_gQ_149_){
_start:
{
lean_object* v_res_150_; 
v_res_150_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___redArg(v_gQ_149_);
lean_dec(v_gQ_149_);
return v_res_150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim(lean_object* v_motive_151_, uint8_t v_t_152_, lean_object* v_h_153_, lean_object* v_gQ_154_){
_start:
{
lean_inc(v_gQ_154_);
return v_gQ_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim___boxed(lean_object* v_motive_155_, lean_object* v_t_156_, lean_object* v_h_157_, lean_object* v_gQ_158_){
_start:
{
uint8_t v_t_boxed_159_; lean_object* v_res_160_; 
v_t_boxed_159_ = lean_unbox(v_t_156_);
v_res_160_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gQ_elim(v_motive_155_, v_t_boxed_159_, v_h_157_, v_gQ_158_);
lean_dec(v_gQ_158_);
return v_res_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___redArg(lean_object* v_gK_161_){
_start:
{
lean_inc(v_gK_161_);
return v_gK_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___redArg___boxed(lean_object* v_gK_162_){
_start:
{
lean_object* v_res_163_; 
v_res_163_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___redArg(v_gK_162_);
lean_dec(v_gK_162_);
return v_res_163_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim(lean_object* v_motive_164_, uint8_t v_t_165_, lean_object* v_h_166_, lean_object* v_gK_167_){
_start:
{
lean_inc(v_gK_167_);
return v_gK_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim___boxed(lean_object* v_motive_168_, lean_object* v_t_169_, lean_object* v_h_170_, lean_object* v_gK_171_){
_start:
{
uint8_t v_t_boxed_172_; lean_object* v_res_173_; 
v_t_boxed_172_ = lean_unbox(v_t_169_);
v_res_173_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_Prog_Fld_gK_elim(v_motive_168_, v_t_boxed_172_, v_h_170_, v_gK_171_);
lean_dec(v_gK_171_);
return v_res_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___redArg(uint8_t v_x_174_, lean_object* v_h__1_175_, lean_object* v_h__2_176_, lean_object* v_h__3_177_, lean_object* v_h__4_178_, lean_object* v_h__5_179_, lean_object* v_h__6_180_, lean_object* v_h__7_181_){
_start:
{
switch(v_x_174_)
{
case 0:
{
lean_object* v___x_182_; lean_object* v___x_183_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__6_180_);
lean_dec(v_h__5_179_);
lean_dec(v_h__4_178_);
lean_dec(v_h__3_177_);
lean_dec(v_h__2_176_);
v___x_182_ = lean_box(0);
v___x_183_ = lean_apply_1(v_h__1_175_, v___x_182_);
return v___x_183_;
}
case 1:
{
lean_object* v___x_184_; lean_object* v___x_185_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__6_180_);
lean_dec(v_h__5_179_);
lean_dec(v_h__4_178_);
lean_dec(v_h__3_177_);
lean_dec(v_h__1_175_);
v___x_184_ = lean_box(0);
v___x_185_ = lean_apply_1(v_h__2_176_, v___x_184_);
return v___x_185_;
}
case 2:
{
lean_object* v___x_186_; lean_object* v___x_187_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__6_180_);
lean_dec(v_h__5_179_);
lean_dec(v_h__4_178_);
lean_dec(v_h__2_176_);
lean_dec(v_h__1_175_);
v___x_186_ = lean_box(0);
v___x_187_ = lean_apply_1(v_h__3_177_, v___x_186_);
return v___x_187_;
}
case 3:
{
lean_object* v___x_188_; lean_object* v___x_189_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__6_180_);
lean_dec(v_h__5_179_);
lean_dec(v_h__3_177_);
lean_dec(v_h__2_176_);
lean_dec(v_h__1_175_);
v___x_188_ = lean_box(0);
v___x_189_ = lean_apply_1(v_h__4_178_, v___x_188_);
return v___x_189_;
}
case 4:
{
lean_object* v___x_190_; lean_object* v___x_191_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__6_180_);
lean_dec(v_h__4_178_);
lean_dec(v_h__3_177_);
lean_dec(v_h__2_176_);
lean_dec(v_h__1_175_);
v___x_190_ = lean_box(0);
v___x_191_ = lean_apply_1(v_h__5_179_, v___x_190_);
return v___x_191_;
}
case 5:
{
lean_object* v___x_192_; lean_object* v___x_193_; 
lean_dec(v_h__7_181_);
lean_dec(v_h__5_179_);
lean_dec(v_h__4_178_);
lean_dec(v_h__3_177_);
lean_dec(v_h__2_176_);
lean_dec(v_h__1_175_);
v___x_192_ = lean_box(0);
v___x_193_ = lean_apply_1(v_h__6_180_, v___x_192_);
return v___x_193_;
}
default: 
{
lean_object* v___x_194_; lean_object* v___x_195_; 
lean_dec(v_h__6_180_);
lean_dec(v_h__5_179_);
lean_dec(v_h__4_178_);
lean_dec(v_h__3_177_);
lean_dec(v_h__2_176_);
lean_dec(v_h__1_175_);
v___x_194_ = lean_box(v_x_174_);
v___x_195_ = lean_apply_7(v_h__7_181_, v___x_194_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_195_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___redArg___boxed(lean_object* v_x_196_, lean_object* v_h__1_197_, lean_object* v_h__2_198_, lean_object* v_h__3_199_, lean_object* v_h__4_200_, lean_object* v_h__5_201_, lean_object* v_h__6_202_, lean_object* v_h__7_203_){
_start:
{
uint8_t v_x_42__boxed_204_; lean_object* v_res_205_; 
v_x_42__boxed_204_ = lean_unbox(v_x_196_);
v_res_205_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___redArg(v_x_42__boxed_204_, v_h__1_197_, v_h__2_198_, v_h__3_199_, v_h__4_200_, v_h__5_201_, v_h__6_202_, v_h__7_203_);
return v_res_205_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter(lean_object* v_motive_206_, uint8_t v_x_207_, lean_object* v_h__1_208_, lean_object* v_h__2_209_, lean_object* v_h__3_210_, lean_object* v_h__4_211_, lean_object* v_h__5_212_, lean_object* v_h__6_213_, lean_object* v_h__7_214_){
_start:
{
switch(v_x_207_)
{
case 0:
{
lean_object* v___x_215_; lean_object* v___x_216_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
v___x_215_ = lean_box(0);
v___x_216_ = lean_apply_1(v_h__1_208_, v___x_215_);
return v___x_216_;
}
case 1:
{
lean_object* v___x_217_; lean_object* v___x_218_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__1_208_);
v___x_217_ = lean_box(0);
v___x_218_ = lean_apply_1(v_h__2_209_, v___x_217_);
return v___x_218_;
}
case 2:
{
lean_object* v___x_219_; lean_object* v___x_220_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_219_ = lean_box(0);
v___x_220_ = lean_apply_1(v_h__3_210_, v___x_219_);
return v___x_220_;
}
case 3:
{
lean_object* v___x_221_; lean_object* v___x_222_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_221_ = lean_box(0);
v___x_222_ = lean_apply_1(v_h__4_211_, v___x_221_);
return v___x_222_;
}
case 4:
{
lean_object* v___x_223_; lean_object* v___x_224_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__6_213_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_223_ = lean_box(0);
v___x_224_ = lean_apply_1(v_h__5_212_, v___x_223_);
return v___x_224_;
}
case 5:
{
lean_object* v___x_225_; lean_object* v___x_226_; 
lean_dec(v_h__7_214_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_225_ = lean_box(0);
v___x_226_ = lean_apply_1(v_h__6_213_, v___x_225_);
return v___x_226_;
}
default: 
{
lean_object* v___x_227_; lean_object* v___x_228_; 
lean_dec(v_h__6_213_);
lean_dec(v_h__5_212_);
lean_dec(v_h__4_211_);
lean_dec(v_h__3_210_);
lean_dec(v_h__2_209_);
lean_dec(v_h__1_208_);
v___x_227_ = lean_box(v_x_207_);
v___x_228_ = lean_apply_7(v_h__7_214_, v___x_227_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_228_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter___boxed(lean_object* v_motive_229_, lean_object* v_x_230_, lean_object* v_h__1_231_, lean_object* v_h__2_232_, lean_object* v_h__3_233_, lean_object* v_h__4_234_, lean_object* v_h__5_235_, lean_object* v_h__6_236_, lean_object* v_h__7_237_){
_start:
{
uint8_t v_x_73__boxed_238_; lean_object* v_res_239_; 
v_x_73__boxed_238_ = lean_unbox(v_x_230_);
v_res_239_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_Fld_InRange_match__1_splitter(v_motive_229_, v_x_73__boxed_238_, v_h__1_231_, v_h__2_232_, v_h__3_233_, v_h__4_234_, v_h__5_235_, v_h__6_236_, v_h__7_237_);
return v_res_239_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___redArg(uint8_t v_x_240_, lean_object* v_x_241_, lean_object* v_x_242_, lean_object* v_h__1_243_, lean_object* v_h__2_244_, lean_object* v_h__3_245_, lean_object* v_h__4_246_, lean_object* v_h__5_247_, lean_object* v_h__6_248_, lean_object* v_h__7_249_, lean_object* v_h__8_250_, lean_object* v_h__9_251_, lean_object* v_h__10_252_, lean_object* v_h__11_253_){
_start:
{
switch(v_x_240_)
{
case 0:
{
lean_object* v___x_254_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
v___x_254_ = lean_apply_2(v_h__1_243_, v_x_241_, v_x_242_);
return v___x_254_;
}
case 1:
{
lean_object* v___x_255_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__1_243_);
v___x_255_ = lean_apply_2(v_h__2_244_, v_x_241_, v_x_242_);
return v___x_255_;
}
case 2:
{
lean_object* v___x_256_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_256_ = lean_apply_2(v_h__3_245_, v_x_241_, v_x_242_);
return v___x_256_;
}
case 3:
{
lean_object* v___x_257_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_257_ = lean_apply_2(v_h__4_246_, v_x_241_, v_x_242_);
return v___x_257_;
}
case 4:
{
lean_object* v___x_258_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_258_ = lean_apply_2(v_h__5_247_, v_x_241_, v_x_242_);
return v___x_258_;
}
case 5:
{
lean_object* v___x_259_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_259_ = lean_apply_2(v_h__6_248_, v_x_241_, v_x_242_);
return v___x_259_;
}
case 6:
{
lean_object* v___x_260_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_260_ = lean_apply_2(v_h__7_249_, v_x_241_, v_x_242_);
return v___x_260_;
}
case 7:
{
lean_object* v___x_261_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_261_ = lean_apply_2(v_h__8_250_, v_x_241_, v_x_242_);
return v___x_261_;
}
case 8:
{
lean_object* v___x_262_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__10_252_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_262_ = lean_apply_2(v_h__9_251_, v_x_241_, v_x_242_);
return v___x_262_;
}
case 9:
{
lean_object* v___x_263_; 
lean_dec(v_h__11_253_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_263_ = lean_apply_2(v_h__10_252_, v_x_241_, v_x_242_);
return v___x_263_;
}
default: 
{
lean_object* v___x_264_; 
lean_dec(v_h__10_252_);
lean_dec(v_h__9_251_);
lean_dec(v_h__8_250_);
lean_dec(v_h__7_249_);
lean_dec(v_h__6_248_);
lean_dec(v_h__5_247_);
lean_dec(v_h__4_246_);
lean_dec(v_h__3_245_);
lean_dec(v_h__2_244_);
lean_dec(v_h__1_243_);
v___x_264_ = lean_apply_2(v_h__11_253_, v_x_241_, v_x_242_);
return v___x_264_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___redArg___boxed(lean_object* v_x_265_, lean_object* v_x_266_, lean_object* v_x_267_, lean_object* v_h__1_268_, lean_object* v_h__2_269_, lean_object* v_h__3_270_, lean_object* v_h__4_271_, lean_object* v_h__5_272_, lean_object* v_h__6_273_, lean_object* v_h__7_274_, lean_object* v_h__8_275_, lean_object* v_h__9_276_, lean_object* v_h__10_277_, lean_object* v_h__11_278_){
_start:
{
uint8_t v_x_77__boxed_279_; lean_object* v_res_280_; 
v_x_77__boxed_279_ = lean_unbox(v_x_265_);
v_res_280_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___redArg(v_x_77__boxed_279_, v_x_266_, v_x_267_, v_h__1_268_, v_h__2_269_, v_h__3_270_, v_h__4_271_, v_h__5_272_, v_h__6_273_, v_h__7_274_, v_h__8_275_, v_h__9_276_, v_h__10_277_, v_h__11_278_);
return v_res_280_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter(lean_object* v_S_281_, lean_object* v_n_282_, lean_object* v_motive_283_, uint8_t v_x_284_, lean_object* v_x_285_, lean_object* v_x_286_, lean_object* v_h__1_287_, lean_object* v_h__2_288_, lean_object* v_h__3_289_, lean_object* v_h__4_290_, lean_object* v_h__5_291_, lean_object* v_h__6_292_, lean_object* v_h__7_293_, lean_object* v_h__8_294_, lean_object* v_h__9_295_, lean_object* v_h__10_296_, lean_object* v_h__11_297_){
_start:
{
switch(v_x_284_)
{
case 0:
{
lean_object* v___x_298_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
v___x_298_ = lean_apply_2(v_h__1_287_, v_x_285_, v_x_286_);
return v___x_298_;
}
case 1:
{
lean_object* v___x_299_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__1_287_);
v___x_299_ = lean_apply_2(v_h__2_288_, v_x_285_, v_x_286_);
return v___x_299_;
}
case 2:
{
lean_object* v___x_300_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_300_ = lean_apply_2(v_h__3_289_, v_x_285_, v_x_286_);
return v___x_300_;
}
case 3:
{
lean_object* v___x_301_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_301_ = lean_apply_2(v_h__4_290_, v_x_285_, v_x_286_);
return v___x_301_;
}
case 4:
{
lean_object* v___x_302_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_302_ = lean_apply_2(v_h__5_291_, v_x_285_, v_x_286_);
return v___x_302_;
}
case 5:
{
lean_object* v___x_303_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_303_ = lean_apply_2(v_h__6_292_, v_x_285_, v_x_286_);
return v___x_303_;
}
case 6:
{
lean_object* v___x_304_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_304_ = lean_apply_2(v_h__7_293_, v_x_285_, v_x_286_);
return v___x_304_;
}
case 7:
{
lean_object* v___x_305_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_305_ = lean_apply_2(v_h__8_294_, v_x_285_, v_x_286_);
return v___x_305_;
}
case 8:
{
lean_object* v___x_306_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__10_296_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_306_ = lean_apply_2(v_h__9_295_, v_x_285_, v_x_286_);
return v___x_306_;
}
case 9:
{
lean_object* v___x_307_; 
lean_dec(v_h__11_297_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_307_ = lean_apply_2(v_h__10_296_, v_x_285_, v_x_286_);
return v___x_307_;
}
default: 
{
lean_object* v___x_308_; 
lean_dec(v_h__10_296_);
lean_dec(v_h__9_295_);
lean_dec(v_h__8_294_);
lean_dec(v_h__7_293_);
lean_dec(v_h__6_292_);
lean_dec(v_h__5_291_);
lean_dec(v_h__4_290_);
lean_dec(v_h__3_289_);
lean_dec(v_h__2_288_);
lean_dec(v_h__1_287_);
v___x_308_ = lean_apply_2(v_h__11_297_, v_x_285_, v_x_286_);
return v___x_308_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter___boxed(lean_object** _args){
lean_object* v_S_309_ = _args[0];
lean_object* v_n_310_ = _args[1];
lean_object* v_motive_311_ = _args[2];
lean_object* v_x_312_ = _args[3];
lean_object* v_x_313_ = _args[4];
lean_object* v_x_314_ = _args[5];
lean_object* v_h__1_315_ = _args[6];
lean_object* v_h__2_316_ = _args[7];
lean_object* v_h__3_317_ = _args[8];
lean_object* v_h__4_318_ = _args[9];
lean_object* v_h__5_319_ = _args[10];
lean_object* v_h__6_320_ = _args[11];
lean_object* v_h__7_321_ = _args[12];
lean_object* v_h__8_322_ = _args[13];
lean_object* v_h__9_323_ = _args[14];
lean_object* v_h__10_324_ = _args[15];
lean_object* v_h__11_325_ = _args[16];
_start:
{
uint8_t v_x_108__boxed_326_; lean_object* v_res_327_; 
v_x_108__boxed_326_ = lean_unbox(v_x_312_);
v_res_327_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionAdam_Limit_0__TensorEngine_Programs_AttentionAdam_Prog_fldW_match__1_splitter(v_S_309_, v_n_310_, v_motive_311_, v_x_108__boxed_326_, v_x_313_, v_x_314_, v_h__1_315_, v_h__2_316_, v_h__3_317_, v_h__4_318_, v_h__5_319_, v_h__6_320_, v_h__7_321_, v_h__8_322_, v_h__9_323_, v_h__10_324_, v_h__11_325_);
lean_dec(v_n_310_);
lean_dec(v_S_309_);
return v_res_327_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_CloseInd(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Exec(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MomLim(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Limit(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_CloseInd(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_Exec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MomLim(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
