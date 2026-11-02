// Lean compiler output
// Module: TensorEngine.Proofs.TrainingNoAtom.State
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Training.Defs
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
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_pack(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_pack___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_pack(lean_object* v_d_1_, lean_object* v_u_2_, lean_object* v_v_3_, lean_object* v_i_4_){
_start:
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Fin_snoc___redArg(v_d_1_, v_u_2_, v_v_3_, v_i_4_);
return v___x_5_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_pack___boxed(lean_object* v_d_6_, lean_object* v_u_7_, lean_object* v_v_8_, lean_object* v_i_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_pack(v_d_6_, v_u_7_, v_v_8_, v_i_9_);
lean_dec(v_v_8_);
lean_dec(v_d_6_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___redArg(lean_object* v_x_11_, lean_object* v_x_12_, lean_object* v_x_13_, lean_object* v_h__1_14_, lean_object* v_h__2_15_){
_start:
{
lean_object* v_zero_16_; uint8_t v_isZero_17_; 
v_zero_16_ = lean_unsigned_to_nat(0u);
v_isZero_17_ = lean_nat_dec_eq(v_x_11_, v_zero_16_);
if (v_isZero_17_ == 1)
{
lean_object* v___x_18_; 
lean_dec(v_h__2_15_);
v___x_18_ = lean_apply_2(v_h__1_14_, v_x_12_, v_x_13_);
return v___x_18_;
}
else
{
lean_object* v_one_19_; lean_object* v_n_20_; lean_object* v___x_21_; 
lean_dec(v_h__1_14_);
v_one_19_ = lean_unsigned_to_nat(1u);
v_n_20_ = lean_nat_sub(v_x_11_, v_one_19_);
v___x_21_ = lean_apply_3(v_h__2_15_, v_n_20_, v_x_12_, v_x_13_);
return v___x_21_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___redArg___boxed(lean_object* v_x_22_, lean_object* v_x_23_, lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_){
_start:
{
lean_object* v_res_27_; 
v_res_27_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___redArg(v_x_22_, v_x_23_, v_x_24_, v_h__1_25_, v_h__2_26_);
lean_dec(v_x_22_);
return v_res_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter(lean_object* v_d_28_, lean_object* v_motive_29_, lean_object* v_x_30_, lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_, lean_object* v_h__2_34_){
_start:
{
lean_object* v_zero_35_; uint8_t v_isZero_36_; 
v_zero_35_ = lean_unsigned_to_nat(0u);
v_isZero_36_ = lean_nat_dec_eq(v_x_30_, v_zero_35_);
if (v_isZero_36_ == 1)
{
lean_object* v___x_37_; 
lean_dec(v_h__2_34_);
v___x_37_ = lean_apply_2(v_h__1_33_, v_x_31_, v_x_32_);
return v___x_37_;
}
else
{
lean_object* v_one_38_; lean_object* v_n_39_; lean_object* v___x_40_; 
lean_dec(v_h__1_33_);
v_one_38_ = lean_unsigned_to_nat(1u);
v_n_39_ = lean_nat_sub(v_x_30_, v_one_38_);
v___x_40_ = lean_apply_3(v_h__2_34_, v_n_39_, v_x_31_, v_x_32_);
return v___x_40_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter___boxed(lean_object* v_d_41_, lean_object* v_motive_42_, lean_object* v_x_43_, lean_object* v_x_44_, lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_State_0__TensorEngine_Programs_Training_rs_match__1_splitter(v_d_41_, v_motive_42_, v_x_43_, v_x_44_, v_x_45_, v_h__1_46_, v_h__2_47_);
lean_dec(v_x_43_);
lean_dec(v_d_41_);
return v_res_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__0(lean_object* v_z_49_, lean_object* v_d_50_, lean_object* v_w_51_, lean_object* v_00_u03b7_52_, lean_object* v_j_53_){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___f_57_; lean_object* v___f_58_; lean_object* v___f_59_; lean_object* v___f_60_; 
lean_inc(v_z_49_);
lean_inc(v_j_53_);
v___x_54_ = lean_apply_1(v_z_49_, v_j_53_);
v___x_55_ = lean_apply_1(v_z_49_, v_d_50_);
v___x_56_ = lean_apply_1(v_w_51_, v_j_53_);
v___f_57_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_57_, 0, v___x_55_);
lean_closure_set(v___f_57_, 1, v___x_56_);
v___f_58_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_58_, 0, v_00_u03b7_52_);
lean_closure_set(v___f_58_, 1, v___f_57_);
v___f_59_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_59_, 0, v___f_58_);
v___f_60_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_60_, 0, v___x_54_);
lean_closure_set(v___f_60_, 1, v___f_59_);
return v___f_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__1(lean_object* v_w_61_, lean_object* v_z_62_, lean_object* v_j_63_){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___f_66_; 
lean_inc(v_j_63_);
v___x_64_ = lean_apply_1(v_w_61_, v_j_63_);
v___x_65_ = lean_apply_1(v_z_62_, v_j_63_);
v___f_66_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_66_, 0, v___x_64_);
lean_closure_set(v___f_66_, 1, v___x_65_);
return v___f_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__2(lean_object* v_d_67_, lean_object* v_w_68_, lean_object* v_00_u03b7_69_, lean_object* v_z_70_, lean_object* v___y_71_){
_start:
{
lean_object* v___f_72_; lean_object* v___f_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___f_77_; lean_object* v___f_78_; lean_object* v___f_79_; lean_object* v___x_80_; 
lean_inc(v_00_u03b7_69_);
lean_inc(v_w_68_);
lean_inc_n(v_d_67_, 3);
lean_inc_n(v_z_70_, 2);
v___f_72_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__0), 5, 4);
lean_closure_set(v___f_72_, 0, v_z_70_);
lean_closure_set(v___f_72_, 1, v_d_67_);
lean_closure_set(v___f_72_, 2, v_w_68_);
lean_closure_set(v___f_72_, 3, v_00_u03b7_69_);
v___f_73_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__1), 3, 2);
lean_closure_set(v___f_73_, 0, v_w_68_);
lean_closure_set(v___f_73_, 1, v_z_70_);
v___x_74_ = lean_apply_1(v_z_70_, v_d_67_);
v___x_75_ = l_List_finRange(v_d_67_);
v___x_76_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_75_, v___f_73_);
v___f_77_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_77_, 0, v_00_u03b7_69_);
lean_closure_set(v___f_77_, 1, v___x_76_);
v___f_78_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_78_, 0, v___f_77_);
v___f_79_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_79_, 0, v___x_74_);
lean_closure_set(v___f_79_, 1, v___f_78_);
v___x_80_ = lp_mathlib_Fin_snoc___redArg(v_d_67_, v___f_72_, v___f_79_, v___y_71_);
lean_dec_ref(v___f_79_);
lean_dec(v_d_67_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw(lean_object* v_d_81_, lean_object* v_00_u03b7_82_, lean_object* v_w_83_){
_start:
{
lean_object* v___f_84_; 
v___f_84_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Lw___lam__2), 5, 3);
lean_closure_set(v___f_84_, 0, v_d_81_);
lean_closure_set(v___f_84_, 1, v_w_83_);
lean_closure_set(v___f_84_, 2, v_00_u03b7_82_);
return v___f_84_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_State(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
