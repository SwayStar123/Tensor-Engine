// Lean compiler output
// Module: TensorEngine.Proofs.TrainingNoAtom.AdamFrozen
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Training.AdamT public import TensorEngine.Proofs.TrainingNoAtom.AdamCoord public import TensorEngine.Proofs.TrainingNoAtom.State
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__0(lean_object* v_z_1_, lean_object* v_d_2_, lean_object* v_w_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___f_7_; 
v___x_5_ = lean_apply_1(v_z_1_, v_d_2_);
v___x_6_ = lean_apply_1(v_w_3_, v_j_4_);
v___f_7_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_7_, 0, v___x_5_);
lean_closure_set(v___f_7_, 1, v___x_6_);
return v___f_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__1(lean_object* v_w_8_, lean_object* v_z_9_, lean_object* v_j_10_){
_start:
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___f_13_; 
lean_inc(v_j_10_);
v___x_11_ = lean_apply_1(v_w_8_, v_j_10_);
v___x_12_ = lean_apply_1(v_z_9_, v_j_10_);
v___f_13_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_13_, 0, v___x_11_);
lean_closure_set(v___f_13_, 1, v___x_12_);
return v___f_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw(lean_object* v_d_14_, lean_object* v_w_15_, lean_object* v_z_16_, lean_object* v_a_17_){
_start:
{
lean_object* v___f_18_; lean_object* v___f_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
lean_inc(v_w_15_);
lean_inc_n(v_d_14_, 2);
lean_inc(v_z_16_);
v___f_18_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__0), 4, 3);
lean_closure_set(v___f_18_, 0, v_z_16_);
lean_closure_set(v___f_18_, 1, v_d_14_);
lean_closure_set(v___f_18_, 2, v_w_15_);
v___f_19_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_Kw___lam__1), 3, 2);
lean_closure_set(v___f_19_, 0, v_w_15_);
lean_closure_set(v___f_19_, 1, v_z_16_);
v___x_20_ = l_List_finRange(v_d_14_);
v___x_21_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_20_, v___f_19_);
v___x_22_ = lp_mathlib_Fin_snoc___redArg(v_d_14_, v___f_18_, v___x_21_, v_a_17_);
lean_dec(v___x_21_);
lean_dec(v_d_14_);
return v___x_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0(lean_object* v_x_23_){
_start:
{
lean_object* v___x_24_; 
v___x_24_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0___boxed(lean_object* v_x_25_){
_start:
{
lean_object* v_res_26_; 
v_res_26_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___lam__0(v_x_25_);
lean_dec(v_x_25_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg(lean_object* v_x_28_){
_start:
{
lean_object* v___f_29_; lean_object* v___x_30_; 
v___f_29_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg___closed__0));
v___x_30_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_30_, 0, v_x_28_);
lean_ctor_set(v___x_30_, 1, v___f_29_);
lean_ctor_set(v___x_30_, 2, v___f_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0(lean_object* v_d_31_, lean_object* v_x_32_){
_start:
{
lean_object* v___x_33_; 
v___x_33_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___redArg(v_x_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0___boxed(lean_object* v_d_34_, lean_object* v_x_35_){
_start:
{
lean_object* v_res_36_; 
v_res_36_ = lp_TensorEngine_TensorEngine_Programs_TrainNoAtom_fz0(v_d_34_, v_x_35_);
lean_dec(v_d_34_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___redArg(lean_object* v_x_37_, lean_object* v_h__1_38_, lean_object* v_h__2_39_){
_start:
{
lean_object* v_zero_40_; uint8_t v_isZero_41_; 
v_zero_40_ = lean_unsigned_to_nat(0u);
v_isZero_41_ = lean_nat_dec_eq(v_x_37_, v_zero_40_);
if (v_isZero_41_ == 1)
{
lean_object* v___x_42_; lean_object* v___x_43_; 
lean_dec(v_h__2_39_);
v___x_42_ = lean_box(0);
v___x_43_ = lean_apply_1(v_h__1_38_, v___x_42_);
return v___x_43_;
}
else
{
lean_object* v_one_44_; lean_object* v_n_45_; lean_object* v___x_46_; 
lean_dec(v_h__1_38_);
v_one_44_ = lean_unsigned_to_nat(1u);
v_n_45_ = lean_nat_sub(v_x_37_, v_one_44_);
v___x_46_ = lean_apply_1(v_h__2_39_, v_n_45_);
return v___x_46_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___redArg___boxed(lean_object* v_x_47_, lean_object* v_h__1_48_, lean_object* v_h__2_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___redArg(v_x_47_, v_h__1_48_, v_h__2_49_);
lean_dec(v_x_47_);
return v_res_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter(lean_object* v_motive_51_, lean_object* v_x_52_, lean_object* v_h__1_53_, lean_object* v_h__2_54_){
_start:
{
lean_object* v_zero_55_; uint8_t v_isZero_56_; 
v_zero_55_ = lean_unsigned_to_nat(0u);
v_isZero_56_ = lean_nat_dec_eq(v_x_52_, v_zero_55_);
if (v_isZero_56_ == 1)
{
lean_object* v___x_57_; lean_object* v___x_58_; 
lean_dec(v_h__2_54_);
v___x_57_ = lean_box(0);
v___x_58_ = lean_apply_1(v_h__1_53_, v___x_57_);
return v___x_58_;
}
else
{
lean_object* v_one_59_; lean_object* v_n_60_; lean_object* v___x_61_; 
lean_dec(v_h__1_53_);
v_one_59_ = lean_unsigned_to_nat(1u);
v_n_60_ = lean_nat_sub(v_x_52_, v_one_59_);
v___x_61_ = lean_apply_1(v_h__2_54_, v_n_60_);
return v___x_61_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter___boxed(lean_object* v_motive_62_, lean_object* v_x_63_, lean_object* v_h__1_64_, lean_object* v_h__2_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine___private_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen_0__TensorEngine_Programs_TrainNoAtom_fz_match__1_splitter(v_motive_62_, v_x_63_, v_h__1_64_, v_h__2_65_);
lean_dec(v_x_63_);
return v_res_66_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_AdamT(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamCoord(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_State(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamFrozen(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Training_AdamT(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_AdamCoord(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_TrainingNoAtom_State(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
