// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Apriori.Program
// Imports: public import Init public meta import Init public import TensorEngine.OpsReal public import TensorEngine.Proofs.Programs.Transpose.Defs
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT___redArg(lean_object* v_mat_1_, lean_object* v_tr_2_, lean_object* v_k_3_, lean_object* v_00_u03b1_4_, lean_object* v_00_u03b2_5_){
_start:
{
lean_object* v___x_6_; uint8_t v___x_7_; 
lean_inc(v_k_3_);
v___x_6_ = lean_apply_1(v_tr_2_, v_k_3_);
v___x_7_ = lean_unbox(v___x_6_);
if (v___x_7_ == 0)
{
lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_8_ = lean_apply_1(v_mat_1_, v_k_3_);
v___x_9_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_9_, 0, v_00_u03b1_4_);
lean_ctor_set(v___x_9_, 1, v_00_u03b2_5_);
v___x_10_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_8_);
lean_ctor_set(v___x_10_, 1, v___x_9_);
return v___x_10_;
}
else
{
lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; 
v___x_11_ = lean_apply_1(v_mat_1_, v_k_3_);
v___x_12_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_12_, 0, v_00_u03b2_5_);
lean_ctor_set(v___x_12_, 1, v_00_u03b1_4_);
v___x_13_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_13_, 0, v___x_11_);
lean_ctor_set(v___x_13_, 1, v___x_12_);
return v___x_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT(lean_object* v_M_14_, lean_object* v_mat_15_, lean_object* v_tr_16_, lean_object* v_k_17_, lean_object* v_n_18_, lean_object* v_00_u03b1_19_, lean_object* v_00_u03b2_20_){
_start:
{
lean_object* v___x_21_; 
v___x_21_ = lp_TensorEngine_TensorEngine_Programs_Univ_entryT___redArg(v_mat_15_, v_tr_16_, v_k_17_, v_00_u03b1_19_, v_00_u03b2_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_entryT___boxed(lean_object* v_M_22_, lean_object* v_mat_23_, lean_object* v_tr_24_, lean_object* v_k_25_, lean_object* v_n_26_, lean_object* v_00_u03b1_27_, lean_object* v_00_u03b2_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_TensorEngine_Programs_Univ_entryT(v_M_22_, v_mat_23_, v_tr_24_, v_k_25_, v_n_26_, v_00_u03b1_27_, v_00_u03b2_28_);
lean_dec(v_n_26_);
lean_dec(v_M_22_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(lean_object* v_x_30_, lean_object* v_h__1_31_, lean_object* v_h__2_32_){
_start:
{
lean_object* v_zero_33_; uint8_t v_isZero_34_; 
v_zero_33_ = lean_unsigned_to_nat(0u);
v_isZero_34_ = lean_nat_dec_eq(v_x_30_, v_zero_33_);
if (v_isZero_34_ == 1)
{
lean_object* v___x_35_; lean_object* v___x_36_; 
lean_dec(v_h__2_32_);
v___x_35_ = lean_box(0);
v___x_36_ = lean_apply_1(v_h__1_31_, v___x_35_);
return v___x_36_;
}
else
{
lean_object* v_one_37_; lean_object* v_n_38_; lean_object* v___x_39_; 
lean_dec(v_h__1_31_);
v_one_37_ = lean_unsigned_to_nat(1u);
v_n_38_ = lean_nat_sub(v_x_30_, v_one_37_);
v___x_39_ = lean_apply_1(v_h__2_32_, v_n_38_);
return v___x_39_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_40_, lean_object* v_h__1_41_, lean_object* v_h__2_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___redArg(v_x_40_, v_h__1_41_, v_h__2_42_);
lean_dec(v_x_40_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter(lean_object* v_motive_44_, lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
lean_object* v_zero_48_; uint8_t v_isZero_49_; 
v_zero_48_ = lean_unsigned_to_nat(0u);
v_isZero_49_ = lean_nat_dec_eq(v_x_45_, v_zero_48_);
if (v_isZero_49_ == 1)
{
lean_object* v___x_50_; lean_object* v___x_51_; 
lean_dec(v_h__2_47_);
v___x_50_ = lean_box(0);
v___x_51_ = lean_apply_1(v_h__1_46_, v___x_50_);
return v___x_51_;
}
else
{
lean_object* v_one_52_; lean_object* v_n_53_; lean_object* v___x_54_; 
lean_dec(v_h__1_46_);
v_one_52_ = lean_unsigned_to_nat(1u);
v_n_53_ = lean_nat_sub(v_x_45_, v_one_52_);
v___x_54_ = lean_apply_1(v_h__2_47_, v_n_53_);
return v___x_54_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter___boxed(lean_object* v_motive_55_, lean_object* v_x_56_, lean_object* v_h__1_57_, lean_object* v_h__2_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Univ_Apriori_Program_0__TensorEngine_Programs_gvarsT_match__1_splitter(v_motive_55_, v_x_56_, v_h__1_57_, v_h__2_58_);
lean_dec(v_x_56_);
return v_res_59_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_OpsReal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
