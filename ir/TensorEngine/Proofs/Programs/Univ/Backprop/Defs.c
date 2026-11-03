// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Backprop.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps public import TensorEngine.Proofs.Programs.Univ.Apriori.Program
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
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rd(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rd___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_trB(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_trB___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_00_u03c3B(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_00_u03c3B___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rd(lean_object* v_j_1_, lean_object* v_u_2_, lean_object* v_a_3_){
_start:
{
uint8_t v___x_4_; 
v___x_4_ = lean_nat_dec_lt(v_a_3_, v_j_1_);
if (v___x_4_ == 0)
{
lean_object* v___x_5_; 
lean_dec(v_a_3_);
lean_dec(v_u_2_);
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_5_;
}
else
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_u_2_, v_a_3_);
return v___x_6_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_rd___boxed(lean_object* v_j_7_, lean_object* v_u_8_, lean_object* v_a_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_Univ_rd(v_j_7_, v_u_8_, v_a_9_);
lean_dec(v_j_7_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg(lean_object* v_K_11_, lean_object* v_mat_12_, lean_object* v_j_13_){
_start:
{
uint8_t v___x_14_; 
v___x_14_ = lean_nat_dec_lt(v_j_13_, v_K_11_);
if (v___x_14_ == 0)
{
lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_15_ = lean_unsigned_to_nat(2u);
v___x_16_ = lean_nat_mul(v___x_15_, v_K_11_);
v___x_17_ = lean_unsigned_to_nat(1u);
v___x_18_ = lean_nat_sub(v___x_16_, v___x_17_);
lean_dec(v___x_16_);
v___x_19_ = lean_nat_sub(v___x_18_, v_j_13_);
lean_dec(v_j_13_);
lean_dec(v___x_18_);
v___x_20_ = lean_apply_1(v_mat_12_, v___x_19_);
return v___x_20_;
}
else
{
lean_object* v___x_21_; 
v___x_21_ = lean_apply_1(v_mat_12_, v_j_13_);
return v___x_21_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg___boxed(lean_object* v_K_22_, lean_object* v_mat_23_, lean_object* v_j_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg(v_K_22_, v_mat_23_, v_j_24_);
lean_dec(v_K_22_);
return v_res_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB(lean_object* v_M_26_, lean_object* v_K_27_, lean_object* v_mat_28_, lean_object* v_j_29_){
_start:
{
lean_object* v___x_30_; 
v___x_30_ = lp_TensorEngine_TensorEngine_Programs_Univ_matB___redArg(v_K_27_, v_mat_28_, v_j_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_matB___boxed(lean_object* v_M_31_, lean_object* v_K_32_, lean_object* v_mat_33_, lean_object* v_j_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Programs_Univ_matB(v_M_31_, v_K_32_, v_mat_33_, v_j_34_);
lean_dec(v_K_32_);
lean_dec(v_M_31_);
return v_res_35_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_trB(lean_object* v_K_36_, lean_object* v_tr_37_, lean_object* v_j_38_){
_start:
{
uint8_t v___x_39_; 
v___x_39_ = lean_nat_dec_lt(v_j_38_, v_K_36_);
if (v___x_39_ == 0)
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; uint8_t v___x_46_; 
v___x_40_ = lean_unsigned_to_nat(2u);
v___x_41_ = lean_nat_mul(v___x_40_, v_K_36_);
v___x_42_ = lean_unsigned_to_nat(1u);
v___x_43_ = lean_nat_sub(v___x_41_, v___x_42_);
lean_dec(v___x_41_);
v___x_44_ = lean_nat_sub(v___x_43_, v_j_38_);
lean_dec(v_j_38_);
lean_dec(v___x_43_);
v___x_45_ = lean_apply_1(v_tr_37_, v___x_44_);
v___x_46_ = lean_unbox(v___x_45_);
if (v___x_46_ == 0)
{
uint8_t v___x_47_; 
v___x_47_ = 1;
return v___x_47_;
}
else
{
return v___x_39_;
}
}
else
{
lean_object* v___x_48_; uint8_t v___x_49_; 
v___x_48_ = lean_apply_1(v_tr_37_, v_j_38_);
v___x_49_ = lean_unbox(v___x_48_);
return v___x_49_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_trB___boxed(lean_object* v_K_50_, lean_object* v_tr_51_, lean_object* v_j_52_){
_start:
{
uint8_t v_res_53_; lean_object* v_r_54_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Programs_Univ_trB(v_K_50_, v_tr_51_, v_j_52_);
lean_dec(v_K_50_);
v_r_54_ = lean_box(v_res_53_);
return v_r_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_00_u03c3B(lean_object* v_K_55_, lean_object* v_00_u03c3_56_, lean_object* v_j_57_){
_start:
{
uint8_t v___x_58_; 
v___x_58_ = lean_nat_dec_lt(v_j_57_, v_K_55_);
if (v___x_58_ == 0)
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_59_ = lean_unsigned_to_nat(2u);
v___x_60_ = lean_nat_mul(v___x_59_, v_K_55_);
v___x_61_ = lean_unsigned_to_nat(1u);
v___x_62_ = lean_nat_sub(v___x_60_, v___x_61_);
lean_dec(v___x_60_);
v___x_63_ = lean_nat_sub(v___x_62_, v_j_57_);
lean_dec(v_j_57_);
lean_dec(v___x_62_);
v___x_64_ = lean_apply_1(v_00_u03c3_56_, v___x_63_);
return v___x_64_;
}
else
{
lean_object* v___x_65_; 
v___x_65_ = lean_apply_1(v_00_u03c3_56_, v_j_57_);
return v___x_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_00_u03c3B___boxed(lean_object* v_K_66_, lean_object* v_00_u03c3_67_, lean_object* v_j_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Programs_Univ_00_u03c3B(v_K_66_, v_00_u03c3_67_, v_j_68_);
lean_dec(v_K_66_);
return v_res_69_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_PolyOps(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Backprop_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_PolyOps(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
