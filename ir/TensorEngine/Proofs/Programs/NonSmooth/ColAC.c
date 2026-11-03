// Lean compiler output
// Module: TensorEngine.Proofs.Programs.NonSmooth.ColAC
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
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
lean_object* lp_TensorEngine_TensorEngine_Programs_initCol___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___lam__0(lean_object* v_a_1_, lean_object* v_n_2_, lean_object* v_i_3_){
_start:
{
lean_object* v___x_4_; 
v___x_4_ = lean_apply_2(v_a_1_, v_i_3_, v_n_2_);
return v___x_4_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___boxed(lean_object* v_n_5_, lean_object* v_F_6_, lean_object* v_x_7_, lean_object* v_a_8_, lean_object* v_a_9_){
_start:
{
lean_object* v_res_10_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow(v_n_5_, v_F_6_, v_x_7_, v_a_8_, v_a_9_);
lean_dec(v_x_7_);
return v_res_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow(lean_object* v_n_11_, lean_object* v_F_12_, lean_object* v_x_13_, lean_object* v_a_14_, lean_object* v_a_15_){
_start:
{
lean_object* v_zero_16_; uint8_t v_isZero_17_; lean_object* v_one_18_; lean_object* v_n_19_; lean_object* v___f_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v_zero_16_ = lean_unsigned_to_nat(0u);
v_isZero_17_ = lean_nat_dec_eq(v_x_13_, v_zero_16_);
v_one_18_ = lean_unsigned_to_nat(1u);
v_n_19_ = lean_nat_sub(v_x_13_, v_one_18_);
lean_inc_n(v_n_19_, 4);
lean_inc(v_a_14_);
v___f_20_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___lam__0), 3, 2);
lean_closure_set(v___f_20_, 0, v_a_14_);
lean_closure_set(v___f_20_, 1, v_n_19_);
lean_inc(v_n_11_);
v___x_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_initCol___boxed), 5, 3);
lean_closure_set(v___x_21_, 0, v_n_11_);
lean_closure_set(v___x_21_, 1, v_n_19_);
lean_closure_set(v___x_21_, 2, v_a_14_);
lean_inc_ref(v___x_21_);
lean_inc(v_F_12_);
v___x_22_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_GenX_NonSmooth_colRow___boxed), 5, 4);
lean_closure_set(v___x_22_, 0, v_n_11_);
lean_closure_set(v___x_22_, 1, v_F_12_);
lean_closure_set(v___x_22_, 2, v_n_19_);
lean_closure_set(v___x_22_, 3, v___x_21_);
lean_inc_ref(v___x_22_);
v___x_23_ = lean_apply_4(v_F_12_, v_n_19_, v___x_21_, v___x_22_, v___f_20_);
v___x_24_ = lp_mathlib_Fin_snoc___redArg(v_n_19_, v___x_22_, v___x_23_, v_a_15_);
lean_dec(v___x_23_);
lean_dec(v_n_19_);
return v___x_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___redArg(lean_object* v_x_25_, lean_object* v_h__1_26_, lean_object* v_h__2_27_){
_start:
{
lean_object* v_zero_28_; uint8_t v_isZero_29_; 
v_zero_28_ = lean_unsigned_to_nat(0u);
v_isZero_29_ = lean_nat_dec_eq(v_x_25_, v_zero_28_);
if (v_isZero_29_ == 1)
{
lean_object* v___x_30_; lean_object* v___x_31_; 
lean_dec(v_h__2_27_);
v___x_30_ = lean_box(0);
v___x_31_ = lean_apply_1(v_h__1_26_, v___x_30_);
return v___x_31_;
}
else
{
lean_object* v_one_32_; lean_object* v_n_33_; lean_object* v___x_34_; 
lean_dec(v_h__1_26_);
v_one_32_ = lean_unsigned_to_nat(1u);
v_n_33_ = lean_nat_sub(v_x_25_, v_one_32_);
v___x_34_ = lean_apply_1(v_h__2_27_, v_n_33_);
return v___x_34_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___redArg___boxed(lean_object* v_x_35_, lean_object* v_h__1_36_, lean_object* v_h__2_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___redArg(v_x_35_, v_h__1_36_, v_h__2_37_);
lean_dec(v_x_35_);
return v_res_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter(lean_object* v_motive_39_, lean_object* v_x_40_, lean_object* v_h__1_41_, lean_object* v_h__2_42_){
_start:
{
lean_object* v_zero_43_; uint8_t v_isZero_44_; 
v_zero_43_ = lean_unsigned_to_nat(0u);
v_isZero_44_ = lean_nat_dec_eq(v_x_40_, v_zero_43_);
if (v_isZero_44_ == 1)
{
lean_object* v___x_45_; lean_object* v___x_46_; 
lean_dec(v_h__2_42_);
v___x_45_ = lean_box(0);
v___x_46_ = lean_apply_1(v_h__1_41_, v___x_45_);
return v___x_46_;
}
else
{
lean_object* v_one_47_; lean_object* v_n_48_; lean_object* v___x_49_; 
lean_dec(v_h__1_41_);
v_one_47_ = lean_unsigned_to_nat(1u);
v_n_48_ = lean_nat_sub(v_x_40_, v_one_47_);
v___x_49_ = lean_apply_1(v_h__2_42_, v_n_48_);
return v___x_49_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter___boxed(lean_object* v_motive_50_, lean_object* v_x_51_, lean_object* v_h__1_52_, lean_object* v_h__2_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_NonSmooth_ColAC_0__TensorEngine_Programs_GenX_NonSmooth_colRow_match__1_splitter(v_motive_50_, v_x_51_, v_h__1_52_, v_h__2_53_);
lean_dec(v_x_51_);
return v_res_54_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_NoAtom(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_ColAC(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_NonSmooth_NoAtom(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
