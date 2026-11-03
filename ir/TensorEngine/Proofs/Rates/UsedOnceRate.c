// Lean compiler output
// Module: TensorEngine.Proofs.Rates.UsedOnceRate
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Rates.UsedOnceRepr public import TensorEngine.Proofs.Rates.UsedOnceIdeal public import TensorEngine.Proofs.Rates.UsedOnceOrtho public import TensorEngine.Proofs.Rates.UsedOnceStep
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
lean_object* v_zero_4_; uint8_t v_isZero_5_; 
v_zero_4_ = lean_unsigned_to_nat(0u);
v_isZero_5_ = lean_nat_dec_eq(v_x_1_, v_zero_4_);
if (v_isZero_5_ == 1)
{
lean_object* v___x_6_; lean_object* v___x_7_; 
lean_dec(v_h__2_3_);
v___x_6_ = lean_box(0);
v___x_7_ = lean_apply_1(v_h__1_2_, v___x_6_);
return v___x_7_;
}
else
{
lean_object* v_one_8_; lean_object* v_n_9_; lean_object* v___x_10_; 
lean_dec(v_h__1_2_);
v_one_8_ = lean_unsigned_to_nat(1u);
v_n_9_ = lean_nat_sub(v_x_1_, v_one_8_);
v___x_10_ = lean_apply_1(v_h__2_3_, v_n_9_);
return v___x_10_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___redArg___boxed(lean_object* v_x_11_, lean_object* v_h__1_12_, lean_object* v_h__2_13_){
_start:
{
lean_object* v_res_14_; 
v_res_14_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___redArg(v_x_11_, v_h__1_12_, v_h__2_13_);
lean_dec(v_x_11_);
return v_res_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter(lean_object* v_motive_15_, lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
lean_object* v_zero_19_; uint8_t v_isZero_20_; 
v_zero_19_ = lean_unsigned_to_nat(0u);
v_isZero_20_ = lean_nat_dec_eq(v_x_16_, v_zero_19_);
if (v_isZero_20_ == 1)
{
lean_object* v___x_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v___x_21_ = lean_box(0);
v___x_22_ = lean_apply_1(v_h__1_17_, v___x_21_);
return v___x_22_;
}
else
{
lean_object* v_one_23_; lean_object* v_n_24_; lean_object* v___x_25_; 
lean_dec(v_h__1_17_);
v_one_23_ = lean_unsigned_to_nat(1u);
v_n_24_ = lean_nat_sub(v_x_16_, v_one_23_);
v___x_25_ = lean_apply_1(v_h__2_18_, v_n_24_);
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter___boxed(lean_object* v_motive_26_, lean_object* v_x_27_, lean_object* v_h__1_28_, lean_object* v_h__2_29_){
_start:
{
lean_object* v_res_30_; 
v_res_30_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_xiRow_match__1_splitter(v_motive_26_, v_x_27_, v_h__1_28_, v_h__2_29_);
lean_dec(v_x_27_);
return v_res_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___redArg(lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_h__1_33_){
_start:
{
lean_object* v_zero_34_; uint8_t v_isZero_35_; lean_object* v_one_36_; lean_object* v_n_37_; lean_object* v___x_38_; 
v_zero_34_ = lean_unsigned_to_nat(0u);
v_isZero_35_ = lean_nat_dec_eq(v_x_31_, v_zero_34_);
v_one_36_ = lean_unsigned_to_nat(1u);
v_n_37_ = lean_nat_sub(v_x_31_, v_one_36_);
v___x_38_ = lean_apply_2(v_h__1_33_, v_n_37_, v_x_32_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___redArg___boxed(lean_object* v_x_39_, lean_object* v_x_40_, lean_object* v_h__1_41_){
_start:
{
lean_object* v_res_42_; 
v_res_42_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___redArg(v_x_39_, v_x_40_, v_h__1_41_);
lean_dec(v_x_39_);
return v_res_42_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter(lean_object* v_motive_43_, lean_object* v_x_44_, lean_object* v_x_45_, lean_object* v_h__1_46_){
_start:
{
lean_object* v_zero_47_; uint8_t v_isZero_48_; lean_object* v_one_49_; lean_object* v_n_50_; lean_object* v___x_51_; 
v_zero_47_ = lean_unsigned_to_nat(0u);
v_isZero_48_ = lean_nat_dec_eq(v_x_44_, v_zero_47_);
v_one_49_ = lean_unsigned_to_nat(1u);
v_n_50_ = lean_nat_sub(v_x_44_, v_one_49_);
v___x_51_ = lean_apply_2(v_h__1_46_, v_n_50_, v_x_45_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter___boxed(lean_object* v_motive_52_, lean_object* v_x_53_, lean_object* v_x_54_, lean_object* v_h__1_55_){
_start:
{
lean_object* v_res_56_; 
v_res_56_ = lp_TensorEngine___private_TensorEngine_Proofs_Rates_UsedOnceRate_0__TensorEngine_Rates_rCol_match__1_splitter(v_motive_52_, v_x_53_, v_x_54_, v_h__1_55_);
lean_dec(v_x_53_);
return v_res_56_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceRepr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceIdeal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceOrtho(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceStep(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceRate(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceRepr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceIdeal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceOrtho(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_UsedOnceStep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
