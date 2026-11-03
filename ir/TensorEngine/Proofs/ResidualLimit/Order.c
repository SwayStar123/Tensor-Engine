// Lean compiler output
// Module: TensorEngine.Proofs.ResidualLimit.Order
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.ResidualLimit.Layout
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_bz(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iS(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iS___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_jS(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_jS___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iS(lean_object* v_L_1_, lean_object* v_T_2_, lean_object* v_l_3_, lean_object* v_t_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_5_ = lean_unsigned_to_nat(2u);
v___x_6_ = lean_unsigned_to_nat(1u);
v___x_7_ = lean_nat_add(v_T_2_, v___x_6_);
v___x_8_ = lean_nat_mul(v_l_3_, v___x_7_);
lean_dec(v___x_7_);
v___x_9_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_1_, v_T_2_);
v___x_10_ = lean_nat_mul(v___x_9_, v_t_4_);
lean_dec(v___x_9_);
v___x_11_ = lean_nat_add(v___x_8_, v___x_10_);
lean_dec(v___x_10_);
lean_dec(v___x_8_);
v___x_12_ = lean_nat_add(v___x_5_, v___x_11_);
lean_dec(v___x_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_iS___boxed(lean_object* v_L_13_, lean_object* v_T_14_, lean_object* v_l_15_, lean_object* v_t_16_){
_start:
{
lean_object* v_res_17_; 
v_res_17_ = lp_TensorEngine_TensorEngine_Programs_ResNet_iS(v_L_13_, v_T_14_, v_l_15_, v_t_16_);
lean_dec(v_t_16_);
lean_dec(v_l_15_);
lean_dec(v_T_14_);
lean_dec(v_L_13_);
return v_res_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_jS(lean_object* v_L_18_, lean_object* v_T_19_, lean_object* v_l_20_, lean_object* v_t_21_){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_22_ = lean_unsigned_to_nat(2u);
v___x_23_ = lean_unsigned_to_nat(1u);
v___x_24_ = lean_nat_add(v_T_19_, v___x_23_);
v___x_25_ = lean_nat_mul(v_L_18_, v___x_24_);
v___x_26_ = lean_nat_add(v___x_25_, v___x_23_);
lean_dec(v___x_25_);
v___x_27_ = lean_nat_sub(v_L_18_, v_l_20_);
v___x_28_ = lean_nat_mul(v___x_27_, v___x_24_);
lean_dec(v___x_24_);
lean_dec(v___x_27_);
v___x_29_ = lean_nat_add(v___x_26_, v___x_28_);
lean_dec(v___x_28_);
lean_dec(v___x_26_);
v___x_30_ = lp_TensorEngine_TensorEngine_Programs_ResNet_bz(v_L_18_, v_T_19_);
v___x_31_ = lean_nat_mul(v___x_30_, v_t_21_);
lean_dec(v___x_30_);
v___x_32_ = lean_nat_add(v___x_29_, v___x_31_);
lean_dec(v___x_31_);
lean_dec(v___x_29_);
v___x_33_ = lean_nat_add(v___x_22_, v___x_32_);
lean_dec(v___x_32_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_ResNet_jS___boxed(lean_object* v_L_34_, lean_object* v_T_35_, lean_object* v_l_36_, lean_object* v_t_37_){
_start:
{
lean_object* v_res_38_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Programs_ResNet_jS(v_L_34_, v_T_35_, v_l_36_, v_t_37_);
lean_dec(v_t_37_);
lean_dec(v_l_36_);
lean_dec(v_T_35_);
lean_dec(v_L_34_);
return v_res_38_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Layout(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Order(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_ResidualLimit_Layout(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
