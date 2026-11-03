// Lean compiler output
// Module: TensorEngine.Proofs.Transformer.Net
// Imports: public import Init public meta import Init public import TensorEngine.Ops.Attention public import TensorEngine.Ops.Norm public import TensorEngine.Proofs.AttentionAdam.MatrixInvariant public import TensorEngine.Proofs.Transformer.Cfg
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
lean_object* lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_ownDim(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_ownDim___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__4(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_ownDim(lean_object* v_c_1_, lean_object* v_n_2_, lean_object* v_x_3_){
_start:
{
if (lean_obj_tag(v_x_3_) == 5)
{
lean_object* v_O_4_; 
v_O_4_ = lean_ctor_get(v_c_1_, 4);
lean_inc(v_O_4_);
return v_O_4_;
}
else
{
lean_inc(v_n_2_);
return v_n_2_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_ownDim___boxed(lean_object* v_c_5_, lean_object* v_n_6_, lean_object* v_x_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_Transformer_ownDim(v_c_5_, v_n_6_, v_x_7_);
lean_dec(v_x_7_);
lean_dec(v_n_6_);
lean_dec_ref(v_c_5_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__0(lean_object* v_W_9_, lean_object* v_m_10_, lean_object* v___y_11_, lean_object* v___y_12_){
_start:
{
lean_object* v___x_13_; lean_object* v_weight_14_; lean_object* v___x_15_; 
v___x_13_ = lean_apply_1(v_W_9_, v_m_10_);
v_weight_14_ = lean_ctor_get(v___x_13_, 0);
lean_inc(v_weight_14_);
lean_dec_ref(v___x_13_);
v___x_15_ = lean_apply_2(v_weight_14_, v___y_11_, v___y_12_);
return v___x_15_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_16_ = lean_unsigned_to_nat(1u);
v___x_17_ = lean_unsigned_to_nat(0u);
v___x_18_ = lean_nat_mod(v___x_17_, v___x_16_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1(lean_object* v_gA_19_, lean_object* v_l_20_, lean_object* v_i_21_){
_start:
{
lean_object* v___x_22_; lean_object* v_weight_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_22_ = lean_apply_1(v_gA_19_, v_l_20_);
v_weight_23_ = lean_ctor_get(v___x_22_, 0);
lean_inc(v_weight_23_);
lean_dec_ref(v___x_22_);
v___x_24_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0, &lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0);
v___x_25_ = lean_apply_2(v_weight_23_, v_i_21_, v___x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__2(lean_object* v_gM_26_, lean_object* v_l_27_, lean_object* v_i_28_){
_start:
{
lean_object* v___x_29_; lean_object* v_weight_30_; lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_29_ = lean_apply_1(v_gM_26_, v_l_27_);
v_weight_30_ = lean_ctor_get(v___x_29_, 0);
lean_inc(v_weight_30_);
lean_dec_ref(v___x_29_);
v___x_31_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0, &lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0);
v___x_32_ = lean_apply_2(v_weight_30_, v_i_28_, v___x_31_);
return v___x_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__3(lean_object* v_gF_33_, lean_object* v_i_34_){
_start:
{
lean_object* v_weight_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v_weight_35_ = lean_ctor_get(v_gF_33_, 0);
lean_inc(v_weight_35_);
lean_dec_ref(v_gF_33_);
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0, &lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1___closed__0);
v___x_37_ = lean_apply_2(v_weight_35_, v_i_34_, v___x_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg(lean_object* v_M_38_){
_start:
{
lean_object* v_E_39_; lean_object* v_R_40_; lean_object* v_W_41_; lean_object* v_gA_42_; lean_object* v_gM_43_; lean_object* v_gF_44_; lean_object* v___x_46_; uint8_t v_isShared_47_; uint8_t v_isSharedCheck_57_; 
v_E_39_ = lean_ctor_get(v_M_38_, 0);
v_R_40_ = lean_ctor_get(v_M_38_, 5);
v_W_41_ = lean_ctor_get(v_M_38_, 1);
v_gA_42_ = lean_ctor_get(v_M_38_, 2);
v_gM_43_ = lean_ctor_get(v_M_38_, 3);
v_gF_44_ = lean_ctor_get(v_M_38_, 4);
v_isSharedCheck_57_ = !lean_is_exclusive(v_M_38_);
if (v_isSharedCheck_57_ == 0)
{
v___x_46_ = v_M_38_;
v_isShared_47_ = v_isSharedCheck_57_;
goto v_resetjp_45_;
}
else
{
lean_inc(v_R_40_);
lean_inc(v_gF_44_);
lean_inc(v_gM_43_);
lean_inc(v_gA_42_);
lean_inc(v_W_41_);
lean_inc(v_E_39_);
lean_dec(v_M_38_);
v___x_46_ = lean_box(0);
v_isShared_47_ = v_isSharedCheck_57_;
goto v_resetjp_45_;
}
v_resetjp_45_:
{
lean_object* v_weight_48_; lean_object* v_weight_49_; lean_object* v___f_50_; lean_object* v___f_51_; lean_object* v___f_52_; lean_object* v___f_53_; lean_object* v___x_55_; 
v_weight_48_ = lean_ctor_get(v_E_39_, 0);
lean_inc(v_weight_48_);
lean_dec_ref(v_E_39_);
v_weight_49_ = lean_ctor_get(v_R_40_, 0);
lean_inc(v_weight_49_);
lean_dec_ref(v_R_40_);
v___f_50_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__0), 4, 1);
lean_closure_set(v___f_50_, 0, v_W_41_);
v___f_51_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__1), 3, 1);
lean_closure_set(v___f_51_, 0, v_gA_42_);
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__2), 3, 1);
lean_closure_set(v___f_52_, 0, v_gM_43_);
v___f_53_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg___lam__3), 2, 1);
lean_closure_set(v___f_53_, 0, v_gF_44_);
if (v_isShared_47_ == 0)
{
lean_ctor_set(v___x_46_, 5, v_weight_49_);
lean_ctor_set(v___x_46_, 4, v___f_53_);
lean_ctor_set(v___x_46_, 3, v___f_52_);
lean_ctor_set(v___x_46_, 2, v___f_51_);
lean_ctor_set(v___x_46_, 1, v___f_50_);
lean_ctor_set(v___x_46_, 0, v_weight_48_);
v___x_55_ = v___x_46_;
goto v_reusejp_54_;
}
else
{
lean_object* v_reuseFailAlloc_56_; 
v_reuseFailAlloc_56_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v_reuseFailAlloc_56_, 0, v_weight_48_);
lean_ctor_set(v_reuseFailAlloc_56_, 1, v___f_50_);
lean_ctor_set(v_reuseFailAlloc_56_, 2, v___f_51_);
lean_ctor_set(v_reuseFailAlloc_56_, 3, v___f_52_);
lean_ctor_set(v_reuseFailAlloc_56_, 4, v___f_53_);
lean_ctor_set(v_reuseFailAlloc_56_, 5, v_weight_49_);
v___x_55_ = v_reuseFailAlloc_56_;
goto v_reusejp_54_;
}
v_reusejp_54_:
{
return v___x_55_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights(lean_object* v_c_58_, lean_object* v_n_59_, lean_object* v_M_60_){
_start:
{
lean_object* v___x_61_; 
v___x_61_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___redArg(v_M_60_);
return v___x_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights___boxed(lean_object* v_c_62_, lean_object* v_n_63_, lean_object* v_M_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_weights(v_c_62_, v_n_63_, v_M_64_);
lean_dec(v_n_63_);
lean_dec_ref(v_c_62_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__0(lean_object* v_W_66_, lean_object* v_m_67_){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_68_ = lean_apply_1(v_W_66_, v_m_67_);
v___x_69_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___x_68_);
return v___x_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1(lean_object* v_gA_70_, lean_object* v_l_71_, lean_object* v_i_72_, lean_object* v_x_73_){
_start:
{
lean_object* v___x_74_; 
v___x_74_ = lean_apply_2(v_gA_70_, v_l_71_, v_i_72_);
return v___x_74_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1___boxed(lean_object* v_gA_75_, lean_object* v_l_76_, lean_object* v_i_77_, lean_object* v_x_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1(v_gA_75_, v_l_76_, v_i_77_, v_x_78_);
lean_dec(v_x_78_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__2(lean_object* v_gA_80_, lean_object* v_l_81_){
_start:
{
lean_object* v___f_82_; lean_object* v___x_83_; 
v___f_82_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__1___boxed), 4, 2);
lean_closure_set(v___f_82_, 0, v_gA_80_);
lean_closure_set(v___f_82_, 1, v_l_81_);
v___x_83_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___f_82_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3(lean_object* v_gM_84_, lean_object* v_l_85_, lean_object* v_i_86_, lean_object* v_x_87_){
_start:
{
lean_object* v___x_88_; 
v___x_88_ = lean_apply_2(v_gM_84_, v_l_85_, v_i_86_);
return v___x_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3___boxed(lean_object* v_gM_89_, lean_object* v_l_90_, lean_object* v_i_91_, lean_object* v_x_92_){
_start:
{
lean_object* v_res_93_; 
v_res_93_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3(v_gM_89_, v_l_90_, v_i_91_, v_x_92_);
lean_dec(v_x_92_);
return v_res_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__4(lean_object* v_gM_94_, lean_object* v_l_95_){
_start:
{
lean_object* v___f_96_; lean_object* v___x_97_; 
v___f_96_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__3___boxed), 4, 2);
lean_closure_set(v___f_96_, 0, v_gM_94_);
lean_closure_set(v___f_96_, 1, v_l_95_);
v___x_97_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___f_96_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5(lean_object* v_gF_98_, lean_object* v_i_99_, lean_object* v_x_100_){
_start:
{
lean_object* v___x_101_; 
v___x_101_ = lean_apply_1(v_gF_98_, v_i_99_);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5___boxed(lean_object* v_gF_102_, lean_object* v_i_103_, lean_object* v_x_104_){
_start:
{
lean_object* v_res_105_; 
v_res_105_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5(v_gF_102_, v_i_103_, v_x_104_);
lean_dec(v_x_104_);
return v_res_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg(lean_object* v_W_u2080_106_){
_start:
{
lean_object* v_E_107_; lean_object* v_W_108_; lean_object* v_gA_109_; lean_object* v_gM_110_; lean_object* v_gF_111_; lean_object* v_R_112_; lean_object* v___x_114_; uint8_t v_isShared_115_; uint8_t v_isSharedCheck_126_; 
v_E_107_ = lean_ctor_get(v_W_u2080_106_, 0);
v_W_108_ = lean_ctor_get(v_W_u2080_106_, 1);
v_gA_109_ = lean_ctor_get(v_W_u2080_106_, 2);
v_gM_110_ = lean_ctor_get(v_W_u2080_106_, 3);
v_gF_111_ = lean_ctor_get(v_W_u2080_106_, 4);
v_R_112_ = lean_ctor_get(v_W_u2080_106_, 5);
v_isSharedCheck_126_ = !lean_is_exclusive(v_W_u2080_106_);
if (v_isSharedCheck_126_ == 0)
{
v___x_114_ = v_W_u2080_106_;
v_isShared_115_ = v_isSharedCheck_126_;
goto v_resetjp_113_;
}
else
{
lean_inc(v_R_112_);
lean_inc(v_gF_111_);
lean_inc(v_gM_110_);
lean_inc(v_gA_109_);
lean_inc(v_W_108_);
lean_inc(v_E_107_);
lean_dec(v_W_u2080_106_);
v___x_114_ = lean_box(0);
v_isShared_115_ = v_isSharedCheck_126_;
goto v_resetjp_113_;
}
v_resetjp_113_:
{
lean_object* v___f_116_; lean_object* v___f_117_; lean_object* v___f_118_; lean_object* v___f_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_124_; 
v___f_116_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__0), 2, 1);
lean_closure_set(v___f_116_, 0, v_W_108_);
v___f_117_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__2), 2, 1);
lean_closure_set(v___f_117_, 0, v_gA_109_);
v___f_118_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__4), 2, 1);
lean_closure_set(v___f_118_, 0, v_gM_110_);
v___f_119_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg___lam__5___boxed), 3, 1);
lean_closure_set(v___f_119_, 0, v_gF_111_);
v___x_120_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_E_107_);
v___x_121_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v___f_119_);
v___x_122_ = lp_TensorEngine_TensorEngine_Programs_AttentionAdam_matrixInit___redArg(v_R_112_);
if (v_isShared_115_ == 0)
{
lean_ctor_set(v___x_114_, 5, v___x_122_);
lean_ctor_set(v___x_114_, 4, v___x_121_);
lean_ctor_set(v___x_114_, 3, v___f_118_);
lean_ctor_set(v___x_114_, 2, v___f_117_);
lean_ctor_set(v___x_114_, 1, v___f_116_);
lean_ctor_set(v___x_114_, 0, v___x_120_);
v___x_124_ = v___x_114_;
goto v_reusejp_123_;
}
else
{
lean_object* v_reuseFailAlloc_125_; 
v_reuseFailAlloc_125_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v_reuseFailAlloc_125_, 0, v___x_120_);
lean_ctor_set(v_reuseFailAlloc_125_, 1, v___f_116_);
lean_ctor_set(v_reuseFailAlloc_125_, 2, v___f_117_);
lean_ctor_set(v_reuseFailAlloc_125_, 3, v___f_118_);
lean_ctor_set(v_reuseFailAlloc_125_, 4, v___x_121_);
lean_ctor_set(v_reuseFailAlloc_125_, 5, v___x_122_);
v___x_124_ = v_reuseFailAlloc_125_;
goto v_reusejp_123_;
}
v_reusejp_123_:
{
return v___x_124_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init(lean_object* v_c_127_, lean_object* v_n_128_, lean_object* v_W_u2080_129_){
_start:
{
lean_object* v___x_130_; 
v___x_130_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___redArg(v_W_u2080_129_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_State_init___boxed(lean_object* v_c_131_, lean_object* v_n_132_, lean_object* v_W_u2080_133_){
_start:
{
lean_object* v_res_134_; 
v_res_134_ = lp_TensorEngine_TensorEngine_Programs_Transformer_State_init(v_c_131_, v_n_132_, v_W_u2080_133_);
lean_dec(v_n_132_);
lean_dec_ref(v_c_131_);
return v_res_134_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__0(lean_object* v_00_u03b8_135_, lean_object* v_i_136_, lean_object* v_a_137_){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; 
v___x_138_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_138_, 0, v_i_136_);
lean_ctor_set(v___x_138_, 1, v_a_137_);
v___x_139_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
v___x_140_ = lean_apply_1(v_00_u03b8_135_, v___x_139_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__1(lean_object* v_00_u03b8_141_, lean_object* v_m_142_, lean_object* v_i_143_, lean_object* v_j_144_){
_start:
{
lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_145_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_145_, 0, v_i_143_);
lean_ctor_set(v___x_145_, 1, v_j_144_);
v___x_146_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_146_, 0, v_m_142_);
lean_ctor_set(v___x_146_, 1, v___x_145_);
v___x_147_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_147_, 0, v___x_146_);
v___x_148_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
v___x_149_ = lean_apply_1(v_00_u03b8_141_, v___x_148_);
return v___x_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2(lean_object* v_x_150_, lean_object* v_x_151_){
_start:
{
lean_object* v___x_152_; 
v___x_152_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2___boxed(lean_object* v_x_153_, lean_object* v_x_154_){
_start:
{
lean_object* v_res_155_; 
v_res_155_ = lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__2(v_x_153_, v_x_154_);
lean_dec(v_x_154_);
lean_dec(v_x_153_);
return v_res_155_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3(lean_object* v_x_156_){
_start:
{
lean_object* v___x_157_; 
v___x_157_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3___boxed(lean_object* v_x_158_){
_start:
{
lean_object* v_res_159_; 
v_res_159_ = lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__3(v_x_158_);
lean_dec(v_x_158_);
return v_res_159_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__4(lean_object* v_00_u03b8_160_, lean_object* v_o_161_, lean_object* v_i_162_){
_start:
{
lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_163_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_163_, 0, v_o_161_);
lean_ctor_set(v___x_163_, 1, v_i_162_);
v___x_164_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_164_, 0, v___x_163_);
v___x_165_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_165_, 0, v___x_164_);
v___x_166_ = lean_apply_1(v_00_u03b8_160_, v___x_165_);
return v___x_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg(lean_object* v_00_u03b8_169_){
_start:
{
lean_object* v___f_170_; lean_object* v___f_171_; lean_object* v___f_172_; lean_object* v___f_173_; lean_object* v___f_174_; lean_object* v___x_175_; 
lean_inc_n(v_00_u03b8_169_, 2);
v___f_170_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__0), 3, 1);
lean_closure_set(v___f_170_, 0, v_00_u03b8_169_);
v___f_171_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__1), 4, 1);
lean_closure_set(v___f_171_, 0, v_00_u03b8_169_);
v___f_172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__0));
v___f_173_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___closed__1));
v___f_174_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg___lam__4), 3, 1);
lean_closure_set(v___f_174_, 0, v_00_u03b8_169_);
v___x_175_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_175_, 0, v___f_170_);
lean_ctor_set(v___x_175_, 1, v___f_171_);
lean_ctor_set(v___x_175_, 2, v___f_172_);
lean_ctor_set(v___x_175_, 3, v___f_172_);
lean_ctor_set(v___x_175_, 4, v___f_173_);
lean_ctor_set(v___x_175_, 5, v___f_174_);
return v___x_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW(lean_object* v_c_176_, lean_object* v_n_177_, lean_object* v_00_u03b8_178_){
_start:
{
lean_object* v___x_179_; 
v___x_179_ = lp_TensorEngine_TensorEngine_Programs_Transformer_initW___redArg(v_00_u03b8_178_);
return v___x_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_initW___boxed(lean_object* v_c_180_, lean_object* v_n_181_, lean_object* v_00_u03b8_182_){
_start:
{
lean_object* v_res_183_; 
v_res_183_ = lp_TensorEngine_TensorEngine_Programs_Transformer_initW(v_c_180_, v_n_181_, v_00_u03b8_182_);
lean_dec(v_n_181_);
lean_dec_ref(v_c_180_);
return v_res_183_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg(lean_object* v_x_184_){
_start:
{
switch(lean_obj_tag(v_x_184_))
{
case 0:
{
lean_object* v___x_185_; 
v___x_185_ = lean_unsigned_to_nat(0u);
return v___x_185_;
}
case 1:
{
lean_object* v___x_186_; 
v___x_186_ = lean_unsigned_to_nat(1u);
return v___x_186_;
}
case 2:
{
lean_object* v___x_187_; 
v___x_187_ = lean_unsigned_to_nat(2u);
return v___x_187_;
}
case 3:
{
lean_object* v___x_188_; 
v___x_188_ = lean_unsigned_to_nat(3u);
return v___x_188_;
}
case 4:
{
lean_object* v___x_189_; 
v___x_189_ = lean_unsigned_to_nat(4u);
return v___x_189_;
}
case 5:
{
lean_object* v___x_190_; 
v___x_190_ = lean_unsigned_to_nat(5u);
return v___x_190_;
}
case 6:
{
lean_object* v___x_191_; 
v___x_191_ = lean_unsigned_to_nat(6u);
return v___x_191_;
}
case 7:
{
lean_object* v___x_192_; 
v___x_192_ = lean_unsigned_to_nat(7u);
return v___x_192_;
}
case 8:
{
lean_object* v___x_193_; 
v___x_193_ = lean_unsigned_to_nat(8u);
return v___x_193_;
}
case 9:
{
lean_object* v___x_194_; 
v___x_194_ = lean_unsigned_to_nat(9u);
return v___x_194_;
}
case 10:
{
lean_object* v___x_195_; 
v___x_195_ = lean_unsigned_to_nat(10u);
return v___x_195_;
}
case 11:
{
lean_object* v___x_196_; 
v___x_196_ = lean_unsigned_to_nat(11u);
return v___x_196_;
}
case 12:
{
lean_object* v___x_197_; 
v___x_197_ = lean_unsigned_to_nat(12u);
return v___x_197_;
}
case 13:
{
lean_object* v___x_198_; 
v___x_198_ = lean_unsigned_to_nat(13u);
return v___x_198_;
}
case 14:
{
lean_object* v___x_199_; 
v___x_199_ = lean_unsigned_to_nat(14u);
return v___x_199_;
}
case 15:
{
lean_object* v___x_200_; 
v___x_200_ = lean_unsigned_to_nat(15u);
return v___x_200_;
}
case 16:
{
lean_object* v___x_201_; 
v___x_201_ = lean_unsigned_to_nat(16u);
return v___x_201_;
}
case 17:
{
lean_object* v___x_202_; 
v___x_202_ = lean_unsigned_to_nat(17u);
return v___x_202_;
}
case 18:
{
lean_object* v___x_203_; 
v___x_203_ = lean_unsigned_to_nat(18u);
return v___x_203_;
}
case 19:
{
lean_object* v___x_204_; 
v___x_204_ = lean_unsigned_to_nat(19u);
return v___x_204_;
}
case 20:
{
lean_object* v___x_205_; 
v___x_205_ = lean_unsigned_to_nat(20u);
return v___x_205_;
}
case 21:
{
lean_object* v___x_206_; 
v___x_206_ = lean_unsigned_to_nat(21u);
return v___x_206_;
}
case 22:
{
lean_object* v___x_207_; 
v___x_207_ = lean_unsigned_to_nat(22u);
return v___x_207_;
}
default: 
{
lean_object* v___x_208_; 
v___x_208_ = lean_unsigned_to_nat(23u);
return v___x_208_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg___boxed(lean_object* v_x_209_){
_start:
{
lean_object* v_res_210_; 
v_res_210_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg(v_x_209_);
lean_dec(v_x_209_);
return v_res_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx(lean_object* v_L_211_, lean_object* v_H_212_, lean_object* v_S_213_, lean_object* v_O_214_, lean_object* v_x_215_){
_start:
{
lean_object* v___x_216_; 
v___x_216_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___redArg(v_x_215_);
return v___x_216_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx___boxed(lean_object* v_L_217_, lean_object* v_H_218_, lean_object* v_S_219_, lean_object* v_O_220_, lean_object* v_x_221_){
_start:
{
lean_object* v_res_222_; 
v_res_222_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorIdx(v_L_217_, v_H_218_, v_S_219_, v_O_220_, v_x_221_);
lean_dec(v_x_221_);
lean_dec(v_O_220_);
lean_dec(v_S_219_);
lean_dec(v_H_218_);
lean_dec(v_L_217_);
return v_res_222_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(lean_object* v_t_223_, lean_object* v_k_224_){
_start:
{
switch(lean_obj_tag(v_t_223_))
{
case 2:
{
lean_object* v_l_225_; lean_object* v_h_226_; lean_object* v_p_227_; lean_object* v___x_228_; 
v_l_225_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_225_);
v_h_226_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_226_);
v_p_227_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_227_);
lean_dec_ref_known(v_t_223_, 3);
v___x_228_ = lean_apply_3(v_k_224_, v_l_225_, v_h_226_, v_p_227_);
return v___x_228_;
}
case 3:
{
lean_object* v_l_229_; lean_object* v_h_230_; lean_object* v_p_231_; lean_object* v___x_232_; 
v_l_229_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_229_);
v_h_230_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_230_);
v_p_231_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_231_);
lean_dec_ref_known(v_t_223_, 3);
v___x_232_ = lean_apply_3(v_k_224_, v_l_229_, v_h_230_, v_p_231_);
return v___x_232_;
}
case 4:
{
lean_object* v_l_233_; lean_object* v_h_234_; lean_object* v_p_235_; lean_object* v___x_236_; 
v_l_233_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_233_);
v_h_234_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_234_);
v_p_235_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_235_);
lean_dec_ref_known(v_t_223_, 3);
v___x_236_ = lean_apply_3(v_k_224_, v_l_233_, v_h_234_, v_p_235_);
return v___x_236_;
}
case 5:
{
lean_object* v_l_237_; lean_object* v_h_238_; lean_object* v_p_239_; lean_object* v___x_240_; 
v_l_237_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_237_);
v_h_238_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_238_);
v_p_239_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_239_);
lean_dec_ref_known(v_t_223_, 3);
v___x_240_ = lean_apply_3(v_k_224_, v_l_237_, v_h_238_, v_p_239_);
return v___x_240_;
}
case 9:
{
lean_object* v_p_241_; lean_object* v___x_242_; 
v_p_241_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_p_241_);
lean_dec_ref_known(v_t_223_, 1);
v___x_242_ = lean_apply_1(v_k_224_, v_p_241_);
return v___x_242_;
}
case 10:
{
lean_object* v_l_243_; lean_object* v___x_244_; 
v_l_243_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_243_);
lean_dec_ref_known(v_t_223_, 1);
v___x_244_ = lean_apply_1(v_k_224_, v_l_243_);
return v___x_244_;
}
case 11:
{
lean_object* v_l_245_; lean_object* v___x_246_; 
v_l_245_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_245_);
lean_dec_ref_known(v_t_223_, 1);
v___x_246_ = lean_apply_1(v_k_224_, v_l_245_);
return v___x_246_;
}
case 12:
{
return v_k_224_;
}
case 13:
{
lean_object* v_o_247_; lean_object* v___x_248_; 
v_o_247_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_o_247_);
lean_dec_ref_known(v_t_223_, 1);
v___x_248_ = lean_apply_1(v_k_224_, v_o_247_);
return v___x_248_;
}
case 16:
{
lean_object* v_l_249_; lean_object* v_h_250_; lean_object* v_p_251_; lean_object* v___x_252_; 
v_l_249_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_249_);
v_h_250_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_250_);
v_p_251_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_251_);
lean_dec_ref_known(v_t_223_, 3);
v___x_252_ = lean_apply_3(v_k_224_, v_l_249_, v_h_250_, v_p_251_);
return v___x_252_;
}
case 17:
{
lean_object* v_l_253_; lean_object* v_h_254_; lean_object* v_p_255_; lean_object* v___x_256_; 
v_l_253_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_253_);
v_h_254_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_254_);
v_p_255_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_255_);
lean_dec_ref_known(v_t_223_, 3);
v___x_256_ = lean_apply_3(v_k_224_, v_l_253_, v_h_254_, v_p_255_);
return v___x_256_;
}
case 18:
{
lean_object* v_l_257_; lean_object* v_h_258_; lean_object* v_p_259_; lean_object* v___x_260_; 
v_l_257_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_257_);
v_h_258_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_258_);
v_p_259_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_259_);
lean_dec_ref_known(v_t_223_, 3);
v___x_260_ = lean_apply_3(v_k_224_, v_l_257_, v_h_258_, v_p_259_);
return v___x_260_;
}
case 19:
{
lean_object* v_l_261_; lean_object* v_h_262_; lean_object* v_p_263_; lean_object* v___x_264_; 
v_l_261_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_261_);
v_h_262_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_h_262_);
v_p_263_ = lean_ctor_get(v_t_223_, 2);
lean_inc(v_p_263_);
lean_dec_ref_known(v_t_223_, 3);
v___x_264_ = lean_apply_3(v_k_224_, v_l_261_, v_h_262_, v_p_263_);
return v___x_264_;
}
case 23:
{
lean_object* v_p_265_; lean_object* v___x_266_; 
v_p_265_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_p_265_);
lean_dec_ref_known(v_t_223_, 1);
v___x_266_ = lean_apply_1(v_k_224_, v_p_265_);
return v___x_266_;
}
default: 
{
lean_object* v_l_267_; lean_object* v_p_268_; lean_object* v___x_269_; 
v_l_267_ = lean_ctor_get(v_t_223_, 0);
lean_inc(v_l_267_);
v_p_268_ = lean_ctor_get(v_t_223_, 1);
lean_inc(v_p_268_);
lean_dec(v_t_223_);
v___x_269_ = lean_apply_2(v_k_224_, v_l_267_, v_p_268_);
return v___x_269_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim(lean_object* v_L_270_, lean_object* v_H_271_, lean_object* v_S_272_, lean_object* v_O_273_, lean_object* v_motive_274_, lean_object* v_ctorIdx_275_, lean_object* v_t_276_, lean_object* v_h_277_, lean_object* v_k_278_){
_start:
{
lean_object* v___x_279_; 
v___x_279_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_276_, v_k_278_);
return v___x_279_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___boxed(lean_object* v_L_280_, lean_object* v_H_281_, lean_object* v_S_282_, lean_object* v_O_283_, lean_object* v_motive_284_, lean_object* v_ctorIdx_285_, lean_object* v_t_286_, lean_object* v_h_287_, lean_object* v_k_288_){
_start:
{
lean_object* v_res_289_; 
v_res_289_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim(v_L_280_, v_H_281_, v_S_282_, v_O_283_, v_motive_284_, v_ctorIdx_285_, v_t_286_, v_h_287_, v_k_288_);
lean_dec(v_ctorIdx_285_);
lean_dec(v_O_283_);
lean_dec(v_S_282_);
lean_dec(v_H_281_);
lean_dec(v_L_280_);
return v_res_289_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim___redArg(lean_object* v_t_290_, lean_object* v_x_291_){
_start:
{
lean_object* v___x_292_; 
v___x_292_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_290_, v_x_291_);
return v___x_292_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim(lean_object* v_L_293_, lean_object* v_H_294_, lean_object* v_S_295_, lean_object* v_O_296_, lean_object* v_motive_297_, lean_object* v_t_298_, lean_object* v_h_299_, lean_object* v_x_300_){
_start:
{
lean_object* v___x_301_; 
v___x_301_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_298_, v_x_300_);
return v___x_301_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim___boxed(lean_object* v_L_302_, lean_object* v_H_303_, lean_object* v_S_304_, lean_object* v_O_305_, lean_object* v_motive_306_, lean_object* v_t_307_, lean_object* v_h_308_, lean_object* v_x_309_){
_start:
{
lean_object* v_res_310_; 
v_res_310_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_x_elim(v_L_302_, v_H_303_, v_S_304_, v_O_305_, v_motive_306_, v_t_307_, v_h_308_, v_x_309_);
lean_dec(v_O_305_);
lean_dec(v_S_304_);
lean_dec(v_H_303_);
lean_dec(v_L_302_);
return v_res_310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim___redArg(lean_object* v_t_311_, lean_object* v_a_312_){
_start:
{
lean_object* v___x_313_; 
v___x_313_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_311_, v_a_312_);
return v___x_313_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim(lean_object* v_L_314_, lean_object* v_H_315_, lean_object* v_S_316_, lean_object* v_O_317_, lean_object* v_motive_318_, lean_object* v_t_319_, lean_object* v_h_320_, lean_object* v_a_321_){
_start:
{
lean_object* v___x_322_; 
v___x_322_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_319_, v_a_321_);
return v___x_322_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim___boxed(lean_object* v_L_323_, lean_object* v_H_324_, lean_object* v_S_325_, lean_object* v_O_326_, lean_object* v_motive_327_, lean_object* v_t_328_, lean_object* v_h_329_, lean_object* v_a_330_){
_start:
{
lean_object* v_res_331_; 
v_res_331_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_a_elim(v_L_323_, v_H_324_, v_S_325_, v_O_326_, v_motive_327_, v_t_328_, v_h_329_, v_a_330_);
lean_dec(v_O_326_);
lean_dec(v_S_325_);
lean_dec(v_H_324_);
lean_dec(v_L_323_);
return v_res_331_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim___redArg(lean_object* v_t_332_, lean_object* v_q_333_){
_start:
{
lean_object* v___x_334_; 
v___x_334_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_332_, v_q_333_);
return v___x_334_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim(lean_object* v_L_335_, lean_object* v_H_336_, lean_object* v_S_337_, lean_object* v_O_338_, lean_object* v_motive_339_, lean_object* v_t_340_, lean_object* v_h_341_, lean_object* v_q_342_){
_start:
{
lean_object* v___x_343_; 
v___x_343_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_340_, v_q_342_);
return v___x_343_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim___boxed(lean_object* v_L_344_, lean_object* v_H_345_, lean_object* v_S_346_, lean_object* v_O_347_, lean_object* v_motive_348_, lean_object* v_t_349_, lean_object* v_h_350_, lean_object* v_q_351_){
_start:
{
lean_object* v_res_352_; 
v_res_352_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_q_elim(v_L_344_, v_H_345_, v_S_346_, v_O_347_, v_motive_348_, v_t_349_, v_h_350_, v_q_351_);
lean_dec(v_O_347_);
lean_dec(v_S_346_);
lean_dec(v_H_345_);
lean_dec(v_L_344_);
return v_res_352_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim___redArg(lean_object* v_t_353_, lean_object* v_k_354_){
_start:
{
lean_object* v___x_355_; 
v___x_355_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_353_, v_k_354_);
return v___x_355_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim(lean_object* v_L_356_, lean_object* v_H_357_, lean_object* v_S_358_, lean_object* v_O_359_, lean_object* v_motive_360_, lean_object* v_t_361_, lean_object* v_h_362_, lean_object* v_k_363_){
_start:
{
lean_object* v___x_364_; 
v___x_364_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_361_, v_k_363_);
return v___x_364_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim___boxed(lean_object* v_L_365_, lean_object* v_H_366_, lean_object* v_S_367_, lean_object* v_O_368_, lean_object* v_motive_369_, lean_object* v_t_370_, lean_object* v_h_371_, lean_object* v_k_372_){
_start:
{
lean_object* v_res_373_; 
v_res_373_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_k_elim(v_L_365_, v_H_366_, v_S_367_, v_O_368_, v_motive_369_, v_t_370_, v_h_371_, v_k_372_);
lean_dec(v_O_368_);
lean_dec(v_S_367_);
lean_dec(v_H_366_);
lean_dec(v_L_365_);
return v_res_373_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim___redArg(lean_object* v_t_374_, lean_object* v_v_375_){
_start:
{
lean_object* v___x_376_; 
v___x_376_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_374_, v_v_375_);
return v___x_376_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim(lean_object* v_L_377_, lean_object* v_H_378_, lean_object* v_S_379_, lean_object* v_O_380_, lean_object* v_motive_381_, lean_object* v_t_382_, lean_object* v_h_383_, lean_object* v_v_384_){
_start:
{
lean_object* v___x_385_; 
v___x_385_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_382_, v_v_384_);
return v___x_385_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim___boxed(lean_object* v_L_386_, lean_object* v_H_387_, lean_object* v_S_388_, lean_object* v_O_389_, lean_object* v_motive_390_, lean_object* v_t_391_, lean_object* v_h_392_, lean_object* v_v_393_){
_start:
{
lean_object* v_res_394_; 
v_res_394_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_v_elim(v_L_386_, v_H_387_, v_S_388_, v_O_389_, v_motive_390_, v_t_391_, v_h_392_, v_v_393_);
lean_dec(v_O_389_);
lean_dec(v_S_388_);
lean_dec(v_H_387_);
lean_dec(v_L_386_);
return v_res_394_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim___redArg(lean_object* v_t_395_, lean_object* v_A_396_){
_start:
{
lean_object* v___x_397_; 
v___x_397_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_395_, v_A_396_);
return v___x_397_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim(lean_object* v_L_398_, lean_object* v_H_399_, lean_object* v_S_400_, lean_object* v_O_401_, lean_object* v_motive_402_, lean_object* v_t_403_, lean_object* v_h_404_, lean_object* v_A_405_){
_start:
{
lean_object* v___x_406_; 
v___x_406_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_403_, v_A_405_);
return v___x_406_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim___boxed(lean_object* v_L_407_, lean_object* v_H_408_, lean_object* v_S_409_, lean_object* v_O_410_, lean_object* v_motive_411_, lean_object* v_t_412_, lean_object* v_h_413_, lean_object* v_A_414_){
_start:
{
lean_object* v_res_415_; 
v_res_415_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_A_elim(v_L_407_, v_H_408_, v_S_409_, v_O_410_, v_motive_411_, v_t_412_, v_h_413_, v_A_414_);
lean_dec(v_O_410_);
lean_dec(v_S_409_);
lean_dec(v_H_408_);
lean_dec(v_L_407_);
return v_res_415_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim___redArg(lean_object* v_t_416_, lean_object* v_y_417_){
_start:
{
lean_object* v___x_418_; 
v___x_418_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_416_, v_y_417_);
return v___x_418_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim(lean_object* v_L_419_, lean_object* v_H_420_, lean_object* v_S_421_, lean_object* v_O_422_, lean_object* v_motive_423_, lean_object* v_t_424_, lean_object* v_h_425_, lean_object* v_y_426_){
_start:
{
lean_object* v___x_427_; 
v___x_427_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_424_, v_y_426_);
return v___x_427_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim___boxed(lean_object* v_L_428_, lean_object* v_H_429_, lean_object* v_S_430_, lean_object* v_O_431_, lean_object* v_motive_432_, lean_object* v_t_433_, lean_object* v_h_434_, lean_object* v_y_435_){
_start:
{
lean_object* v_res_436_; 
v_res_436_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_y_elim(v_L_428_, v_H_429_, v_S_430_, v_O_431_, v_motive_432_, v_t_433_, v_h_434_, v_y_435_);
lean_dec(v_O_431_);
lean_dec(v_S_430_);
lean_dec(v_H_429_);
lean_dec(v_L_428_);
return v_res_436_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim___redArg(lean_object* v_t_437_, lean_object* v_b_438_){
_start:
{
lean_object* v___x_439_; 
v___x_439_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_437_, v_b_438_);
return v___x_439_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim(lean_object* v_L_440_, lean_object* v_H_441_, lean_object* v_S_442_, lean_object* v_O_443_, lean_object* v_motive_444_, lean_object* v_t_445_, lean_object* v_h_446_, lean_object* v_b_447_){
_start:
{
lean_object* v___x_448_; 
v___x_448_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_445_, v_b_447_);
return v___x_448_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim___boxed(lean_object* v_L_449_, lean_object* v_H_450_, lean_object* v_S_451_, lean_object* v_O_452_, lean_object* v_motive_453_, lean_object* v_t_454_, lean_object* v_h_455_, lean_object* v_b_456_){
_start:
{
lean_object* v_res_457_; 
v_res_457_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_b_elim(v_L_449_, v_H_450_, v_S_451_, v_O_452_, v_motive_453_, v_t_454_, v_h_455_, v_b_456_);
lean_dec(v_O_452_);
lean_dec(v_S_451_);
lean_dec(v_H_450_);
lean_dec(v_L_449_);
return v_res_457_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim___redArg(lean_object* v_t_458_, lean_object* v_hid_459_){
_start:
{
lean_object* v___x_460_; 
v___x_460_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_458_, v_hid_459_);
return v___x_460_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim(lean_object* v_L_461_, lean_object* v_H_462_, lean_object* v_S_463_, lean_object* v_O_464_, lean_object* v_motive_465_, lean_object* v_t_466_, lean_object* v_h_467_, lean_object* v_hid_468_){
_start:
{
lean_object* v___x_469_; 
v___x_469_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_466_, v_hid_468_);
return v___x_469_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim___boxed(lean_object* v_L_470_, lean_object* v_H_471_, lean_object* v_S_472_, lean_object* v_O_473_, lean_object* v_motive_474_, lean_object* v_t_475_, lean_object* v_h_476_, lean_object* v_hid_477_){
_start:
{
lean_object* v_res_478_; 
v_res_478_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_hid_elim(v_L_470_, v_H_471_, v_S_472_, v_O_473_, v_motive_474_, v_t_475_, v_h_476_, v_hid_477_);
lean_dec(v_O_473_);
lean_dec(v_S_472_);
lean_dec(v_H_471_);
lean_dec(v_L_470_);
return v_res_478_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim___redArg(lean_object* v_t_479_, lean_object* v_z_480_){
_start:
{
lean_object* v___x_481_; 
v___x_481_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_479_, v_z_480_);
return v___x_481_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim(lean_object* v_L_482_, lean_object* v_H_483_, lean_object* v_S_484_, lean_object* v_O_485_, lean_object* v_motive_486_, lean_object* v_t_487_, lean_object* v_h_488_, lean_object* v_z_489_){
_start:
{
lean_object* v___x_490_; 
v___x_490_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_487_, v_z_489_);
return v___x_490_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim___boxed(lean_object* v_L_491_, lean_object* v_H_492_, lean_object* v_S_493_, lean_object* v_O_494_, lean_object* v_motive_495_, lean_object* v_t_496_, lean_object* v_h_497_, lean_object* v_z_498_){
_start:
{
lean_object* v_res_499_; 
v_res_499_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_z_elim(v_L_491_, v_H_492_, v_S_493_, v_O_494_, v_motive_495_, v_t_496_, v_h_497_, v_z_498_);
lean_dec(v_O_494_);
lean_dec(v_S_493_);
lean_dec(v_H_492_);
lean_dec(v_L_491_);
return v_res_499_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim___redArg(lean_object* v_t_500_, lean_object* v_gainA_501_){
_start:
{
lean_object* v___x_502_; 
v___x_502_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_500_, v_gainA_501_);
return v___x_502_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim(lean_object* v_L_503_, lean_object* v_H_504_, lean_object* v_S_505_, lean_object* v_O_506_, lean_object* v_motive_507_, lean_object* v_t_508_, lean_object* v_h_509_, lean_object* v_gainA_510_){
_start:
{
lean_object* v___x_511_; 
v___x_511_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_508_, v_gainA_510_);
return v___x_511_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim___boxed(lean_object* v_L_512_, lean_object* v_H_513_, lean_object* v_S_514_, lean_object* v_O_515_, lean_object* v_motive_516_, lean_object* v_t_517_, lean_object* v_h_518_, lean_object* v_gainA_519_){
_start:
{
lean_object* v_res_520_; 
v_res_520_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainA_elim(v_L_512_, v_H_513_, v_S_514_, v_O_515_, v_motive_516_, v_t_517_, v_h_518_, v_gainA_519_);
lean_dec(v_O_515_);
lean_dec(v_S_514_);
lean_dec(v_H_513_);
lean_dec(v_L_512_);
return v_res_520_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim___redArg(lean_object* v_t_521_, lean_object* v_gainM_522_){
_start:
{
lean_object* v___x_523_; 
v___x_523_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_521_, v_gainM_522_);
return v___x_523_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim(lean_object* v_L_524_, lean_object* v_H_525_, lean_object* v_S_526_, lean_object* v_O_527_, lean_object* v_motive_528_, lean_object* v_t_529_, lean_object* v_h_530_, lean_object* v_gainM_531_){
_start:
{
lean_object* v___x_532_; 
v___x_532_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_529_, v_gainM_531_);
return v___x_532_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim___boxed(lean_object* v_L_533_, lean_object* v_H_534_, lean_object* v_S_535_, lean_object* v_O_536_, lean_object* v_motive_537_, lean_object* v_t_538_, lean_object* v_h_539_, lean_object* v_gainM_540_){
_start:
{
lean_object* v_res_541_; 
v_res_541_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainM_elim(v_L_533_, v_H_534_, v_S_535_, v_O_536_, v_motive_537_, v_t_538_, v_h_539_, v_gainM_540_);
lean_dec(v_O_536_);
lean_dec(v_S_535_);
lean_dec(v_H_534_);
lean_dec(v_L_533_);
return v_res_541_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim___redArg(lean_object* v_t_542_, lean_object* v_gainF_543_){
_start:
{
lean_object* v___x_544_; 
v___x_544_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_542_, v_gainF_543_);
return v___x_544_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim(lean_object* v_L_545_, lean_object* v_H_546_, lean_object* v_S_547_, lean_object* v_O_548_, lean_object* v_motive_549_, lean_object* v_t_550_, lean_object* v_h_551_, lean_object* v_gainF_552_){
_start:
{
lean_object* v___x_553_; 
v___x_553_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_550_, v_gainF_552_);
return v___x_553_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim___boxed(lean_object* v_L_554_, lean_object* v_H_555_, lean_object* v_S_556_, lean_object* v_O_557_, lean_object* v_motive_558_, lean_object* v_t_559_, lean_object* v_h_560_, lean_object* v_gainF_561_){
_start:
{
lean_object* v_res_562_; 
v_res_562_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_gainF_elim(v_L_554_, v_H_555_, v_S_556_, v_O_557_, v_motive_558_, v_t_559_, v_h_560_, v_gainF_561_);
lean_dec(v_O_557_);
lean_dec(v_S_556_);
lean_dec(v_H_555_);
lean_dec(v_L_554_);
return v_res_562_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim___redArg(lean_object* v_t_563_, lean_object* v_readout_564_){
_start:
{
lean_object* v___x_565_; 
v___x_565_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_563_, v_readout_564_);
return v___x_565_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim(lean_object* v_L_566_, lean_object* v_H_567_, lean_object* v_S_568_, lean_object* v_O_569_, lean_object* v_motive_570_, lean_object* v_t_571_, lean_object* v_h_572_, lean_object* v_readout_573_){
_start:
{
lean_object* v___x_574_; 
v___x_574_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_571_, v_readout_573_);
return v___x_574_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim___boxed(lean_object* v_L_575_, lean_object* v_H_576_, lean_object* v_S_577_, lean_object* v_O_578_, lean_object* v_motive_579_, lean_object* v_t_580_, lean_object* v_h_581_, lean_object* v_readout_582_){
_start:
{
lean_object* v_res_583_; 
v_res_583_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_readout_elim(v_L_575_, v_H_576_, v_S_577_, v_O_578_, v_motive_579_, v_t_580_, v_h_581_, v_readout_582_);
lean_dec(v_O_578_);
lean_dec(v_S_577_);
lean_dec(v_H_576_);
lean_dec(v_L_575_);
return v_res_583_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim___redArg(lean_object* v_t_584_, lean_object* v_dx_585_){
_start:
{
lean_object* v___x_586_; 
v___x_586_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_584_, v_dx_585_);
return v___x_586_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim(lean_object* v_L_587_, lean_object* v_H_588_, lean_object* v_S_589_, lean_object* v_O_590_, lean_object* v_motive_591_, lean_object* v_t_592_, lean_object* v_h_593_, lean_object* v_dx_594_){
_start:
{
lean_object* v___x_595_; 
v___x_595_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_592_, v_dx_594_);
return v___x_595_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim___boxed(lean_object* v_L_596_, lean_object* v_H_597_, lean_object* v_S_598_, lean_object* v_O_599_, lean_object* v_motive_600_, lean_object* v_t_601_, lean_object* v_h_602_, lean_object* v_dx_603_){
_start:
{
lean_object* v_res_604_; 
v_res_604_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dx_elim(v_L_596_, v_H_597_, v_S_598_, v_O_599_, v_motive_600_, v_t_601_, v_h_602_, v_dx_603_);
lean_dec(v_O_599_);
lean_dec(v_S_598_);
lean_dec(v_H_597_);
lean_dec(v_L_596_);
return v_res_604_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim___redArg(lean_object* v_t_605_, lean_object* v_dy_606_){
_start:
{
lean_object* v___x_607_; 
v___x_607_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_605_, v_dy_606_);
return v___x_607_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim(lean_object* v_L_608_, lean_object* v_H_609_, lean_object* v_S_610_, lean_object* v_O_611_, lean_object* v_motive_612_, lean_object* v_t_613_, lean_object* v_h_614_, lean_object* v_dy_615_){
_start:
{
lean_object* v___x_616_; 
v___x_616_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_613_, v_dy_615_);
return v___x_616_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim___boxed(lean_object* v_L_617_, lean_object* v_H_618_, lean_object* v_S_619_, lean_object* v_O_620_, lean_object* v_motive_621_, lean_object* v_t_622_, lean_object* v_h_623_, lean_object* v_dy_624_){
_start:
{
lean_object* v_res_625_; 
v_res_625_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dy_elim(v_L_617_, v_H_618_, v_S_619_, v_O_620_, v_motive_621_, v_t_622_, v_h_623_, v_dy_624_);
lean_dec(v_O_620_);
lean_dec(v_S_619_);
lean_dec(v_H_618_);
lean_dec(v_L_617_);
return v_res_625_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim___redArg(lean_object* v_t_626_, lean_object* v_dA_627_){
_start:
{
lean_object* v___x_628_; 
v___x_628_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_626_, v_dA_627_);
return v___x_628_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim(lean_object* v_L_629_, lean_object* v_H_630_, lean_object* v_S_631_, lean_object* v_O_632_, lean_object* v_motive_633_, lean_object* v_t_634_, lean_object* v_h_635_, lean_object* v_dA_636_){
_start:
{
lean_object* v___x_637_; 
v___x_637_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_634_, v_dA_636_);
return v___x_637_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim___boxed(lean_object* v_L_638_, lean_object* v_H_639_, lean_object* v_S_640_, lean_object* v_O_641_, lean_object* v_motive_642_, lean_object* v_t_643_, lean_object* v_h_644_, lean_object* v_dA_645_){
_start:
{
lean_object* v_res_646_; 
v_res_646_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dA_elim(v_L_638_, v_H_639_, v_S_640_, v_O_641_, v_motive_642_, v_t_643_, v_h_644_, v_dA_645_);
lean_dec(v_O_641_);
lean_dec(v_S_640_);
lean_dec(v_H_639_);
lean_dec(v_L_638_);
return v_res_646_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim___redArg(lean_object* v_t_647_, lean_object* v_dv_648_){
_start:
{
lean_object* v___x_649_; 
v___x_649_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_647_, v_dv_648_);
return v___x_649_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim(lean_object* v_L_650_, lean_object* v_H_651_, lean_object* v_S_652_, lean_object* v_O_653_, lean_object* v_motive_654_, lean_object* v_t_655_, lean_object* v_h_656_, lean_object* v_dv_657_){
_start:
{
lean_object* v___x_658_; 
v___x_658_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_655_, v_dv_657_);
return v___x_658_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim___boxed(lean_object* v_L_659_, lean_object* v_H_660_, lean_object* v_S_661_, lean_object* v_O_662_, lean_object* v_motive_663_, lean_object* v_t_664_, lean_object* v_h_665_, lean_object* v_dv_666_){
_start:
{
lean_object* v_res_667_; 
v_res_667_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dv_elim(v_L_659_, v_H_660_, v_S_661_, v_O_662_, v_motive_663_, v_t_664_, v_h_665_, v_dv_666_);
lean_dec(v_O_662_);
lean_dec(v_S_661_);
lean_dec(v_H_660_);
lean_dec(v_L_659_);
return v_res_667_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim___redArg(lean_object* v_t_668_, lean_object* v_dq_669_){
_start:
{
lean_object* v___x_670_; 
v___x_670_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_668_, v_dq_669_);
return v___x_670_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim(lean_object* v_L_671_, lean_object* v_H_672_, lean_object* v_S_673_, lean_object* v_O_674_, lean_object* v_motive_675_, lean_object* v_t_676_, lean_object* v_h_677_, lean_object* v_dq_678_){
_start:
{
lean_object* v___x_679_; 
v___x_679_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_676_, v_dq_678_);
return v___x_679_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim___boxed(lean_object* v_L_680_, lean_object* v_H_681_, lean_object* v_S_682_, lean_object* v_O_683_, lean_object* v_motive_684_, lean_object* v_t_685_, lean_object* v_h_686_, lean_object* v_dq_687_){
_start:
{
lean_object* v_res_688_; 
v_res_688_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dq_elim(v_L_680_, v_H_681_, v_S_682_, v_O_683_, v_motive_684_, v_t_685_, v_h_686_, v_dq_687_);
lean_dec(v_O_683_);
lean_dec(v_S_682_);
lean_dec(v_H_681_);
lean_dec(v_L_680_);
return v_res_688_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim___redArg(lean_object* v_t_689_, lean_object* v_dk_690_){
_start:
{
lean_object* v___x_691_; 
v___x_691_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_689_, v_dk_690_);
return v___x_691_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim(lean_object* v_L_692_, lean_object* v_H_693_, lean_object* v_S_694_, lean_object* v_O_695_, lean_object* v_motive_696_, lean_object* v_t_697_, lean_object* v_h_698_, lean_object* v_dk_699_){
_start:
{
lean_object* v___x_700_; 
v___x_700_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_697_, v_dk_699_);
return v___x_700_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim___boxed(lean_object* v_L_701_, lean_object* v_H_702_, lean_object* v_S_703_, lean_object* v_O_704_, lean_object* v_motive_705_, lean_object* v_t_706_, lean_object* v_h_707_, lean_object* v_dk_708_){
_start:
{
lean_object* v_res_709_; 
v_res_709_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dk_elim(v_L_701_, v_H_702_, v_S_703_, v_O_704_, v_motive_705_, v_t_706_, v_h_707_, v_dk_708_);
lean_dec(v_O_704_);
lean_dec(v_S_703_);
lean_dec(v_H_702_);
lean_dec(v_L_701_);
return v_res_709_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim___redArg(lean_object* v_t_710_, lean_object* v_da_711_){
_start:
{
lean_object* v___x_712_; 
v___x_712_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_710_, v_da_711_);
return v___x_712_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim(lean_object* v_L_713_, lean_object* v_H_714_, lean_object* v_S_715_, lean_object* v_O_716_, lean_object* v_motive_717_, lean_object* v_t_718_, lean_object* v_h_719_, lean_object* v_da_720_){
_start:
{
lean_object* v___x_721_; 
v___x_721_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_718_, v_da_720_);
return v___x_721_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim___boxed(lean_object* v_L_722_, lean_object* v_H_723_, lean_object* v_S_724_, lean_object* v_O_725_, lean_object* v_motive_726_, lean_object* v_t_727_, lean_object* v_h_728_, lean_object* v_da_729_){
_start:
{
lean_object* v_res_730_; 
v_res_730_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_da_elim(v_L_722_, v_H_723_, v_S_724_, v_O_725_, v_motive_726_, v_t_727_, v_h_728_, v_da_729_);
lean_dec(v_O_725_);
lean_dec(v_S_724_);
lean_dec(v_H_723_);
lean_dec(v_L_722_);
return v_res_730_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim___redArg(lean_object* v_t_731_, lean_object* v_db_732_){
_start:
{
lean_object* v___x_733_; 
v___x_733_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_731_, v_db_732_);
return v___x_733_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim(lean_object* v_L_734_, lean_object* v_H_735_, lean_object* v_S_736_, lean_object* v_O_737_, lean_object* v_motive_738_, lean_object* v_t_739_, lean_object* v_h_740_, lean_object* v_db_741_){
_start:
{
lean_object* v___x_742_; 
v___x_742_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_739_, v_db_741_);
return v___x_742_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim___boxed(lean_object* v_L_743_, lean_object* v_H_744_, lean_object* v_S_745_, lean_object* v_O_746_, lean_object* v_motive_747_, lean_object* v_t_748_, lean_object* v_h_749_, lean_object* v_db_750_){
_start:
{
lean_object* v_res_751_; 
v_res_751_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_db_elim(v_L_743_, v_H_744_, v_S_745_, v_O_746_, v_motive_747_, v_t_748_, v_h_749_, v_db_750_);
lean_dec(v_O_746_);
lean_dec(v_S_745_);
lean_dec(v_H_744_);
lean_dec(v_L_743_);
return v_res_751_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim___redArg(lean_object* v_t_752_, lean_object* v_dh_753_){
_start:
{
lean_object* v___x_754_; 
v___x_754_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_752_, v_dh_753_);
return v___x_754_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim(lean_object* v_L_755_, lean_object* v_H_756_, lean_object* v_S_757_, lean_object* v_O_758_, lean_object* v_motive_759_, lean_object* v_t_760_, lean_object* v_h_761_, lean_object* v_dh_762_){
_start:
{
lean_object* v___x_763_; 
v___x_763_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_760_, v_dh_762_);
return v___x_763_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim___boxed(lean_object* v_L_764_, lean_object* v_H_765_, lean_object* v_S_766_, lean_object* v_O_767_, lean_object* v_motive_768_, lean_object* v_t_769_, lean_object* v_h_770_, lean_object* v_dh_771_){
_start:
{
lean_object* v_res_772_; 
v_res_772_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dh_elim(v_L_764_, v_H_765_, v_S_766_, v_O_767_, v_motive_768_, v_t_769_, v_h_770_, v_dh_771_);
lean_dec(v_O_767_);
lean_dec(v_S_766_);
lean_dec(v_H_765_);
lean_dec(v_L_764_);
return v_res_772_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim___redArg(lean_object* v_t_773_, lean_object* v_dz_774_){
_start:
{
lean_object* v___x_775_; 
v___x_775_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_773_, v_dz_774_);
return v___x_775_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim(lean_object* v_L_776_, lean_object* v_H_777_, lean_object* v_S_778_, lean_object* v_O_779_, lean_object* v_motive_780_, lean_object* v_t_781_, lean_object* v_h_782_, lean_object* v_dz_783_){
_start:
{
lean_object* v___x_784_; 
v___x_784_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_ctorElim___redArg(v_t_781_, v_dz_783_);
return v___x_784_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim___boxed(lean_object* v_L_785_, lean_object* v_H_786_, lean_object* v_S_787_, lean_object* v_O_788_, lean_object* v_motive_789_, lean_object* v_t_790_, lean_object* v_h_791_, lean_object* v_dz_792_){
_start:
{
lean_object* v_res_793_; 
v_res_793_ = lp_TensorEngine_TensorEngine_Programs_Transformer_Fld_dz_elim(v_L_785_, v_H_786_, v_S_787_, v_O_788_, v_motive_789_, v_t_790_, v_h_791_, v_dz_792_);
lean_dec(v_O_788_);
lean_dec(v_S_787_);
lean_dec(v_H_786_);
lean_dec(v_L_785_);
return v_res_793_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Attention(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Norm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Cfg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Transformer_Net(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Attention(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Norm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionAdam_MatrixInvariant(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Transformer_Cfg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
