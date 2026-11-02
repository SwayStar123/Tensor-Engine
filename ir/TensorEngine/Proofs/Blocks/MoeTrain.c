// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.MoeTrain
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.MoeWit public import TensorEngine.Proofs.Blocks.StatPw public import TensorEngine.Proofs.Blocks.TopKExpr public import TensorEngine.Proofs.Blocks.TrainExec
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_rdc(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDO___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_mgDI___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_moeMat___boxed(lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_viewB___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_zeroE(lean_object*);
lean_object* l_Fin_addCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_moeMat___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jr___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jr(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_jtf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_jtf___lam__0, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_jtf___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg(lean_object* v_ds_1_, lean_object* v_df_2_, lean_object* v_N_3_, lean_object* v_k_4_, lean_object* v_u_5_, lean_object* v_b_6_){
_start:
{
lean_object* v___x_7_; uint8_t v___x_8_; 
v___x_7_ = lean_unsigned_to_nat(0u);
v___x_8_ = lean_nat_dec_eq(v_k_4_, v___x_7_);
if (v___x_8_ == 0)
{
lean_object* v___x_9_; uint8_t v___x_10_; 
v___x_9_ = lean_unsigned_to_nat(1u);
v___x_10_ = lean_nat_dec_eq(v_k_4_, v___x_9_);
if (v___x_10_ == 0)
{
lean_object* v___x_11_; uint8_t v___x_12_; 
v___x_11_ = lean_unsigned_to_nat(2u);
v___x_12_ = lean_nat_dec_eq(v_k_4_, v___x_11_);
if (v___x_12_ == 0)
{
lean_object* v___x_13_; uint8_t v___x_14_; 
lean_dec(v_b_6_);
lean_dec(v_u_5_);
v___x_13_ = lean_unsigned_to_nat(3u);
v___x_14_ = lean_nat_dec_eq(v_k_4_, v___x_13_);
if (v___x_14_ == 0)
{
lean_object* v___x_15_; 
v___x_15_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_15_;
}
else
{
lean_object* v___x_16_; 
v___x_16_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_16_;
}
}
else
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_17_ = lean_nat_mul(v_N_3_, v_df_2_);
v___x_18_ = lean_nat_add(v_ds_1_, v___x_17_);
lean_dec(v___x_17_);
v___x_19_ = lean_nat_add(v___x_18_, v_N_3_);
lean_dec(v___x_18_);
v___x_20_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v___x_19_, v_k_4_, v_u_5_, v___x_7_, v_b_6_);
lean_dec(v___x_19_);
return v___x_20_;
}
}
else
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_21_ = lean_nat_mul(v_N_3_, v_df_2_);
v___x_22_ = lean_nat_add(v_ds_1_, v___x_21_);
lean_dec(v___x_21_);
v___x_23_ = lean_nat_add(v___x_22_, v_N_3_);
lean_dec(v___x_22_);
v___x_24_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v___x_23_, v_k_4_, v_u_5_, v___x_7_, v_b_6_);
lean_dec(v___x_23_);
return v___x_24_;
}
}
else
{
lean_object* v___x_25_; 
lean_dec(v_b_6_);
lean_dec(v_u_5_);
v___x_25_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_25_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg___boxed(lean_object* v_ds_26_, lean_object* v_df_27_, lean_object* v_N_28_, lean_object* v_k_29_, lean_object* v_u_30_, lean_object* v_b_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg(v_ds_26_, v_df_27_, v_N_28_, v_k_29_, v_u_30_, v_b_31_);
lean_dec(v_k_29_);
lean_dec(v_N_28_);
lean_dec(v_df_27_);
lean_dec(v_ds_26_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi(lean_object* v_ds_33_, lean_object* v_df_34_, lean_object* v_N_35_, lean_object* v_k_36_, lean_object* v_x_37_, lean_object* v_u_38_, lean_object* v_b_39_){
_start:
{
lean_object* v___x_40_; 
v___x_40_ = lp_TensorEngine_TensorEngine_Blocks_mtPhi___redArg(v_ds_33_, v_df_34_, v_N_35_, v_k_36_, v_u_38_, v_b_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPhi___boxed(lean_object* v_ds_41_, lean_object* v_df_42_, lean_object* v_N_43_, lean_object* v_k_44_, lean_object* v_x_45_, lean_object* v_u_46_, lean_object* v_b_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = lp_TensorEngine_TensorEngine_Blocks_mtPhi(v_ds_41_, v_df_42_, v_N_43_, v_k_44_, v_x_45_, v_u_46_, v_b_47_);
lean_dec(v_x_45_);
lean_dec(v_k_44_);
lean_dec(v_N_43_);
lean_dec(v_df_42_);
lean_dec(v_ds_41_);
return v_res_48_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0(lean_object* v_k_49_){
_start:
{
lean_object* v___x_50_; uint8_t v___x_51_; 
v___x_50_ = lean_unsigned_to_nat(3u);
v___x_51_ = lean_nat_dec_eq(v_k_49_, v___x_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0___boxed(lean_object* v_k_52_){
_start:
{
uint8_t v_res_53_; lean_object* v_r_54_; 
v_res_53_ = lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__0(v_k_52_);
lean_dec(v_k_52_);
v_r_54_ = lean_box(v_res_53_);
return v_r_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1(lean_object* v_x_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1___boxed(lean_object* v_x_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__1(v_x_57_);
lean_dec(v_x_57_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2(lean_object* v_x_59_, lean_object* v_x_60_, lean_object* v_x_61_){
_start:
{
lean_object* v___x_62_; 
v___x_62_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2___boxed(lean_object* v_x_63_, lean_object* v_x_64_, lean_object* v_x_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__2(v_x_63_, v_x_64_, v_x_65_);
lean_dec(v_x_65_);
lean_dec(v_x_64_);
lean_dec(v_x_63_);
return v_res_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__3(lean_object* v___x_67_, lean_object* v_w_68_, lean_object* v_a_69_, lean_object* v_b_70_){
_start:
{
lean_object* v___x_71_; lean_object* v_toFun_72_; lean_object* v_toFun_73_; lean_object* v___x_75_; uint8_t v_isShared_76_; uint8_t v_isSharedCheck_83_; 
v___x_71_ = lp_mathlib_finProdFinEquiv___redArg(v___x_67_);
v_toFun_72_ = lean_ctor_get(v___x_71_, 0);
lean_inc(v_toFun_72_);
v_toFun_73_ = lean_ctor_get(v___x_71_, 0);
v_isSharedCheck_83_ = !lean_is_exclusive(v___x_71_);
if (v_isSharedCheck_83_ == 0)
{
lean_object* v_unused_84_; 
v_unused_84_ = lean_ctor_get(v___x_71_, 1);
lean_dec(v_unused_84_);
v___x_75_ = v___x_71_;
v_isShared_76_ = v_isSharedCheck_83_;
goto v_resetjp_74_;
}
else
{
lean_inc(v_toFun_73_);
lean_dec(v___x_71_);
v___x_75_ = lean_box(0);
v_isShared_76_ = v_isSharedCheck_83_;
goto v_resetjp_74_;
}
v_resetjp_74_:
{
lean_object* v___x_78_; 
if (v_isShared_76_ == 0)
{
lean_ctor_set(v___x_75_, 1, v_a_69_);
lean_ctor_set(v___x_75_, 0, v_w_68_);
v___x_78_ = v___x_75_;
goto v_reusejp_77_;
}
else
{
lean_object* v_reuseFailAlloc_82_; 
v_reuseFailAlloc_82_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_82_, 0, v_w_68_);
lean_ctor_set(v_reuseFailAlloc_82_, 1, v_a_69_);
v___x_78_ = v_reuseFailAlloc_82_;
goto v_reusejp_77_;
}
v_reusejp_77_:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_79_ = lean_apply_1(v_toFun_72_, v___x_78_);
v___x_80_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_80_, 0, v___x_79_);
lean_ctor_set(v___x_80_, 1, v_b_70_);
v___x_81_ = lean_apply_1(v_toFun_73_, v___x_80_);
return v___x_81_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg(lean_object* v_ds_89_, lean_object* v_df_90_, lean_object* v_N_91_){
_start:
{
lean_object* v___f_92_; lean_object* v___f_93_; lean_object* v___f_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___f_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; lean_object* v___x_106_; 
v___f_92_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__0));
v___f_93_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__1));
v___f_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__2));
v___x_95_ = lean_nat_mul(v_N_91_, v_df_90_);
v___x_96_ = lean_nat_add(v_ds_89_, v___x_95_);
lean_dec(v___x_95_);
v___x_97_ = lean_nat_add(v___x_96_, v_N_91_);
lean_dec(v___x_96_);
lean_inc(v___x_97_);
v___f_98_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___lam__3), 4, 1);
lean_closure_set(v___f_98_, 0, v___x_97_);
v___x_99_ = lean_unsigned_to_nat(4u);
lean_inc_n(v_N_91_, 2);
lean_inc_n(v_df_90_, 2);
lean_inc_n(v_ds_89_, 2);
v___x_100_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mgDO___boxed), 4, 3);
lean_closure_set(v___x_100_, 0, v_ds_89_);
lean_closure_set(v___x_100_, 1, v_df_90_);
lean_closure_set(v___x_100_, 2, v_N_91_);
v___x_101_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mgDI___boxed), 4, 3);
lean_closure_set(v___x_101_, 0, v_ds_89_);
lean_closure_set(v___x_101_, 1, v_df_90_);
lean_closure_set(v___x_101_, 2, v_N_91_);
v___x_102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg___closed__3));
v___x_103_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtPhi___boxed), 7, 3);
lean_closure_set(v___x_103_, 0, v_ds_89_);
lean_closure_set(v___x_103_, 1, v_df_90_);
lean_closure_set(v___x_103_, 2, v_N_91_);
v___x_104_ = lean_nat_mul(v___x_99_, v___x_97_);
v___x_105_ = lean_nat_mul(v___x_104_, v___x_97_);
lean_dec(v___x_97_);
lean_dec(v___x_104_);
v___x_106_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_106_, 0, v___x_99_);
lean_ctor_set(v___x_106_, 1, v___x_100_);
lean_ctor_set(v___x_106_, 2, v___x_101_);
lean_ctor_set(v___x_106_, 3, v___x_102_);
lean_ctor_set(v___x_106_, 4, v___f_92_);
lean_ctor_set(v___x_106_, 5, v___f_93_);
lean_ctor_set(v___x_106_, 6, v___x_103_);
lean_ctor_set(v___x_106_, 7, v___f_94_);
lean_ctor_set(v___x_106_, 8, v___x_105_);
lean_ctor_set(v___x_106_, 9, v___f_98_);
return v___x_106_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtSpec(lean_object* v_ds_107_, lean_object* v_df_108_, lean_object* v_N_109_, lean_object* v_hds_110_){
_start:
{
lean_object* v___x_111_; 
v___x_111_ = lp_TensorEngine_TensorEngine_Blocks_mtSpec___redArg(v_ds_107_, v_df_108_, v_N_109_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0(lean_object* v_x_112_){
_start:
{
lean_object* v___x_113_; 
v___x_113_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0___boxed(lean_object* v_x_114_){
_start:
{
lean_object* v_res_115_; 
v_res_115_ = lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__0(v_x_114_);
lean_dec(v_x_114_);
return v_res_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__2(lean_object* v___x_116_, lean_object* v_k_117_, lean_object* v___x_118_, lean_object* v_b_119_, lean_object* v_v_120_){
_start:
{
lean_object* v___x_121_; lean_object* v___x_122_; 
lean_inc(v_k_117_);
lean_inc(v___x_116_);
v___x_121_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_viewB___boxed), 5, 3);
lean_closure_set(v___x_121_, 0, v___x_116_);
lean_closure_set(v___x_121_, 1, v_k_117_);
lean_closure_set(v___x_121_, 2, v_v_120_);
v___x_122_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v___x_116_, v_k_117_, v___x_121_, v___x_118_, v_b_119_);
lean_dec(v_k_117_);
lean_dec(v___x_116_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__3(lean_object* v___x_123_, lean_object* v___f_124_, lean_object* v___f_125_, lean_object* v_k_126_, lean_object* v_b_127_){
_start:
{
lean_object* v___x_128_; uint8_t v___x_129_; 
v___x_128_ = lean_unsigned_to_nat(0u);
v___x_129_ = lean_nat_dec_eq(v_k_126_, v___x_128_);
if (v___x_129_ == 0)
{
lean_object* v___x_130_; uint8_t v___x_131_; 
lean_dec(v___f_125_);
v___x_130_ = lean_unsigned_to_nat(1u);
v___x_131_ = lean_nat_dec_eq(v_k_126_, v___x_130_);
if (v___x_131_ == 0)
{
lean_object* v___x_132_; uint8_t v___x_133_; 
v___x_132_ = lean_unsigned_to_nat(2u);
v___x_133_ = lean_nat_dec_eq(v_k_126_, v___x_132_);
if (v___x_133_ == 0)
{
lean_object* v___x_134_; uint8_t v___x_135_; 
lean_dec(v_b_127_);
v___x_134_ = lean_unsigned_to_nat(3u);
v___x_135_ = lean_nat_dec_eq(v_k_126_, v___x_134_);
if (v___x_135_ == 0)
{
lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; 
lean_dec(v___f_124_);
v___x_136_ = lean_nat_mul(v_k_126_, v___x_123_);
lean_dec(v___x_123_);
v___x_137_ = lean_nat_add(v_k_126_, v___x_136_);
lean_dec(v___x_136_);
lean_dec(v_k_126_);
v___x_138_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v___x_137_);
lean_dec(v___x_137_);
return v___x_138_;
}
else
{
lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; 
v___x_139_ = lean_nat_mul(v_k_126_, v___x_123_);
lean_dec(v___x_123_);
v___x_140_ = lean_nat_add(v_k_126_, v___x_139_);
lean_dec(v___x_139_);
lean_dec(v_k_126_);
v___x_141_ = lp_TensorEngine_TensorEngine_Blocks_fnE(v___x_140_, v___f_124_);
return v___x_141_;
}
}
else
{
lean_object* v___f_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
lean_dec(v___f_124_);
lean_inc(v_k_126_);
lean_inc(v___x_123_);
v___f_142_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__2), 5, 4);
lean_closure_set(v___f_142_, 0, v___x_123_);
lean_closure_set(v___f_142_, 1, v_k_126_);
lean_closure_set(v___f_142_, 2, v___x_128_);
lean_closure_set(v___f_142_, 3, v_b_127_);
v___x_143_ = lean_nat_mul(v_k_126_, v___x_123_);
lean_dec(v___x_123_);
v___x_144_ = lean_nat_add(v_k_126_, v___x_143_);
lean_dec(v___x_143_);
lean_dec(v_k_126_);
v___x_145_ = lp_TensorEngine_TensorEngine_Blocks_fnE(v___x_144_, v___f_142_);
return v___x_145_;
}
}
else
{
lean_object* v___f_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; 
lean_dec(v___f_124_);
lean_inc(v_k_126_);
lean_inc(v___x_123_);
v___f_146_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__2), 5, 4);
lean_closure_set(v___f_146_, 0, v___x_123_);
lean_closure_set(v___f_146_, 1, v_k_126_);
lean_closure_set(v___f_146_, 2, v___x_128_);
lean_closure_set(v___f_146_, 3, v_b_127_);
v___x_147_ = lean_nat_mul(v_k_126_, v___x_123_);
lean_dec(v___x_123_);
v___x_148_ = lean_nat_add(v_k_126_, v___x_147_);
lean_dec(v___x_147_);
lean_dec(v_k_126_);
v___x_149_ = lp_TensorEngine_TensorEngine_Blocks_fnE(v___x_148_, v___f_146_);
return v___x_149_;
}
}
else
{
lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; 
lean_dec(v_b_127_);
lean_dec(v___f_124_);
v___x_150_ = lean_nat_mul(v_k_126_, v___x_123_);
lean_dec(v___x_123_);
v___x_151_ = lean_nat_add(v_k_126_, v___x_150_);
lean_dec(v___x_150_);
lean_dec(v_k_126_);
v___x_152_ = lp_TensorEngine_TensorEngine_Blocks_fnE(v___x_151_, v___f_125_);
return v___x_152_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1(lean_object* v___x_153_, lean_object* v_x_154_){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_155_ = lean_nat_mul(v_x_154_, v___x_153_);
v___x_156_ = lean_nat_add(v_x_154_, v___x_155_);
lean_dec(v___x_155_);
v___x_157_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v___x_156_);
lean_dec(v___x_156_);
return v___x_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1___boxed(lean_object* v___x_158_, lean_object* v_x_159_){
_start:
{
lean_object* v_res_160_; 
v_res_160_ = lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1(v___x_158_, v_x_159_);
lean_dec(v_x_159_);
lean_dec(v___x_158_);
return v_res_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg(lean_object* v_ds_162_, lean_object* v_df_163_, lean_object* v_N_164_){
_start:
{
lean_object* v___f_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___f_169_; lean_object* v___f_170_; lean_object* v___x_171_; 
v___f_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___closed__0));
v___x_166_ = lean_nat_mul(v_N_164_, v_df_163_);
v___x_167_ = lean_nat_add(v_ds_162_, v___x_166_);
lean_dec(v___x_166_);
v___x_168_ = lean_nat_add(v___x_167_, v_N_164_);
lean_dec(v___x_167_);
lean_inc(v___x_168_);
v___f_169_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__3), 5, 3);
lean_closure_set(v___f_169_, 0, v___x_168_);
lean_closure_set(v___f_169_, 1, v___f_165_);
lean_closure_set(v___f_169_, 2, v___f_165_);
v___f_170_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___lam__1___boxed), 2, 1);
lean_closure_set(v___f_170_, 0, v___x_168_);
v___x_171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_171_, 0, v___f_169_);
lean_ctor_set(v___x_171_, 1, v___f_170_);
return v___x_171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg___boxed(lean_object* v_ds_172_, lean_object* v_df_173_, lean_object* v_N_174_){
_start:
{
lean_object* v_res_175_; 
v_res_175_ = lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg(v_ds_172_, v_df_173_, v_N_174_);
lean_dec(v_N_174_);
lean_dec(v_df_173_);
lean_dec(v_ds_172_);
return v_res_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW(lean_object* v_ds_176_, lean_object* v_df_177_, lean_object* v_N_178_, lean_object* v_hds_179_){
_start:
{
lean_object* v___x_180_; 
v___x_180_ = lp_TensorEngine_TensorEngine_Blocks_mtPW___redArg(v_ds_176_, v_df_177_, v_N_178_);
return v___x_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mtPW___boxed(lean_object* v_ds_181_, lean_object* v_df_182_, lean_object* v_N_183_, lean_object* v_hds_184_){
_start:
{
lean_object* v_res_185_; 
v_res_185_ = lp_TensorEngine_TensorEngine_Blocks_mtPW(v_ds_181_, v_df_182_, v_N_183_, v_hds_184_);
lean_dec(v_N_183_);
lean_dec(v_df_182_);
lean_dec(v_ds_181_);
return v_res_185_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm___redArg(lean_object* v_v_186_, lean_object* v_i_187_){
_start:
{
lean_object* v___x_188_; 
v___x_188_ = lean_apply_1(v_v_186_, v_i_187_);
return v___x_188_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm(lean_object* v_D_189_, lean_object* v_v_190_, lean_object* v_i_191_){
_start:
{
lean_object* v___x_192_; 
v___x_192_ = lean_apply_1(v_v_190_, v_i_191_);
return v___x_192_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jm___boxed(lean_object* v_D_193_, lean_object* v_v_194_, lean_object* v_i_195_){
_start:
{
lean_object* v_res_196_; 
v_res_196_ = lp_TensorEngine_TensorEngine_Blocks_jm(v_D_193_, v_v_194_, v_i_195_);
lean_dec(v_D_193_);
return v_res_196_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jr___lam__0(lean_object* v_D_197_, lean_object* v_v_198_, lean_object* v_t_x27_199_, lean_object* v_c_x27_200_){
_start:
{
lean_object* v___x_201_; lean_object* v_toFun_202_; lean_object* v___x_204_; uint8_t v_isShared_205_; uint8_t v_isSharedCheck_213_; 
v___x_201_ = lp_mathlib_finProdFinEquiv___redArg(v_D_197_);
v_toFun_202_ = lean_ctor_get(v___x_201_, 0);
v_isSharedCheck_213_ = !lean_is_exclusive(v___x_201_);
if (v_isSharedCheck_213_ == 0)
{
lean_object* v_unused_214_; 
v_unused_214_ = lean_ctor_get(v___x_201_, 1);
lean_dec(v_unused_214_);
v___x_204_ = v___x_201_;
v_isShared_205_ = v_isSharedCheck_213_;
goto v_resetjp_203_;
}
else
{
lean_inc(v_toFun_202_);
lean_dec(v___x_201_);
v___x_204_ = lean_box(0);
v_isShared_205_ = v_isSharedCheck_213_;
goto v_resetjp_203_;
}
v_resetjp_203_:
{
lean_object* v___x_206_; lean_object* v___x_208_; 
v___x_206_ = lean_unsigned_to_nat(2u);
if (v_isShared_205_ == 0)
{
lean_ctor_set(v___x_204_, 1, v_c_x27_200_);
lean_ctor_set(v___x_204_, 0, v_t_x27_199_);
v___x_208_ = v___x_204_;
goto v_reusejp_207_;
}
else
{
lean_object* v_reuseFailAlloc_212_; 
v_reuseFailAlloc_212_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_212_, 0, v_t_x27_199_);
lean_ctor_set(v_reuseFailAlloc_212_, 1, v_c_x27_200_);
v___x_208_ = v_reuseFailAlloc_212_;
goto v_reusejp_207_;
}
v_reusejp_207_:
{
lean_object* v___x_209_; lean_object* v___x_210_; lean_object* v___x_211_; 
v___x_209_ = lean_apply_1(v_toFun_202_, v___x_208_);
v___x_210_ = lean_nat_add(v___x_206_, v___x_209_);
lean_dec(v___x_209_);
v___x_211_ = lean_apply_1(v_v_198_, v___x_210_);
return v___x_211_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jr(lean_object* v_D_215_, lean_object* v_v_216_, lean_object* v_t_217_, lean_object* v_c_218_){
_start:
{
lean_object* v___f_219_; lean_object* v___x_220_; lean_object* v___x_221_; 
lean_inc(v_D_215_);
v___f_219_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_jr___lam__0), 4, 2);
lean_closure_set(v___f_219_, 0, v_D_215_);
lean_closure_set(v___f_219_, 1, v_v_216_);
v___x_220_ = lean_unsigned_to_nat(4u);
v___x_221_ = lp_TensorEngine_TensorEngine_Blocks_rdc(v_D_215_, v___x_220_, v___f_219_, v_t_217_, v_c_218_);
lean_dec(v_D_215_);
return v___x_221_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v___redArg(lean_object* v_D_222_, lean_object* v_v_223_, lean_object* v_e_224_){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; 
v___x_225_ = lean_unsigned_to_nat(1u);
v___x_226_ = lp_TensorEngine_TensorEngine_Blocks_jr(v_D_222_, v_v_223_, v___x_225_, v_e_224_);
return v___x_226_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v(lean_object* v_D_227_, lean_object* v_N_228_, lean_object* v_v_229_, lean_object* v_e_230_){
_start:
{
lean_object* v___x_231_; 
v___x_231_ = lp_TensorEngine_TensorEngine_Blocks_r0v___redArg(v_D_227_, v_v_229_, v_e_230_);
return v___x_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_r0v___boxed(lean_object* v_D_232_, lean_object* v_N_233_, lean_object* v_v_234_, lean_object* v_e_235_){
_start:
{
lean_object* v_res_236_; 
v_res_236_ = lp_TensorEngine_TensorEngine_Blocks_r0v(v_D_232_, v_N_233_, v_v_234_, v_e_235_);
lean_dec(v_N_233_);
return v_res_236_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___redArg(lean_object* v_df_237_, lean_object* v_e_238_, lean_object* v_c_239_){
_start:
{
lean_object* v___x_240_; lean_object* v___x_241_; 
v___x_240_ = lean_nat_mul(v_df_237_, v_e_238_);
v___x_241_ = lean_nat_add(v_c_239_, v___x_240_);
lean_dec(v___x_240_);
return v___x_241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___redArg___boxed(lean_object* v_df_242_, lean_object* v_e_243_, lean_object* v_c_244_){
_start:
{
lean_object* v_res_245_; 
v_res_245_ = lp_TensorEngine_TensorEngine_Blocks_hc___redArg(v_df_242_, v_e_243_, v_c_244_);
lean_dec(v_c_244_);
lean_dec(v_e_243_);
lean_dec(v_df_242_);
return v_res_245_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc(lean_object* v_df_246_, lean_object* v_N_247_, lean_object* v_e_248_, lean_object* v_c_249_){
_start:
{
lean_object* v___x_250_; lean_object* v___x_251_; 
v___x_250_ = lean_nat_mul(v_df_246_, v_e_248_);
v___x_251_ = lean_nat_add(v_c_249_, v___x_250_);
lean_dec(v___x_250_);
return v___x_251_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_hc___boxed(lean_object* v_df_252_, lean_object* v_N_253_, lean_object* v_e_254_, lean_object* v_c_255_){
_start:
{
lean_object* v_res_256_; 
v_res_256_ = lp_TensorEngine_TensorEngine_Blocks_hc(v_df_252_, v_N_253_, v_e_254_, v_c_255_);
lean_dec(v_c_255_);
lean_dec(v_e_254_);
lean_dec(v_N_253_);
lean_dec(v_df_252_);
return v_res_256_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0(lean_object* v_df_257_, lean_object* v_e_258_, lean_object* v_D_259_, lean_object* v_v_260_, lean_object* v_act_261_, lean_object* v_c_262_){
_start:
{
lean_object* v___x_263_; lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___f_270_; 
v___x_263_ = lean_unsigned_to_nat(3u);
v___x_264_ = lean_nat_mul(v_df_257_, v_e_258_);
v___x_265_ = lean_nat_add(v_c_262_, v___x_264_);
lean_dec(v___x_264_);
lean_inc(v___x_265_);
lean_inc(v_v_260_);
lean_inc(v_D_259_);
v___x_266_ = lp_TensorEngine_TensorEngine_Blocks_jr(v_D_259_, v_v_260_, v___x_263_, v___x_265_);
v___x_267_ = lean_unsigned_to_nat(2u);
v___x_268_ = lp_TensorEngine_TensorEngine_Blocks_jr(v_D_259_, v_v_260_, v___x_267_, v___x_265_);
v___x_269_ = lean_apply_1(v_act_261_, v___x_268_);
v___f_270_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_270_, 0, v___x_266_);
lean_closure_set(v___f_270_, 1, v___x_269_);
return v___f_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0___boxed(lean_object* v_df_271_, lean_object* v_e_272_, lean_object* v_D_273_, lean_object* v_v_274_, lean_object* v_act_275_, lean_object* v_c_276_){
_start:
{
lean_object* v_res_277_; 
v_res_277_ = lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0(v_df_271_, v_e_272_, v_D_273_, v_v_274_, v_act_275_, v_c_276_);
lean_dec(v_c_276_);
lean_dec(v_e_272_);
lean_dec(v_df_271_);
return v_res_277_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___redArg(lean_object* v_D_278_, lean_object* v_df_279_, lean_object* v_act_280_, lean_object* v_v_281_, lean_object* v_e_282_){
_start:
{
lean_object* v___f_283_; lean_object* v___x_284_; lean_object* v___x_285_; 
lean_inc(v_df_279_);
v___f_283_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_wv___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_283_, 0, v_df_279_);
lean_closure_set(v___f_283_, 1, v_e_282_);
lean_closure_set(v___f_283_, 2, v_D_278_);
lean_closure_set(v___f_283_, 3, v_v_281_);
lean_closure_set(v___f_283_, 4, v_act_280_);
v___x_284_ = l_List_finRange(v_df_279_);
v___x_285_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_284_, v___f_283_);
return v___x_285_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv(lean_object* v_D_286_, lean_object* v_df_287_, lean_object* v_N_288_, lean_object* v_act_289_, lean_object* v_v_290_, lean_object* v_e_291_){
_start:
{
lean_object* v___x_292_; 
v___x_292_ = lp_TensorEngine_TensorEngine_Blocks_wv___redArg(v_D_286_, v_df_287_, v_act_289_, v_v_290_, v_e_291_);
return v___x_292_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_wv___boxed(lean_object* v_D_293_, lean_object* v_df_294_, lean_object* v_N_295_, lean_object* v_act_296_, lean_object* v_v_297_, lean_object* v_e_298_){
_start:
{
lean_object* v_res_299_; 
v_res_299_ = lp_TensorEngine_TensorEngine_Blocks_wv(v_D_293_, v_df_294_, v_N_295_, v_act_296_, v_v_297_, v_e_298_);
lean_dec(v_N_295_);
return v_res_299_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0(void){
_start:
{
lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; 
v___x_300_ = lean_unsigned_to_nat(2u);
v___x_301_ = lean_unsigned_to_nat(1u);
v___x_302_ = lean_nat_mod(v___x_301_, v___x_300_);
return v___x_302_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1(void){
_start:
{
lean_object* v___x_303_; lean_object* v___x_304_; lean_object* v___x_305_; 
v___x_303_ = lean_unsigned_to_nat(2u);
v___x_304_ = lean_unsigned_to_nat(0u);
v___x_305_ = lean_nat_mod(v___x_304_, v___x_303_);
return v___x_305_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___redArg(lean_object* v_00_u03b7_306_, lean_object* v_ys_307_, lean_object* v_v_308_){
_start:
{
lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___f_311_; lean_object* v___f_312_; lean_object* v___f_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___f_316_; 
v___x_309_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0, &lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__0);
lean_inc(v_v_308_);
v___x_310_ = lean_apply_1(v_v_308_, v___x_309_);
v___f_311_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_311_, 0, v_ys_307_);
v___f_312_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_312_, 0, v___x_310_);
lean_closure_set(v___f_312_, 1, v___f_311_);
v___f_313_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_313_, 0, v_00_u03b7_306_);
lean_closure_set(v___f_313_, 1, v___f_312_);
v___x_314_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1, &lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Blocks_dFv___redArg___closed__1);
v___x_315_ = lean_apply_1(v_v_308_, v___x_314_);
v___f_316_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_316_, 0, v___f_313_);
lean_closure_set(v___f_316_, 1, v___x_315_);
return v___f_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv(lean_object* v_D_317_, lean_object* v_00_u03b7_318_, lean_object* v_ys_319_, lean_object* v_v_320_){
_start:
{
lean_object* v___x_321_; 
v___x_321_ = lp_TensorEngine_TensorEngine_Blocks_dFv___redArg(v_00_u03b7_318_, v_ys_319_, v_v_320_);
return v___x_321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_dFv___boxed(lean_object* v_D_322_, lean_object* v_00_u03b7_323_, lean_object* v_ys_324_, lean_object* v_v_325_){
_start:
{
lean_object* v_res_326_; 
v_res_326_ = lp_TensorEngine_TensorEngine_Blocks_dFv(v_D_322_, v_00_u03b7_323_, v_ys_324_, v_v_325_);
lean_dec(v_D_322_);
return v_res_326_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs___redArg(lean_object* v_x_327_, lean_object* v_a_328_){
_start:
{
lean_object* v___x_329_; 
v___x_329_ = lean_apply_1(v_x_327_, v_a_328_);
return v___x_329_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs(lean_object* v_N_330_, lean_object* v_d_331_, lean_object* v_x_332_, lean_object* v_a_333_){
_start:
{
lean_object* v___x_334_; 
v___x_334_ = lean_apply_1(v_x_332_, v_a_333_);
return v___x_334_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mxs___boxed(lean_object* v_N_335_, lean_object* v_d_336_, lean_object* v_x_337_, lean_object* v_a_338_){
_start:
{
lean_object* v_res_339_; 
v_res_339_ = lp_TensorEngine_TensorEngine_Blocks_mxs(v_N_335_, v_d_336_, v_x_337_, v_a_338_);
lean_dec(v_d_336_);
lean_dec(v_N_335_);
return v_res_339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___redArg(lean_object* v_N_340_, lean_object* v_x_341_, lean_object* v_i_342_){
_start:
{
lean_object* v___x_343_; lean_object* v___x_344_; 
v___x_343_ = lean_nat_add(v_N_340_, v_i_342_);
v___x_344_ = lean_apply_1(v_x_341_, v___x_343_);
return v___x_344_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___redArg___boxed(lean_object* v_N_345_, lean_object* v_x_346_, lean_object* v_i_347_){
_start:
{
lean_object* v_res_348_; 
v_res_348_ = lp_TensorEngine_TensorEngine_Blocks_xv___redArg(v_N_345_, v_x_346_, v_i_347_);
lean_dec(v_i_347_);
lean_dec(v_N_345_);
return v_res_348_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv(lean_object* v_N_349_, lean_object* v_d_350_, lean_object* v_x_351_, lean_object* v_i_352_){
_start:
{
lean_object* v___x_353_; 
v___x_353_ = lp_TensorEngine_TensorEngine_Blocks_xv___redArg(v_N_349_, v_x_351_, v_i_352_);
return v___x_353_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_xv___boxed(lean_object* v_N_354_, lean_object* v_d_355_, lean_object* v_x_356_, lean_object* v_i_357_){
_start:
{
lean_object* v_res_358_; 
v_res_358_ = lp_TensorEngine_TensorEngine_Blocks_xv(v_N_354_, v_d_355_, v_x_356_, v_i_357_);
lean_dec(v_i_357_);
lean_dec(v_d_355_);
lean_dec(v_N_354_);
return v_res_358_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__0(lean_object* v_q_359_){
_start:
{
lean_object* v___x_360_; 
v___x_360_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_360_, 0, v_q_359_);
return v___x_360_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1(lean_object* v___x_361_, lean_object* v_x_362_){
_start:
{
lean_object* v___x_363_; 
v___x_363_ = lp_TensorEngine_TensorEngine_Blocks_zeroE(v___x_361_);
return v___x_363_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1___boxed(lean_object* v___x_364_, lean_object* v_x_365_){
_start:
{
lean_object* v_res_366_; 
v_res_366_ = lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1(v___x_364_, v_x_365_);
lean_dec(v_x_365_);
lean_dec(v___x_364_);
return v_res_366_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf(lean_object* v_D_368_, lean_object* v_i_369_){
_start:
{
lean_object* v___f_370_; lean_object* v___x_371_; lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___f_374_; lean_object* v___x_375_; 
v___f_370_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_jtf___closed__0));
v___x_371_ = lean_unsigned_to_nat(2u);
v___x_372_ = lean_unsigned_to_nat(4u);
v___x_373_ = lean_nat_mul(v___x_372_, v_D_368_);
v___f_374_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_jtf___lam__1___boxed), 2, 1);
lean_closure_set(v___f_374_, 0, v___x_373_);
v___x_375_ = l_Fin_addCases___redArg(v___x_371_, v___f_374_, v___f_370_, v_i_369_);
return v___x_375_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_jtf___boxed(lean_object* v_D_376_, lean_object* v_i_377_){
_start:
{
lean_object* v_res_378_; 
v_res_378_ = lp_TensorEngine_TensorEngine_Blocks_jtf(v_D_376_, v_i_377_);
lean_dec(v_D_376_);
return v_res_378_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeWit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_StatPw(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopKExpr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeTrain(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_MoeWit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_StatPw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopKExpr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_TrainExec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
