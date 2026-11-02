// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RectZdot.RayTransfer
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.RectZdot.RayExact public import TensorEngine.Proofs.Programs.Stability.Inputs public import TensorEngine.Proofs.Programs.Stability.Program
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
lean_object* lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Multiset_filter___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize___redArg(lean_object* v_d_1_, lean_object* v_00_u03bc_2_, lean_object* v_w_3_, lean_object* v_c_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_5_ = lean_apply_1(v_00_u03bc_2_, v_w_3_);
v___x_6_ = lean_apply_1(v_d_1_, v_c_4_);
v___x_7_ = lean_nat_mul(v___x_5_, v___x_6_);
lean_dec(v___x_6_);
lean_dec(v___x_5_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize(lean_object* v_P_8_, lean_object* v_d_9_, lean_object* v_00_u03bc_10_, lean_object* v_w_11_, lean_object* v_c_12_){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_apply_1(v_00_u03bc_10_, v_w_11_);
v___x_14_ = lean_apply_1(v_d_9_, v_c_12_);
v___x_15_ = lean_nat_mul(v___x_13_, v___x_14_);
lean_dec(v___x_14_);
lean_dec(v___x_13_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_blkSize___boxed(lean_object* v_P_16_, lean_object* v_d_17_, lean_object* v_00_u03bc_18_, lean_object* v_w_19_, lean_object* v_c_20_){
_start:
{
lean_object* v_res_21_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Blocks_blkSize(v_P_16_, v_d_17_, v_00_u03bc_18_, v_w_19_, v_c_20_);
lean_dec_ref(v_P_16_);
return v_res_21_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0(lean_object* v_n1_22_, lean_object* v_w_23_, lean_object* v_c_24_, lean_object* v_00_u03bc_25_, lean_object* v_d_26_, lean_object* v_a_27_){
_start:
{
lean_object* v___x_28_; uint8_t v___x_29_; 
lean_inc(v_c_24_);
lean_inc(v_w_23_);
v___x_28_ = lean_apply_2(v_n1_22_, v_w_23_, v_c_24_);
v___x_29_ = lean_nat_dec_le(v___x_28_, v_a_27_);
lean_dec(v___x_28_);
if (v___x_29_ == 0)
{
lean_dec_ref(v_d_26_);
lean_dec_ref(v_00_u03bc_25_);
lean_dec(v_c_24_);
lean_dec(v_w_23_);
return v___x_29_;
}
else
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; uint8_t v___x_33_; 
v___x_30_ = lean_apply_1(v_00_u03bc_25_, v_w_23_);
v___x_31_ = lean_apply_1(v_d_26_, v_c_24_);
v___x_32_ = lean_nat_mul(v___x_30_, v___x_31_);
lean_dec(v___x_31_);
lean_dec(v___x_30_);
v___x_33_ = lean_nat_dec_lt(v_a_27_, v___x_32_);
lean_dec(v___x_32_);
return v___x_33_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0___boxed(lean_object* v_n1_34_, lean_object* v_w_35_, lean_object* v_c_36_, lean_object* v_00_u03bc_37_, lean_object* v_d_38_, lean_object* v_a_39_){
_start:
{
uint8_t v_res_40_; lean_object* v_r_41_; 
v_res_40_ = lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0(v_n1_34_, v_w_35_, v_c_36_, v_00_u03bc_37_, v_d_38_, v_a_39_);
lean_dec(v_a_39_);
v_r_41_ = lean_box(v_res_40_);
return v_r_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg(lean_object* v_d_42_, lean_object* v_00_u03bc_43_, lean_object* v_n1_44_, lean_object* v_c_45_, lean_object* v_w_46_){
_start:
{
lean_object* v___f_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
lean_inc(v_w_46_);
v___f_47_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_47_, 0, v_n1_44_);
lean_closure_set(v___f_47_, 1, v_w_46_);
lean_closure_set(v___f_47_, 2, v_c_45_);
lean_closure_set(v___f_47_, 3, v_00_u03bc_43_);
lean_closure_set(v___f_47_, 4, v_d_42_);
v___x_48_ = l_List_finRange(v_w_46_);
v___x_49_ = lp_mathlib_Multiset_filter___redArg(v___f_47_, v___x_48_);
return v___x_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet(lean_object* v_P_50_, lean_object* v_d_51_, lean_object* v_00_u03bc_52_, lean_object* v_n1_53_, lean_object* v_c_54_, lean_object* v_w_55_){
_start:
{
lean_object* v___f_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
lean_inc(v_w_55_);
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_mmSet___redArg___lam__0___boxed), 6, 5);
lean_closure_set(v___f_56_, 0, v_n1_53_);
lean_closure_set(v___f_56_, 1, v_w_55_);
lean_closure_set(v___f_56_, 2, v_c_54_);
lean_closure_set(v___f_56_, 3, v_00_u03bc_52_);
lean_closure_set(v___f_56_, 4, v_d_51_);
v___x_57_ = l_List_finRange(v_w_55_);
v___x_58_ = lp_mathlib_Multiset_filter___redArg(v___f_56_, v___x_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_mmSet___boxed(lean_object* v_P_59_, lean_object* v_d_60_, lean_object* v_00_u03bc_61_, lean_object* v_n1_62_, lean_object* v_c_63_, lean_object* v_w_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Blocks_mmSet(v_P_59_, v_d_60_, v_00_u03bc_61_, v_n1_62_, v_c_63_, v_w_64_);
lean_dec_ref(v_P_59_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___redArg(lean_object* v_P_66_, lean_object* v_c_67_, lean_object* v_n_68_, lean_object* v_G_69_, lean_object* v_i_70_, lean_object* v_t_71_){
_start:
{
lean_object* v___x_72_; uint8_t v___x_73_; 
lean_inc(v_t_71_);
v___x_72_ = lp_TensorEngine_TensorEngine_Blocks_CSpec_outC(v_P_66_, v_t_71_);
v___x_73_ = lean_nat_dec_eq(v___x_72_, v_c_67_);
lean_dec(v___x_72_);
if (v___x_73_ == 0)
{
lean_object* v___x_74_; 
lean_dec(v_t_71_);
lean_dec(v_i_70_);
lean_dec(v_G_69_);
v___x_74_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_74_;
}
else
{
uint8_t v___x_75_; 
v___x_75_ = lean_nat_dec_lt(v_i_70_, v_n_68_);
if (v___x_75_ == 0)
{
lean_object* v___x_76_; 
lean_dec(v_t_71_);
lean_dec(v_i_70_);
lean_dec(v_G_69_);
v___x_76_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_76_;
}
else
{
lean_object* v___x_77_; 
v___x_77_ = lean_apply_2(v_G_69_, v_i_70_, v_t_71_);
return v___x_77_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___redArg___boxed(lean_object* v_P_78_, lean_object* v_c_79_, lean_object* v_n_80_, lean_object* v_G_81_, lean_object* v_i_82_, lean_object* v_t_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Blocks_maskA___redArg(v_P_78_, v_c_79_, v_n_80_, v_G_81_, v_i_82_, v_t_83_);
lean_dec(v_n_80_);
lean_dec(v_c_79_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA(lean_object* v_P_85_, lean_object* v_c_86_, lean_object* v_n_87_, lean_object* v_w_88_, lean_object* v_K_89_, lean_object* v_G_90_, lean_object* v_i_91_, lean_object* v_t_92_){
_start:
{
lean_object* v___x_93_; 
v___x_93_ = lp_TensorEngine_TensorEngine_Blocks_maskA___redArg(v_P_85_, v_c_86_, v_n_87_, v_G_90_, v_i_91_, v_t_92_);
return v___x_93_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_maskA___boxed(lean_object* v_P_94_, lean_object* v_c_95_, lean_object* v_n_96_, lean_object* v_w_97_, lean_object* v_K_98_, lean_object* v_G_99_, lean_object* v_i_100_, lean_object* v_t_101_){
_start:
{
lean_object* v_res_102_; 
v_res_102_ = lp_TensorEngine_TensorEngine_Blocks_maskA(v_P_94_, v_c_95_, v_n_96_, v_w_97_, v_K_98_, v_G_99_, v_i_100_, v_t_101_);
lean_dec(v_K_98_);
lean_dec(v_w_97_);
lean_dec(v_n_96_);
lean_dec(v_c_95_);
return v_res_102_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayExact(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Inputs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Program(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayTransfer(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayExact(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Inputs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Program(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
