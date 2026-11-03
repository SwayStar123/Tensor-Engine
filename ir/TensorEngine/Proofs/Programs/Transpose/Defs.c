// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Transpose.Defs
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.Defs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_TensorEngine_TensorEngine_Programs_inp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_init___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___redArg___lam__0(lean_object* v_mat_1_, lean_object* v_k_2_, lean_object* v_00_u03c3_3_, lean_object* v_00_u03c6_4_, lean_object* v_u_5_, lean_object* v_s_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; uint8_t v___x_9_; 
lean_inc_ref(v_mat_1_);
lean_inc(v_s_6_);
v___x_7_ = lean_apply_1(v_mat_1_, v_s_6_);
lean_inc(v_k_2_);
v___x_8_ = lean_apply_1(v_mat_1_, v_k_2_);
v___x_9_ = lean_nat_dec_eq(v___x_7_, v___x_8_);
lean_dec(v___x_8_);
lean_dec(v___x_7_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
lean_dec(v_s_6_);
lean_dec(v_u_5_);
lean_dec(v_00_u03c6_4_);
lean_dec(v_00_u03c3_3_);
lean_dec(v_k_2_);
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lp_TensorEngine_TensorEngine_Programs_inp(v_00_u03c3_3_, v_00_u03c6_4_, v_k_2_, v_s_6_, v_u_5_);
lean_dec(v_k_2_);
return v___x_11_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___redArg(lean_object* v_mat_12_, lean_object* v_00_u03c3_13_, lean_object* v_00_u03c6_14_, lean_object* v_k_15_, lean_object* v_u_16_){
_start:
{
lean_object* v___f_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
lean_inc(v_k_15_);
v___f_17_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_partIn___redArg___lam__0), 6, 5);
lean_closure_set(v___f_17_, 0, v_mat_12_);
lean_closure_set(v___f_17_, 1, v_k_15_);
lean_closure_set(v___f_17_, 2, v_00_u03c3_13_);
lean_closure_set(v___f_17_, 3, v_00_u03c6_14_);
lean_closure_set(v___f_17_, 4, v_u_16_);
v___x_18_ = l_List_finRange(v_k_15_);
v___x_19_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_18_, v___f_17_);
return v___x_19_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn(lean_object* v_M_20_, lean_object* v_mat_21_, lean_object* v_00_u03c3_22_, lean_object* v_00_u03c6_23_, lean_object* v_k_24_, lean_object* v_u_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Programs_partIn___redArg(v_mat_21_, v_00_u03c3_22_, v_00_u03c6_23_, v_k_24_, v_u_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partIn___boxed(lean_object* v_M_27_, lean_object* v_mat_28_, lean_object* v_00_u03c3_29_, lean_object* v_00_u03c6_30_, lean_object* v_k_31_, lean_object* v_u_32_){
_start:
{
lean_object* v_res_33_; 
v_res_33_ = lp_TensorEngine_TensorEngine_Programs_partIn(v_M_27_, v_mat_28_, v_00_u03c3_29_, v_00_u03c6_30_, v_k_31_, v_u_32_);
lean_dec(v_M_27_);
return v_res_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___redArg___lam__0(lean_object* v_mat_34_, lean_object* v_k_35_, lean_object* v_u_36_, lean_object* v_s_37_){
_start:
{
lean_object* v___x_38_; lean_object* v___x_39_; uint8_t v___x_40_; 
lean_inc_ref(v_mat_34_);
lean_inc(v_s_37_);
v___x_38_ = lean_apply_1(v_mat_34_, v_s_37_);
v___x_39_ = lean_apply_1(v_mat_34_, v_k_35_);
v___x_40_ = lean_nat_dec_eq(v___x_38_, v___x_39_);
lean_dec(v___x_39_);
lean_dec(v___x_38_);
if (v___x_40_ == 0)
{
lean_object* v___x_41_; 
lean_dec(v_s_37_);
lean_dec(v_u_36_);
v___x_41_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_41_;
}
else
{
lean_object* v___x_42_; 
v___x_42_ = lean_apply_1(v_u_36_, v_s_37_);
return v___x_42_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___redArg(lean_object* v_mat_43_, lean_object* v_k_44_, lean_object* v_u_45_){
_start:
{
lean_object* v___f_46_; lean_object* v___x_47_; lean_object* v___x_48_; 
lean_inc(v_k_44_);
v___f_46_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_partOut___redArg___lam__0), 4, 3);
lean_closure_set(v___f_46_, 0, v_mat_43_);
lean_closure_set(v___f_46_, 1, v_k_44_);
lean_closure_set(v___f_46_, 2, v_u_45_);
v___x_47_ = l_List_finRange(v_k_44_);
v___x_48_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_47_, v___f_46_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut(lean_object* v_M_49_, lean_object* v_mat_50_, lean_object* v_k_51_, lean_object* v_u_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_TensorEngine_Programs_partOut___redArg(v_mat_50_, v_k_51_, v_u_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_partOut___boxed(lean_object* v_M_54_, lean_object* v_mat_55_, lean_object* v_k_56_, lean_object* v_u_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine_TensorEngine_Programs_partOut(v_M_54_, v_mat_55_, v_k_56_, v_u_57_);
lean_dec(v_M_54_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___redArg___boxed(lean_object* v_mat_59_, lean_object* v_00_u03c3_60_, lean_object* v_00_u03c6_61_, lean_object* v_x_62_, lean_object* v_a_63_, lean_object* v_a_64_, lean_object* v_a_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine_TensorEngine_Programs_phiT___redArg(v_mat_59_, v_00_u03c3_60_, v_00_u03c6_61_, v_x_62_, v_a_63_, v_a_64_, v_a_65_);
lean_dec(v_x_62_);
return v_res_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___redArg(lean_object* v_mat_67_, lean_object* v_00_u03c3_68_, lean_object* v_00_u03c6_69_, lean_object* v_x_70_, lean_object* v_a_71_, lean_object* v_a_72_, lean_object* v_a_73_){
_start:
{
lean_object* v_zero_74_; uint8_t v_isZero_75_; lean_object* v_one_76_; lean_object* v_n_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v_fst_82_; lean_object* v_snd_83_; lean_object* v___x_84_; lean_object* v___f_85_; lean_object* v___x_86_; lean_object* v___f_87_; lean_object* v___f_88_; lean_object* v___x_89_; 
v_zero_74_ = lean_unsigned_to_nat(0u);
v_isZero_75_ = lean_nat_dec_eq(v_x_70_, v_zero_74_);
v_one_76_ = lean_unsigned_to_nat(1u);
v_n_77_ = lean_nat_sub(v_x_70_, v_one_76_);
lean_inc_ref(v_a_71_);
lean_inc_n(v_n_77_, 6);
v___x_78_ = lean_alloc_closure((void*)(lp_mathlib_Fin_init___boxed), 4, 3);
lean_closure_set(v___x_78_, 0, v_n_77_);
lean_closure_set(v___x_78_, 1, lean_box(0));
lean_closure_set(v___x_78_, 2, v_a_71_);
lean_inc(v_a_72_);
v___x_79_ = lean_alloc_closure((void*)(lp_mathlib_Fin_init___boxed), 4, 3);
lean_closure_set(v___x_79_, 0, v_n_77_);
lean_closure_set(v___x_79_, 1, lean_box(0));
lean_closure_set(v___x_79_, 2, v_a_72_);
lean_inc(v_00_u03c6_69_);
lean_inc(v_00_u03c3_68_);
lean_inc_ref(v_mat_67_);
v___x_80_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Programs_phiT___redArg___boxed), 7, 6);
lean_closure_set(v___x_80_, 0, v_mat_67_);
lean_closure_set(v___x_80_, 1, v_00_u03c3_68_);
lean_closure_set(v___x_80_, 2, v_00_u03c6_69_);
lean_closure_set(v___x_80_, 3, v_n_77_);
lean_closure_set(v___x_80_, 4, v___x_78_);
lean_closure_set(v___x_80_, 5, v___x_79_);
v___x_81_ = lean_apply_1(v_a_71_, v_n_77_);
v_fst_82_ = lean_ctor_get(v___x_81_, 0);
lean_inc(v_fst_82_);
v_snd_83_ = lean_ctor_get(v___x_81_, 1);
lean_inc(v_snd_83_);
lean_dec_ref(v___x_81_);
lean_inc_ref(v___x_80_);
v___x_84_ = lp_TensorEngine_TensorEngine_Programs_partIn___redArg(v_mat_67_, v_00_u03c3_68_, v_00_u03c6_69_, v_n_77_, v___x_80_);
v___f_85_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_85_, 0, v_snd_83_);
lean_closure_set(v___f_85_, 1, v___x_84_);
v___x_86_ = lean_apply_1(v_a_72_, v_n_77_);
v___f_87_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_87_, 0, v_fst_82_);
lean_closure_set(v___f_87_, 1, v___x_86_);
v___f_88_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_88_, 0, v___f_85_);
lean_closure_set(v___f_88_, 1, v___f_87_);
v___x_89_ = lp_mathlib_Fin_snoc___redArg(v_n_77_, v___x_80_, v___f_88_, v_a_73_);
lean_dec_ref(v___f_88_);
lean_dec(v_n_77_);
return v___x_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT(lean_object* v_M_90_, lean_object* v_mat_91_, lean_object* v_00_u03c3_92_, lean_object* v_00_u03c6_93_, lean_object* v_x_94_, lean_object* v_a_95_, lean_object* v_a_96_, lean_object* v_a_97_){
_start:
{
lean_object* v___x_98_; 
v___x_98_ = lp_TensorEngine_TensorEngine_Programs_phiT___redArg(v_mat_91_, v_00_u03c3_92_, v_00_u03c6_93_, v_x_94_, v_a_95_, v_a_96_, v_a_97_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_phiT___boxed(lean_object* v_M_99_, lean_object* v_mat_100_, lean_object* v_00_u03c3_101_, lean_object* v_00_u03c6_102_, lean_object* v_x_103_, lean_object* v_a_104_, lean_object* v_a_105_, lean_object* v_a_106_){
_start:
{
lean_object* v_res_107_; 
v_res_107_ = lp_TensorEngine_TensorEngine_Programs_phiT(v_M_99_, v_mat_100_, v_00_u03c3_101_, v_00_u03c6_102_, v_x_103_, v_a_104_, v_a_105_, v_a_106_);
lean_dec(v_x_103_);
lean_dec(v_M_99_);
return v_res_107_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
