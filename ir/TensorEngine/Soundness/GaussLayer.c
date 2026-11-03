// Lean compiler output
// Module: TensorEngine.Soundness.GaussLayer
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Plumbing public import TensorEngine.Soundness.Defs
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__0(lean_object* v_i_1_, lean_object* v_W_2_, lean_object* v_c_3_, lean_object* v_j_4_){
_start:
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; 
lean_inc(v_j_4_);
v___x_5_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_5_, 0, v_i_1_);
lean_ctor_set(v___x_5_, 1, v_j_4_);
v___x_6_ = lean_apply_1(v_W_2_, v___x_5_);
v___x_7_ = lean_apply_1(v_c_3_, v_j_4_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_8_, 0, v___x_6_);
lean_closure_set(v___f_8_, 1, v___x_7_);
return v___f_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__1(lean_object* v_c_9_, lean_object* v_n_10_, lean_object* v_W_11_, lean_object* v_i_12_){
_start:
{
lean_object* v___f_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___f_13_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__0), 4, 3);
lean_closure_set(v___f_13_, 0, v_i_12_);
lean_closure_set(v___f_13_, 1, v_W_11_);
lean_closure_set(v___f_13_, 2, v_c_9_);
v___x_14_ = l_List_finRange(v_n_10_);
v___x_15_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_14_, v___f_13_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowLin(lean_object* v_n_16_, lean_object* v_c_17_){
_start:
{
lean_object* v___f_18_; 
v___f_18_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_rowLin___lam__1), 4, 2);
lean_closure_set(v___f_18_, 0, v_c_17_);
lean_closure_set(v___f_18_, 1, v_n_16_);
return v___f_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin___lam__0(lean_object* v_j_19_, lean_object* v_W_20_, lean_object* v_c_21_, lean_object* v_i_22_){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___f_26_; 
lean_inc(v_i_22_);
v___x_23_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_23_, 0, v_i_22_);
lean_ctor_set(v___x_23_, 1, v_j_19_);
v___x_24_ = lean_apply_1(v_W_20_, v___x_23_);
v___x_25_ = lean_apply_1(v_c_21_, v_i_22_);
v___f_26_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_26_, 0, v___x_24_);
lean_closure_set(v___f_26_, 1, v___x_25_);
return v___f_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin___lam__1(lean_object* v_c_27_, lean_object* v_n_28_, lean_object* v_W_29_, lean_object* v_j_30_){
_start:
{
lean_object* v___f_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___f_31_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_colLin___lam__0), 4, 3);
lean_closure_set(v___f_31_, 0, v_j_30_);
lean_closure_set(v___f_31_, 1, v_W_29_);
lean_closure_set(v___f_31_, 2, v_c_27_);
v___x_32_ = l_List_finRange(v_n_28_);
v___x_33_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_32_, v___f_31_);
return v___x_33_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_colLin(lean_object* v_n_34_, lean_object* v_c_35_){
_start:
{
lean_object* v___f_36_; 
v___f_36_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_colLin___lam__1), 4, 2);
lean_closure_set(v___f_36_, 0, v_c_35_);
lean_closure_set(v___f_36_, 1, v_n_34_);
return v___f_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin___lam__0(lean_object* v_c_37_, lean_object* v_W_38_, lean_object* v_u_39_, lean_object* v_j_40_){
_start:
{
lean_object* v_fst_41_; lean_object* v_snd_42_; lean_object* v___x_44_; uint8_t v_isShared_45_; uint8_t v_isSharedCheck_61_; 
v_fst_41_ = lean_ctor_get(v_c_37_, 0);
v_snd_42_ = lean_ctor_get(v_c_37_, 1);
v_isSharedCheck_61_ = !lean_is_exclusive(v_c_37_);
if (v_isSharedCheck_61_ == 0)
{
v___x_44_ = v_c_37_;
v_isShared_45_ = v_isSharedCheck_61_;
goto v_resetjp_43_;
}
else
{
lean_inc(v_snd_42_);
lean_inc(v_fst_41_);
lean_dec(v_c_37_);
v___x_44_ = lean_box(0);
v_isShared_45_ = v_isSharedCheck_61_;
goto v_resetjp_43_;
}
v_resetjp_43_:
{
lean_object* v___x_47_; 
lean_inc(v_j_40_);
if (v_isShared_45_ == 0)
{
lean_ctor_set(v___x_44_, 1, v_j_40_);
v___x_47_ = v___x_44_;
goto v_reusejp_46_;
}
else
{
lean_object* v_reuseFailAlloc_60_; 
v_reuseFailAlloc_60_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_60_, 0, v_fst_41_);
lean_ctor_set(v_reuseFailAlloc_60_, 1, v_j_40_);
v___x_47_ = v_reuseFailAlloc_60_;
goto v_reusejp_46_;
}
v_reusejp_46_:
{
lean_object* v___x_48_; lean_object* v___y_50_; uint8_t v___x_57_; 
v___x_48_ = lean_apply_1(v_W_38_, v___x_47_);
v___x_57_ = lean_nat_dec_eq(v_j_40_, v_snd_42_);
if (v___x_57_ == 0)
{
lean_object* v___x_58_; 
v___x_58_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
v___y_50_ = v___x_58_;
goto v___jp_49_;
}
else
{
lean_object* v___x_59_; 
v___x_59_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___y_50_ = v___x_59_;
goto v___jp_49_;
}
v___jp_49_:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___f_53_; lean_object* v___f_54_; lean_object* v___f_55_; lean_object* v___f_56_; 
lean_inc(v_u_39_);
v___x_51_ = lean_apply_1(v_u_39_, v_j_40_);
v___x_52_ = lean_apply_1(v_u_39_, v_snd_42_);
v___f_53_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_53_, 0, v___x_51_);
lean_closure_set(v___f_53_, 1, v___x_52_);
v___f_54_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_54_, 0, v___f_53_);
lean_inc(v___y_50_);
v___f_55_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_55_, 0, v___y_50_);
lean_closure_set(v___f_55_, 1, v___f_54_);
v___f_56_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_56_, 0, v___x_48_);
lean_closure_set(v___f_56_, 1, v___f_55_);
return v___f_56_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin___lam__1(lean_object* v_u_62_, lean_object* v_n_63_, lean_object* v_W_64_, lean_object* v_c_65_){
_start:
{
lean_object* v___f_66_; lean_object* v___x_67_; lean_object* v___x_68_; 
v___f_66_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_restLin___lam__0), 4, 3);
lean_closure_set(v___f_66_, 0, v_c_65_);
lean_closure_set(v___f_66_, 1, v_W_64_);
lean_closure_set(v___f_66_, 2, v_u_62_);
v___x_67_ = l_List_finRange(v_n_63_);
v___x_68_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_67_, v___f_66_);
return v___x_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_restLin(lean_object* v_n_69_, lean_object* v_u_70_){
_start:
{
lean_object* v___f_71_; 
v___f_71_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_restLin___lam__1), 4, 2);
lean_closure_set(v___f_71_, 0, v_u_70_);
lean_closure_set(v___f_71_, 1, v_n_69_);
return v___f_71_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_GaussLayer(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Plumbing(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
