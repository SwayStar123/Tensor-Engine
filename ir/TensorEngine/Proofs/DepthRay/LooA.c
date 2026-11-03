// Lean compiler output
// Module: TensorEngine.Proofs.DepthRay.LooA
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.DepthRay.Limit public import TensorEngine.Proofs.DepthRay.Suffix public import TensorEngine.Proofs.Rates.Gaussian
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
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(lean_object*);
lean_object* lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bnd(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg(lean_object* v_l_1_, lean_object* v_Ws_2_, lean_object* v_p_3_){
_start:
{
lean_object* v_fst_4_; uint8_t v___x_5_; 
v_fst_4_ = lean_ctor_get(v_p_3_, 0);
v___x_5_ = lean_nat_dec_eq(v_fst_4_, v_l_1_);
if (v___x_5_ == 0)
{
lean_object* v___x_6_; 
v___x_6_ = lean_apply_1(v_Ws_2_, v_p_3_);
return v___x_6_;
}
else
{
lean_object* v___x_7_; lean_object* v___f_8_; 
v___x_7_ = lean_apply_1(v_Ws_2_, v_p_3_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_8_, 0, v___x_7_);
return v___f_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg___boxed(lean_object* v_l_9_, lean_object* v_Ws_10_, lean_object* v_p_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg(v_l_9_, v_Ws_10_, v_p_11_);
lean_dec(v_l_9_);
return v_res_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk(lean_object* v_L_13_, lean_object* v_n_14_, lean_object* v_l_15_, lean_object* v_Ws_16_, lean_object* v_p_17_){
_start:
{
lean_object* v___x_18_; 
v___x_18_ = lp_TensorEngine_TensorEngine_DepthRay_flipBlk___redArg(v_l_15_, v_Ws_16_, v_p_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_flipBlk___boxed(lean_object* v_L_19_, lean_object* v_n_20_, lean_object* v_l_21_, lean_object* v_Ws_22_, lean_object* v_p_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_DepthRay_flipBlk(v_L_19_, v_n_20_, v_l_21_, v_Ws_22_, v_p_23_);
lean_dec(v_l_21_);
lean_dec(v_n_20_);
lean_dec(v_L_19_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0(lean_object* v___x_25_, lean_object* v_x_26_){
_start:
{
lean_inc_ref(v___x_25_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0___boxed(lean_object* v___x_27_, lean_object* v_x_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0(v___x_27_, v_x_28_);
lean_dec(v_x_28_);
lean_dec_ref(v___x_27_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1(lean_object* v_a_30_){
_start:
{
lean_object* v___x_31_; lean_object* v___f_32_; 
v___x_31_ = lp_mathlib_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00NNReal_instSemiring_spec__2_spec__3_spec__4_spec__5(v_a_30_);
v___f_32_ = lean_alloc_closure((void*)(lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_32_, 0, v___x_31_);
return v___f_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0(lean_object* v_a_33_){
_start:
{
lean_object* v___x_34_; 
v___x_34_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1(v_a_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0(lean_object* v_a_35_){
_start:
{
lean_object* v___x_36_; 
v___x_36_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1(v_a_35_);
return v___x_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_DepthRay_bnd(lean_object* v_00_u03c1_37_, lean_object* v_a_38_, lean_object* v_b_39_, lean_object* v_k_40_){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___f_43_; lean_object* v___f_44_; lean_object* v___f_45_; 
v___x_41_ = lp_mathlib_npowRec___at___00Cardinal_cantorFunctionAux_spec__0(v_k_40_, v_00_u03c1_37_);
v___x_42_ = lp_TensorEngine_Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1(v_k_40_);
v___f_43_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_43_, 0, v___x_42_);
lean_closure_set(v___f_43_, 1, v_b_39_);
v___f_44_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_44_, 0, v_a_38_);
lean_closure_set(v___f_44_, 1, v___f_43_);
v___f_45_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_45_, 0, v___x_41_);
lean_closure_set(v___f_45_, 1, v___f_44_);
return v___f_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(lean_object* v_x_46_, lean_object* v_x_47_){
_start:
{
lean_inc_ref(v_x_46_);
return v_x_46_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed(lean_object* v_x_48_, lean_object* v_x_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0(v_x_48_, v_x_49_);
lean_dec(v_x_49_);
lean_dec_ref(v_x_48_);
return v_res_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg(lean_object* v_x_51_){
_start:
{
lean_object* v___f_52_; 
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_52_, 0, v_x_51_);
return v___f_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3(lean_object* v_inst_53_, lean_object* v_inst_54_, lean_object* v_x_55_){
_start:
{
lean_object* v___f_56_; 
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine_CauSeq_const___at___00CauSeq_Completion_ofRat___at___00Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1_spec__3_spec__8___at___00Nat_cast___at___00Nat_cast___at___00Nat_cast___at___00TensorEngine_DepthRay_bnd_spec__0_spec__0_spec__1_spec__3___redArg___lam__0___boxed), 2, 1);
lean_closure_set(v___f_56_, 0, v_x_55_);
return v___f_56_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Limit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Suffix(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_DepthRay_LooA(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Limit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_DepthRay_Suffix(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Rates_Gaussian(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
