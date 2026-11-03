// Lean compiler output
// Module: TensorEngine.Soundness.RunExact
// Imports: public import Init public meta import Init public import TensorEngine.Soundness.Run public import TensorEngine.Soundness.K1StepBasic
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn___redArg(lean_object* v_z_1_, lean_object* v_i_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_i_2_);
lean_ctor_set(v___x_4_, 1, v_a_3_);
v___x_5_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_5_, 0, v___x_4_);
v___x_6_ = lean_apply_1(v_z_1_, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn(lean_object* v_k_7_, lean_object* v_d_8_, lean_object* v_n_9_, lean_object* v_z_10_, lean_object* v_i_11_, lean_object* v_a_12_){
_start:
{
lean_object* v___x_13_; 
v___x_13_ = lp_TensorEngine_TensorEngine_Soundness_zIn___redArg(v_z_10_, v_i_11_, v_a_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zIn___boxed(lean_object* v_k_14_, lean_object* v_d_15_, lean_object* v_n_16_, lean_object* v_z_17_, lean_object* v_i_18_, lean_object* v_a_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Soundness_zIn(v_k_14_, v_d_15_, v_n_16_, v_z_17_, v_i_18_, v_a_19_);
lean_dec(v_n_16_);
lean_dec(v_d_15_);
lean_dec(v_k_14_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV___redArg(lean_object* v_z_21_, lean_object* v_j_22_){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_23_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_23_, 0, v_j_22_);
v___x_24_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_24_, 0, v___x_23_);
v___x_25_ = lean_apply_1(v_z_21_, v___x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV(lean_object* v_k_26_, lean_object* v_d_27_, lean_object* v_n_28_, lean_object* v_z_29_, lean_object* v_j_30_){
_start:
{
lean_object* v___x_31_; 
v___x_31_ = lp_TensorEngine_TensorEngine_Soundness_zOutV___redArg(v_z_29_, v_j_30_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zOutV___boxed(lean_object* v_k_32_, lean_object* v_d_33_, lean_object* v_n_34_, lean_object* v_z_35_, lean_object* v_j_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Soundness_zOutV(v_k_32_, v_d_33_, v_n_34_, v_z_35_, v_j_36_);
lean_dec(v_n_34_);
lean_dec(v_d_33_);
lean_dec(v_k_32_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid___redArg(lean_object* v_z_38_, lean_object* v_m_39_, lean_object* v_ij_40_){
_start:
{
lean_object* v_fst_41_; lean_object* v_snd_42_; lean_object* v___x_44_; uint8_t v_isShared_45_; uint8_t v_isSharedCheck_53_; 
v_fst_41_ = lean_ctor_get(v_ij_40_, 0);
v_snd_42_ = lean_ctor_get(v_ij_40_, 1);
v_isSharedCheck_53_ = !lean_is_exclusive(v_ij_40_);
if (v_isSharedCheck_53_ == 0)
{
v___x_44_ = v_ij_40_;
v_isShared_45_ = v_isSharedCheck_53_;
goto v_resetjp_43_;
}
else
{
lean_inc(v_snd_42_);
lean_inc(v_fst_41_);
lean_dec(v_ij_40_);
v___x_44_ = lean_box(0);
v_isShared_45_ = v_isSharedCheck_53_;
goto v_resetjp_43_;
}
v_resetjp_43_:
{
lean_object* v___x_47_; 
if (v_isShared_45_ == 0)
{
v___x_47_ = v___x_44_;
goto v_reusejp_46_;
}
else
{
lean_object* v_reuseFailAlloc_52_; 
v_reuseFailAlloc_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_52_, 0, v_fst_41_);
lean_ctor_set(v_reuseFailAlloc_52_, 1, v_snd_42_);
v___x_47_ = v_reuseFailAlloc_52_;
goto v_reusejp_46_;
}
v_reusejp_46_:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_48_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_48_, 0, v_m_39_);
lean_ctor_set(v___x_48_, 1, v___x_47_);
v___x_49_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_49_, 0, v___x_48_);
v___x_50_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_50_, 0, v___x_49_);
v___x_51_ = lean_apply_1(v_z_38_, v___x_50_);
return v___x_51_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid(lean_object* v_k_54_, lean_object* v_d_55_, lean_object* v_n_56_, lean_object* v_z_57_, lean_object* v_m_58_, lean_object* v_ij_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_TensorEngine_Soundness_zHid___redArg(v_z_57_, v_m_58_, v_ij_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_zHid___boxed(lean_object* v_k_61_, lean_object* v_d_62_, lean_object* v_n_63_, lean_object* v_z_64_, lean_object* v_m_65_, lean_object* v_ij_66_){
_start:
{
lean_object* v_res_67_; 
v_res_67_ = lp_TensorEngine_TensorEngine_Soundness_zHid(v_k_61_, v_d_62_, v_n_63_, v_z_64_, v_m_65_, v_ij_66_);
lean_dec(v_n_63_);
lean_dec(v_d_62_);
lean_dec(v_k_61_);
return v_res_67_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Run(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_K1StepBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_RunExact(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Soundness_Run(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_K1StepBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
