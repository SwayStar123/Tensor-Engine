// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Cavity.Defs
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Stability.Transfer public import TensorEngine.Proofs.Programs.Univ.Apriori.Program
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
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(lean_object* v_00_u03b3_1_, lean_object* v_x_2_){
_start:
{
lean_object* v_snd_3_; lean_object* v_fst_4_; lean_object* v_snd_5_; uint8_t v___x_6_; 
v_snd_3_ = lean_ctor_get(v_x_2_, 1);
v_fst_4_ = lean_ctor_get(v_snd_3_, 0);
v_snd_5_ = lean_ctor_get(v_snd_3_, 1);
v___x_6_ = lean_nat_dec_eq(v_fst_4_, v_00_u03b3_1_);
if (v___x_6_ == 0)
{
uint8_t v___x_7_; 
v___x_7_ = lean_nat_dec_eq(v_snd_5_, v_00_u03b3_1_);
return v___x_7_;
}
else
{
return v___x_6_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg___boxed(lean_object* v_00_u03b3_8_, lean_object* v_x_9_){
_start:
{
uint8_t v_res_10_; lean_object* v_r_11_; 
v_res_10_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(v_00_u03b3_8_, v_x_9_);
lean_dec_ref(v_x_9_);
lean_dec(v_00_u03b3_8_);
v_r_11_ = lean_box(v_res_10_);
return v_r_11_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1(lean_object* v_M_12_, lean_object* v_n_13_, lean_object* v_00_u03b3_14_, lean_object* v_x_15_){
_start:
{
uint8_t v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(v_00_u03b3_14_, v_x_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___boxed(lean_object* v_M_17_, lean_object* v_n_18_, lean_object* v_00_u03b3_19_, lean_object* v_x_20_){
_start:
{
uint8_t v_res_21_; lean_object* v_r_22_; 
v_res_21_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1(v_M_17_, v_n_18_, v_00_u03b3_19_, v_x_20_);
lean_dec_ref(v_x_20_);
lean_dec(v_00_u03b3_19_);
lean_dec(v_n_18_);
lean_dec(v_M_17_);
v_r_22_ = lean_box(v_res_21_);
return v_r_22_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___redArg(lean_object* v_00_u03b3_23_, lean_object* v_x_24_){
_start:
{
uint8_t v___x_25_; 
v___x_25_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(v_00_u03b3_23_, v_x_24_);
return v___x_25_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___redArg___boxed(lean_object* v_00_u03b3_26_, lean_object* v_x_27_){
_start:
{
uint8_t v_res_28_; lean_object* v_r_29_; 
v_res_28_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___redArg(v_00_u03b3_26_, v_x_27_);
lean_dec_ref(v_x_27_);
lean_dec(v_00_u03b3_26_);
v_r_29_ = lean_box(v_res_28_);
return v_r_29_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder(lean_object* v_M_30_, lean_object* v_n_31_, lean_object* v_00_u03b3_32_, lean_object* v_x_33_){
_start:
{
uint8_t v___x_34_; 
v___x_34_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(v_00_u03b3_32_, v_x_33_);
return v___x_34_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___boxed(lean_object* v_M_35_, lean_object* v_n_36_, lean_object* v_00_u03b3_37_, lean_object* v_x_38_){
_start:
{
uint8_t v_res_39_; lean_object* v_r_40_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder(v_M_35_, v_n_36_, v_00_u03b3_37_, v_x_38_);
lean_dec_ref(v_x_38_);
lean_dec(v_00_u03b3_37_);
lean_dec(v_n_36_);
lean_dec(v_M_35_);
v_r_40_ = lean_box(v_res_39_);
return v_r_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg(lean_object* v_00_u03b3_41_, lean_object* v_W_42_, lean_object* v_e_43_){
_start:
{
uint8_t v___x_44_; 
v___x_44_ = lp_TensorEngine_TensorEngine_Programs_Univ_instDecidablePredIdxBorder___aux__1___redArg(v_00_u03b3_41_, v_e_43_);
if (v___x_44_ == 0)
{
lean_object* v___x_45_; 
v___x_45_ = lean_apply_1(v_W_42_, v_e_43_);
return v___x_45_;
}
else
{
lean_object* v___x_46_; 
lean_dec_ref(v_e_43_);
lean_dec(v_W_42_);
v___x_46_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_46_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg___boxed(lean_object* v_00_u03b3_47_, lean_object* v_W_48_, lean_object* v_e_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg(v_00_u03b3_47_, v_W_48_, v_e_49_);
lean_dec(v_00_u03b3_47_);
return v_res_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav(lean_object* v_M_51_, lean_object* v_n_52_, lean_object* v_00_u03b3_53_, lean_object* v_W_54_, lean_object* v_e_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_TensorEngine_TensorEngine_Programs_Univ_cav___redArg(v_00_u03b3_53_, v_W_54_, v_e_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_cav___boxed(lean_object* v_M_57_, lean_object* v_n_58_, lean_object* v_00_u03b3_59_, lean_object* v_W_60_, lean_object* v_e_61_){
_start:
{
lean_object* v_res_62_; 
v_res_62_ = lp_TensorEngine_TensorEngine_Programs_Univ_cav(v_M_57_, v_n_58_, v_00_u03b3_59_, v_W_60_, v_e_61_);
lean_dec(v_00_u03b3_59_);
lean_dec(v_n_58_);
lean_dec(v_M_57_);
return v_res_62_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Transfer(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Defs(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Transfer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Apriori_Program(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
