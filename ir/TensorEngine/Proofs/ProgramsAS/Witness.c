// Lean compiler output
// Module: TensorEngine.Proofs.ProgramsAS.Witness
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Degenerate.Exact public import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs public import TensorEngine.Proofs.Programs.General.X.MCalc public import TensorEngine.Proofs.Programs.Rate.Master public import TensorEngine.Proofs.Programs.Stability.Tail public import TensorEngine.Proofs.ProgramsAS.StableCalc public import TensorEngine.Proofs.ProgramsAS.WitnessDefs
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg(lean_object* v_a_1_, lean_object* v_r_2_, lean_object* v_k_3_){
_start:
{
lean_object* v_fst_4_; lean_object* v_snd_5_; uint8_t v___x_6_; 
v_fst_4_ = lean_ctor_get(v_k_3_, 0);
v_snd_5_ = lean_ctor_get(v_k_3_, 1);
v___x_6_ = lean_nat_dec_eq(v_fst_4_, v_a_1_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
v___x_7_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_7_;
}
else
{
lean_object* v_fst_8_; uint8_t v___x_9_; 
v_fst_8_ = lean_ctor_get(v_snd_5_, 0);
v___x_9_ = lean_nat_dec_eq(v_fst_8_, v_r_2_);
if (v___x_9_ == 0)
{
lean_object* v___x_10_; 
v___x_10_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_10_;
}
else
{
lean_object* v___x_11_; 
v___x_11_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_11_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg___boxed(lean_object* v_a_12_, lean_object* v_r_13_, lean_object* v_k_14_){
_start:
{
lean_object* v_res_15_; 
v_res_15_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg(v_a_12_, v_r_13_, v_k_14_);
lean_dec_ref(v_k_14_);
lean_dec(v_r_13_);
lean_dec(v_a_12_);
return v_res_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind(lean_object* v_n_16_, lean_object* v_a_17_, lean_object* v_r_18_, lean_object* v_k_19_){
_start:
{
lean_object* v___x_20_; 
v___x_20_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___redArg(v_a_17_, v_r_18_, v_k_19_);
return v___x_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind___boxed(lean_object* v_n_21_, lean_object* v_a_22_, lean_object* v_r_23_, lean_object* v_k_24_){
_start:
{
lean_object* v_res_25_; 
v_res_25_ = lp_TensorEngine_TensorEngine_ProgramsAS_Witness_ind(v_n_21_, v_a_22_, v_r_23_, v_k_24_);
lean_dec_ref(v_k_24_);
lean_dec(v_r_23_);
lean_dec(v_a_22_);
lean_dec(v_n_21_);
return v_res_25_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Exact(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenDefs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Rate_Master(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_StableCalc(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_WitnessDefs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_Witness(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_Exact(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Degenerate_FrozenDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Rate_Master(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_Tail(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_StableCalc(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_ProgramsAS_WitnessDefs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
