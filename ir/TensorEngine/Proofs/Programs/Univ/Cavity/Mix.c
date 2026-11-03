// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Univ.Cavity.Mix
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw public import TensorEngine.Proofs.Programs.Univ.Cavity.Det public import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix___redArg(lean_object* v_inst_1_, lean_object* v_W_2_, lean_object* v_W_x27_3_, lean_object* v_e_4_){
_start:
{
lean_object* v___x_5_; uint8_t v___x_6_; 
lean_inc_ref(v_e_4_);
v___x_5_ = lean_apply_1(v_inst_1_, v_e_4_);
v___x_6_ = lean_unbox(v___x_5_);
if (v___x_6_ == 0)
{
lean_object* v___x_7_; 
lean_dec(v_W_x27_3_);
v___x_7_ = lean_apply_1(v_W_2_, v_e_4_);
return v___x_7_;
}
else
{
lean_object* v___x_8_; 
lean_dec(v_W_2_);
v___x_8_ = lean_apply_1(v_W_x27_3_, v_e_4_);
return v___x_8_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix(lean_object* v_M_9_, lean_object* v_n_10_, lean_object* v_T_11_, lean_object* v_inst_12_, lean_object* v_W_13_, lean_object* v_W_x27_14_, lean_object* v_e_15_){
_start:
{
lean_object* v___x_16_; 
v___x_16_ = lp_TensorEngine_TensorEngine_Programs_Univ_mix___redArg(v_inst_12_, v_W_13_, v_W_x27_14_, v_e_15_);
return v___x_16_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_Univ_mix___boxed(lean_object* v_M_17_, lean_object* v_n_18_, lean_object* v_T_19_, lean_object* v_inst_20_, lean_object* v_W_21_, lean_object* v_W_x27_22_, lean_object* v_e_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Programs_Univ_mix(v_M_17_, v_n_18_, v_T_19_, v_inst_20_, v_W_21_, v_W_x27_22_, v_e_23_);
lean_dec(v_n_18_);
lean_dec(v_M_17_);
return v_res_24_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleTLaw(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Det(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Theta(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Mix(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Transpose_ResampleTLaw(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Det(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Univ_Cavity_Theta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
