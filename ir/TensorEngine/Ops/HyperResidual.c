// Lean compiler output
// Module: TensorEngine.Ops.HyperResidual
// Imports: public import Init public meta import Init public import TensorEngine.Ops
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
lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg___lam__0(lean_object* v_mixing_1_, lean_object* v_k_2_, lean_object* v_stream_3_, lean_object* v_c_4_, lean_object* v_inst_5_, lean_object* v_j_6_){
_start:
{
lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
lean_inc(v_j_6_);
v___x_7_ = lean_apply_2(v_mixing_1_, v_j_6_, v_k_2_);
v___x_8_ = lean_apply_2(v_stream_3_, v_j_6_, v_c_4_);
v___x_9_ = lean_apply_2(v_inst_5_, v___x_7_, v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg(lean_object* v_inst_10_, lean_object* v_inst_11_, lean_object* v_inst_12_, lean_object* v_n_13_, lean_object* v_factor_14_, lean_object* v_stream_15_, lean_object* v_mixing_16_, lean_object* v_write_17_, lean_object* v_branch_18_, lean_object* v_k_19_, lean_object* v_c_20_){
_start:
{
lean_object* v___f_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_27_; 
lean_inc_n(v_inst_12_, 2);
lean_inc(v_c_20_);
lean_inc(v_k_19_);
v___f_21_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg___lam__0), 6, 5);
lean_closure_set(v___f_21_, 0, v_mixing_16_);
lean_closure_set(v___f_21_, 1, v_k_19_);
lean_closure_set(v___f_21_, 2, v_stream_15_);
lean_closure_set(v___f_21_, 3, v_c_20_);
lean_closure_set(v___f_21_, 4, v_inst_12_);
lean_inc(v_inst_11_);
v___x_22_ = lp_TensorEngine_TensorEngine_Ops_sumFin___redArg(v_inst_10_, v_inst_11_, v_n_13_, v___f_21_);
v___x_23_ = lean_apply_1(v_write_17_, v_k_19_);
v___x_24_ = lean_apply_1(v_branch_18_, v_c_20_);
v___x_25_ = lean_apply_2(v_inst_12_, v___x_23_, v___x_24_);
v___x_26_ = lean_apply_2(v_inst_12_, v_factor_14_, v___x_25_);
v___x_27_ = lean_apply_2(v_inst_11_, v___x_22_, v___x_26_);
return v___x_27_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate(lean_object* v_00_u03b1_28_, lean_object* v_inst_29_, lean_object* v_inst_30_, lean_object* v_inst_31_, lean_object* v_n_32_, lean_object* v_d_33_, lean_object* v_factor_34_, lean_object* v_stream_35_, lean_object* v_mixing_36_, lean_object* v_write_37_, lean_object* v_branch_38_, lean_object* v_k_39_, lean_object* v_c_40_){
_start:
{
lean_object* v___x_41_; 
v___x_41_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___redArg(v_inst_29_, v_inst_30_, v_inst_31_, v_n_32_, v_factor_34_, v_stream_35_, v_mixing_36_, v_write_37_, v_branch_38_, v_k_39_, v_c_40_);
return v___x_41_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___boxed(lean_object* v_00_u03b1_42_, lean_object* v_inst_43_, lean_object* v_inst_44_, lean_object* v_inst_45_, lean_object* v_n_46_, lean_object* v_d_47_, lean_object* v_factor_48_, lean_object* v_stream_49_, lean_object* v_mixing_50_, lean_object* v_write_51_, lean_object* v_branch_52_, lean_object* v_k_53_, lean_object* v_c_54_){
_start:
{
lean_object* v_res_55_; 
v_res_55_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate(v_00_u03b1_42_, v_inst_43_, v_inst_44_, v_inst_45_, v_n_46_, v_d_47_, v_factor_48_, v_stream_49_, v_mixing_50_, v_write_51_, v_branch_52_, v_k_53_, v_c_54_);
lean_dec(v_d_47_);
return v_res_55_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_HyperResidual(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
