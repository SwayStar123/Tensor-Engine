// Lean compiler output
// Module: TensorEngine.Ops.NormResidual
// Imports: public import Init public meta import Init public import TensorEngine.Ops.Elementwise public import TensorEngine.Ops.Norm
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
lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___redArg(lean_object* v_inst_1_, lean_object* v_inst_2_, lean_object* v_inst_3_, lean_object* v_inst_4_, lean_object* v_inst_5_, lean_object* v_inst_6_, lean_object* v_inst_7_, lean_object* v_n_8_, lean_object* v_eps_9_, lean_object* v_factor_10_, lean_object* v_step_11_, lean_object* v_x_12_, lean_object* v_br_13_, lean_object* v_dy_14_, lean_object* v_i_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
lean_inc(v_step_11_);
lean_inc(v_factor_10_);
lean_inc(v_n_8_);
lean_inc_n(v_inst_5_, 3);
lean_inc_n(v_inst_4_, 2);
lean_inc(v_inst_3_);
v___x_16_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed), 10, 9);
lean_closure_set(v___x_16_, 0, lean_box(0));
lean_closure_set(v___x_16_, 1, v_inst_3_);
lean_closure_set(v___x_16_, 2, v_inst_4_);
lean_closure_set(v___x_16_, 3, v_inst_5_);
lean_closure_set(v___x_16_, 4, v_n_8_);
lean_closure_set(v___x_16_, 5, v_factor_10_);
lean_closure_set(v___x_16_, 6, v_step_11_);
lean_closure_set(v___x_16_, 7, v_x_12_);
lean_closure_set(v___x_16_, 8, v_br_13_);
lean_inc(v_i_15_);
lean_inc(v_inst_2_);
v___x_17_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(v_inst_1_, v_inst_2_, v_inst_3_, v_inst_4_, v_inst_5_, v_inst_6_, v_inst_7_, v_n_8_, v_eps_9_, v_dy_14_, v___x_16_, v_i_15_);
v___x_18_ = lean_apply_1(v_step_11_, v_i_15_);
v___x_19_ = lean_apply_2(v_inst_5_, v_factor_10_, v___x_18_);
v___x_20_ = lean_apply_2(v_inst_4_, v_inst_2_, v___x_19_);
v___x_21_ = lean_apply_2(v_inst_5_, v___x_17_, v___x_20_);
return v___x_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpX(lean_object* v_00_u03b1_22_, lean_object* v_inst_23_, lean_object* v_inst_24_, lean_object* v_inst_25_, lean_object* v_inst_26_, lean_object* v_inst_27_, lean_object* v_inst_28_, lean_object* v_inst_29_, lean_object* v_n_30_, lean_object* v_eps_31_, lean_object* v_factor_32_, lean_object* v_step_33_, lean_object* v_x_34_, lean_object* v_br_35_, lean_object* v_dy_36_, lean_object* v_i_37_){
_start:
{
lean_object* v___x_38_; 
v___x_38_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpX___redArg(v_inst_23_, v_inst_24_, v_inst_25_, v_inst_26_, v_inst_27_, v_inst_28_, v_inst_29_, v_n_30_, v_eps_31_, v_factor_32_, v_step_33_, v_x_34_, v_br_35_, v_dy_36_, v_i_37_);
return v___x_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___redArg(lean_object* v_inst_39_, lean_object* v_inst_40_, lean_object* v_inst_41_, lean_object* v_inst_42_, lean_object* v_inst_43_, lean_object* v_inst_44_, lean_object* v_inst_45_, lean_object* v_n_46_, lean_object* v_eps_47_, lean_object* v_factor_48_, lean_object* v_step_49_, lean_object* v_x_50_, lean_object* v_br_51_, lean_object* v_dy_52_, lean_object* v_i_53_){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
lean_inc(v_step_49_);
lean_inc(v_factor_48_);
lean_inc(v_n_46_);
lean_inc_n(v_inst_43_, 3);
lean_inc(v_inst_42_);
lean_inc(v_inst_41_);
v___x_54_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed), 10, 9);
lean_closure_set(v___x_54_, 0, lean_box(0));
lean_closure_set(v___x_54_, 1, v_inst_41_);
lean_closure_set(v___x_54_, 2, v_inst_42_);
lean_closure_set(v___x_54_, 3, v_inst_43_);
lean_closure_set(v___x_54_, 4, v_n_46_);
lean_closure_set(v___x_54_, 5, v_factor_48_);
lean_closure_set(v___x_54_, 6, v_step_49_);
lean_closure_set(v___x_54_, 7, v_x_50_);
lean_closure_set(v___x_54_, 8, v_br_51_);
lean_inc(v_i_53_);
v___x_55_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(v_inst_39_, v_inst_40_, v_inst_41_, v_inst_42_, v_inst_43_, v_inst_44_, v_inst_45_, v_n_46_, v_eps_47_, v_dy_52_, v___x_54_, v_i_53_);
v___x_56_ = lean_apply_1(v_step_49_, v_i_53_);
v___x_57_ = lean_apply_2(v_inst_43_, v_factor_48_, v___x_56_);
v___x_58_ = lean_apply_2(v_inst_43_, v___x_55_, v___x_57_);
return v___x_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch(lean_object* v_00_u03b1_59_, lean_object* v_inst_60_, lean_object* v_inst_61_, lean_object* v_inst_62_, lean_object* v_inst_63_, lean_object* v_inst_64_, lean_object* v_inst_65_, lean_object* v_inst_66_, lean_object* v_n_67_, lean_object* v_eps_68_, lean_object* v_factor_69_, lean_object* v_step_70_, lean_object* v_x_71_, lean_object* v_br_72_, lean_object* v_dy_73_, lean_object* v_i_74_){
_start:
{
lean_object* v___x_75_; 
v___x_75_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpBranch___redArg(v_inst_60_, v_inst_61_, v_inst_62_, v_inst_63_, v_inst_64_, v_inst_65_, v_inst_66_, v_n_67_, v_eps_68_, v_factor_69_, v_step_70_, v_x_71_, v_br_72_, v_dy_73_, v_i_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___redArg(lean_object* v_inst_76_, lean_object* v_inst_77_, lean_object* v_inst_78_, lean_object* v_inst_79_, lean_object* v_inst_80_, lean_object* v_inst_81_, lean_object* v_inst_82_, lean_object* v_n_83_, lean_object* v_eps_84_, lean_object* v_factor_85_, lean_object* v_step_86_, lean_object* v_x_87_, lean_object* v_br_88_, lean_object* v_dy_89_, lean_object* v_i_90_){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
lean_inc(v_br_88_);
lean_inc(v_x_87_);
lean_inc(v_factor_85_);
lean_inc(v_n_83_);
lean_inc_n(v_inst_80_, 3);
lean_inc_n(v_inst_79_, 2);
lean_inc(v_inst_78_);
v___x_91_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_normResidualMix___boxed), 10, 9);
lean_closure_set(v___x_91_, 0, lean_box(0));
lean_closure_set(v___x_91_, 1, v_inst_78_);
lean_closure_set(v___x_91_, 2, v_inst_79_);
lean_closure_set(v___x_91_, 3, v_inst_80_);
lean_closure_set(v___x_91_, 4, v_n_83_);
lean_closure_set(v___x_91_, 5, v_factor_85_);
lean_closure_set(v___x_91_, 6, v_step_86_);
lean_closure_set(v___x_91_, 7, v_x_87_);
lean_closure_set(v___x_91_, 8, v_br_88_);
lean_inc_n(v_i_90_, 2);
v___x_92_ = lp_TensorEngine_TensorEngine_Ops_rmsnormVjp___redArg(v_inst_76_, v_inst_77_, v_inst_78_, v_inst_79_, v_inst_80_, v_inst_81_, v_inst_82_, v_n_83_, v_eps_84_, v_dy_89_, v___x_91_, v_i_90_);
v___x_93_ = lean_apply_1(v_br_88_, v_i_90_);
v___x_94_ = lean_apply_1(v_x_87_, v_i_90_);
v___x_95_ = lean_apply_2(v_inst_79_, v___x_93_, v___x_94_);
v___x_96_ = lean_apply_2(v_inst_80_, v_factor_85_, v___x_95_);
v___x_97_ = lean_apply_2(v_inst_80_, v___x_92_, v___x_96_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep(lean_object* v_00_u03b1_98_, lean_object* v_inst_99_, lean_object* v_inst_100_, lean_object* v_inst_101_, lean_object* v_inst_102_, lean_object* v_inst_103_, lean_object* v_inst_104_, lean_object* v_inst_105_, lean_object* v_n_106_, lean_object* v_eps_107_, lean_object* v_factor_108_, lean_object* v_step_109_, lean_object* v_x_110_, lean_object* v_br_111_, lean_object* v_dy_112_, lean_object* v_i_113_){
_start:
{
lean_object* v___x_114_; 
v___x_114_ = lp_TensorEngine_TensorEngine_Ops_normResidualVjpStep___redArg(v_inst_99_, v_inst_100_, v_inst_101_, v_inst_102_, v_inst_103_, v_inst_104_, v_inst_105_, v_n_106_, v_eps_107_, v_factor_108_, v_step_109_, v_x_110_, v_br_111_, v_dy_112_, v_i_113_);
return v___x_114_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Elementwise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Norm(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_NormResidual(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Elementwise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_Norm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
