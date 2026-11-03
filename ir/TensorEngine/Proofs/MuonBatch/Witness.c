// Lean compiler output
// Module: TensorEngine.Proofs.MuonBatch.Witness
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AdamBatch.Ridge public import TensorEngine.Proofs.MuonBatch.Defs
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
lean_object* lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___boxed(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Programs_AdamBatch_depXs___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0(lean_object* v_b_1_, lean_object* v_k_2_){
_start:
{
uint8_t v___x_3_; 
v___x_3_ = lean_nat_dec_eq(v_k_2_, v_b_1_);
if (v___x_3_ == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_4_;
}
else
{
lean_object* v___x_5_; 
v___x_5_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
return v___x_5_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0___boxed(lean_object* v_b_6_, lean_object* v_k_7_){
_start:
{
lean_object* v_res_8_; 
v_res_8_ = lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___lam__0(v_b_6_, v_k_7_);
lean_dec(v_k_7_);
lean_dec(v_b_6_);
return v_res_8_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg(lean_object* v_T_10_, lean_object* v_B_11_){
_start:
{
lean_object* v___f_12_; lean_object* v___x_13_; 
v___f_12_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_witnessCfg___closed__0));
lean_inc(v_B_11_);
v___x_13_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_13_, 0, v_T_10_);
lean_ctor_set(v___x_13_, 1, v_B_11_);
lean_ctor_set(v___x_13_, 2, v_B_11_);
lean_ctor_set(v___x_13_, 3, v___f_12_);
return v___x_13_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg(lean_object* v_T_15_, lean_object* v_B_16_){
_start:
{
lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_17_ = lean_unsigned_to_nat(1u);
v___x_18_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Programs_GenX_MuonBatch_depCfg___closed__0));
v___x_19_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_19_, 0, v_T_15_);
lean_ctor_set(v___x_19_, 1, v_B_16_);
lean_ctor_set(v___x_19_, 2, v___x_17_);
lean_ctor_set(v___x_19_, 3, v___x_18_);
return v___x_19_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Ridge(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Witness(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AdamBatch_Ridge(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
