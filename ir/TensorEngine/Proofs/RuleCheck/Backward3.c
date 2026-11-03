// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Backward3
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BackwardBasic public import TensorEngine.Proofs.RuleCheck.Present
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
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_to_list(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_List_zipWith___at___00List_zip_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0___boxed(lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_bcontrib___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_bcontrib___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_bcontrib___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bcontrib(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bcontrib___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0(lean_object* v_t_1_, lean_object* v_a_2_, lean_object* v_a_3_){
_start:
{
if (lean_obj_tag(v_a_2_) == 0)
{
lean_object* v___x_4_; 
v___x_4_ = lean_array_to_list(v_a_3_);
return v___x_4_;
}
else
{
lean_object* v_head_5_; lean_object* v_tail_6_; lean_object* v_fst_7_; lean_object* v_snd_8_; uint8_t v___x_9_; 
v_head_5_ = lean_ctor_get(v_a_2_, 0);
lean_inc(v_head_5_);
v_tail_6_ = lean_ctor_get(v_a_2_, 1);
lean_inc(v_tail_6_);
lean_dec_ref_known(v_a_2_, 2);
v_fst_7_ = lean_ctor_get(v_head_5_, 0);
lean_inc(v_fst_7_);
v_snd_8_ = lean_ctor_get(v_head_5_, 1);
lean_inc(v_snd_8_);
lean_dec(v_head_5_);
v___x_9_ = lean_nat_dec_eq(v_fst_7_, v_t_1_);
lean_dec(v_fst_7_);
if (v___x_9_ == 0)
{
lean_dec(v_snd_8_);
v_a_2_ = v_tail_6_;
goto _start;
}
else
{
if (lean_obj_tag(v_snd_8_) == 0)
{
v_a_2_ = v_tail_6_;
goto _start;
}
else
{
lean_object* v_val_12_; lean_object* v___x_13_; 
v_val_12_ = lean_ctor_get(v_snd_8_, 0);
lean_inc(v_val_12_);
lean_dec_ref_known(v_snd_8_, 1);
v___x_13_ = lean_array_push(v_a_3_, v_val_12_);
v_a_2_ = v_tail_6_;
v_a_3_ = v___x_13_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0___boxed(lean_object* v_t_15_, lean_object* v_a_16_, lean_object* v_a_17_){
_start:
{
lean_object* v_res_18_; 
v_res_18_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0(v_t_15_, v_a_16_, v_a_17_);
lean_dec(v_t_15_);
return v_res_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bcontrib(lean_object* v_G_21_, lean_object* v_nd_22_, lean_object* v_t_23_){
_start:
{
lean_object* v_inputs_24_; lean_object* v_output_25_; lean_object* v_rule_26_; lean_object* v___x_27_; 
v_inputs_24_ = lean_ctor_get(v_nd_22_, 0);
lean_inc(v_inputs_24_);
v_output_25_ = lean_ctor_get(v_nd_22_, 1);
lean_inc(v_output_25_);
v_rule_26_ = lean_ctor_get(v_nd_22_, 2);
lean_inc_ref(v_rule_26_);
lean_dec_ref(v_nd_22_);
v___x_27_ = lean_apply_1(v_G_21_, v_output_25_);
if (lean_obj_tag(v___x_27_) == 0)
{
lean_object* v___x_28_; 
lean_dec_ref(v_rule_26_);
lean_dec(v_inputs_24_);
v___x_28_ = lean_box(0);
return v___x_28_;
}
else
{
lean_object* v_val_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v_val_29_ = lean_ctor_get(v___x_27_, 0);
lean_inc(v_val_29_);
lean_dec_ref_known(v___x_27_, 1);
v___x_30_ = lean_apply_1(v_rule_26_, v_val_29_);
v___x_31_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v_inputs_24_, v___x_30_);
v___x_32_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_bcontrib___closed__0));
v___x_33_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_bcontrib_spec__0(v_t_23_, v___x_31_, v___x_32_);
return v___x_33_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bcontrib___boxed(lean_object* v_G_34_, lean_object* v_nd_35_, lean_object* v_t_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_TensorEngine_TensorEngine_Rules_bcontrib(v_G_34_, v_nd_35_, v_t_36_);
lean_dec(v_t_36_);
return v_res_37_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Backward3(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
