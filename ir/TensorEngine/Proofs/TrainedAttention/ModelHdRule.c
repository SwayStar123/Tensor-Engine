// Lean compiler output
// Module: TensorEngine.Proofs.TrainedAttention.ModelHdRule
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Examples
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
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops;
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_AttnPre_ops;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1(void){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__0));
v___x_4_ = lean_unsigned_to_nat(5u);
v___x_5_ = lp_TensorEngine_TensorEngine_Rules_Attn_ops;
v___x_6_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v___x_5_, v___x_5_, v___x_4_, v___x_3_);
return v___x_6_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnPre_ops(void){
_start:
{
lean_object* v___x_7_; 
v___x_7_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnPre_ops___closed__1);
return v___x_7_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Examples(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_TrainedAttention_ModelHdRule(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Examples(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_AttnPre_ops = _init_lp_TensorEngine_TensorEngine_Rules_AttnPre_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_AttnPre_ops);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
