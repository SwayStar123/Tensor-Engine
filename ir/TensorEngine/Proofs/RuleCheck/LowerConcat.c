// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LowerConcat
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Lower2 public import TensorEngine.Proofs.RuleCheck.Violated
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
lean_object* lp_TensorEngine_TensorEngine_Rules_concatTerm(lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__9(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_concatTotal(lean_object*, lean_object*);
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOK(lean_object*, lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_concatDom___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_concatDom___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_concatDom___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_concatDom(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatDom___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_lowerOKC___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKC___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_lowerOKC___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOKC(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKC___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0(lean_object* v_val_1_, lean_object* v_val_2_, lean_object* v_fst_3_, lean_object* v_x_4_){
_start:
{
if (lean_obj_tag(v_x_4_) == 0)
{
uint8_t v___x_5_; 
lean_dec(v_fst_3_);
lean_dec(v_val_2_);
lean_dec(v_val_1_);
v___x_5_ = 1;
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_8_; uint8_t v___x_9_; 
v_head_6_ = lean_ctor_get(v_x_4_, 0);
lean_inc(v_head_6_);
v_tail_7_ = lean_ctor_get(v_x_4_, 1);
lean_inc(v_tail_7_);
lean_dec_ref_known(v_x_4_, 2);
lean_inc(v_fst_3_);
lean_inc(v_val_2_);
lean_inc(v_val_1_);
v___x_8_ = lp_TensorEngine_TensorEngine_Rules_concatTerm(v_val_1_, v_val_2_, v_fst_3_);
v___x_9_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_head_6_, v___x_8_);
if (v___x_9_ == 0)
{
lean_dec(v_tail_7_);
lean_dec(v_fst_3_);
lean_dec(v_val_2_);
lean_dec(v_val_1_);
return v___x_9_;
}
else
{
v_x_4_ = v_tail_7_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0___boxed(lean_object* v_val_11_, lean_object* v_val_12_, lean_object* v_fst_13_, lean_object* v_x_14_){
_start:
{
uint8_t v_res_15_; lean_object* v_r_16_; 
v_res_15_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0(v_val_11_, v_val_12_, v_fst_13_, v_x_14_);
v_r_16_ = lean_box(v_res_15_);
return v_r_16_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_concatDom(lean_object* v_op_19_, lean_object* v_xs_20_, lean_object* v_j_21_){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_22_ = lean_box(0);
lean_inc(v_xs_20_);
v___x_23_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__9(v_xs_20_, v___x_22_);
v___x_24_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_concatDom___closed__0));
lean_inc_ref(v_op_19_);
v___x_25_ = lp_TensorEngine_TensorEngine_Rules_concat(v_op_19_, v___x_23_, v___x_24_);
if (lean_obj_tag(v___x_25_) == 1)
{
lean_object* v_a_26_; lean_object* v_fst_27_; lean_object* v___x_28_; 
v_a_26_ = lean_ctor_get(v___x_25_, 0);
lean_inc(v_a_26_);
lean_dec_ref_known(v___x_25_, 1);
v_fst_27_ = lean_ctor_get(v_a_26_, 0);
lean_inc(v_fst_27_);
lean_dec(v_a_26_);
lean_inc_ref(v_op_19_);
v___x_28_ = lp_TensorEngine_TensorEngine_Rules_concatTotal(v_op_19_, v___x_24_);
if (lean_obj_tag(v___x_28_) == 1)
{
lean_object* v_a_29_; lean_object* v_fst_30_; lean_object* v___x_31_; 
v_a_29_ = lean_ctor_get(v___x_28_, 0);
lean_inc(v_a_29_);
lean_dec_ref_known(v___x_28_, 1);
v_fst_30_ = lean_ctor_get(v_a_29_, 0);
lean_inc(v_fst_30_);
lean_dec(v_a_29_);
lean_inc(v_j_21_);
v___x_31_ = l_List_get_x3fInternal___redArg(v_xs_20_, v_j_21_);
lean_dec(v_xs_20_);
if (lean_obj_tag(v___x_31_) == 1)
{
lean_object* v_val_32_; lean_object* v_inputSizes_33_; lean_object* v___x_34_; 
v_val_32_ = lean_ctor_get(v___x_31_, 0);
lean_inc(v_val_32_);
lean_dec_ref_known(v___x_31_, 1);
v_inputSizes_33_ = lean_ctor_get(v_op_19_, 25);
lean_inc(v_inputSizes_33_);
lean_dec_ref(v_op_19_);
v___x_34_ = l_List_get_x3fInternal___redArg(v_inputSizes_33_, v_j_21_);
lean_dec(v_inputSizes_33_);
if (lean_obj_tag(v___x_34_) == 1)
{
lean_object* v_val_35_; uint8_t v___x_36_; 
v_val_35_ = lean_ctor_get(v___x_34_, 0);
lean_inc(v_val_35_);
lean_dec_ref_known(v___x_34_, 1);
v___x_36_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_concatDom_spec__0(v_val_32_, v_val_35_, v_fst_30_, v_fst_27_);
return v___x_36_;
}
else
{
uint8_t v___x_37_; 
lean_dec(v___x_34_);
lean_dec(v_val_32_);
lean_dec(v_fst_30_);
lean_dec(v_fst_27_);
v___x_37_ = 0;
return v___x_37_;
}
}
else
{
uint8_t v___x_38_; 
lean_dec(v___x_31_);
lean_dec(v_fst_30_);
lean_dec(v_fst_27_);
lean_dec(v_j_21_);
lean_dec_ref(v_op_19_);
v___x_38_ = 0;
return v___x_38_;
}
}
else
{
uint8_t v___x_39_; 
lean_dec_ref(v___x_28_);
lean_dec(v_fst_27_);
lean_dec(v_j_21_);
lean_dec(v_xs_20_);
lean_dec_ref(v_op_19_);
v___x_39_ = 0;
return v___x_39_;
}
}
else
{
uint8_t v___x_40_; 
lean_dec_ref(v___x_25_);
lean_dec(v_j_21_);
lean_dec(v_xs_20_);
lean_dec_ref(v_op_19_);
v___x_40_ = 0;
return v___x_40_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatDom___boxed(lean_object* v_op_41_, lean_object* v_xs_42_, lean_object* v_j_43_){
_start:
{
uint8_t v_res_44_; lean_object* v_r_45_; 
v_res_44_ = lp_TensorEngine_TensorEngine_Rules_concatDom(v_op_41_, v_xs_42_, v_j_43_);
v_r_45_ = lean_box(v_res_44_);
return v_r_45_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOKC(lean_object* v_op_47_, lean_object* v_p_48_, lean_object* v_xs_49_, lean_object* v_j_50_){
_start:
{
uint8_t v___x_51_; 
lean_inc(v_xs_49_);
v___x_51_ = lp_TensorEngine_TensorEngine_Rules_lowerOK(v_op_47_, v_p_48_, v_xs_49_);
if (v___x_51_ == 0)
{
lean_dec(v_j_50_);
lean_dec(v_xs_49_);
lean_dec_ref(v_op_47_);
return v___x_51_;
}
else
{
lean_object* v_kind_52_; lean_object* v___x_53_; uint8_t v___x_54_; 
v_kind_52_ = lean_ctor_get(v_op_47_, 0);
v___x_53_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_lowerOKC___closed__0));
v___x_54_ = lean_string_dec_eq(v_kind_52_, v___x_53_);
if (v___x_54_ == 0)
{
lean_dec(v_j_50_);
lean_dec(v_xs_49_);
lean_dec_ref(v_op_47_);
return v___x_51_;
}
else
{
uint8_t v___x_55_; 
v___x_55_ = lp_TensorEngine_TensorEngine_Rules_concatDom(v_op_47_, v_xs_49_, v_j_50_);
return v___x_55_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKC___boxed(lean_object* v_op_56_, lean_object* v_p_57_, lean_object* v_xs_58_, lean_object* v_j_59_){
_start:
{
uint8_t v_res_60_; lean_object* v_r_61_; 
v_res_60_ = lp_TensorEngine_TensorEngine_Rules_lowerOKC(v_op_56_, v_p_57_, v_xs_58_, v_j_59_);
v_r_61_ = lean_box(v_res_60_);
return v_r_61_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Lower2(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Violated(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerConcat(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Lower2(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Violated(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
