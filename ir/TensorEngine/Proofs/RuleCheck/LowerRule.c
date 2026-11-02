// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.LowerRule
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.GenRules public import TensorEngine.Proofs.RuleCheck.LowerBasic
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
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_addOK(lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_pretrainedShape(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_biasOK(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_biasOK___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "bias"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "add"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__1_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOKPrim(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOK(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOK___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_biasOK(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_1_) == 1)
{
lean_object* v_val_3_; lean_object* v_sigma_4_; 
v_val_3_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_3_);
lean_dec_ref_known(v_x_1_, 1);
v_sigma_4_ = lean_ctor_get(v_val_3_, 0);
if (lean_obj_tag(v_sigma_4_) == 0)
{
lean_object* v_grown_5_; 
v_grown_5_ = lean_ctor_get(v_val_3_, 2);
lean_inc(v_grown_5_);
lean_dec(v_val_3_);
if (lean_obj_tag(v_grown_5_) == 1)
{
if (lean_obj_tag(v_x_2_) == 1)
{
lean_object* v_val_6_; lean_object* v_head_7_; uint8_t v___x_8_; 
v_val_6_ = lean_ctor_get(v_grown_5_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_grown_5_, 1);
v_head_7_ = lean_ctor_get(v_x_2_, 0);
lean_inc(v_head_7_);
lean_dec_ref_known(v_x_2_, 2);
v___x_8_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_val_6_, v_head_7_);
return v___x_8_;
}
else
{
uint8_t v___x_9_; 
lean_dec_ref_known(v_grown_5_, 1);
lean_dec(v_x_2_);
v___x_9_ = 1;
return v___x_9_;
}
}
else
{
uint8_t v___x_10_; 
lean_dec(v_grown_5_);
lean_dec(v_x_2_);
v___x_10_ = 1;
return v___x_10_;
}
}
else
{
uint8_t v___x_11_; 
lean_dec(v_val_3_);
lean_dec(v_x_2_);
v___x_11_ = 1;
return v___x_11_;
}
}
else
{
uint8_t v___x_12_; 
lean_dec(v_x_2_);
lean_dec(v_x_1_);
v___x_12_ = 1;
return v___x_12_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_biasOK___boxed(lean_object* v_x_13_, lean_object* v_x_14_){
_start:
{
uint8_t v_res_15_; lean_object* v_r_16_; 
v_res_15_ = lp_TensorEngine_TensorEngine_Rules_biasOK(v_x_13_, v_x_14_);
v_r_16_ = lean_box(v_res_15_);
return v_r_16_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOKPrim(lean_object* v_op_19_, lean_object* v_p_20_, lean_object* v_xs_21_){
_start:
{
lean_object* v_kind_22_; lean_object* v___x_28_; uint8_t v___x_29_; 
v_kind_22_ = lean_ctor_get(v_op_19_, 0);
v___x_28_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__1));
v___x_29_ = lean_string_dec_eq(v_kind_22_, v___x_28_);
if (v___x_29_ == 0)
{
goto v___jp_23_;
}
else
{
uint8_t v___x_30_; 
lean_inc(v_xs_21_);
v___x_30_ = lp_TensorEngine_TensorEngine_Rules_addOK(v_xs_21_);
if (v___x_30_ == 0)
{
lean_dec(v_xs_21_);
lean_dec(v_p_20_);
return v___x_30_;
}
else
{
goto v___jp_23_;
}
}
v___jp_23_:
{
lean_object* v___x_24_; uint8_t v___x_25_; 
v___x_24_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___closed__0));
v___x_25_ = lean_string_dec_eq(v_kind_22_, v___x_24_);
if (v___x_25_ == 0)
{
uint8_t v___x_26_; 
lean_dec(v_xs_21_);
lean_dec(v_p_20_);
v___x_26_ = 1;
return v___x_26_;
}
else
{
uint8_t v___x_27_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Rules_biasOK(v_p_20_, v_xs_21_);
return v___x_27_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOKPrim___boxed(lean_object* v_op_31_, lean_object* v_p_32_, lean_object* v_xs_33_){
_start:
{
uint8_t v_res_34_; lean_object* v_r_35_; 
v_res_34_ = lp_TensorEngine_TensorEngine_Rules_lowerOKPrim(v_op_31_, v_p_32_, v_xs_33_);
lean_dec_ref(v_op_31_);
v_r_35_ = lean_box(v_res_34_);
return v_r_35_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_lowerOK(lean_object* v_op_36_, lean_object* v_p_37_, lean_object* v_xs_38_){
_start:
{
uint8_t v___x_39_; 
v___x_39_ = lp_TensorEngine_TensorEngine_Rules_pretrainedShape(v_p_37_);
if (v___x_39_ == 0)
{
uint8_t v___x_40_; 
v___x_40_ = lp_TensorEngine_TensorEngine_Rules_lowerOKPrim(v_op_36_, v_p_37_, v_xs_38_);
return v___x_40_;
}
else
{
uint8_t v___x_41_; 
lean_dec(v_xs_38_);
lean_dec(v_p_37_);
v___x_41_ = 0;
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_lowerOK___boxed(lean_object* v_op_42_, lean_object* v_p_43_, lean_object* v_xs_44_){
_start:
{
uint8_t v_res_45_; lean_object* v_r_46_; 
v_res_45_ = lp_TensorEngine_TensorEngine_Rules_lowerOK(v_op_42_, v_p_43_, v_xs_44_);
lean_dec_ref(v_op_42_);
v_r_46_ = lean_box(v_res_45_);
return v_r_46_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerBasic(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerRule(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_GenRules(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_LowerBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
