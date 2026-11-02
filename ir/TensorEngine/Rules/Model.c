// Lean compiler output
// Module: TensorEngine.Rules.Model
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Delta public import TensorEngine.Rules.Forward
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
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONVEX__MEAN__PLUS__NOISE;
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_pick(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_delta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forward_spec__0(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forward___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forward___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forward___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "pool"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_read"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "shortconv"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "sink_softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "NotImplementedError "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[keys]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "weight"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "mean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__14_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "the depth stack's sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "attrs[block].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "d_bias"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__25_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forward_spec__0(lean_object* v_mu_1_, lean_object* v_a_2_, lean_object* v_a_3_){
_start:
{
if (lean_obj_tag(v_a_2_) == 0)
{
lean_object* v___x_4_; 
lean_dec(v_mu_1_);
v___x_4_ = l_List_reverse___redArg(v_a_3_);
return v___x_4_;
}
else
{
lean_object* v_tail_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_13_; 
v_tail_5_ = lean_ctor_get(v_a_2_, 1);
v_isSharedCheck_13_ = !lean_is_exclusive(v_a_2_);
if (v_isSharedCheck_13_ == 0)
{
lean_object* v_unused_14_; 
v_unused_14_ = lean_ctor_get(v_a_2_, 0);
lean_dec(v_unused_14_);
v___x_7_ = v_a_2_;
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_tail_5_);
lean_dec(v_a_2_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_13_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
lean_object* v___x_10_; 
lean_inc(v_mu_1_);
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v_a_3_);
lean_ctor_set(v___x_7_, 0, v_mu_1_);
v___x_10_ = v___x_7_;
goto v_reusejp_9_;
}
else
{
lean_object* v_reuseFailAlloc_12_; 
v_reuseFailAlloc_12_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_12_, 0, v_mu_1_);
lean_ctor_set(v_reuseFailAlloc_12_, 1, v_a_3_);
v___x_10_ = v_reuseFailAlloc_12_;
goto v_reusejp_9_;
}
v_reusejp_9_:
{
v_a_2_ = v_tail_5_;
v_a_3_ = v___x_10_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object* v_op_16_, lean_object* v_xs_17_, lean_object* v_p_18_, lean_object* v_ctx_19_, lean_object* v_a_20_){
_start:
{
lean_object* v___x_21_; 
lean_inc_ref(v_ctx_19_);
lean_inc(v_p_18_);
lean_inc(v_xs_17_);
lean_inc_ref(v_op_16_);
v___x_21_ = lp_TensorEngine_TensorEngine_Rules_forwardPrim(v_op_16_, v_xs_17_, v_p_18_, v_ctx_19_, v_a_20_);
if (lean_obj_tag(v___x_21_) == 0)
{
lean_dec_ref(v_ctx_19_);
lean_dec(v_p_18_);
lean_dec(v_xs_17_);
lean_dec_ref(v_op_16_);
return v___x_21_;
}
else
{
lean_object* v_a_22_; lean_object* v___x_24_; uint8_t v_isShared_25_; uint8_t v_isSharedCheck_94_; 
v_a_22_ = lean_ctor_get(v___x_21_, 0);
v_isSharedCheck_94_ = !lean_is_exclusive(v___x_21_);
if (v_isSharedCheck_94_ == 0)
{
v___x_24_ = v___x_21_;
v_isShared_25_ = v_isSharedCheck_94_;
goto v_resetjp_23_;
}
else
{
lean_inc(v_a_22_);
lean_dec(v___x_21_);
v___x_24_ = lean_box(0);
v_isShared_25_ = v_isSharedCheck_94_;
goto v_resetjp_23_;
}
v_resetjp_23_:
{
lean_object* v_fst_26_; lean_object* v_snd_27_; lean_object* v___x_29_; uint8_t v_isShared_30_; uint8_t v_isSharedCheck_93_; 
v_fst_26_ = lean_ctor_get(v_a_22_, 0);
v_snd_27_ = lean_ctor_get(v_a_22_, 1);
v_isSharedCheck_93_ = !lean_is_exclusive(v_a_22_);
if (v_isSharedCheck_93_ == 0)
{
v___x_29_ = v_a_22_;
v_isShared_30_ = v_isSharedCheck_93_;
goto v_resetjp_28_;
}
else
{
lean_inc(v_snd_27_);
lean_inc(v_fst_26_);
lean_dec(v_a_22_);
v___x_29_ = lean_box(0);
v_isShared_30_ = v_isSharedCheck_93_;
goto v_resetjp_28_;
}
v_resetjp_28_:
{
if (lean_obj_tag(v_p_18_) == 1)
{
lean_object* v_val_38_; lean_object* v___x_40_; uint8_t v_isShared_41_; uint8_t v_isSharedCheck_92_; 
v_val_38_ = lean_ctor_get(v_p_18_, 0);
v_isSharedCheck_92_ = !lean_is_exclusive(v_p_18_);
if (v_isSharedCheck_92_ == 0)
{
v___x_40_ = v_p_18_;
v_isShared_41_ = v_isSharedCheck_92_;
goto v_resetjp_39_;
}
else
{
lean_inc(v_val_38_);
lean_dec(v_p_18_);
v___x_40_ = lean_box(0);
v_isShared_41_ = v_isSharedCheck_92_;
goto v_resetjp_39_;
}
v_resetjp_39_:
{
lean_object* v_sigma_42_; 
v_sigma_42_ = lean_ctor_get(v_val_38_, 0);
lean_inc(v_sigma_42_);
if (lean_obj_tag(v_sigma_42_) == 1)
{
lean_object* v_mu_43_; 
v_mu_43_ = lean_ctor_get(v_val_38_, 1);
lean_inc(v_mu_43_);
if (lean_obj_tag(v_mu_43_) == 0)
{
lean_object* v_grown_44_; lean_object* v___x_46_; uint8_t v_isShared_47_; uint8_t v_isSharedCheck_89_; 
v_grown_44_ = lean_ctor_get(v_val_38_, 2);
v_isSharedCheck_89_ = !lean_is_exclusive(v_val_38_);
if (v_isSharedCheck_89_ == 0)
{
lean_object* v_unused_90_; lean_object* v_unused_91_; 
v_unused_90_ = lean_ctor_get(v_val_38_, 1);
lean_dec(v_unused_90_);
v_unused_91_ = lean_ctor_get(v_val_38_, 0);
lean_dec(v_unused_91_);
v___x_46_ = v_val_38_;
v_isShared_47_ = v_isSharedCheck_89_;
goto v_resetjp_45_;
}
else
{
lean_inc(v_grown_44_);
lean_dec(v_val_38_);
v___x_46_ = lean_box(0);
v_isShared_47_ = v_isSharedCheck_89_;
goto v_resetjp_45_;
}
v_resetjp_45_:
{
if (lean_obj_tag(v_grown_44_) == 1)
{
lean_object* v_assumptions_48_; lean_object* v_factor_49_; lean_object* v_exact_50_; lean_object* v_deviationAxis_51_; lean_object* v_deviation_52_; lean_object* v___x_54_; uint8_t v_isShared_55_; uint8_t v_isSharedCheck_87_; 
lean_del_object(v___x_29_);
lean_del_object(v___x_24_);
v_assumptions_48_ = lean_ctor_get(v_ctx_19_, 0);
v_factor_49_ = lean_ctor_get(v_ctx_19_, 2);
v_exact_50_ = lean_ctor_get(v_ctx_19_, 3);
v_deviationAxis_51_ = lean_ctor_get(v_ctx_19_, 4);
v_deviation_52_ = lean_ctor_get(v_ctx_19_, 5);
v_isSharedCheck_87_ = !lean_is_exclusive(v_ctx_19_);
if (v_isSharedCheck_87_ == 0)
{
lean_object* v_unused_88_; 
v_unused_88_ = lean_ctor_get(v_ctx_19_, 1);
lean_dec(v_unused_88_);
v___x_54_ = v_ctx_19_;
v_isShared_55_ = v_isSharedCheck_87_;
goto v_resetjp_53_;
}
else
{
lean_inc(v_deviation_52_);
lean_inc(v_deviationAxis_51_);
lean_inc(v_exact_50_);
lean_inc(v_factor_49_);
lean_inc(v_assumptions_48_);
lean_dec(v_ctx_19_);
v___x_54_ = lean_box(0);
v_isShared_55_ = v_isSharedCheck_87_;
goto v_resetjp_53_;
}
v_resetjp_53_:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_59_; 
v___x_56_ = lean_box(0);
lean_inc(v_xs_17_);
v___x_57_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forward_spec__0(v_mu_43_, v_xs_17_, v___x_56_);
if (v_isShared_47_ == 0)
{
lean_ctor_set(v___x_46_, 2, v_mu_43_);
lean_ctor_set(v___x_46_, 1, v_grown_44_);
v___x_59_ = v___x_46_;
goto v_reusejp_58_;
}
else
{
lean_object* v_reuseFailAlloc_86_; 
v_reuseFailAlloc_86_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v_reuseFailAlloc_86_, 0, v_sigma_42_);
lean_ctor_set(v_reuseFailAlloc_86_, 1, v_grown_44_);
lean_ctor_set(v_reuseFailAlloc_86_, 2, v_mu_43_);
v___x_59_ = v_reuseFailAlloc_86_;
goto v_reusejp_58_;
}
v_reusejp_58_:
{
lean_object* v___x_61_; 
if (v_isShared_41_ == 0)
{
lean_ctor_set(v___x_40_, 0, v___x_59_);
v___x_61_ = v___x_40_;
goto v_reusejp_60_;
}
else
{
lean_object* v_reuseFailAlloc_85_; 
v_reuseFailAlloc_85_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_85_, 0, v___x_59_);
v___x_61_ = v_reuseFailAlloc_85_;
goto v_reusejp_60_;
}
v_reusejp_60_:
{
lean_object* v___x_62_; lean_object* v___x_64_; 
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forward___closed__0));
if (v_isShared_55_ == 0)
{
lean_ctor_set(v___x_54_, 1, v___x_62_);
v___x_64_ = v___x_54_;
goto v_reusejp_63_;
}
else
{
lean_object* v_reuseFailAlloc_84_; 
v_reuseFailAlloc_84_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v_reuseFailAlloc_84_, 0, v_assumptions_48_);
lean_ctor_set(v_reuseFailAlloc_84_, 1, v___x_62_);
lean_ctor_set(v_reuseFailAlloc_84_, 2, v_factor_49_);
lean_ctor_set(v_reuseFailAlloc_84_, 3, v_exact_50_);
lean_ctor_set(v_reuseFailAlloc_84_, 4, v_deviationAxis_51_);
lean_ctor_set(v_reuseFailAlloc_84_, 5, v_deviation_52_);
v___x_64_ = v_reuseFailAlloc_84_;
goto v_reusejp_63_;
}
v_reusejp_63_:
{
lean_object* v___x_65_; 
v___x_65_ = lp_TensorEngine_TensorEngine_Rules_delta(v_op_16_, v_xs_17_, v___x_57_, v___x_61_, v___x_64_, v_snd_27_);
if (lean_obj_tag(v___x_65_) == 0)
{
lean_dec(v_fst_26_);
return v___x_65_;
}
else
{
lean_object* v_a_66_; lean_object* v___x_68_; uint8_t v_isShared_69_; uint8_t v_isSharedCheck_83_; 
v_a_66_ = lean_ctor_get(v___x_65_, 0);
v_isSharedCheck_83_ = !lean_is_exclusive(v___x_65_);
if (v_isSharedCheck_83_ == 0)
{
v___x_68_ = v___x_65_;
v_isShared_69_ = v_isSharedCheck_83_;
goto v_resetjp_67_;
}
else
{
lean_inc(v_a_66_);
lean_dec(v___x_65_);
v___x_68_ = lean_box(0);
v_isShared_69_ = v_isSharedCheck_83_;
goto v_resetjp_67_;
}
v_resetjp_67_:
{
lean_object* v_fst_70_; lean_object* v_snd_71_; lean_object* v___x_73_; uint8_t v_isShared_74_; uint8_t v_isSharedCheck_82_; 
v_fst_70_ = lean_ctor_get(v_a_66_, 0);
v_snd_71_ = lean_ctor_get(v_a_66_, 1);
v_isSharedCheck_82_ = !lean_is_exclusive(v_a_66_);
if (v_isSharedCheck_82_ == 0)
{
v___x_73_ = v_a_66_;
v_isShared_74_ = v_isSharedCheck_82_;
goto v_resetjp_72_;
}
else
{
lean_inc(v_snd_71_);
lean_inc(v_fst_70_);
lean_dec(v_a_66_);
v___x_73_ = lean_box(0);
v_isShared_74_ = v_isSharedCheck_82_;
goto v_resetjp_72_;
}
v_resetjp_72_:
{
lean_object* v___x_75_; lean_object* v___x_77_; 
v___x_75_ = l_List_appendTR___redArg(v_fst_26_, v_fst_70_);
if (v_isShared_74_ == 0)
{
lean_ctor_set(v___x_73_, 0, v___x_75_);
v___x_77_ = v___x_73_;
goto v_reusejp_76_;
}
else
{
lean_object* v_reuseFailAlloc_81_; 
v_reuseFailAlloc_81_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_81_, 0, v___x_75_);
lean_ctor_set(v_reuseFailAlloc_81_, 1, v_snd_71_);
v___x_77_ = v_reuseFailAlloc_81_;
goto v_reusejp_76_;
}
v_reusejp_76_:
{
lean_object* v___x_79_; 
if (v_isShared_69_ == 0)
{
lean_ctor_set(v___x_68_, 0, v___x_77_);
v___x_79_ = v___x_68_;
goto v_reusejp_78_;
}
else
{
lean_object* v_reuseFailAlloc_80_; 
v_reuseFailAlloc_80_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_80_, 0, v___x_77_);
v___x_79_ = v_reuseFailAlloc_80_;
goto v_reusejp_78_;
}
v_reusejp_78_:
{
return v___x_79_;
}
}
}
}
}
}
}
}
}
}
else
{
lean_del_object(v___x_46_);
lean_dec(v_grown_44_);
lean_dec_ref_known(v_sigma_42_, 1);
lean_del_object(v___x_40_);
lean_dec_ref(v_ctx_19_);
lean_dec(v_xs_17_);
lean_dec_ref(v_op_16_);
goto v___jp_31_;
}
}
}
else
{
lean_dec_ref_known(v_sigma_42_, 1);
lean_dec(v_mu_43_);
lean_del_object(v___x_40_);
lean_dec(v_val_38_);
lean_dec_ref(v_ctx_19_);
lean_dec(v_xs_17_);
lean_dec_ref(v_op_16_);
goto v___jp_31_;
}
}
else
{
lean_dec(v_sigma_42_);
lean_del_object(v___x_40_);
lean_dec(v_val_38_);
lean_dec_ref(v_ctx_19_);
lean_dec(v_xs_17_);
lean_dec_ref(v_op_16_);
goto v___jp_31_;
}
}
}
else
{
lean_dec_ref(v_ctx_19_);
lean_dec(v_p_18_);
lean_dec(v_xs_17_);
lean_dec_ref(v_op_16_);
goto v___jp_31_;
}
v___jp_31_:
{
lean_object* v___x_33_; 
if (v_isShared_30_ == 0)
{
v___x_33_ = v___x_29_;
goto v_reusejp_32_;
}
else
{
lean_object* v_reuseFailAlloc_37_; 
v_reuseFailAlloc_37_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_37_, 0, v_fst_26_);
lean_ctor_set(v_reuseFailAlloc_37_, 1, v_snd_27_);
v___x_33_ = v_reuseFailAlloc_37_;
goto v_reusejp_32_;
}
v_reusejp_32_:
{
lean_object* v___x_35_; 
if (v_isShared_25_ == 0)
{
lean_ctor_set(v___x_24_, 0, v___x_33_);
v___x_35_ = v___x_24_;
goto v_reusejp_34_;
}
else
{
lean_object* v_reuseFailAlloc_36_; 
v_reuseFailAlloc_36_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_36_, 0, v___x_33_);
v___x_35_ = v_reuseFailAlloc_36_;
goto v_reusejp_34_;
}
v_reusejp_34_:
{
return v___x_35_;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9(void){
_start:
{
lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_104_ = lean_unsigned_to_nat(1u);
v___x_105_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_104_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10(void){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; 
v___x_106_ = lean_unsigned_to_nat(2u);
v___x_107_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_106_);
return v___x_107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11(void){
_start:
{
lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; 
v___x_108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10, &lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__10);
v___x_109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9, &lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__9);
v___x_110_ = l_Rat_div(v___x_109_, v___x_108_);
return v___x_110_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation(lean_object* v_op_129_, lean_object* v_xs_130_, lean_object* v_a_131_, lean_object* v_factor_132_, lean_object* v_a_133_){
_start:
{
lean_object* v_kind_134_; lean_object* v_paramName_135_; lean_object* v_keys_136_; lean_object* v_depth_137_; lean_object* v_block_138_; lean_object* v_outputSize_139_; lean_object* v___x_140_; 
v_kind_134_ = lean_ctor_get(v_op_129_, 0);
v_paramName_135_ = lean_ctor_get(v_op_129_, 2);
v_keys_136_ = lean_ctor_get(v_op_129_, 11);
v_depth_137_ = lean_ctor_get(v_op_129_, 15);
v_block_138_ = lean_ctor_get(v_op_129_, 16);
v_outputSize_139_ = lean_ctor_get(v_op_129_, 26);
v___x_140_ = lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules(v_kind_134_);
if (lean_obj_tag(v___x_140_) == 1)
{
lean_object* v_val_141_; lean_object* v___x_142_; 
v_val_141_ = lean_ctor_get(v___x_140_, 0);
lean_inc(v_val_141_);
lean_dec_ref_known(v___x_140_, 1);
v___x_142_ = lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation(v_val_141_, v_op_129_, v_xs_130_, v_a_131_, v_factor_132_, v_a_133_);
return v___x_142_;
}
else
{
lean_object* v___x_143_; lean_object* v___x_144_; 
lean_inc(v_outputSize_139_);
lean_inc(v_block_138_);
lean_inc(v_depth_137_);
lean_inc(v_keys_136_);
lean_inc(v_paramName_135_);
lean_inc_ref(v_kind_134_);
lean_dec(v___x_140_);
lean_dec(v_factor_132_);
lean_dec_ref(v_op_129_);
v___x_143_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__0));
v___x_144_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_paramName_135_, v___x_143_, v_a_133_);
if (lean_obj_tag(v___x_144_) == 0)
{
lean_object* v_a_145_; lean_object* v___x_147_; uint8_t v_isShared_148_; uint8_t v_isSharedCheck_152_; 
lean_dec(v_outputSize_139_);
lean_dec(v_block_138_);
lean_dec(v_depth_137_);
lean_dec(v_keys_136_);
lean_dec_ref(v_kind_134_);
lean_dec_ref(v_a_131_);
lean_dec(v_xs_130_);
v_a_145_ = lean_ctor_get(v___x_144_, 0);
v_isSharedCheck_152_ = !lean_is_exclusive(v___x_144_);
if (v_isSharedCheck_152_ == 0)
{
v___x_147_ = v___x_144_;
v_isShared_148_ = v_isSharedCheck_152_;
goto v_resetjp_146_;
}
else
{
lean_inc(v_a_145_);
lean_dec(v___x_144_);
v___x_147_ = lean_box(0);
v_isShared_148_ = v_isSharedCheck_152_;
goto v_resetjp_146_;
}
v_resetjp_146_:
{
lean_object* v___x_150_; 
if (v_isShared_148_ == 0)
{
v___x_150_ = v___x_147_;
goto v_reusejp_149_;
}
else
{
lean_object* v_reuseFailAlloc_151_; 
v_reuseFailAlloc_151_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_151_, 0, v_a_145_);
v___x_150_ = v_reuseFailAlloc_151_;
goto v_reusejp_149_;
}
v_reusejp_149_:
{
return v___x_150_;
}
}
}
else
{
lean_object* v_a_153_; lean_object* v___x_155_; uint8_t v_isShared_156_; uint8_t v_isSharedCheck_413_; 
v_a_153_ = lean_ctor_get(v___x_144_, 0);
v_isSharedCheck_413_ = !lean_is_exclusive(v___x_144_);
if (v_isSharedCheck_413_ == 0)
{
v___x_155_ = v___x_144_;
v_isShared_156_ = v_isSharedCheck_413_;
goto v_resetjp_154_;
}
else
{
lean_inc(v_a_153_);
lean_dec(v___x_144_);
v___x_155_ = lean_box(0);
v_isShared_156_ = v_isSharedCheck_413_;
goto v_resetjp_154_;
}
v_resetjp_154_:
{
lean_object* v_snd_157_; lean_object* v___x_159_; uint8_t v_isShared_160_; uint8_t v_isSharedCheck_411_; 
v_snd_157_ = lean_ctor_get(v_a_153_, 1);
v_isSharedCheck_411_ = !lean_is_exclusive(v_a_153_);
if (v_isSharedCheck_411_ == 0)
{
lean_object* v_unused_412_; 
v_unused_412_ = lean_ctor_get(v_a_153_, 0);
lean_dec(v_unused_412_);
v___x_159_ = v_a_153_;
v_isShared_160_ = v_isSharedCheck_411_;
goto v_resetjp_158_;
}
else
{
lean_inc(v_snd_157_);
lean_dec(v_a_153_);
v___x_159_ = lean_box(0);
v_isShared_160_ = v_isSharedCheck_411_;
goto v_resetjp_158_;
}
v_resetjp_158_:
{
lean_object* v___x_161_; uint8_t v___x_162_; 
v___x_161_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__1));
v___x_162_ = lean_string_dec_eq(v_kind_134_, v___x_161_);
if (v___x_162_ == 0)
{
lean_object* v___x_163_; uint8_t v___x_164_; 
lean_dec(v_block_138_);
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__2));
v___x_164_ = lean_string_dec_eq(v_kind_134_, v___x_163_);
if (v___x_164_ == 0)
{
lean_object* v___x_165_; uint8_t v___x_166_; 
lean_dec(v_outputSize_139_);
lean_dec(v_depth_137_);
v___x_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__3));
v___x_166_ = lean_string_dec_eq(v_kind_134_, v___x_165_);
if (v___x_166_ == 0)
{
lean_object* v___x_167_; uint8_t v___x_168_; 
lean_dec(v_xs_130_);
v___x_167_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__4));
v___x_168_ = lean_string_dec_eq(v_kind_134_, v___x_167_);
if (v___x_168_ == 0)
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_172_; 
lean_del_object(v___x_159_);
lean_dec(v_snd_157_);
lean_dec(v_keys_136_);
lean_dec_ref(v_a_131_);
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__5));
v___x_170_ = lean_string_append(v___x_169_, v_kind_134_);
lean_dec_ref(v_kind_134_);
if (v_isShared_156_ == 0)
{
lean_ctor_set_tag(v___x_155_, 0);
lean_ctor_set(v___x_155_, 0, v___x_170_);
v___x_172_ = v___x_155_;
goto v_reusejp_171_;
}
else
{
lean_object* v_reuseFailAlloc_173_; 
v_reuseFailAlloc_173_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_173_, 0, v___x_170_);
v___x_172_ = v_reuseFailAlloc_173_;
goto v_reusejp_171_;
}
v_reusejp_171_:
{
return v___x_172_;
}
}
else
{
lean_object* v___x_174_; lean_object* v___x_175_; 
lean_del_object(v___x_155_);
lean_dec_ref(v_kind_134_);
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__6));
v___x_175_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_136_, v___x_174_, v_snd_157_);
if (lean_obj_tag(v___x_175_) == 0)
{
lean_del_object(v___x_159_);
lean_dec_ref(v_a_131_);
return v___x_175_;
}
else
{
lean_object* v_a_176_; lean_object* v_fst_177_; lean_object* v_snd_178_; lean_object* v___x_180_; uint8_t v_isShared_181_; uint8_t v_isSharedCheck_281_; 
v_a_176_ = lean_ctor_get(v___x_175_, 0);
lean_inc(v_a_176_);
lean_dec_ref_known(v___x_175_, 1);
v_fst_177_ = lean_ctor_get(v_a_176_, 0);
v_snd_178_ = lean_ctor_get(v_a_176_, 1);
v_isSharedCheck_281_ = !lean_is_exclusive(v_a_176_);
if (v_isSharedCheck_281_ == 0)
{
v___x_180_ = v_a_176_;
v_isShared_181_ = v_isSharedCheck_281_;
goto v_resetjp_179_;
}
else
{
lean_inc(v_snd_178_);
lean_inc(v_fst_177_);
lean_dec(v_a_176_);
v___x_180_ = lean_box(0);
v_isShared_181_ = v_isSharedCheck_281_;
goto v_resetjp_179_;
}
v_resetjp_179_:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_185_; 
v___x_182_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
v___x_183_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__7));
lean_inc(v_fst_177_);
if (v_isShared_181_ == 0)
{
lean_ctor_set(v___x_180_, 1, v_fst_177_);
lean_ctor_set(v___x_180_, 0, v___x_183_);
v___x_185_ = v___x_180_;
goto v_reusejp_184_;
}
else
{
lean_object* v_reuseFailAlloc_280_; 
v_reuseFailAlloc_280_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_280_, 0, v___x_183_);
lean_ctor_set(v_reuseFailAlloc_280_, 1, v_fst_177_);
v___x_185_ = v_reuseFailAlloc_280_;
goto v_reusejp_184_;
}
v_reusejp_184_:
{
lean_object* v___x_186_; lean_object* v___x_188_; 
v___x_186_ = lean_box(0);
if (v_isShared_160_ == 0)
{
lean_ctor_set_tag(v___x_159_, 1);
lean_ctor_set(v___x_159_, 1, v___x_186_);
lean_ctor_set(v___x_159_, 0, v___x_185_);
v___x_188_ = v___x_159_;
goto v_reusejp_187_;
}
else
{
lean_object* v_reuseFailAlloc_279_; 
v_reuseFailAlloc_279_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_279_, 0, v___x_185_);
lean_ctor_set(v_reuseFailAlloc_279_, 1, v___x_186_);
v___x_188_ = v_reuseFailAlloc_279_;
goto v_reusejp_187_;
}
v_reusejp_187_:
{
lean_object* v___x_189_; 
v___x_189_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_182_, v___x_188_, v_snd_178_);
lean_dec_ref(v___x_188_);
if (lean_obj_tag(v___x_189_) == 0)
{
lean_object* v_a_190_; lean_object* v___x_192_; uint8_t v_isShared_193_; uint8_t v_isSharedCheck_197_; 
lean_dec(v_fst_177_);
lean_dec_ref(v_a_131_);
v_a_190_ = lean_ctor_get(v___x_189_, 0);
v_isSharedCheck_197_ = !lean_is_exclusive(v___x_189_);
if (v_isSharedCheck_197_ == 0)
{
v___x_192_ = v___x_189_;
v_isShared_193_ = v_isSharedCheck_197_;
goto v_resetjp_191_;
}
else
{
lean_inc(v_a_190_);
lean_dec(v___x_189_);
v___x_192_ = lean_box(0);
v_isShared_193_ = v_isSharedCheck_197_;
goto v_resetjp_191_;
}
v_resetjp_191_:
{
lean_object* v___x_195_; 
if (v_isShared_193_ == 0)
{
v___x_195_ = v___x_192_;
goto v_reusejp_194_;
}
else
{
lean_object* v_reuseFailAlloc_196_; 
v_reuseFailAlloc_196_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_196_, 0, v_a_190_);
v___x_195_ = v_reuseFailAlloc_196_;
goto v_reusejp_194_;
}
v_reusejp_194_:
{
return v___x_195_;
}
}
}
else
{
lean_object* v_a_198_; lean_object* v_fst_199_; lean_object* v_snd_200_; lean_object* v___x_202_; uint8_t v_isShared_203_; uint8_t v_isSharedCheck_278_; 
v_a_198_ = lean_ctor_get(v___x_189_, 0);
lean_inc(v_a_198_);
lean_dec_ref_known(v___x_189_, 1);
v_fst_199_ = lean_ctor_get(v_a_198_, 0);
v_snd_200_ = lean_ctor_get(v_a_198_, 1);
v_isSharedCheck_278_ = !lean_is_exclusive(v_a_198_);
if (v_isSharedCheck_278_ == 0)
{
v___x_202_ = v_a_198_;
v_isShared_203_ = v_isSharedCheck_278_;
goto v_resetjp_201_;
}
else
{
lean_inc(v_snd_200_);
lean_inc(v_fst_199_);
lean_dec(v_a_198_);
v___x_202_ = lean_box(0);
v_isShared_203_ = v_isSharedCheck_278_;
goto v_resetjp_201_;
}
v_resetjp_201_:
{
lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; 
v___x_204_ = lean_unsigned_to_nat(0u);
v___x_205_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__8));
v___x_206_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_199_, v___x_204_, v___x_205_, v_snd_200_);
lean_dec(v_fst_199_);
if (lean_obj_tag(v___x_206_) == 0)
{
lean_del_object(v___x_202_);
lean_dec(v_fst_177_);
lean_dec_ref(v_a_131_);
return v___x_206_;
}
else
{
lean_object* v_a_207_; lean_object* v_fst_208_; lean_object* v_snd_209_; lean_object* v___x_211_; uint8_t v_isShared_212_; uint8_t v_isSharedCheck_277_; 
v_a_207_ = lean_ctor_get(v___x_206_, 0);
lean_inc(v_a_207_);
lean_dec_ref_known(v___x_206_, 1);
v_fst_208_ = lean_ctor_get(v_a_207_, 0);
v_snd_209_ = lean_ctor_get(v_a_207_, 1);
v_isSharedCheck_277_ = !lean_is_exclusive(v_a_207_);
if (v_isSharedCheck_277_ == 0)
{
v___x_211_ = v_a_207_;
v_isShared_212_ = v_isSharedCheck_277_;
goto v_resetjp_210_;
}
else
{
lean_inc(v_snd_209_);
lean_inc(v_fst_208_);
lean_dec(v_a_207_);
v___x_211_ = lean_box(0);
v_isShared_212_ = v_isSharedCheck_277_;
goto v_resetjp_210_;
}
v_resetjp_210_:
{
lean_object* v___y_214_; lean_object* v_gradientScale_272_; lean_object* v___x_273_; uint8_t v___x_274_; 
v_gradientScale_272_ = lean_ctor_get(v_a_131_, 4);
v___x_273_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__17));
v___x_274_ = lean_string_dec_eq(v_gradientScale_272_, v___x_273_);
if (v___x_274_ == 0)
{
lean_object* v___x_275_; 
v___x_275_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__18));
v___y_214_ = v___x_275_;
goto v___jp_213_;
}
else
{
lean_object* v___x_276_; 
v___x_276_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__19));
v___y_214_ = v___x_276_;
goto v___jp_213_;
}
v___jp_213_:
{
lean_object* v___x_215_; 
lean_inc_ref(v___y_214_);
lean_inc(v_fst_177_);
v___x_215_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_fst_177_, v___y_214_, v___x_186_, v_snd_209_);
if (lean_obj_tag(v___x_215_) == 0)
{
lean_del_object(v___x_211_);
lean_dec(v_fst_208_);
lean_del_object(v___x_202_);
lean_dec(v_fst_177_);
lean_dec_ref(v_a_131_);
return v___x_215_;
}
else
{
lean_object* v_a_216_; lean_object* v_fst_217_; lean_object* v_snd_218_; lean_object* v___x_220_; uint8_t v_isShared_221_; uint8_t v_isSharedCheck_271_; 
v_a_216_ = lean_ctor_get(v___x_215_, 0);
lean_inc(v_a_216_);
lean_dec_ref_known(v___x_215_, 1);
v_fst_217_ = lean_ctor_get(v_a_216_, 0);
v_snd_218_ = lean_ctor_get(v_a_216_, 1);
v_isSharedCheck_271_ = !lean_is_exclusive(v_a_216_);
if (v_isSharedCheck_271_ == 0)
{
v___x_220_ = v_a_216_;
v_isShared_221_ = v_isSharedCheck_271_;
goto v_resetjp_219_;
}
else
{
lean_inc(v_snd_218_);
lean_inc(v_fst_217_);
lean_dec(v_a_216_);
v___x_220_ = lean_box(0);
v_isShared_221_ = v_isSharedCheck_271_;
goto v_resetjp_219_;
}
v_resetjp_219_:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_228_; 
v___x_222_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11, &lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__11);
v___x_223_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_217_);
v___x_224_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_222_, v___x_223_);
v___x_225_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONVEX__MEAN__PLUS__NOISE;
v___x_226_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__12));
if (v_isShared_221_ == 0)
{
lean_ctor_set(v___x_220_, 1, v_fst_177_);
lean_ctor_set(v___x_220_, 0, v___x_226_);
v___x_228_ = v___x_220_;
goto v_reusejp_227_;
}
else
{
lean_object* v_reuseFailAlloc_270_; 
v_reuseFailAlloc_270_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_270_, 0, v___x_226_);
lean_ctor_set(v_reuseFailAlloc_270_, 1, v_fst_177_);
v___x_228_ = v_reuseFailAlloc_270_;
goto v_reusejp_227_;
}
v_reusejp_227_:
{
lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_232_; 
v___x_229_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__13));
v___x_230_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_186_, v___x_224_);
if (v_isShared_212_ == 0)
{
lean_ctor_set(v___x_211_, 1, v___x_230_);
lean_ctor_set(v___x_211_, 0, v___x_229_);
v___x_232_ = v___x_211_;
goto v_reusejp_231_;
}
else
{
lean_object* v_reuseFailAlloc_269_; 
v_reuseFailAlloc_269_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_269_, 0, v___x_229_);
lean_ctor_set(v_reuseFailAlloc_269_, 1, v___x_230_);
v___x_232_ = v_reuseFailAlloc_269_;
goto v_reusejp_231_;
}
v_reusejp_231_:
{
lean_object* v___x_233_; lean_object* v___x_235_; 
v___x_233_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__16));
if (v_isShared_203_ == 0)
{
lean_ctor_set_tag(v___x_202_, 1);
lean_ctor_set(v___x_202_, 1, v___x_233_);
lean_ctor_set(v___x_202_, 0, v___x_232_);
v___x_235_ = v___x_202_;
goto v_reusejp_234_;
}
else
{
lean_object* v_reuseFailAlloc_268_; 
v_reuseFailAlloc_268_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_268_, 0, v___x_232_);
lean_ctor_set(v_reuseFailAlloc_268_, 1, v___x_233_);
v___x_235_ = v_reuseFailAlloc_268_;
goto v_reusejp_234_;
}
v_reusejp_234_:
{
lean_object* v___x_236_; lean_object* v___x_237_; 
v___x_236_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_236_, 0, v___x_228_);
lean_ctor_set(v___x_236_, 1, v___x_235_);
v___x_237_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_225_, v___x_236_, v_snd_218_);
lean_dec_ref_known(v___x_236_, 2);
if (lean_obj_tag(v___x_237_) == 0)
{
lean_object* v_a_238_; lean_object* v___x_240_; uint8_t v_isShared_241_; uint8_t v_isSharedCheck_245_; 
lean_dec(v_fst_208_);
lean_dec_ref(v_a_131_);
v_a_238_ = lean_ctor_get(v___x_237_, 0);
v_isSharedCheck_245_ = !lean_is_exclusive(v___x_237_);
if (v_isSharedCheck_245_ == 0)
{
v___x_240_ = v___x_237_;
v_isShared_241_ = v_isSharedCheck_245_;
goto v_resetjp_239_;
}
else
{
lean_inc(v_a_238_);
lean_dec(v___x_237_);
v___x_240_ = lean_box(0);
v_isShared_241_ = v_isSharedCheck_245_;
goto v_resetjp_239_;
}
v_resetjp_239_:
{
lean_object* v___x_243_; 
if (v_isShared_241_ == 0)
{
v___x_243_ = v___x_240_;
goto v_reusejp_242_;
}
else
{
lean_object* v_reuseFailAlloc_244_; 
v_reuseFailAlloc_244_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_244_, 0, v_a_238_);
v___x_243_ = v_reuseFailAlloc_244_;
goto v_reusejp_242_;
}
v_reusejp_242_:
{
return v___x_243_;
}
}
}
else
{
lean_object* v_a_246_; lean_object* v_fst_247_; lean_object* v_snd_248_; lean_object* v___x_249_; 
v_a_246_ = lean_ctor_get(v___x_237_, 0);
lean_inc(v_a_246_);
lean_dec_ref_known(v___x_237_, 1);
v_fst_247_ = lean_ctor_get(v_a_246_, 0);
lean_inc(v_fst_247_);
v_snd_248_ = lean_ctor_get(v_a_246_, 1);
lean_inc(v_snd_248_);
lean_dec(v_a_246_);
v___x_249_ = lp_TensorEngine_TensorEngine_Rules_pick(v_fst_247_, v_a_131_, v_snd_248_);
lean_dec_ref(v_a_131_);
lean_dec(v_fst_247_);
if (lean_obj_tag(v___x_249_) == 0)
{
lean_dec(v_fst_208_);
return v___x_249_;
}
else
{
lean_object* v_a_250_; lean_object* v___x_252_; uint8_t v_isShared_253_; uint8_t v_isSharedCheck_267_; 
v_a_250_ = lean_ctor_get(v___x_249_, 0);
v_isSharedCheck_267_ = !lean_is_exclusive(v___x_249_);
if (v_isSharedCheck_267_ == 0)
{
v___x_252_ = v___x_249_;
v_isShared_253_ = v_isSharedCheck_267_;
goto v_resetjp_251_;
}
else
{
lean_inc(v_a_250_);
lean_dec(v___x_249_);
v___x_252_ = lean_box(0);
v_isShared_253_ = v_isSharedCheck_267_;
goto v_resetjp_251_;
}
v_resetjp_251_:
{
lean_object* v_fst_254_; lean_object* v_snd_255_; lean_object* v___x_257_; uint8_t v_isShared_258_; uint8_t v_isSharedCheck_266_; 
v_fst_254_ = lean_ctor_get(v_a_250_, 0);
v_snd_255_ = lean_ctor_get(v_a_250_, 1);
v_isSharedCheck_266_ = !lean_is_exclusive(v_a_250_);
if (v_isSharedCheck_266_ == 0)
{
v___x_257_ = v_a_250_;
v_isShared_258_ = v_isSharedCheck_266_;
goto v_resetjp_256_;
}
else
{
lean_inc(v_snd_255_);
lean_inc(v_fst_254_);
lean_dec(v_a_250_);
v___x_257_ = lean_box(0);
v_isShared_258_ = v_isSharedCheck_266_;
goto v_resetjp_256_;
}
v_resetjp_256_:
{
lean_object* v___x_259_; lean_object* v___x_261_; 
v___x_259_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_208_, v_fst_254_);
if (v_isShared_258_ == 0)
{
lean_ctor_set(v___x_257_, 0, v___x_259_);
v___x_261_ = v___x_257_;
goto v_reusejp_260_;
}
else
{
lean_object* v_reuseFailAlloc_265_; 
v_reuseFailAlloc_265_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_265_, 0, v___x_259_);
lean_ctor_set(v_reuseFailAlloc_265_, 1, v_snd_255_);
v___x_261_ = v_reuseFailAlloc_265_;
goto v_reusejp_260_;
}
v_reusejp_260_:
{
lean_object* v___x_263_; 
if (v_isShared_253_ == 0)
{
lean_ctor_set(v___x_252_, 0, v___x_261_);
v___x_263_ = v___x_252_;
goto v_reusejp_262_;
}
else
{
lean_object* v_reuseFailAlloc_264_; 
v_reuseFailAlloc_264_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_264_, 0, v___x_261_);
v___x_263_ = v_reuseFailAlloc_264_;
goto v_reusejp_262_;
}
v_reusejp_262_:
{
return v___x_263_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v___x_284_; 
lean_del_object(v___x_159_);
lean_del_object(v___x_155_);
lean_dec(v_keys_136_);
lean_dec_ref(v_kind_134_);
lean_dec_ref(v_a_131_);
v___x_282_ = lean_unsigned_to_nat(0u);
v___x_283_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__20));
v___x_284_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_282_, v___x_283_, v_snd_157_);
lean_dec(v_xs_130_);
return v___x_284_;
}
}
else
{
lean_object* v___x_285_; lean_object* v___x_286_; 
lean_del_object(v___x_155_);
lean_dec(v_keys_136_);
lean_dec_ref(v_kind_134_);
v___x_285_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__21));
v___x_286_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_137_, v___x_285_, v_snd_157_);
if (lean_obj_tag(v___x_286_) == 0)
{
lean_del_object(v___x_159_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
lean_dec(v_xs_130_);
return v___x_286_;
}
else
{
lean_object* v_a_287_; lean_object* v_fst_288_; lean_object* v_snd_289_; lean_object* v___x_291_; uint8_t v_isShared_292_; uint8_t v_isSharedCheck_363_; 
v_a_287_ = lean_ctor_get(v___x_286_, 0);
lean_inc(v_a_287_);
lean_dec_ref_known(v___x_286_, 1);
v_fst_288_ = lean_ctor_get(v_a_287_, 0);
v_snd_289_ = lean_ctor_get(v_a_287_, 1);
v_isSharedCheck_363_ = !lean_is_exclusive(v_a_287_);
if (v_isSharedCheck_363_ == 0)
{
v___x_291_ = v_a_287_;
v_isShared_292_ = v_isSharedCheck_363_;
goto v_resetjp_290_;
}
else
{
lean_inc(v_snd_289_);
lean_inc(v_fst_288_);
lean_dec(v_a_287_);
v___x_291_ = lean_box(0);
v_isShared_292_ = v_isSharedCheck_363_;
goto v_resetjp_290_;
}
v_resetjp_290_:
{
lean_object* v___x_293_; lean_object* v___x_294_; lean_object* v___x_296_; 
v___x_293_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
v___x_294_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__22));
lean_inc(v_fst_288_);
if (v_isShared_292_ == 0)
{
lean_ctor_set(v___x_291_, 1, v_fst_288_);
lean_ctor_set(v___x_291_, 0, v___x_294_);
v___x_296_ = v___x_291_;
goto v_reusejp_295_;
}
else
{
lean_object* v_reuseFailAlloc_362_; 
v_reuseFailAlloc_362_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_362_, 0, v___x_294_);
lean_ctor_set(v_reuseFailAlloc_362_, 1, v_fst_288_);
v___x_296_ = v_reuseFailAlloc_362_;
goto v_reusejp_295_;
}
v_reusejp_295_:
{
lean_object* v___x_297_; lean_object* v___x_299_; 
v___x_297_ = lean_box(0);
if (v_isShared_160_ == 0)
{
lean_ctor_set_tag(v___x_159_, 1);
lean_ctor_set(v___x_159_, 1, v___x_297_);
lean_ctor_set(v___x_159_, 0, v___x_296_);
v___x_299_ = v___x_159_;
goto v_reusejp_298_;
}
else
{
lean_object* v_reuseFailAlloc_361_; 
v_reuseFailAlloc_361_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_361_, 0, v___x_296_);
lean_ctor_set(v_reuseFailAlloc_361_, 1, v___x_297_);
v___x_299_ = v_reuseFailAlloc_361_;
goto v_reusejp_298_;
}
v_reusejp_298_:
{
lean_object* v___x_300_; 
v___x_300_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_293_, v___x_299_, v_snd_289_);
lean_dec_ref(v___x_299_);
if (lean_obj_tag(v___x_300_) == 0)
{
lean_object* v_a_301_; lean_object* v___x_303_; uint8_t v_isShared_304_; uint8_t v_isSharedCheck_308_; 
lean_dec(v_fst_288_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
lean_dec(v_xs_130_);
v_a_301_ = lean_ctor_get(v___x_300_, 0);
v_isSharedCheck_308_ = !lean_is_exclusive(v___x_300_);
if (v_isSharedCheck_308_ == 0)
{
v___x_303_ = v___x_300_;
v_isShared_304_ = v_isSharedCheck_308_;
goto v_resetjp_302_;
}
else
{
lean_inc(v_a_301_);
lean_dec(v___x_300_);
v___x_303_ = lean_box(0);
v_isShared_304_ = v_isSharedCheck_308_;
goto v_resetjp_302_;
}
v_resetjp_302_:
{
lean_object* v___x_306_; 
if (v_isShared_304_ == 0)
{
v___x_306_ = v___x_303_;
goto v_reusejp_305_;
}
else
{
lean_object* v_reuseFailAlloc_307_; 
v_reuseFailAlloc_307_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_307_, 0, v_a_301_);
v___x_306_ = v_reuseFailAlloc_307_;
goto v_reusejp_305_;
}
v_reusejp_305_:
{
return v___x_306_;
}
}
}
else
{
lean_object* v_a_309_; lean_object* v_fst_310_; lean_object* v_snd_311_; lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; 
v_a_309_ = lean_ctor_get(v___x_300_, 0);
lean_inc(v_a_309_);
lean_dec_ref_known(v___x_300_, 1);
v_fst_310_ = lean_ctor_get(v_a_309_, 0);
lean_inc(v_fst_310_);
v_snd_311_ = lean_ctor_get(v_a_309_, 1);
lean_inc(v_snd_311_);
lean_dec(v_a_309_);
v___x_312_ = lean_unsigned_to_nat(0u);
v___x_313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__8));
v___x_314_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_310_, v___x_312_, v___x_313_, v_snd_311_);
lean_dec(v_fst_310_);
if (lean_obj_tag(v___x_314_) == 0)
{
lean_dec(v_fst_288_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
lean_dec(v_xs_130_);
return v___x_314_;
}
else
{
lean_object* v_a_315_; lean_object* v_fst_316_; lean_object* v_snd_317_; lean_object* v___x_318_; 
v_a_315_ = lean_ctor_get(v___x_314_, 0);
lean_inc(v_a_315_);
lean_dec_ref_known(v___x_314_, 1);
v_fst_316_ = lean_ctor_get(v_a_315_, 0);
lean_inc(v_fst_316_);
v_snd_317_ = lean_ctor_get(v_a_315_, 1);
lean_inc(v_snd_317_);
lean_dec(v_a_315_);
v___x_318_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_xs_130_, v_snd_317_);
if (lean_obj_tag(v___x_318_) == 0)
{
lean_dec(v_fst_316_);
lean_dec(v_fst_288_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
return v___x_318_;
}
else
{
lean_object* v_a_319_; lean_object* v_fst_320_; lean_object* v_snd_321_; lean_object* v___x_322_; lean_object* v___x_323_; 
v_a_319_ = lean_ctor_get(v___x_318_, 0);
lean_inc(v_a_319_);
lean_dec_ref_known(v___x_318_, 1);
v_fst_320_ = lean_ctor_get(v_a_319_, 0);
lean_inc(v_fst_320_);
v_snd_321_ = lean_ctor_get(v_a_319_, 1);
lean_inc(v_snd_321_);
lean_dec(v_a_319_);
v___x_322_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__19));
lean_inc(v_outputSize_139_);
v___x_323_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_outputSize_139_, v___x_322_, v_snd_321_);
if (lean_obj_tag(v___x_323_) == 0)
{
lean_dec(v_fst_320_);
lean_dec(v_fst_316_);
lean_dec(v_fst_288_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
return v___x_323_;
}
else
{
lean_object* v_a_324_; lean_object* v_fst_325_; lean_object* v_snd_326_; lean_object* v___x_327_; 
v_a_324_ = lean_ctor_get(v___x_323_, 0);
lean_inc(v_a_324_);
lean_dec_ref_known(v___x_323_, 1);
v_fst_325_ = lean_ctor_get(v_a_324_, 0);
lean_inc(v_fst_325_);
v_snd_326_ = lean_ctor_get(v_a_324_, 1);
lean_inc(v_snd_326_);
lean_dec(v_a_324_);
lean_inc(v_fst_288_);
v___x_327_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_288_, v___x_322_, v_snd_326_);
if (lean_obj_tag(v___x_327_) == 0)
{
lean_dec(v_fst_325_);
lean_dec(v_fst_320_);
lean_dec(v_fst_316_);
lean_dec(v_fst_288_);
lean_dec(v_outputSize_139_);
lean_dec_ref(v_a_131_);
return v___x_327_;
}
else
{
lean_object* v_a_328_; lean_object* v_fst_329_; lean_object* v_snd_330_; lean_object* v___x_331_; lean_object* v___x_332_; 
v_a_328_ = lean_ctor_get(v___x_327_, 0);
lean_inc(v_a_328_);
lean_dec_ref_known(v___x_327_, 1);
v_fst_329_ = lean_ctor_get(v_a_328_, 0);
lean_inc(v_fst_329_);
v_snd_330_ = lean_ctor_get(v_a_328_, 1);
lean_inc(v_snd_330_);
lean_dec(v_a_328_);
v___x_331_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__18));
v___x_332_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_outputSize_139_, v___x_331_, v_snd_330_);
if (lean_obj_tag(v___x_332_) == 0)
{
lean_dec(v_fst_329_);
lean_dec(v_fst_325_);
lean_dec(v_fst_320_);
lean_dec(v_fst_316_);
lean_dec(v_fst_288_);
lean_dec_ref(v_a_131_);
return v___x_332_;
}
else
{
lean_object* v_a_333_; lean_object* v_fst_334_; lean_object* v_snd_335_; lean_object* v___x_337_; uint8_t v_isShared_338_; uint8_t v_isSharedCheck_360_; 
v_a_333_ = lean_ctor_get(v___x_332_, 0);
lean_inc(v_a_333_);
lean_dec_ref_known(v___x_332_, 1);
v_fst_334_ = lean_ctor_get(v_a_333_, 0);
v_snd_335_ = lean_ctor_get(v_a_333_, 1);
v_isSharedCheck_360_ = !lean_is_exclusive(v_a_333_);
if (v_isSharedCheck_360_ == 0)
{
v___x_337_ = v_a_333_;
v_isShared_338_ = v_isSharedCheck_360_;
goto v_resetjp_336_;
}
else
{
lean_inc(v_snd_335_);
lean_inc(v_fst_334_);
lean_dec(v_a_333_);
v___x_337_ = lean_box(0);
v_isShared_338_ = v_isSharedCheck_360_;
goto v_resetjp_336_;
}
v_resetjp_336_:
{
lean_object* v___x_339_; 
v___x_339_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_288_, v___x_331_, v_snd_335_);
if (lean_obj_tag(v___x_339_) == 0)
{
lean_del_object(v___x_337_);
lean_dec(v_fst_334_);
lean_dec(v_fst_329_);
lean_dec(v_fst_325_);
lean_dec(v_fst_320_);
lean_dec(v_fst_316_);
lean_dec_ref(v_a_131_);
return v___x_339_;
}
else
{
lean_object* v_a_340_; lean_object* v_fst_341_; lean_object* v_snd_342_; lean_object* v___x_344_; uint8_t v_isShared_345_; uint8_t v_isSharedCheck_359_; 
v_a_340_ = lean_ctor_get(v___x_339_, 0);
lean_inc(v_a_340_);
lean_dec_ref_known(v___x_339_, 1);
v_fst_341_ = lean_ctor_get(v_a_340_, 0);
v_snd_342_ = lean_ctor_get(v_a_340_, 1);
v_isSharedCheck_359_ = !lean_is_exclusive(v_a_340_);
if (v_isSharedCheck_359_ == 0)
{
v___x_344_ = v_a_340_;
v_isShared_345_ = v_isSharedCheck_359_;
goto v_resetjp_343_;
}
else
{
lean_inc(v_snd_342_);
lean_inc(v_fst_341_);
lean_dec(v_a_340_);
v___x_344_ = lean_box(0);
v_isShared_345_ = v_isSharedCheck_359_;
goto v_resetjp_343_;
}
v_resetjp_343_:
{
lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_353_; 
lean_inc(v_fst_320_);
v___x_346_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_320_, v_fst_325_);
v___x_347_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_346_, v_fst_329_);
v___x_348_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_320_, v_fst_334_);
v___x_349_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_348_, v_fst_341_);
lean_inc(v_fst_316_);
v___x_350_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_347_, v_fst_316_);
v___x_351_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_349_, v_fst_316_);
if (v_isShared_345_ == 0)
{
lean_ctor_set_tag(v___x_344_, 1);
lean_ctor_set(v___x_344_, 1, v___x_297_);
lean_ctor_set(v___x_344_, 0, v___x_351_);
v___x_353_ = v___x_344_;
goto v_reusejp_352_;
}
else
{
lean_object* v_reuseFailAlloc_358_; 
v_reuseFailAlloc_358_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_358_, 0, v___x_351_);
lean_ctor_set(v_reuseFailAlloc_358_, 1, v___x_297_);
v___x_353_ = v_reuseFailAlloc_358_;
goto v_reusejp_352_;
}
v_reusejp_352_:
{
lean_object* v___x_355_; 
if (v_isShared_338_ == 0)
{
lean_ctor_set_tag(v___x_337_, 1);
lean_ctor_set(v___x_337_, 1, v___x_353_);
lean_ctor_set(v___x_337_, 0, v___x_350_);
v___x_355_ = v___x_337_;
goto v_reusejp_354_;
}
else
{
lean_object* v_reuseFailAlloc_357_; 
v_reuseFailAlloc_357_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_357_, 0, v___x_350_);
lean_ctor_set(v_reuseFailAlloc_357_, 1, v___x_353_);
v___x_355_ = v_reuseFailAlloc_357_;
goto v_reusejp_354_;
}
v_reusejp_354_:
{
lean_object* v___x_356_; 
v___x_356_ = lp_TensorEngine_TensorEngine_Rules_pick(v___x_355_, v_a_131_, v_snd_342_);
lean_dec_ref(v_a_131_);
lean_dec_ref(v___x_355_);
return v___x_356_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
lean_del_object(v___x_155_);
lean_dec(v_outputSize_139_);
lean_dec(v_depth_137_);
lean_dec(v_keys_136_);
lean_dec_ref(v_kind_134_);
lean_dec_ref(v_a_131_);
v___x_364_ = lean_unsigned_to_nat(0u);
v___x_365_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__20));
v___x_366_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_364_, v___x_365_, v_snd_157_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_366_) == 0)
{
lean_del_object(v___x_159_);
lean_dec(v_block_138_);
return v___x_366_;
}
else
{
lean_object* v_a_367_; lean_object* v_fst_368_; lean_object* v_snd_369_; lean_object* v___x_371_; uint8_t v_isShared_372_; uint8_t v_isSharedCheck_410_; 
v_a_367_ = lean_ctor_get(v___x_366_, 0);
lean_inc(v_a_367_);
lean_dec_ref_known(v___x_366_, 1);
v_fst_368_ = lean_ctor_get(v_a_367_, 0);
v_snd_369_ = lean_ctor_get(v_a_367_, 1);
v_isSharedCheck_410_ = !lean_is_exclusive(v_a_367_);
if (v_isSharedCheck_410_ == 0)
{
v___x_371_ = v_a_367_;
v_isShared_372_ = v_isSharedCheck_410_;
goto v_resetjp_370_;
}
else
{
lean_inc(v_snd_369_);
lean_inc(v_fst_368_);
lean_dec(v_a_367_);
v___x_371_ = lean_box(0);
v_isShared_372_ = v_isSharedCheck_410_;
goto v_resetjp_370_;
}
v_resetjp_370_:
{
lean_object* v___x_373_; lean_object* v___x_374_; 
v___x_373_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__23));
v___x_374_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_block_138_, v___x_373_, v_snd_369_);
if (lean_obj_tag(v___x_374_) == 0)
{
lean_del_object(v___x_371_);
lean_dec(v_fst_368_);
lean_del_object(v___x_159_);
return v___x_374_;
}
else
{
lean_object* v_a_375_; lean_object* v_fst_376_; lean_object* v_snd_377_; lean_object* v___x_379_; uint8_t v_isShared_380_; uint8_t v_isSharedCheck_409_; 
v_a_375_ = lean_ctor_get(v___x_374_, 0);
lean_inc(v_a_375_);
lean_dec_ref_known(v___x_374_, 1);
v_fst_376_ = lean_ctor_get(v_a_375_, 0);
v_snd_377_ = lean_ctor_get(v_a_375_, 1);
v_isSharedCheck_409_ = !lean_is_exclusive(v_a_375_);
if (v_isSharedCheck_409_ == 0)
{
v___x_379_ = v_a_375_;
v_isShared_380_ = v_isSharedCheck_409_;
goto v_resetjp_378_;
}
else
{
lean_inc(v_snd_377_);
lean_inc(v_fst_376_);
lean_dec(v_a_375_);
v___x_379_ = lean_box(0);
v_isShared_380_ = v_isSharedCheck_409_;
goto v_resetjp_378_;
}
v_resetjp_378_:
{
lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_384_; 
v___x_381_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
v___x_382_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__24));
if (v_isShared_380_ == 0)
{
lean_ctor_set(v___x_379_, 1, v_fst_368_);
lean_ctor_set(v___x_379_, 0, v___x_382_);
v___x_384_ = v___x_379_;
goto v_reusejp_383_;
}
else
{
lean_object* v_reuseFailAlloc_408_; 
v_reuseFailAlloc_408_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_408_, 0, v___x_382_);
lean_ctor_set(v_reuseFailAlloc_408_, 1, v_fst_368_);
v___x_384_ = v_reuseFailAlloc_408_;
goto v_reusejp_383_;
}
v_reusejp_383_:
{
lean_object* v___x_385_; lean_object* v___x_387_; 
v___x_385_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__12));
if (v_isShared_372_ == 0)
{
lean_ctor_set(v___x_371_, 1, v_fst_376_);
lean_ctor_set(v___x_371_, 0, v___x_385_);
v___x_387_ = v___x_371_;
goto v_reusejp_386_;
}
else
{
lean_object* v_reuseFailAlloc_407_; 
v_reuseFailAlloc_407_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_407_, 0, v___x_385_);
lean_ctor_set(v_reuseFailAlloc_407_, 1, v_fst_376_);
v___x_387_ = v_reuseFailAlloc_407_;
goto v_reusejp_386_;
}
v_reusejp_386_:
{
lean_object* v___x_388_; lean_object* v___x_390_; 
v___x_388_ = lean_box(0);
if (v_isShared_160_ == 0)
{
lean_ctor_set_tag(v___x_159_, 1);
lean_ctor_set(v___x_159_, 1, v___x_388_);
lean_ctor_set(v___x_159_, 0, v___x_387_);
v___x_390_ = v___x_159_;
goto v_reusejp_389_;
}
else
{
lean_object* v_reuseFailAlloc_406_; 
v_reuseFailAlloc_406_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_406_, 0, v___x_387_);
lean_ctor_set(v_reuseFailAlloc_406_, 1, v___x_388_);
v___x_390_ = v_reuseFailAlloc_406_;
goto v_reusejp_389_;
}
v_reusejp_389_:
{
lean_object* v___x_391_; lean_object* v___x_392_; 
v___x_391_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_391_, 0, v___x_384_);
lean_ctor_set(v___x_391_, 1, v___x_390_);
v___x_392_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_381_, v___x_391_, v_snd_377_);
lean_dec_ref_known(v___x_391_, 2);
if (lean_obj_tag(v___x_392_) == 0)
{
lean_object* v_a_393_; lean_object* v___x_395_; uint8_t v_isShared_396_; uint8_t v_isSharedCheck_400_; 
v_a_393_ = lean_ctor_get(v___x_392_, 0);
v_isSharedCheck_400_ = !lean_is_exclusive(v___x_392_);
if (v_isSharedCheck_400_ == 0)
{
v___x_395_ = v___x_392_;
v_isShared_396_ = v_isSharedCheck_400_;
goto v_resetjp_394_;
}
else
{
lean_inc(v_a_393_);
lean_dec(v___x_392_);
v___x_395_ = lean_box(0);
v_isShared_396_ = v_isSharedCheck_400_;
goto v_resetjp_394_;
}
v_resetjp_394_:
{
lean_object* v___x_398_; 
if (v_isShared_396_ == 0)
{
v___x_398_ = v___x_395_;
goto v_reusejp_397_;
}
else
{
lean_object* v_reuseFailAlloc_399_; 
v_reuseFailAlloc_399_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_399_, 0, v_a_393_);
v___x_398_ = v_reuseFailAlloc_399_;
goto v_reusejp_397_;
}
v_reusejp_397_:
{
return v___x_398_;
}
}
}
else
{
lean_object* v_a_401_; lean_object* v_fst_402_; lean_object* v_snd_403_; lean_object* v___x_404_; lean_object* v___x_405_; 
v_a_401_ = lean_ctor_get(v___x_392_, 0);
lean_inc(v_a_401_);
lean_dec_ref_known(v___x_392_, 1);
v_fst_402_ = lean_ctor_get(v_a_401_, 0);
lean_inc(v_fst_402_);
v_snd_403_ = lean_ctor_get(v_a_401_, 1);
lean_inc(v_snd_403_);
lean_dec(v_a_401_);
v___x_404_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_paramActivation___closed__25));
v___x_405_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_402_, v___x_364_, v___x_404_, v_snd_403_);
lean_dec(v_fst_402_);
return v___x_405_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Delta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Forward(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Model(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Forward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
