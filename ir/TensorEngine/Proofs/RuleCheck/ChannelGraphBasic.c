// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ChannelGraphBasic
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.DeltaBasic public import TensorEngine.Proofs.RuleCheck.ForwardBasic public import TensorEngine.Rules.Values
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
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagateV___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagateV(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic_0__TensorEngine_Rules_propagateV_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic_0__TensorEngine_Rules_propagateV_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg(lean_object* v_env_1_, lean_object* v_x_2_, lean_object* v_x_3_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = l_List_reverse___redArg(v_x_3_);
v___x_5_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_5_, 0, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_18_; 
v_head_6_ = lean_ctor_get(v_x_2_, 0);
v_tail_7_ = lean_ctor_get(v_x_2_, 1);
v_isSharedCheck_18_ = !lean_is_exclusive(v_x_2_);
if (v_isSharedCheck_18_ == 0)
{
v___x_9_ = v_x_2_;
v_isShared_10_ = v_isSharedCheck_18_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_tail_7_);
lean_inc(v_head_6_);
lean_dec(v_x_2_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_18_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___x_11_; 
v___x_11_ = l_List_get_x3fInternal___redArg(v_env_1_, v_head_6_);
if (lean_obj_tag(v___x_11_) == 0)
{
lean_object* v___x_12_; 
lean_del_object(v___x_9_);
lean_dec(v_tail_7_);
lean_dec(v_x_3_);
v___x_12_ = lean_box(0);
return v___x_12_;
}
else
{
lean_object* v_val_13_; lean_object* v___x_15_; 
v_val_13_ = lean_ctor_get(v___x_11_, 0);
lean_inc(v_val_13_);
lean_dec_ref_known(v___x_11_, 1);
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 1, v_x_3_);
lean_ctor_set(v___x_9_, 0, v_val_13_);
v___x_15_ = v___x_9_;
goto v_reusejp_14_;
}
else
{
lean_object* v_reuseFailAlloc_17_; 
v_reuseFailAlloc_17_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_17_, 0, v_val_13_);
lean_ctor_set(v_reuseFailAlloc_17_, 1, v_x_3_);
v___x_15_ = v_reuseFailAlloc_17_;
goto v_reusejp_14_;
}
v_reusejp_14_:
{
v_x_2_ = v_tail_7_;
v_x_3_ = v___x_15_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg___boxed(lean_object* v_env_19_, lean_object* v_x_20_, lean_object* v_x_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg(v_env_19_, v_x_20_, v_x_21_);
lean_dec(v_env_19_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagateV___redArg(lean_object* v_env_23_, lean_object* v_x_24_){
_start:
{
if (lean_obj_tag(v_x_24_) == 0)
{
lean_object* v___x_25_; 
v___x_25_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_25_, 0, v_env_23_);
return v___x_25_;
}
else
{
lean_object* v_head_26_; lean_object* v_tail_27_; lean_object* v___x_29_; uint8_t v_isShared_30_; uint8_t v_isSharedCheck_44_; 
v_head_26_ = lean_ctor_get(v_x_24_, 0);
v_tail_27_ = lean_ctor_get(v_x_24_, 1);
v_isSharedCheck_44_ = !lean_is_exclusive(v_x_24_);
if (v_isSharedCheck_44_ == 0)
{
v___x_29_ = v_x_24_;
v_isShared_30_ = v_isSharedCheck_44_;
goto v_resetjp_28_;
}
else
{
lean_inc(v_tail_27_);
lean_inc(v_head_26_);
lean_dec(v_x_24_);
v___x_29_ = lean_box(0);
v_isShared_30_ = v_isSharedCheck_44_;
goto v_resetjp_28_;
}
v_resetjp_28_:
{
lean_object* v_inputs_31_; lean_object* v_rule_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v_inputs_31_ = lean_ctor_get(v_head_26_, 0);
lean_inc(v_inputs_31_);
v_rule_32_ = lean_ctor_get(v_head_26_, 1);
lean_inc_ref(v_rule_32_);
lean_dec(v_head_26_);
v___x_33_ = lean_box(0);
v___x_34_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg(v_env_23_, v_inputs_31_, v___x_33_);
if (lean_obj_tag(v___x_34_) == 0)
{
lean_dec_ref(v_rule_32_);
lean_del_object(v___x_29_);
lean_dec(v_tail_27_);
lean_dec(v_env_23_);
return v___x_34_;
}
else
{
lean_object* v_val_35_; lean_object* v___x_36_; 
v_val_35_ = lean_ctor_get(v___x_34_, 0);
lean_inc(v_val_35_);
lean_dec_ref_known(v___x_34_, 1);
v___x_36_ = lean_apply_1(v_rule_32_, v_val_35_);
if (lean_obj_tag(v___x_36_) == 0)
{
lean_object* v___x_37_; 
lean_del_object(v___x_29_);
lean_dec(v_tail_27_);
lean_dec(v_env_23_);
v___x_37_ = lean_box(0);
return v___x_37_;
}
else
{
lean_object* v_val_38_; lean_object* v___x_40_; 
v_val_38_ = lean_ctor_get(v___x_36_, 0);
lean_inc(v_val_38_);
lean_dec_ref_known(v___x_36_, 1);
if (v_isShared_30_ == 0)
{
lean_ctor_set(v___x_29_, 1, v___x_33_);
lean_ctor_set(v___x_29_, 0, v_val_38_);
v___x_40_ = v___x_29_;
goto v_reusejp_39_;
}
else
{
lean_object* v_reuseFailAlloc_43_; 
v_reuseFailAlloc_43_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_43_, 0, v_val_38_);
lean_ctor_set(v_reuseFailAlloc_43_, 1, v___x_33_);
v___x_40_ = v_reuseFailAlloc_43_;
goto v_reusejp_39_;
}
v_reusejp_39_:
{
lean_object* v___x_41_; 
v___x_41_ = l_List_appendTR___redArg(v_env_23_, v___x_40_);
v_env_23_ = v___x_41_;
v_x_24_ = v_tail_27_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagateV(lean_object* v_V_45_, lean_object* v_env_46_, lean_object* v_x_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_TensorEngine_TensorEngine_Rules_propagateV___redArg(v_env_46_, v_x_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0(lean_object* v_V_49_, lean_object* v_env_50_, lean_object* v_x_51_, lean_object* v_x_52_){
_start:
{
lean_object* v___x_53_; 
v___x_53_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___redArg(v_env_50_, v_x_51_, v_x_52_);
return v___x_53_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0___boxed(lean_object* v_V_54_, lean_object* v_env_55_, lean_object* v_x_56_, lean_object* v_x_57_){
_start:
{
lean_object* v_res_58_; 
v_res_58_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagateV_spec__0(v_V_54_, v_env_55_, v_x_56_, v_x_57_);
lean_dec(v_env_55_);
return v_res_58_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic_0__TensorEngine_Rules_propagateV_match__1_splitter___redArg(lean_object* v_x_59_, lean_object* v_h__1_60_, lean_object* v_h__2_61_){
_start:
{
if (lean_obj_tag(v_x_59_) == 0)
{
lean_object* v___x_62_; lean_object* v___x_63_; 
lean_dec(v_h__2_61_);
v___x_62_ = lean_box(0);
v___x_63_ = lean_apply_1(v_h__1_60_, v___x_62_);
return v___x_63_;
}
else
{
lean_object* v_head_64_; lean_object* v_tail_65_; lean_object* v___x_66_; 
lean_dec(v_h__1_60_);
v_head_64_ = lean_ctor_get(v_x_59_, 0);
lean_inc(v_head_64_);
v_tail_65_ = lean_ctor_get(v_x_59_, 1);
lean_inc(v_tail_65_);
lean_dec_ref_known(v_x_59_, 2);
v___x_66_ = lean_apply_2(v_h__2_61_, v_head_64_, v_tail_65_);
return v___x_66_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic_0__TensorEngine_Rules_propagateV_match__1_splitter(lean_object* v_V_67_, lean_object* v_motive_68_, lean_object* v_x_69_, lean_object* v_h__1_70_, lean_object* v_h__2_71_){
_start:
{
if (lean_obj_tag(v_x_69_) == 0)
{
lean_object* v___x_72_; lean_object* v___x_73_; 
lean_dec(v_h__2_71_);
v___x_72_ = lean_box(0);
v___x_73_ = lean_apply_1(v_h__1_70_, v___x_72_);
return v___x_73_;
}
else
{
lean_object* v_head_74_; lean_object* v_tail_75_; lean_object* v___x_76_; 
lean_dec(v_h__1_70_);
v_head_74_ = lean_ctor_get(v_x_69_, 0);
lean_inc(v_head_74_);
v_tail_75_ = lean_ctor_get(v_x_69_, 1);
lean_inc(v_tail_75_);
lean_dec_ref_known(v_x_69_, 2);
v___x_76_ = lean_apply_2(v_h__2_71_, v_head_74_, v_tail_75_);
return v___x_76_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_DeltaBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Values(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_DeltaBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ForwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Values(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
