// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Graph
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Forward public import TensorEngine.Rules.Model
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
lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagate(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_propagate_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_propagate_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_pretrainedShape_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_pretrainedShape_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0___boxed(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardNode(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0(lean_object* v_env_1_, lean_object* v_x_2_, lean_object* v_x_3_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0___boxed(lean_object* v_env_19_, lean_object* v_x_20_, lean_object* v_x_21_){
_start:
{
lean_object* v_res_22_; 
v_res_22_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0(v_env_19_, v_x_20_, v_x_21_);
lean_dec(v_env_19_);
return v_res_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagate(lean_object* v_env_23_, lean_object* v_x_24_){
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
v___x_34_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_propagate_spec__0(v_env_23_, v_inputs_31_, v___x_33_);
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_propagate_match__1_splitter___redArg(lean_object* v_x_45_, lean_object* v_h__1_46_, lean_object* v_h__2_47_){
_start:
{
if (lean_obj_tag(v_x_45_) == 0)
{
lean_object* v___x_48_; lean_object* v___x_49_; 
lean_dec(v_h__2_47_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_apply_1(v_h__1_46_, v___x_48_);
return v___x_49_;
}
else
{
lean_object* v_head_50_; lean_object* v_tail_51_; lean_object* v___x_52_; 
lean_dec(v_h__1_46_);
v_head_50_ = lean_ctor_get(v_x_45_, 0);
lean_inc(v_head_50_);
v_tail_51_ = lean_ctor_get(v_x_45_, 1);
lean_inc(v_tail_51_);
lean_dec_ref_known(v_x_45_, 2);
v___x_52_ = lean_apply_2(v_h__2_47_, v_head_50_, v_tail_51_);
return v___x_52_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_propagate_match__1_splitter(lean_object* v_motive_53_, lean_object* v_x_54_, lean_object* v_h__1_55_, lean_object* v_h__2_56_){
_start:
{
if (lean_obj_tag(v_x_54_) == 0)
{
lean_object* v___x_57_; lean_object* v___x_58_; 
lean_dec(v_h__2_56_);
v___x_57_ = lean_box(0);
v___x_58_ = lean_apply_1(v_h__1_55_, v___x_57_);
return v___x_58_;
}
else
{
lean_object* v_head_59_; lean_object* v_tail_60_; lean_object* v___x_61_; 
lean_dec(v_h__1_55_);
v_head_59_ = lean_ctor_get(v_x_54_, 0);
lean_inc(v_head_59_);
v_tail_60_ = lean_ctor_get(v_x_54_, 1);
lean_inc(v_tail_60_);
lean_dec_ref_known(v_x_54_, 2);
v___x_61_ = lean_apply_2(v_h__2_56_, v_head_59_, v_tail_60_);
return v___x_61_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_pretrainedShape_match__1_splitter___redArg(lean_object* v_x_62_, lean_object* v_h__1_63_, lean_object* v_h__2_64_){
_start:
{
if (lean_obj_tag(v_x_62_) == 1)
{
lean_object* v_val_65_; lean_object* v_sigma_66_; 
v_val_65_ = lean_ctor_get(v_x_62_, 0);
v_sigma_66_ = lean_ctor_get(v_val_65_, 0);
if (lean_obj_tag(v_sigma_66_) == 1)
{
lean_object* v_mu_67_; 
v_mu_67_ = lean_ctor_get(v_val_65_, 1);
if (lean_obj_tag(v_mu_67_) == 0)
{
lean_object* v_grown_68_; 
v_grown_68_ = lean_ctor_get(v_val_65_, 2);
if (lean_obj_tag(v_grown_68_) == 1)
{
lean_object* v_val_69_; lean_object* v_val_70_; lean_object* v___x_71_; 
lean_inc_ref(v_grown_68_);
lean_inc_ref(v_sigma_66_);
lean_dec_ref_known(v_x_62_, 1);
lean_dec(v_h__2_64_);
v_val_69_ = lean_ctor_get(v_sigma_66_, 0);
lean_inc(v_val_69_);
lean_dec_ref_known(v_sigma_66_, 1);
v_val_70_ = lean_ctor_get(v_grown_68_, 0);
lean_inc(v_val_70_);
lean_dec_ref_known(v_grown_68_, 1);
v___x_71_ = lean_apply_2(v_h__1_63_, v_val_69_, v_val_70_);
return v___x_71_;
}
else
{
lean_object* v___x_72_; 
lean_dec(v_h__1_63_);
v___x_72_ = lean_apply_2(v_h__2_64_, v_x_62_, lean_box(0));
return v___x_72_;
}
}
else
{
lean_object* v___x_73_; 
lean_dec(v_h__1_63_);
v___x_73_ = lean_apply_2(v_h__2_64_, v_x_62_, lean_box(0));
return v___x_73_;
}
}
else
{
lean_object* v___x_74_; 
lean_dec(v_h__1_63_);
v___x_74_ = lean_apply_2(v_h__2_64_, v_x_62_, lean_box(0));
return v___x_74_;
}
}
else
{
lean_object* v___x_75_; 
lean_dec(v_h__1_63_);
v___x_75_ = lean_apply_2(v_h__2_64_, v_x_62_, lean_box(0));
return v___x_75_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_pretrainedShape_match__1_splitter(lean_object* v_motive_76_, lean_object* v_x_77_, lean_object* v_h__1_78_, lean_object* v_h__2_79_){
_start:
{
if (lean_obj_tag(v_x_77_) == 1)
{
lean_object* v_val_80_; lean_object* v_sigma_81_; 
v_val_80_ = lean_ctor_get(v_x_77_, 0);
v_sigma_81_ = lean_ctor_get(v_val_80_, 0);
if (lean_obj_tag(v_sigma_81_) == 1)
{
lean_object* v_mu_82_; 
v_mu_82_ = lean_ctor_get(v_val_80_, 1);
if (lean_obj_tag(v_mu_82_) == 0)
{
lean_object* v_grown_83_; 
v_grown_83_ = lean_ctor_get(v_val_80_, 2);
if (lean_obj_tag(v_grown_83_) == 1)
{
lean_object* v_val_84_; lean_object* v_val_85_; lean_object* v___x_86_; 
lean_inc_ref(v_grown_83_);
lean_inc_ref(v_sigma_81_);
lean_dec_ref_known(v_x_77_, 1);
lean_dec(v_h__2_79_);
v_val_84_ = lean_ctor_get(v_sigma_81_, 0);
lean_inc(v_val_84_);
lean_dec_ref_known(v_sigma_81_, 1);
v_val_85_ = lean_ctor_get(v_grown_83_, 0);
lean_inc(v_val_85_);
lean_dec_ref_known(v_grown_83_, 1);
v___x_86_ = lean_apply_2(v_h__1_78_, v_val_84_, v_val_85_);
return v___x_86_;
}
else
{
lean_object* v___x_87_; 
lean_dec(v_h__1_78_);
v___x_87_ = lean_apply_2(v_h__2_79_, v_x_77_, lean_box(0));
return v___x_87_;
}
}
else
{
lean_object* v___x_88_; 
lean_dec(v_h__1_78_);
v___x_88_ = lean_apply_2(v_h__2_79_, v_x_77_, lean_box(0));
return v___x_88_;
}
}
else
{
lean_object* v___x_89_; 
lean_dec(v_h__1_78_);
v___x_89_ = lean_apply_2(v_h__2_79_, v_x_77_, lean_box(0));
return v___x_89_;
}
}
else
{
lean_object* v___x_90_; 
lean_dec(v_h__1_78_);
v___x_90_ = lean_apply_2(v_h__2_79_, v_x_77_, lean_box(0));
return v___x_90_;
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(lean_object* v_x_91_){
_start:
{
if (lean_obj_tag(v_x_91_) == 0)
{
uint8_t v___x_92_; 
v___x_92_ = 1;
return v___x_92_;
}
else
{
lean_object* v_head_93_; lean_object* v_tail_94_; lean_object* v_fst_95_; lean_object* v_snd_96_; uint8_t v___x_97_; 
v_head_93_ = lean_ctor_get(v_x_91_, 0);
lean_inc(v_head_93_);
v_tail_94_ = lean_ctor_get(v_x_91_, 1);
lean_inc(v_tail_94_);
lean_dec_ref_known(v_x_91_, 2);
v_fst_95_ = lean_ctor_get(v_head_93_, 0);
lean_inc(v_fst_95_);
v_snd_96_ = lean_ctor_get(v_head_93_, 1);
lean_inc(v_snd_96_);
lean_dec(v_head_93_);
v___x_97_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_fst_95_, v_snd_96_);
if (v___x_97_ == 0)
{
lean_dec(v_tail_94_);
return v___x_97_;
}
else
{
v_x_91_ = v_tail_94_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0___boxed(lean_object* v_x_99_){
_start:
{
uint8_t v_res_100_; lean_object* v_r_101_; 
v_res_100_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(v_x_99_);
v_r_101_ = lean_box(v_res_100_);
return v_r_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0(lean_object* v_op_104_, lean_object* v_p_105_, lean_object* v_ctx_106_, lean_object* v_es_107_){
_start:
{
lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0___closed__0));
v___x_109_ = lp_TensorEngine_TensorEngine_Rules_forward(v_op_104_, v_es_107_, v_p_105_, v_ctx_106_, v___x_108_);
if (lean_obj_tag(v___x_109_) == 0)
{
lean_object* v___x_110_; 
lean_dec_ref_known(v___x_109_, 1);
v___x_110_ = lean_box(0);
return v___x_110_;
}
else
{
lean_object* v_a_111_; lean_object* v_snd_112_; lean_object* v_fst_113_; lean_object* v_requires_114_; uint8_t v___x_115_; 
v_a_111_ = lean_ctor_get(v___x_109_, 0);
lean_inc(v_a_111_);
lean_dec_ref_known(v___x_109_, 1);
v_snd_112_ = lean_ctor_get(v_a_111_, 1);
lean_inc(v_snd_112_);
v_fst_113_ = lean_ctor_get(v_a_111_, 0);
lean_inc(v_fst_113_);
lean_dec(v_a_111_);
v_requires_114_ = lean_ctor_get(v_snd_112_, 0);
lean_inc(v_requires_114_);
lean_dec(v_snd_112_);
v___x_115_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(v_requires_114_);
if (v___x_115_ == 0)
{
lean_object* v___x_116_; 
lean_dec(v_fst_113_);
v___x_116_ = lean_box(0);
return v___x_116_;
}
else
{
lean_object* v___x_117_; 
v___x_117_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_113_);
return v___x_117_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardNode(lean_object* v_op_118_, lean_object* v_inputs_119_, lean_object* v_p_120_, lean_object* v_ctx_121_){
_start:
{
lean_object* v___f_122_; lean_object* v___x_123_; 
v___f_122_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_forwardNode___lam__0), 4, 3);
lean_closure_set(v___f_122_, 0, v_op_118_);
lean_closure_set(v___f_122_, 1, v_p_120_);
lean_closure_set(v___f_122_, 2, v_ctx_121_);
v___x_123_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_123_, 0, v_inputs_119_);
lean_ctor_set(v___x_123_, 1, v___f_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object* v_x_124_, lean_object* v_h__1_125_, lean_object* v_h__2_126_){
_start:
{
if (lean_obj_tag(v_x_124_) == 0)
{
lean_object* v_a_127_; lean_object* v___x_128_; 
lean_dec(v_h__1_125_);
v_a_127_ = lean_ctor_get(v_x_124_, 0);
lean_inc(v_a_127_);
lean_dec_ref_known(v_x_124_, 1);
v___x_128_ = lean_apply_1(v_h__2_126_, v_a_127_);
return v___x_128_;
}
else
{
lean_object* v_a_129_; lean_object* v_fst_130_; lean_object* v_snd_131_; lean_object* v___x_132_; 
lean_dec(v_h__2_126_);
v_a_129_ = lean_ctor_get(v_x_124_, 0);
lean_inc(v_a_129_);
lean_dec_ref_known(v_x_124_, 1);
v_fst_130_ = lean_ctor_get(v_a_129_, 0);
lean_inc(v_fst_130_);
v_snd_131_ = lean_ctor_get(v_a_129_, 1);
lean_inc(v_snd_131_);
lean_dec(v_a_129_);
v___x_132_ = lean_apply_2(v_h__1_125_, v_fst_130_, v_snd_131_);
return v___x_132_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Graph_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object* v_motive_133_, lean_object* v_x_134_, lean_object* v_h__1_135_, lean_object* v_h__2_136_){
_start:
{
if (lean_obj_tag(v_x_134_) == 0)
{
lean_object* v_a_137_; lean_object* v___x_138_; 
lean_dec(v_h__1_135_);
v_a_137_ = lean_ctor_get(v_x_134_, 0);
lean_inc(v_a_137_);
lean_dec_ref_known(v_x_134_, 1);
v___x_138_ = lean_apply_1(v_h__2_136_, v_a_137_);
return v___x_138_;
}
else
{
lean_object* v_a_139_; lean_object* v_fst_140_; lean_object* v_snd_141_; lean_object* v___x_142_; 
lean_dec(v_h__2_136_);
v_a_139_ = lean_ctor_get(v_x_134_, 0);
lean_inc(v_a_139_);
lean_dec_ref_known(v_x_134_, 1);
v_fst_140_ = lean_ctor_get(v_a_139_, 0);
lean_inc(v_fst_140_);
v_snd_141_ = lean_ctor_get(v_a_139_, 1);
lean_inc(v_snd_141_);
lean_dec(v_a_139_);
v___x_142_ = lean_apply_2(v_h__1_135_, v_fst_140_, v_snd_141_);
return v___x_142_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Model(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Graph(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Model(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
