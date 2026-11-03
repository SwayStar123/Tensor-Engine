// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.ChannelGraph
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BridgeGraph public import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic public import TensorEngine.Proofs.RuleCheck.PerOp5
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
lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__0(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_changeNode(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_changeNode_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_changeNode_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__1(lean_object* v_a_1_, lean_object* v_a_2_){
_start:
{
if (lean_obj_tag(v_a_1_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = l_List_reverse___redArg(v_a_2_);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_snd_5_; lean_object* v_tail_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_15_; 
v_head_4_ = lean_ctor_get(v_a_1_, 0);
v_snd_5_ = lean_ctor_get(v_head_4_, 1);
lean_inc(v_snd_5_);
v_tail_6_ = lean_ctor_get(v_a_1_, 1);
v_isSharedCheck_15_ = !lean_is_exclusive(v_a_1_);
if (v_isSharedCheck_15_ == 0)
{
lean_object* v_unused_16_; 
v_unused_16_ = lean_ctor_get(v_a_1_, 0);
lean_dec(v_unused_16_);
v___x_8_ = v_a_1_;
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_tail_6_);
lean_dec(v_a_1_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_15_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v_fst_10_; lean_object* v___x_12_; 
v_fst_10_ = lean_ctor_get(v_snd_5_, 0);
lean_inc(v_fst_10_);
lean_dec(v_snd_5_);
if (v_isShared_9_ == 0)
{
lean_ctor_set(v___x_8_, 1, v_a_2_);
lean_ctor_set(v___x_8_, 0, v_fst_10_);
v___x_12_ = v___x_8_;
goto v_reusejp_11_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_fst_10_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_a_2_);
v___x_12_ = v_reuseFailAlloc_14_;
goto v_reusejp_11_;
}
v_reusejp_11_:
{
v_a_1_ = v_tail_6_;
v_a_2_ = v___x_12_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__2(lean_object* v_a_17_, lean_object* v_a_18_){
_start:
{
if (lean_obj_tag(v_a_17_) == 0)
{
lean_object* v___x_19_; 
v___x_19_ = l_List_reverse___redArg(v_a_18_);
return v___x_19_;
}
else
{
lean_object* v_head_20_; lean_object* v_snd_21_; lean_object* v_snd_22_; lean_object* v_tail_23_; lean_object* v___x_25_; uint8_t v_isShared_26_; uint8_t v_isSharedCheck_32_; 
v_head_20_ = lean_ctor_get(v_a_17_, 0);
v_snd_21_ = lean_ctor_get(v_head_20_, 1);
v_snd_22_ = lean_ctor_get(v_snd_21_, 1);
lean_inc(v_snd_22_);
v_tail_23_ = lean_ctor_get(v_a_17_, 1);
v_isSharedCheck_32_ = !lean_is_exclusive(v_a_17_);
if (v_isSharedCheck_32_ == 0)
{
lean_object* v_unused_33_; 
v_unused_33_ = lean_ctor_get(v_a_17_, 0);
lean_dec(v_unused_33_);
v___x_25_ = v_a_17_;
v_isShared_26_ = v_isSharedCheck_32_;
goto v_resetjp_24_;
}
else
{
lean_inc(v_tail_23_);
lean_dec(v_a_17_);
v___x_25_ = lean_box(0);
v_isShared_26_ = v_isSharedCheck_32_;
goto v_resetjp_24_;
}
v_resetjp_24_:
{
lean_object* v_fst_27_; lean_object* v___x_29_; 
v_fst_27_ = lean_ctor_get(v_snd_22_, 0);
lean_inc(v_fst_27_);
lean_dec(v_snd_22_);
if (v_isShared_26_ == 0)
{
lean_ctor_set(v___x_25_, 1, v_a_18_);
lean_ctor_set(v___x_25_, 0, v_fst_27_);
v___x_29_ = v___x_25_;
goto v_reusejp_28_;
}
else
{
lean_object* v_reuseFailAlloc_31_; 
v_reuseFailAlloc_31_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_31_, 0, v_fst_27_);
lean_ctor_set(v_reuseFailAlloc_31_, 1, v_a_18_);
v___x_29_ = v_reuseFailAlloc_31_;
goto v_reusejp_28_;
}
v_reusejp_28_:
{
v_a_17_ = v_tail_23_;
v_a_18_ = v___x_29_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__3(lean_object* v_a_34_, lean_object* v_a_35_){
_start:
{
if (lean_obj_tag(v_a_34_) == 0)
{
lean_object* v___x_36_; 
v___x_36_ = l_List_reverse___redArg(v_a_35_);
return v___x_36_;
}
else
{
lean_object* v_head_37_; lean_object* v_snd_38_; lean_object* v_snd_39_; lean_object* v_tail_40_; lean_object* v___x_42_; uint8_t v_isShared_43_; uint8_t v_isSharedCheck_49_; 
v_head_37_ = lean_ctor_get(v_a_34_, 0);
v_snd_38_ = lean_ctor_get(v_head_37_, 1);
v_snd_39_ = lean_ctor_get(v_snd_38_, 1);
lean_inc(v_snd_39_);
v_tail_40_ = lean_ctor_get(v_a_34_, 1);
v_isSharedCheck_49_ = !lean_is_exclusive(v_a_34_);
if (v_isSharedCheck_49_ == 0)
{
lean_object* v_unused_50_; 
v_unused_50_ = lean_ctor_get(v_a_34_, 0);
lean_dec(v_unused_50_);
v___x_42_ = v_a_34_;
v_isShared_43_ = v_isSharedCheck_49_;
goto v_resetjp_41_;
}
else
{
lean_inc(v_tail_40_);
lean_dec(v_a_34_);
v___x_42_ = lean_box(0);
v_isShared_43_ = v_isSharedCheck_49_;
goto v_resetjp_41_;
}
v_resetjp_41_:
{
lean_object* v_snd_44_; lean_object* v___x_46_; 
v_snd_44_ = lean_ctor_get(v_snd_39_, 1);
lean_inc(v_snd_44_);
lean_dec(v_snd_39_);
if (v_isShared_43_ == 0)
{
lean_ctor_set(v___x_42_, 1, v_a_35_);
lean_ctor_set(v___x_42_, 0, v_snd_44_);
v___x_46_ = v___x_42_;
goto v_reusejp_45_;
}
else
{
lean_object* v_reuseFailAlloc_48_; 
v_reuseFailAlloc_48_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_48_, 0, v_snd_44_);
lean_ctor_set(v_reuseFailAlloc_48_, 1, v_a_35_);
v___x_46_ = v_reuseFailAlloc_48_;
goto v_reusejp_45_;
}
v_reusejp_45_:
{
v_a_34_ = v_tail_40_;
v_a_35_ = v___x_46_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__0(lean_object* v_a_51_, lean_object* v_a_52_){
_start:
{
if (lean_obj_tag(v_a_51_) == 0)
{
lean_object* v___x_53_; 
v___x_53_ = l_List_reverse___redArg(v_a_52_);
return v___x_53_;
}
else
{
lean_object* v_head_54_; lean_object* v_tail_55_; lean_object* v___x_57_; uint8_t v_isShared_58_; uint8_t v_isSharedCheck_64_; 
v_head_54_ = lean_ctor_get(v_a_51_, 0);
v_tail_55_ = lean_ctor_get(v_a_51_, 1);
v_isSharedCheck_64_ = !lean_is_exclusive(v_a_51_);
if (v_isSharedCheck_64_ == 0)
{
v___x_57_ = v_a_51_;
v_isShared_58_ = v_isSharedCheck_64_;
goto v_resetjp_56_;
}
else
{
lean_inc(v_tail_55_);
lean_inc(v_head_54_);
lean_dec(v_a_51_);
v___x_57_ = lean_box(0);
v_isShared_58_ = v_isSharedCheck_64_;
goto v_resetjp_56_;
}
v_resetjp_56_:
{
lean_object* v_fst_59_; lean_object* v___x_61_; 
v_fst_59_ = lean_ctor_get(v_head_54_, 0);
lean_inc(v_fst_59_);
lean_dec(v_head_54_);
if (v_isShared_58_ == 0)
{
lean_ctor_set(v___x_57_, 1, v_a_52_);
lean_ctor_set(v___x_57_, 0, v_fst_59_);
v___x_61_ = v___x_57_;
goto v_reusejp_60_;
}
else
{
lean_object* v_reuseFailAlloc_63_; 
v_reuseFailAlloc_63_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_63_, 0, v_fst_59_);
lean_ctor_set(v_reuseFailAlloc_63_, 1, v_a_52_);
v___x_61_ = v_reuseFailAlloc_63_;
goto v_reusejp_60_;
}
v_reusejp_60_:
{
v_a_51_ = v_tail_55_;
v_a_52_ = v___x_61_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0(lean_object* v_op_67_, lean_object* v_p_68_, lean_object* v_ctx_69_, lean_object* v_vs_70_){
_start:
{
lean_object* v___x_71_; lean_object* v_xs_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___x_71_ = lean_box(0);
lean_inc(v_vs_70_);
v_xs_72_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__0(v_vs_70_, v___x_71_);
v___x_73_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0___closed__0));
lean_inc_ref(v_ctx_69_);
lean_inc(v_p_68_);
lean_inc(v_xs_72_);
lean_inc_ref(v_op_67_);
v___x_74_ = lp_TensorEngine_TensorEngine_Rules_forward(v_op_67_, v_xs_72_, v_p_68_, v_ctx_69_, v___x_73_);
if (lean_obj_tag(v___x_74_) == 1)
{
lean_object* v_a_75_; lean_object* v_fst_76_; lean_object* v_snd_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v_a_75_ = lean_ctor_get(v___x_74_, 0);
lean_inc(v_a_75_);
lean_dec_ref_known(v___x_74_, 1);
v_fst_76_ = lean_ctor_get(v_a_75_, 0);
lean_inc(v_fst_76_);
v_snd_77_ = lean_ctor_get(v_a_75_, 1);
lean_inc(v_snd_77_);
lean_dec(v_a_75_);
lean_inc_n(v_vs_70_, 2);
v___x_78_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__1(v_vs_70_, v___x_71_);
v___x_79_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__2(v_vs_70_, v___x_71_);
v___x_80_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_changeNode_spec__3(v_vs_70_, v___x_71_);
v___x_81_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels(v_op_67_, v_xs_72_, v___x_78_, v___x_79_, v___x_80_, v_p_68_, v_ctx_69_, v___x_73_);
if (lean_obj_tag(v___x_81_) == 1)
{
lean_object* v_a_82_; lean_object* v_fst_83_; lean_object* v_snd_84_; lean_object* v_snd_85_; lean_object* v___x_87_; uint8_t v_isShared_88_; uint8_t v_isSharedCheck_130_; 
v_a_82_ = lean_ctor_get(v___x_81_, 0);
lean_inc(v_a_82_);
lean_dec_ref_known(v___x_81_, 1);
v_fst_83_ = lean_ctor_get(v_a_82_, 0);
lean_inc(v_fst_83_);
v_snd_84_ = lean_ctor_get(v_fst_83_, 1);
lean_inc(v_snd_84_);
v_snd_85_ = lean_ctor_get(v_a_82_, 1);
v_isSharedCheck_130_ = !lean_is_exclusive(v_a_82_);
if (v_isSharedCheck_130_ == 0)
{
lean_object* v_unused_131_; 
v_unused_131_ = lean_ctor_get(v_a_82_, 0);
lean_dec(v_unused_131_);
v___x_87_ = v_a_82_;
v_isShared_88_ = v_isSharedCheck_130_;
goto v_resetjp_86_;
}
else
{
lean_inc(v_snd_85_);
lean_dec(v_a_82_);
v___x_87_ = lean_box(0);
v_isShared_88_ = v_isSharedCheck_130_;
goto v_resetjp_86_;
}
v_resetjp_86_:
{
lean_object* v_fst_89_; lean_object* v___x_91_; uint8_t v_isShared_92_; uint8_t v_isSharedCheck_128_; 
v_fst_89_ = lean_ctor_get(v_fst_83_, 0);
v_isSharedCheck_128_ = !lean_is_exclusive(v_fst_83_);
if (v_isSharedCheck_128_ == 0)
{
lean_object* v_unused_129_; 
v_unused_129_ = lean_ctor_get(v_fst_83_, 1);
lean_dec(v_unused_129_);
v___x_91_ = v_fst_83_;
v_isShared_92_ = v_isSharedCheck_128_;
goto v_resetjp_90_;
}
else
{
lean_inc(v_fst_89_);
lean_dec(v_fst_83_);
v___x_91_ = lean_box(0);
v_isShared_92_ = v_isSharedCheck_128_;
goto v_resetjp_90_;
}
v_resetjp_90_:
{
lean_object* v_fst_93_; lean_object* v_snd_94_; lean_object* v___x_96_; uint8_t v_isShared_97_; uint8_t v_isSharedCheck_127_; 
v_fst_93_ = lean_ctor_get(v_snd_84_, 0);
v_snd_94_ = lean_ctor_get(v_snd_84_, 1);
v_isSharedCheck_127_ = !lean_is_exclusive(v_snd_84_);
if (v_isSharedCheck_127_ == 0)
{
v___x_96_ = v_snd_84_;
v_isShared_97_ = v_isSharedCheck_127_;
goto v_resetjp_95_;
}
else
{
lean_inc(v_snd_94_);
lean_inc(v_fst_93_);
lean_dec(v_snd_84_);
v___x_96_ = lean_box(0);
v_isShared_97_ = v_isSharedCheck_127_;
goto v_resetjp_95_;
}
v_resetjp_95_:
{
uint8_t v___y_99_; lean_object* v_requires_123_; uint8_t v___x_124_; 
v_requires_123_ = lean_ctor_get(v_snd_77_, 0);
lean_inc(v_requires_123_);
lean_dec(v_snd_77_);
v___x_124_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(v_requires_123_);
if (v___x_124_ == 0)
{
lean_dec(v_snd_85_);
v___y_99_ = v___x_124_;
goto v___jp_98_;
}
else
{
lean_object* v_requires_125_; uint8_t v___x_126_; 
v_requires_125_ = lean_ctor_get(v_snd_85_, 0);
lean_inc(v_requires_125_);
lean_dec(v_snd_85_);
v___x_126_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_forwardNode_spec__0(v_requires_125_);
v___y_99_ = v___x_126_;
goto v___jp_98_;
}
v___jp_98_:
{
if (v___y_99_ == 0)
{
lean_object* v___x_100_; 
lean_del_object(v___x_96_);
lean_dec(v_snd_94_);
lean_dec(v_fst_93_);
lean_del_object(v___x_91_);
lean_dec(v_fst_89_);
lean_del_object(v___x_87_);
lean_dec(v_fst_76_);
v___x_100_ = lean_box(0);
return v___x_100_;
}
else
{
lean_object* v___x_101_; 
v___x_101_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_76_);
if (lean_obj_tag(v___x_101_) == 0)
{
lean_object* v___x_102_; 
lean_del_object(v___x_96_);
lean_dec(v_snd_94_);
lean_dec(v_fst_93_);
lean_del_object(v___x_91_);
lean_dec(v_fst_89_);
lean_del_object(v___x_87_);
v___x_102_ = lean_box(0);
return v___x_102_;
}
else
{
lean_object* v_val_103_; lean_object* v___x_105_; uint8_t v_isShared_106_; uint8_t v_isSharedCheck_122_; 
v_val_103_ = lean_ctor_get(v___x_101_, 0);
v_isSharedCheck_122_ = !lean_is_exclusive(v___x_101_);
if (v_isSharedCheck_122_ == 0)
{
v___x_105_ = v___x_101_;
v_isShared_106_ = v_isSharedCheck_122_;
goto v_resetjp_104_;
}
else
{
lean_inc(v_val_103_);
lean_dec(v___x_101_);
v___x_105_ = lean_box(0);
v_isShared_106_ = v_isSharedCheck_122_;
goto v_resetjp_104_;
}
v_resetjp_104_:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_111_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_89_);
v___x_108_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_93_);
v___x_109_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_snd_94_);
if (v_isShared_97_ == 0)
{
lean_ctor_set(v___x_96_, 1, v___x_109_);
lean_ctor_set(v___x_96_, 0, v___x_108_);
v___x_111_ = v___x_96_;
goto v_reusejp_110_;
}
else
{
lean_object* v_reuseFailAlloc_121_; 
v_reuseFailAlloc_121_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_121_, 0, v___x_108_);
lean_ctor_set(v_reuseFailAlloc_121_, 1, v___x_109_);
v___x_111_ = v_reuseFailAlloc_121_;
goto v_reusejp_110_;
}
v_reusejp_110_:
{
lean_object* v___x_113_; 
if (v_isShared_92_ == 0)
{
lean_ctor_set(v___x_91_, 1, v___x_111_);
lean_ctor_set(v___x_91_, 0, v___x_107_);
v___x_113_ = v___x_91_;
goto v_reusejp_112_;
}
else
{
lean_object* v_reuseFailAlloc_120_; 
v_reuseFailAlloc_120_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_120_, 0, v___x_107_);
lean_ctor_set(v_reuseFailAlloc_120_, 1, v___x_111_);
v___x_113_ = v_reuseFailAlloc_120_;
goto v_reusejp_112_;
}
v_reusejp_112_:
{
lean_object* v___x_115_; 
if (v_isShared_88_ == 0)
{
lean_ctor_set(v___x_87_, 1, v___x_113_);
lean_ctor_set(v___x_87_, 0, v_val_103_);
v___x_115_ = v___x_87_;
goto v_reusejp_114_;
}
else
{
lean_object* v_reuseFailAlloc_119_; 
v_reuseFailAlloc_119_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_119_, 0, v_val_103_);
lean_ctor_set(v_reuseFailAlloc_119_, 1, v___x_113_);
v___x_115_ = v_reuseFailAlloc_119_;
goto v_reusejp_114_;
}
v_reusejp_114_:
{
lean_object* v___x_117_; 
if (v_isShared_106_ == 0)
{
lean_ctor_set(v___x_105_, 0, v___x_115_);
v___x_117_ = v___x_105_;
goto v_reusejp_116_;
}
else
{
lean_object* v_reuseFailAlloc_118_; 
v_reuseFailAlloc_118_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_118_, 0, v___x_115_);
v___x_117_ = v_reuseFailAlloc_118_;
goto v_reusejp_116_;
}
v_reusejp_116_:
{
return v___x_117_;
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
lean_object* v___x_132_; 
lean_dec_ref(v___x_81_);
lean_dec(v_snd_77_);
lean_dec(v_fst_76_);
v___x_132_ = lean_box(0);
return v___x_132_;
}
}
else
{
lean_object* v___x_133_; 
lean_dec_ref(v___x_74_);
lean_dec(v_xs_72_);
lean_dec(v_vs_70_);
lean_dec_ref(v_ctx_69_);
lean_dec(v_p_68_);
lean_dec_ref(v_op_67_);
v___x_133_ = lean_box(0);
return v___x_133_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_changeNode(lean_object* v_op_134_, lean_object* v_inputs_135_, lean_object* v_p_136_, lean_object* v_ctx_137_){
_start:
{
lean_object* v___f_138_; lean_object* v___x_139_; 
v___f_138_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_changeNode___lam__0), 4, 3);
lean_closure_set(v___f_138_, 0, v_op_134_);
lean_closure_set(v___f_138_, 1, v_p_136_);
lean_closure_set(v___f_138_, 2, v_ctx_137_);
v___x_139_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_139_, 0, v_inputs_135_);
lean_ctor_set(v___x_139_, 1, v___f_138_);
return v___x_139_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_changeNode_match__1_splitter___redArg(lean_object* v_x_140_, lean_object* v_x_141_, lean_object* v_h__1_142_, lean_object* v_h__2_143_){
_start:
{
if (lean_obj_tag(v_x_140_) == 1)
{
if (lean_obj_tag(v_x_141_) == 1)
{
lean_object* v_a_144_; lean_object* v_a_145_; lean_object* v_fst_146_; lean_object* v_snd_147_; lean_object* v_fst_148_; lean_object* v_snd_149_; lean_object* v_snd_150_; lean_object* v_fst_151_; lean_object* v_fst_152_; lean_object* v_snd_153_; lean_object* v___x_154_; 
v_a_144_ = lean_ctor_get(v_x_140_, 0);
lean_inc(v_a_144_);
lean_dec_ref_known(v_x_140_, 1);
lean_dec(v_h__2_143_);
v_a_145_ = lean_ctor_get(v_x_141_, 0);
lean_inc(v_a_145_);
lean_dec_ref_known(v_x_141_, 1);
v_fst_146_ = lean_ctor_get(v_a_145_, 0);
lean_inc(v_fst_146_);
v_snd_147_ = lean_ctor_get(v_fst_146_, 1);
lean_inc(v_snd_147_);
v_fst_148_ = lean_ctor_get(v_a_144_, 0);
lean_inc(v_fst_148_);
v_snd_149_ = lean_ctor_get(v_a_144_, 1);
lean_inc(v_snd_149_);
lean_dec(v_a_144_);
v_snd_150_ = lean_ctor_get(v_a_145_, 1);
lean_inc(v_snd_150_);
lean_dec(v_a_145_);
v_fst_151_ = lean_ctor_get(v_fst_146_, 0);
lean_inc(v_fst_151_);
lean_dec(v_fst_146_);
v_fst_152_ = lean_ctor_get(v_snd_147_, 0);
lean_inc(v_fst_152_);
v_snd_153_ = lean_ctor_get(v_snd_147_, 1);
lean_inc(v_snd_153_);
lean_dec(v_snd_147_);
v___x_154_ = lean_apply_6(v_h__1_142_, v_fst_148_, v_snd_149_, v_fst_151_, v_fst_152_, v_snd_153_, v_snd_150_);
return v___x_154_;
}
else
{
lean_object* v___x_155_; 
lean_dec(v_h__1_142_);
v___x_155_ = lean_apply_3(v_h__2_143_, v_x_140_, v_x_141_, lean_box(0));
return v___x_155_;
}
}
else
{
lean_object* v___x_156_; 
lean_dec(v_h__1_142_);
v___x_156_ = lean_apply_3(v_h__2_143_, v_x_140_, v_x_141_, lean_box(0));
return v___x_156_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_changeNode_match__1_splitter(lean_object* v_motive_157_, lean_object* v_x_158_, lean_object* v_x_159_, lean_object* v_h__1_160_, lean_object* v_h__2_161_){
_start:
{
if (lean_obj_tag(v_x_158_) == 1)
{
if (lean_obj_tag(v_x_159_) == 1)
{
lean_object* v_a_162_; lean_object* v_a_163_; lean_object* v_fst_164_; lean_object* v_snd_165_; lean_object* v_fst_166_; lean_object* v_snd_167_; lean_object* v_snd_168_; lean_object* v_fst_169_; lean_object* v_fst_170_; lean_object* v_snd_171_; lean_object* v___x_172_; 
v_a_162_ = lean_ctor_get(v_x_158_, 0);
lean_inc(v_a_162_);
lean_dec_ref_known(v_x_158_, 1);
lean_dec(v_h__2_161_);
v_a_163_ = lean_ctor_get(v_x_159_, 0);
lean_inc(v_a_163_);
lean_dec_ref_known(v_x_159_, 1);
v_fst_164_ = lean_ctor_get(v_a_163_, 0);
lean_inc(v_fst_164_);
v_snd_165_ = lean_ctor_get(v_fst_164_, 1);
lean_inc(v_snd_165_);
v_fst_166_ = lean_ctor_get(v_a_162_, 0);
lean_inc(v_fst_166_);
v_snd_167_ = lean_ctor_get(v_a_162_, 1);
lean_inc(v_snd_167_);
lean_dec(v_a_162_);
v_snd_168_ = lean_ctor_get(v_a_163_, 1);
lean_inc(v_snd_168_);
lean_dec(v_a_163_);
v_fst_169_ = lean_ctor_get(v_fst_164_, 0);
lean_inc(v_fst_169_);
lean_dec(v_fst_164_);
v_fst_170_ = lean_ctor_get(v_snd_165_, 0);
lean_inc(v_fst_170_);
v_snd_171_ = lean_ctor_get(v_snd_165_, 1);
lean_inc(v_snd_171_);
lean_dec(v_snd_165_);
v___x_172_ = lean_apply_6(v_h__1_160_, v_fst_166_, v_snd_167_, v_fst_169_, v_fst_170_, v_snd_171_, v_snd_168_);
return v___x_172_;
}
else
{
lean_object* v___x_173_; 
lean_dec(v_h__1_160_);
v___x_173_ = lean_apply_3(v_h__2_161_, v_x_158_, v_x_159_, lean_box(0));
return v___x_173_;
}
}
else
{
lean_object* v___x_174_; 
lean_dec(v_h__1_160_);
v___x_174_ = lean_apply_3(v_h__2_161_, v_x_158_, v_x_159_, lean_box(0));
return v___x_174_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object* v_x_175_, lean_object* v_h__1_176_, lean_object* v_h__2_177_){
_start:
{
if (lean_obj_tag(v_x_175_) == 0)
{
lean_object* v_a_178_; lean_object* v___x_179_; 
lean_dec(v_h__1_176_);
v_a_178_ = lean_ctor_get(v_x_175_, 0);
lean_inc(v_a_178_);
lean_dec_ref_known(v_x_175_, 1);
v___x_179_ = lean_apply_1(v_h__2_177_, v_a_178_);
return v___x_179_;
}
else
{
lean_object* v_a_180_; lean_object* v_fst_181_; lean_object* v_snd_182_; lean_object* v___x_183_; 
lean_dec(v_h__2_177_);
v_a_180_ = lean_ctor_get(v_x_175_, 0);
lean_inc(v_a_180_);
lean_dec_ref_known(v_x_175_, 1);
v_fst_181_ = lean_ctor_get(v_a_180_, 0);
lean_inc(v_fst_181_);
v_snd_182_ = lean_ctor_get(v_a_180_, 1);
lean_inc(v_snd_182_);
lean_dec(v_a_180_);
v___x_183_ = lean_apply_2(v_h__1_176_, v_fst_181_, v_snd_182_);
return v___x_183_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_ChannelGraph_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object* v_motive_184_, lean_object* v_x_185_, lean_object* v_h__1_186_, lean_object* v_h__2_187_){
_start:
{
if (lean_obj_tag(v_x_185_) == 0)
{
lean_object* v_a_188_; lean_object* v___x_189_; 
lean_dec(v_h__1_186_);
v_a_188_ = lean_ctor_get(v_x_185_, 0);
lean_inc(v_a_188_);
lean_dec_ref_known(v_x_185_, 1);
v___x_189_ = lean_apply_1(v_h__2_187_, v_a_188_);
return v___x_189_;
}
else
{
lean_object* v_a_190_; lean_object* v_fst_191_; lean_object* v_snd_192_; lean_object* v___x_193_; 
lean_dec(v_h__2_187_);
v_a_190_ = lean_ctor_get(v_x_185_, 0);
lean_inc(v_a_190_);
lean_dec_ref_known(v_x_185_, 1);
v_fst_191_ = lean_ctor_get(v_a_190_, 0);
lean_inc(v_fst_191_);
v_snd_192_ = lean_ctor_get(v_a_190_, 1);
lean_inc(v_snd_192_);
lean_dec(v_a_190_);
v___x_193_ = lean_apply_2(v_h__1_186_, v_fst_191_, v_snd_192_);
return v___x_193_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BridgeGraph(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp5(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraph(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BridgeGraph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelGraphBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_PerOp5(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
