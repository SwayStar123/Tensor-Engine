// Lean compiler output
// Module: TensorEngine.Rules.Sweep
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Graph public import TensorEngine.Rules.Model public import TensorEngine.Rules.Values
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
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_set(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Streams_find(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
uint8_t lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__3(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_nodeRun___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_nodeRun___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_nodeRun___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeRun(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeRun___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweepOp(uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweepOp___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0(uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweep(uint8_t, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweep___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evaluateStreams(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evaluateStreams___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(lean_object* v_x_1_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
uint8_t v___x_2_; 
v___x_2_ = 1;
return v___x_2_;
}
else
{
lean_object* v_head_3_; lean_object* v_tail_4_; lean_object* v_fst_5_; lean_object* v_snd_6_; uint8_t v___x_7_; 
v_head_3_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_head_3_);
v_tail_4_ = lean_ctor_get(v_x_1_, 1);
lean_inc(v_tail_4_);
lean_dec_ref_known(v_x_1_, 2);
v_fst_5_ = lean_ctor_get(v_head_3_, 0);
lean_inc(v_fst_5_);
v_snd_6_ = lean_ctor_get(v_head_3_, 1);
lean_inc(v_snd_6_);
lean_dec(v_head_3_);
v___x_7_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_fst_5_, v_snd_6_);
if (v___x_7_ == 0)
{
lean_dec(v_tail_4_);
return v___x_7_;
}
else
{
v_x_1_ = v_tail_4_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4___boxed(lean_object* v_x_9_){
_start:
{
uint8_t v_res_10_; lean_object* v_r_11_; 
v_res_10_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(v_x_9_);
v_r_11_ = lean_box(v_res_10_);
return v_r_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__2(lean_object* v_a_12_, lean_object* v_a_13_){
_start:
{
if (lean_obj_tag(v_a_12_) == 0)
{
lean_object* v___x_14_; 
v___x_14_ = l_List_reverse___redArg(v_a_13_);
return v___x_14_;
}
else
{
lean_object* v_head_15_; lean_object* v_snd_16_; lean_object* v_snd_17_; lean_object* v_tail_18_; lean_object* v___x_20_; uint8_t v_isShared_21_; uint8_t v_isSharedCheck_27_; 
v_head_15_ = lean_ctor_get(v_a_12_, 0);
v_snd_16_ = lean_ctor_get(v_head_15_, 1);
v_snd_17_ = lean_ctor_get(v_snd_16_, 1);
lean_inc(v_snd_17_);
v_tail_18_ = lean_ctor_get(v_a_12_, 1);
v_isSharedCheck_27_ = !lean_is_exclusive(v_a_12_);
if (v_isSharedCheck_27_ == 0)
{
lean_object* v_unused_28_; 
v_unused_28_ = lean_ctor_get(v_a_12_, 0);
lean_dec(v_unused_28_);
v___x_20_ = v_a_12_;
v_isShared_21_ = v_isSharedCheck_27_;
goto v_resetjp_19_;
}
else
{
lean_inc(v_tail_18_);
lean_dec(v_a_12_);
v___x_20_ = lean_box(0);
v_isShared_21_ = v_isSharedCheck_27_;
goto v_resetjp_19_;
}
v_resetjp_19_:
{
lean_object* v_fst_22_; lean_object* v___x_24_; 
v_fst_22_ = lean_ctor_get(v_snd_17_, 0);
lean_inc(v_fst_22_);
lean_dec(v_snd_17_);
if (v_isShared_21_ == 0)
{
lean_ctor_set(v___x_20_, 1, v_a_13_);
lean_ctor_set(v___x_20_, 0, v_fst_22_);
v___x_24_ = v___x_20_;
goto v_reusejp_23_;
}
else
{
lean_object* v_reuseFailAlloc_26_; 
v_reuseFailAlloc_26_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_26_, 0, v_fst_22_);
lean_ctor_set(v_reuseFailAlloc_26_, 1, v_a_13_);
v___x_24_ = v_reuseFailAlloc_26_;
goto v_reusejp_23_;
}
v_reusejp_23_:
{
v_a_12_ = v_tail_18_;
v_a_13_ = v___x_24_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__1(lean_object* v_a_29_, lean_object* v_a_30_){
_start:
{
if (lean_obj_tag(v_a_29_) == 0)
{
lean_object* v___x_31_; 
v___x_31_ = l_List_reverse___redArg(v_a_30_);
return v___x_31_;
}
else
{
lean_object* v_head_32_; lean_object* v_snd_33_; lean_object* v_tail_34_; lean_object* v___x_36_; uint8_t v_isShared_37_; uint8_t v_isSharedCheck_43_; 
v_head_32_ = lean_ctor_get(v_a_29_, 0);
v_snd_33_ = lean_ctor_get(v_head_32_, 1);
lean_inc(v_snd_33_);
v_tail_34_ = lean_ctor_get(v_a_29_, 1);
v_isSharedCheck_43_ = !lean_is_exclusive(v_a_29_);
if (v_isSharedCheck_43_ == 0)
{
lean_object* v_unused_44_; 
v_unused_44_ = lean_ctor_get(v_a_29_, 0);
lean_dec(v_unused_44_);
v___x_36_ = v_a_29_;
v_isShared_37_ = v_isSharedCheck_43_;
goto v_resetjp_35_;
}
else
{
lean_inc(v_tail_34_);
lean_dec(v_a_29_);
v___x_36_ = lean_box(0);
v_isShared_37_ = v_isSharedCheck_43_;
goto v_resetjp_35_;
}
v_resetjp_35_:
{
lean_object* v_fst_38_; lean_object* v___x_40_; 
v_fst_38_ = lean_ctor_get(v_snd_33_, 0);
lean_inc(v_fst_38_);
lean_dec(v_snd_33_);
if (v_isShared_37_ == 0)
{
lean_ctor_set(v___x_36_, 1, v_a_30_);
lean_ctor_set(v___x_36_, 0, v_fst_38_);
v___x_40_ = v___x_36_;
goto v_reusejp_39_;
}
else
{
lean_object* v_reuseFailAlloc_42_; 
v_reuseFailAlloc_42_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_42_, 0, v_fst_38_);
lean_ctor_set(v_reuseFailAlloc_42_, 1, v_a_30_);
v___x_40_ = v_reuseFailAlloc_42_;
goto v_reusejp_39_;
}
v_reusejp_39_:
{
v_a_29_ = v_tail_34_;
v_a_30_ = v___x_40_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__0(lean_object* v_a_45_, lean_object* v_a_46_){
_start:
{
if (lean_obj_tag(v_a_45_) == 0)
{
lean_object* v___x_47_; 
v___x_47_ = l_List_reverse___redArg(v_a_46_);
return v___x_47_;
}
else
{
lean_object* v_head_48_; lean_object* v_tail_49_; lean_object* v___x_51_; uint8_t v_isShared_52_; uint8_t v_isSharedCheck_58_; 
v_head_48_ = lean_ctor_get(v_a_45_, 0);
v_tail_49_ = lean_ctor_get(v_a_45_, 1);
v_isSharedCheck_58_ = !lean_is_exclusive(v_a_45_);
if (v_isSharedCheck_58_ == 0)
{
v___x_51_ = v_a_45_;
v_isShared_52_ = v_isSharedCheck_58_;
goto v_resetjp_50_;
}
else
{
lean_inc(v_tail_49_);
lean_inc(v_head_48_);
lean_dec(v_a_45_);
v___x_51_ = lean_box(0);
v_isShared_52_ = v_isSharedCheck_58_;
goto v_resetjp_50_;
}
v_resetjp_50_:
{
lean_object* v_fst_53_; lean_object* v___x_55_; 
v_fst_53_ = lean_ctor_get(v_head_48_, 0);
lean_inc(v_fst_53_);
lean_dec(v_head_48_);
if (v_isShared_52_ == 0)
{
lean_ctor_set(v___x_51_, 1, v_a_46_);
lean_ctor_set(v___x_51_, 0, v_fst_53_);
v___x_55_ = v___x_51_;
goto v_reusejp_54_;
}
else
{
lean_object* v_reuseFailAlloc_57_; 
v_reuseFailAlloc_57_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_57_, 0, v_fst_53_);
lean_ctor_set(v_reuseFailAlloc_57_, 1, v_a_46_);
v___x_55_ = v_reuseFailAlloc_57_;
goto v_reusejp_54_;
}
v_reusejp_54_:
{
v_a_45_ = v_tail_49_;
v_a_46_ = v___x_55_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__3(lean_object* v_a_59_, lean_object* v_a_60_){
_start:
{
if (lean_obj_tag(v_a_59_) == 0)
{
lean_object* v___x_61_; 
v___x_61_ = l_List_reverse___redArg(v_a_60_);
return v___x_61_;
}
else
{
lean_object* v_head_62_; lean_object* v_snd_63_; lean_object* v_snd_64_; lean_object* v_tail_65_; lean_object* v___x_67_; uint8_t v_isShared_68_; uint8_t v_isSharedCheck_74_; 
v_head_62_ = lean_ctor_get(v_a_59_, 0);
v_snd_63_ = lean_ctor_get(v_head_62_, 1);
v_snd_64_ = lean_ctor_get(v_snd_63_, 1);
lean_inc(v_snd_64_);
v_tail_65_ = lean_ctor_get(v_a_59_, 1);
v_isSharedCheck_74_ = !lean_is_exclusive(v_a_59_);
if (v_isSharedCheck_74_ == 0)
{
lean_object* v_unused_75_; 
v_unused_75_ = lean_ctor_get(v_a_59_, 0);
lean_dec(v_unused_75_);
v___x_67_ = v_a_59_;
v_isShared_68_ = v_isSharedCheck_74_;
goto v_resetjp_66_;
}
else
{
lean_inc(v_tail_65_);
lean_dec(v_a_59_);
v___x_67_ = lean_box(0);
v_isShared_68_ = v_isSharedCheck_74_;
goto v_resetjp_66_;
}
v_resetjp_66_:
{
lean_object* v_snd_69_; lean_object* v___x_71_; 
v_snd_69_ = lean_ctor_get(v_snd_64_, 1);
lean_inc(v_snd_69_);
lean_dec(v_snd_64_);
if (v_isShared_68_ == 0)
{
lean_ctor_set(v___x_67_, 1, v_a_60_);
lean_ctor_set(v___x_67_, 0, v_snd_69_);
v___x_71_ = v___x_67_;
goto v_reusejp_70_;
}
else
{
lean_object* v_reuseFailAlloc_73_; 
v_reuseFailAlloc_73_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_73_, 0, v_snd_69_);
lean_ctor_set(v_reuseFailAlloc_73_, 1, v_a_60_);
v___x_71_ = v_reuseFailAlloc_73_;
goto v_reusejp_70_;
}
v_reusejp_70_:
{
v_a_59_ = v_tail_65_;
v_a_60_ = v___x_71_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeRun(uint8_t v_strict_78_, lean_object* v_op_79_, lean_object* v_p_80_, lean_object* v_ctx_81_, lean_object* v_vs_82_){
_start:
{
lean_object* v___x_83_; lean_object* v_xs_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_83_ = lean_box(0);
lean_inc(v_vs_82_);
v_xs_84_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__0(v_vs_82_, v___x_83_);
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_nodeRun___closed__0));
lean_inc_ref(v_ctx_81_);
lean_inc(v_p_80_);
lean_inc(v_xs_84_);
lean_inc_ref(v_op_79_);
v___x_86_ = lp_TensorEngine_TensorEngine_Rules_forward(v_op_79_, v_xs_84_, v_p_80_, v_ctx_81_, v___x_85_);
if (lean_obj_tag(v___x_86_) == 1)
{
lean_object* v_a_87_; lean_object* v_fst_88_; lean_object* v_snd_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v_a_87_ = lean_ctor_get(v___x_86_, 0);
lean_inc(v_a_87_);
lean_dec_ref_known(v___x_86_, 1);
v_fst_88_ = lean_ctor_get(v_a_87_, 0);
lean_inc(v_fst_88_);
v_snd_89_ = lean_ctor_get(v_a_87_, 1);
lean_inc(v_snd_89_);
lean_dec(v_a_87_);
lean_inc_n(v_vs_82_, 2);
v___x_90_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__1(v_vs_82_, v___x_83_);
v___x_91_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__2(v_vs_82_, v___x_83_);
v___x_92_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_nodeRun_spec__3(v_vs_82_, v___x_83_);
v___x_93_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels(v_op_79_, v_xs_84_, v___x_90_, v___x_91_, v___x_92_, v_p_80_, v_ctx_81_, v___x_85_);
if (lean_obj_tag(v___x_93_) == 1)
{
lean_object* v_a_94_; lean_object* v_fst_95_; lean_object* v_snd_96_; lean_object* v___x_98_; uint8_t v_isShared_99_; uint8_t v_isSharedCheck_121_; 
v_a_94_ = lean_ctor_get(v___x_93_, 0);
lean_inc(v_a_94_);
lean_dec_ref_known(v___x_93_, 1);
v_fst_95_ = lean_ctor_get(v_a_94_, 0);
v_snd_96_ = lean_ctor_get(v_a_94_, 1);
v_isSharedCheck_121_ = !lean_is_exclusive(v_a_94_);
if (v_isSharedCheck_121_ == 0)
{
v___x_98_ = v_a_94_;
v_isShared_99_ = v_isSharedCheck_121_;
goto v_resetjp_97_;
}
else
{
lean_inc(v_snd_96_);
lean_inc(v_fst_95_);
lean_dec(v_a_94_);
v___x_98_ = lean_box(0);
v_isShared_99_ = v_isSharedCheck_121_;
goto v_resetjp_97_;
}
v_resetjp_97_:
{
uint8_t v___y_115_; 
if (v_strict_78_ == 0)
{
lean_dec(v_snd_96_);
lean_dec(v_snd_89_);
goto v___jp_100_;
}
else
{
lean_object* v_requires_117_; uint8_t v___x_118_; 
v_requires_117_ = lean_ctor_get(v_snd_89_, 0);
lean_inc(v_requires_117_);
lean_dec(v_snd_89_);
v___x_118_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(v_requires_117_);
if (v___x_118_ == 0)
{
lean_dec(v_snd_96_);
v___y_115_ = v___x_118_;
goto v___jp_114_;
}
else
{
lean_object* v_requires_119_; uint8_t v___x_120_; 
v_requires_119_ = lean_ctor_get(v_snd_96_, 0);
lean_inc(v_requires_119_);
lean_dec(v_snd_96_);
v___x_120_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_nodeRun_spec__4(v_requires_119_);
v___y_115_ = v___x_120_;
goto v___jp_114_;
}
}
v___jp_100_:
{
lean_object* v___x_101_; 
v___x_101_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_88_);
if (lean_obj_tag(v___x_101_) == 0)
{
lean_object* v___x_102_; 
lean_del_object(v___x_98_);
lean_dec(v_fst_95_);
v___x_102_ = lean_box(0);
return v___x_102_;
}
else
{
lean_object* v_val_103_; lean_object* v___x_105_; uint8_t v_isShared_106_; uint8_t v_isSharedCheck_113_; 
v_val_103_ = lean_ctor_get(v___x_101_, 0);
v_isSharedCheck_113_ = !lean_is_exclusive(v___x_101_);
if (v_isSharedCheck_113_ == 0)
{
v___x_105_ = v___x_101_;
v_isShared_106_ = v_isSharedCheck_113_;
goto v_resetjp_104_;
}
else
{
lean_inc(v_val_103_);
lean_dec(v___x_101_);
v___x_105_ = lean_box(0);
v_isShared_106_ = v_isSharedCheck_113_;
goto v_resetjp_104_;
}
v_resetjp_104_:
{
lean_object* v___x_108_; 
if (v_isShared_99_ == 0)
{
lean_ctor_set(v___x_98_, 1, v_fst_95_);
lean_ctor_set(v___x_98_, 0, v_val_103_);
v___x_108_ = v___x_98_;
goto v_reusejp_107_;
}
else
{
lean_object* v_reuseFailAlloc_112_; 
v_reuseFailAlloc_112_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_112_, 0, v_val_103_);
lean_ctor_set(v_reuseFailAlloc_112_, 1, v_fst_95_);
v___x_108_ = v_reuseFailAlloc_112_;
goto v_reusejp_107_;
}
v_reusejp_107_:
{
lean_object* v___x_110_; 
if (v_isShared_106_ == 0)
{
lean_ctor_set(v___x_105_, 0, v___x_108_);
v___x_110_ = v___x_105_;
goto v_reusejp_109_;
}
else
{
lean_object* v_reuseFailAlloc_111_; 
v_reuseFailAlloc_111_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_111_, 0, v___x_108_);
v___x_110_ = v_reuseFailAlloc_111_;
goto v_reusejp_109_;
}
v_reusejp_109_:
{
return v___x_110_;
}
}
}
}
}
v___jp_114_:
{
if (v___y_115_ == 0)
{
lean_object* v___x_116_; 
lean_del_object(v___x_98_);
lean_dec(v_fst_95_);
lean_dec(v_fst_88_);
v___x_116_ = lean_box(0);
return v___x_116_;
}
else
{
goto v___jp_100_;
}
}
}
}
else
{
lean_object* v___x_122_; 
lean_dec_ref(v___x_93_);
lean_dec(v_snd_89_);
lean_dec(v_fst_88_);
v___x_122_ = lean_box(0);
return v___x_122_;
}
}
else
{
lean_object* v___x_123_; 
lean_dec_ref(v___x_86_);
lean_dec(v_xs_84_);
lean_dec(v_vs_82_);
lean_dec_ref(v_ctx_81_);
lean_dec(v_p_80_);
lean_dec_ref(v_op_79_);
v___x_123_ = lean_box(0);
return v___x_123_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nodeRun___boxed(lean_object* v_strict_124_, lean_object* v_op_125_, lean_object* v_p_126_, lean_object* v_ctx_127_, lean_object* v_vs_128_){
_start:
{
uint8_t v_strict_boxed_129_; lean_object* v_res_130_; 
v_strict_boxed_129_ = lean_unbox(v_strict_124_);
v_res_130_ = lp_TensorEngine_TensorEngine_Rules_nodeRun(v_strict_boxed_129_, v_op_125_, v_p_126_, v_ctx_127_, v_vs_128_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0(lean_object* v_fst_131_, lean_object* v_x_132_, lean_object* v_x_133_){
_start:
{
if (lean_obj_tag(v_x_132_) == 0)
{
lean_object* v___x_134_; lean_object* v___x_135_; 
v___x_134_ = l_List_reverse___redArg(v_x_133_);
v___x_135_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_135_, 0, v___x_134_);
return v___x_135_;
}
else
{
lean_object* v_head_136_; lean_object* v_tail_137_; lean_object* v___x_139_; uint8_t v_isShared_140_; uint8_t v_isSharedCheck_148_; 
v_head_136_ = lean_ctor_get(v_x_132_, 0);
v_tail_137_ = lean_ctor_get(v_x_132_, 1);
v_isSharedCheck_148_ = !lean_is_exclusive(v_x_132_);
if (v_isSharedCheck_148_ == 0)
{
v___x_139_ = v_x_132_;
v_isShared_140_ = v_isSharedCheck_148_;
goto v_resetjp_138_;
}
else
{
lean_inc(v_tail_137_);
lean_inc(v_head_136_);
lean_dec(v_x_132_);
v___x_139_ = lean_box(0);
v_isShared_140_ = v_isSharedCheck_148_;
goto v_resetjp_138_;
}
v_resetjp_138_:
{
lean_object* v___x_141_; 
v___x_141_ = l_List_get_x3fInternal___redArg(v_fst_131_, v_head_136_);
if (lean_obj_tag(v___x_141_) == 0)
{
lean_object* v___x_142_; 
lean_del_object(v___x_139_);
lean_dec(v_tail_137_);
lean_dec(v_x_133_);
v___x_142_ = lean_box(0);
return v___x_142_;
}
else
{
lean_object* v_val_143_; lean_object* v___x_145_; 
v_val_143_ = lean_ctor_get(v___x_141_, 0);
lean_inc(v_val_143_);
lean_dec_ref_known(v___x_141_, 1);
if (v_isShared_140_ == 0)
{
lean_ctor_set(v___x_139_, 1, v_x_133_);
lean_ctor_set(v___x_139_, 0, v_val_143_);
v___x_145_ = v___x_139_;
goto v_reusejp_144_;
}
else
{
lean_object* v_reuseFailAlloc_147_; 
v_reuseFailAlloc_147_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_147_, 0, v_val_143_);
lean_ctor_set(v_reuseFailAlloc_147_, 1, v_x_133_);
v___x_145_ = v_reuseFailAlloc_147_;
goto v_reusejp_144_;
}
v_reusejp_144_:
{
v_x_132_ = v_tail_137_;
v_x_133_ = v___x_145_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0___boxed(lean_object* v_fst_149_, lean_object* v_x_150_, lean_object* v_x_151_){
_start:
{
lean_object* v_res_152_; 
v_res_152_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0(v_fst_149_, v_x_150_, v_x_151_);
lean_dec(v_fst_149_);
return v_res_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweepOp(uint8_t v_strict_153_, lean_object* v_S_154_, lean_object* v_st_155_, lean_object* v_o_156_){
_start:
{
lean_object* v_fst_157_; lean_object* v_snd_158_; lean_object* v___x_160_; uint8_t v_isShared_161_; uint8_t v_isSharedCheck_285_; 
v_fst_157_ = lean_ctor_get(v_st_155_, 0);
v_snd_158_ = lean_ctor_get(v_st_155_, 1);
v_isSharedCheck_285_ = !lean_is_exclusive(v_st_155_);
if (v_isSharedCheck_285_ == 0)
{
v___x_160_ = v_st_155_;
v_isShared_161_ = v_isSharedCheck_285_;
goto v_resetjp_159_;
}
else
{
lean_inc(v_snd_158_);
lean_inc(v_fst_157_);
lean_dec(v_st_155_);
v___x_160_ = lean_box(0);
v_isShared_161_ = v_isSharedCheck_285_;
goto v_resetjp_159_;
}
v_resetjp_159_:
{
lean_object* v_op_162_; lean_object* v_inputs_163_; lean_object* v_p_164_; lean_object* v_ctx_165_; lean_object* v_stream_166_; lean_object* v___x_167_; lean_object* v___x_168_; 
v_op_162_ = lean_ctor_get(v_o_156_, 0);
lean_inc_ref(v_op_162_);
v_inputs_163_ = lean_ctor_get(v_o_156_, 1);
lean_inc(v_inputs_163_);
v_p_164_ = lean_ctor_get(v_o_156_, 2);
lean_inc(v_p_164_);
v_ctx_165_ = lean_ctor_get(v_o_156_, 3);
lean_inc_ref(v_ctx_165_);
v_stream_166_ = lean_ctor_get(v_o_156_, 4);
lean_inc(v_stream_166_);
lean_dec_ref(v_o_156_);
v___x_167_ = lean_box(0);
v___x_168_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_sweepOp_spec__0(v_fst_157_, v_inputs_163_, v___x_167_);
if (lean_obj_tag(v___x_168_) == 0)
{
lean_object* v___x_169_; 
lean_dec(v_stream_166_);
lean_dec_ref(v_ctx_165_);
lean_dec(v_p_164_);
lean_dec_ref(v_op_162_);
lean_del_object(v___x_160_);
lean_dec(v_snd_158_);
lean_dec(v_fst_157_);
v___x_169_ = lean_box(0);
return v___x_169_;
}
else
{
lean_object* v_val_170_; lean_object* v___x_171_; 
v_val_170_ = lean_ctor_get(v___x_168_, 0);
lean_inc(v_val_170_);
lean_dec_ref_known(v___x_168_, 1);
v___x_171_ = lp_TensorEngine_TensorEngine_Rules_nodeRun(v_strict_153_, v_op_162_, v_p_164_, v_ctx_165_, v_val_170_);
if (lean_obj_tag(v___x_171_) == 0)
{
lean_object* v___x_172_; 
lean_dec(v_stream_166_);
lean_del_object(v___x_160_);
lean_dec(v_snd_158_);
lean_dec(v_fst_157_);
v___x_172_ = lean_box(0);
return v___x_172_;
}
else
{
lean_object* v_val_173_; lean_object* v___x_175_; uint8_t v_isShared_176_; uint8_t v_isSharedCheck_284_; 
v_val_173_ = lean_ctor_get(v___x_171_, 0);
v_isSharedCheck_284_ = !lean_is_exclusive(v___x_171_);
if (v_isSharedCheck_284_ == 0)
{
v___x_175_ = v___x_171_;
v_isShared_176_ = v_isSharedCheck_284_;
goto v_resetjp_174_;
}
else
{
lean_inc(v_val_173_);
lean_dec(v___x_171_);
v___x_175_ = lean_box(0);
v_isShared_176_ = v_isSharedCheck_284_;
goto v_resetjp_174_;
}
v_resetjp_174_:
{
lean_object* v_snd_177_; lean_object* v_snd_178_; 
v_snd_177_ = lean_ctor_get(v_val_173_, 1);
lean_inc(v_snd_177_);
v_snd_178_ = lean_ctor_get(v_snd_177_, 1);
lean_inc(v_snd_178_);
if (lean_obj_tag(v_stream_166_) == 0)
{
lean_object* v_fst_179_; lean_object* v___x_181_; uint8_t v_isShared_182_; uint8_t v_isSharedCheck_215_; 
v_fst_179_ = lean_ctor_get(v_val_173_, 0);
v_isSharedCheck_215_ = !lean_is_exclusive(v_val_173_);
if (v_isSharedCheck_215_ == 0)
{
lean_object* v_unused_216_; 
v_unused_216_ = lean_ctor_get(v_val_173_, 1);
lean_dec(v_unused_216_);
v___x_181_ = v_val_173_;
v_isShared_182_ = v_isSharedCheck_215_;
goto v_resetjp_180_;
}
else
{
lean_inc(v_fst_179_);
lean_dec(v_val_173_);
v___x_181_ = lean_box(0);
v_isShared_182_ = v_isSharedCheck_215_;
goto v_resetjp_180_;
}
v_resetjp_180_:
{
lean_object* v_fst_183_; lean_object* v___x_185_; uint8_t v_isShared_186_; uint8_t v_isSharedCheck_213_; 
v_fst_183_ = lean_ctor_get(v_snd_177_, 0);
v_isSharedCheck_213_ = !lean_is_exclusive(v_snd_177_);
if (v_isSharedCheck_213_ == 0)
{
lean_object* v_unused_214_; 
v_unused_214_ = lean_ctor_get(v_snd_177_, 1);
lean_dec(v_unused_214_);
v___x_185_ = v_snd_177_;
v_isShared_186_ = v_isSharedCheck_213_;
goto v_resetjp_184_;
}
else
{
lean_inc(v_fst_183_);
lean_dec(v_snd_177_);
v___x_185_ = lean_box(0);
v_isShared_186_ = v_isSharedCheck_213_;
goto v_resetjp_184_;
}
v_resetjp_184_:
{
lean_object* v_fst_187_; lean_object* v_snd_188_; lean_object* v___x_190_; uint8_t v_isShared_191_; uint8_t v_isSharedCheck_212_; 
v_fst_187_ = lean_ctor_get(v_snd_178_, 0);
v_snd_188_ = lean_ctor_get(v_snd_178_, 1);
v_isSharedCheck_212_ = !lean_is_exclusive(v_snd_178_);
if (v_isSharedCheck_212_ == 0)
{
v___x_190_ = v_snd_178_;
v_isShared_191_ = v_isSharedCheck_212_;
goto v_resetjp_189_;
}
else
{
lean_inc(v_snd_188_);
lean_inc(v_fst_187_);
lean_dec(v_snd_178_);
v___x_190_ = lean_box(0);
v_isShared_191_ = v_isSharedCheck_212_;
goto v_resetjp_189_;
}
v_resetjp_189_:
{
lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_196_; 
v___x_192_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_183_);
v___x_193_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_187_);
v___x_194_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_snd_188_);
if (v_isShared_191_ == 0)
{
lean_ctor_set(v___x_190_, 1, v___x_194_);
lean_ctor_set(v___x_190_, 0, v___x_193_);
v___x_196_ = v___x_190_;
goto v_reusejp_195_;
}
else
{
lean_object* v_reuseFailAlloc_211_; 
v_reuseFailAlloc_211_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_211_, 0, v___x_193_);
lean_ctor_set(v_reuseFailAlloc_211_, 1, v___x_194_);
v___x_196_ = v_reuseFailAlloc_211_;
goto v_reusejp_195_;
}
v_reusejp_195_:
{
lean_object* v___x_198_; 
if (v_isShared_186_ == 0)
{
lean_ctor_set(v___x_185_, 1, v___x_196_);
lean_ctor_set(v___x_185_, 0, v___x_192_);
v___x_198_ = v___x_185_;
goto v_reusejp_197_;
}
else
{
lean_object* v_reuseFailAlloc_210_; 
v_reuseFailAlloc_210_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_210_, 0, v___x_192_);
lean_ctor_set(v_reuseFailAlloc_210_, 1, v___x_196_);
v___x_198_ = v_reuseFailAlloc_210_;
goto v_reusejp_197_;
}
v_reusejp_197_:
{
lean_object* v___x_200_; 
if (v_isShared_182_ == 0)
{
lean_ctor_set(v___x_181_, 1, v___x_198_);
v___x_200_ = v___x_181_;
goto v_reusejp_199_;
}
else
{
lean_object* v_reuseFailAlloc_209_; 
v_reuseFailAlloc_209_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_209_, 0, v_fst_179_);
lean_ctor_set(v_reuseFailAlloc_209_, 1, v___x_198_);
v___x_200_ = v_reuseFailAlloc_209_;
goto v_reusejp_199_;
}
v_reusejp_199_:
{
lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_204_; 
v___x_201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_201_, 0, v___x_200_);
lean_ctor_set(v___x_201_, 1, v___x_167_);
v___x_202_ = l_List_appendTR___redArg(v_fst_157_, v___x_201_);
if (v_isShared_161_ == 0)
{
lean_ctor_set(v___x_160_, 0, v___x_202_);
v___x_204_ = v___x_160_;
goto v_reusejp_203_;
}
else
{
lean_object* v_reuseFailAlloc_208_; 
v_reuseFailAlloc_208_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_208_, 0, v___x_202_);
lean_ctor_set(v_reuseFailAlloc_208_, 1, v_snd_158_);
v___x_204_ = v_reuseFailAlloc_208_;
goto v_reusejp_203_;
}
v_reusejp_203_:
{
lean_object* v___x_206_; 
if (v_isShared_176_ == 0)
{
lean_ctor_set(v___x_175_, 0, v___x_204_);
v___x_206_ = v___x_175_;
goto v_reusejp_205_;
}
else
{
lean_object* v_reuseFailAlloc_207_; 
v_reuseFailAlloc_207_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_207_, 0, v___x_204_);
v___x_206_ = v_reuseFailAlloc_207_;
goto v_reusejp_205_;
}
v_reusejp_205_:
{
return v___x_206_;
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
lean_object* v_fst_217_; lean_object* v___x_219_; uint8_t v_isShared_220_; uint8_t v_isSharedCheck_282_; 
lean_del_object(v___x_175_);
v_fst_217_ = lean_ctor_get(v_val_173_, 0);
v_isSharedCheck_282_ = !lean_is_exclusive(v_val_173_);
if (v_isSharedCheck_282_ == 0)
{
lean_object* v_unused_283_; 
v_unused_283_ = lean_ctor_get(v_val_173_, 1);
lean_dec(v_unused_283_);
v___x_219_ = v_val_173_;
v_isShared_220_ = v_isSharedCheck_282_;
goto v_resetjp_218_;
}
else
{
lean_inc(v_fst_217_);
lean_dec(v_val_173_);
v___x_219_ = lean_box(0);
v_isShared_220_ = v_isSharedCheck_282_;
goto v_resetjp_218_;
}
v_resetjp_218_:
{
lean_object* v_fst_221_; lean_object* v___x_223_; uint8_t v_isShared_224_; uint8_t v_isSharedCheck_280_; 
v_fst_221_ = lean_ctor_get(v_snd_177_, 0);
v_isSharedCheck_280_ = !lean_is_exclusive(v_snd_177_);
if (v_isSharedCheck_280_ == 0)
{
lean_object* v_unused_281_; 
v_unused_281_ = lean_ctor_get(v_snd_177_, 1);
lean_dec(v_unused_281_);
v___x_223_ = v_snd_177_;
v_isShared_224_ = v_isSharedCheck_280_;
goto v_resetjp_222_;
}
else
{
lean_inc(v_fst_221_);
lean_dec(v_snd_177_);
v___x_223_ = lean_box(0);
v_isShared_224_ = v_isSharedCheck_280_;
goto v_resetjp_222_;
}
v_resetjp_222_:
{
lean_object* v_fst_225_; lean_object* v_snd_226_; lean_object* v___x_228_; uint8_t v_isShared_229_; uint8_t v_isSharedCheck_279_; 
v_fst_225_ = lean_ctor_get(v_snd_178_, 0);
v_snd_226_ = lean_ctor_get(v_snd_178_, 1);
v_isSharedCheck_279_ = !lean_is_exclusive(v_snd_178_);
if (v_isSharedCheck_279_ == 0)
{
v___x_228_ = v_snd_178_;
v_isShared_229_ = v_isSharedCheck_279_;
goto v_resetjp_227_;
}
else
{
lean_inc(v_snd_226_);
lean_inc(v_fst_225_);
lean_dec(v_snd_178_);
v___x_228_ = lean_box(0);
v_isShared_229_ = v_isSharedCheck_279_;
goto v_resetjp_227_;
}
v_resetjp_227_:
{
lean_object* v_val_230_; lean_object* v___x_232_; uint8_t v_isShared_233_; uint8_t v_isSharedCheck_278_; 
v_val_230_ = lean_ctor_get(v_stream_166_, 0);
v_isSharedCheck_278_ = !lean_is_exclusive(v_stream_166_);
if (v_isSharedCheck_278_ == 0)
{
v___x_232_ = v_stream_166_;
v_isShared_233_ = v_isSharedCheck_278_;
goto v_resetjp_231_;
}
else
{
lean_inc(v_val_230_);
lean_dec(v_stream_166_);
v___x_232_ = lean_box(0);
v_isShared_233_ = v_isSharedCheck_278_;
goto v_resetjp_231_;
}
v_resetjp_231_:
{
lean_object* v___y_235_; lean_object* v___y_236_; lean_object* v___x_256_; lean_object* v___y_258_; lean_object* v___y_259_; lean_object* v___y_267_; lean_object* v___y_269_; 
v___x_256_ = lp_TensorEngine_TensorEngine_Rules_Streams_find(v_S_154_, v_val_230_);
if (lean_obj_tag(v___x_256_) == 0)
{
goto v___jp_274_;
}
else
{
lean_object* v_val_275_; 
v_val_275_ = lean_ctor_get(v___x_256_, 0);
lean_inc(v_val_275_);
if (lean_obj_tag(v_val_275_) == 0)
{
goto v___jp_274_;
}
else
{
lean_object* v_val_276_; lean_object* v___x_277_; 
v_val_276_ = lean_ctor_get(v_val_275_, 0);
lean_inc(v_val_276_);
lean_dec_ref_known(v_val_275_, 1);
v___x_277_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_277_, 0, v_val_276_);
lean_ctor_set(v___x_277_, 1, v___x_167_);
v___y_269_ = v___x_277_;
goto v___jp_268_;
}
}
v___jp_234_:
{
lean_object* v___x_237_; lean_object* v___x_239_; 
v___x_237_ = lean_box(0);
if (v_isShared_229_ == 0)
{
lean_ctor_set(v___x_228_, 1, v___y_236_);
lean_ctor_set(v___x_228_, 0, v___x_237_);
v___x_239_ = v___x_228_;
goto v_reusejp_238_;
}
else
{
lean_object* v_reuseFailAlloc_255_; 
v_reuseFailAlloc_255_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_255_, 0, v___x_237_);
lean_ctor_set(v_reuseFailAlloc_255_, 1, v___y_236_);
v___x_239_ = v_reuseFailAlloc_255_;
goto v_reusejp_238_;
}
v_reusejp_238_:
{
lean_object* v___x_241_; 
if (v_isShared_224_ == 0)
{
lean_ctor_set(v___x_223_, 1, v___x_239_);
lean_ctor_set(v___x_223_, 0, v___x_237_);
v___x_241_ = v___x_223_;
goto v_reusejp_240_;
}
else
{
lean_object* v_reuseFailAlloc_254_; 
v_reuseFailAlloc_254_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_254_, 0, v___x_237_);
lean_ctor_set(v_reuseFailAlloc_254_, 1, v___x_239_);
v___x_241_ = v_reuseFailAlloc_254_;
goto v_reusejp_240_;
}
v_reusejp_240_:
{
lean_object* v___x_243_; 
if (v_isShared_220_ == 0)
{
lean_ctor_set(v___x_219_, 1, v___x_241_);
v___x_243_ = v___x_219_;
goto v_reusejp_242_;
}
else
{
lean_object* v_reuseFailAlloc_253_; 
v_reuseFailAlloc_253_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_253_, 0, v_fst_217_);
lean_ctor_set(v_reuseFailAlloc_253_, 1, v___x_241_);
v___x_243_ = v_reuseFailAlloc_253_;
goto v_reusejp_242_;
}
v_reusejp_242_:
{
lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_248_; 
v___x_244_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_244_, 0, v___x_243_);
lean_ctor_set(v___x_244_, 1, v___x_167_);
v___x_245_ = l_List_appendTR___redArg(v_fst_157_, v___x_244_);
v___x_246_ = lp_TensorEngine_TensorEngine_Rules_Streams_set(v_snd_158_, v_val_230_, v___y_235_);
if (v_isShared_161_ == 0)
{
lean_ctor_set(v___x_160_, 1, v___x_246_);
lean_ctor_set(v___x_160_, 0, v___x_245_);
v___x_248_ = v___x_160_;
goto v_reusejp_247_;
}
else
{
lean_object* v_reuseFailAlloc_252_; 
v_reuseFailAlloc_252_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_252_, 0, v___x_245_);
lean_ctor_set(v_reuseFailAlloc_252_, 1, v___x_246_);
v___x_248_ = v_reuseFailAlloc_252_;
goto v_reusejp_247_;
}
v_reusejp_247_:
{
lean_object* v___x_250_; 
if (v_isShared_233_ == 0)
{
lean_ctor_set(v___x_232_, 0, v___x_248_);
v___x_250_ = v___x_232_;
goto v_reusejp_249_;
}
else
{
lean_object* v_reuseFailAlloc_251_; 
v_reuseFailAlloc_251_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_251_, 0, v___x_248_);
v___x_250_ = v_reuseFailAlloc_251_;
goto v_reusejp_249_;
}
v_reusejp_249_:
{
return v___x_250_;
}
}
}
}
}
}
v___jp_257_:
{
lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___x_263_; lean_object* v___x_264_; 
v___x_260_ = l_List_appendTR___redArg(v_fst_221_, v_fst_225_);
v___x_261_ = l_List_appendTR___redArg(v___x_260_, v_snd_226_);
v___x_262_ = l_List_appendTR___redArg(v___x_261_, v___y_258_);
v___x_263_ = l_List_appendTR___redArg(v___x_262_, v___y_259_);
v___x_264_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v___x_263_);
if (lean_obj_tag(v___x_256_) == 0)
{
lean_inc(v___x_264_);
v___y_235_ = v___x_264_;
v___y_236_ = v___x_264_;
goto v___jp_234_;
}
else
{
lean_object* v_val_265_; 
v_val_265_ = lean_ctor_get(v___x_256_, 0);
lean_inc(v_val_265_);
lean_dec_ref_known(v___x_256_, 1);
v___y_235_ = v___x_264_;
v___y_236_ = v_val_265_;
goto v___jp_234_;
}
}
v___jp_266_:
{
v___y_258_ = v___y_267_;
v___y_259_ = v___x_167_;
goto v___jp_257_;
}
v___jp_268_:
{
lean_object* v___x_270_; 
v___x_270_ = lp_TensorEngine_TensorEngine_Rules_Streams_find(v_snd_158_, v_val_230_);
if (lean_obj_tag(v___x_270_) == 0)
{
v___y_267_ = v___y_269_;
goto v___jp_266_;
}
else
{
lean_object* v_val_271_; 
v_val_271_ = lean_ctor_get(v___x_270_, 0);
lean_inc(v_val_271_);
lean_dec_ref_known(v___x_270_, 1);
if (lean_obj_tag(v_val_271_) == 0)
{
v___y_267_ = v___y_269_;
goto v___jp_266_;
}
else
{
lean_object* v_val_272_; lean_object* v___x_273_; 
v_val_272_ = lean_ctor_get(v_val_271_, 0);
lean_inc(v_val_272_);
lean_dec_ref_known(v_val_271_, 1);
v___x_273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_273_, 0, v_val_272_);
lean_ctor_set(v___x_273_, 1, v___x_167_);
v___y_258_ = v___y_269_;
v___y_259_ = v___x_273_;
goto v___jp_257_;
}
}
}
v___jp_274_:
{
v___y_269_ = v___x_167_;
goto v___jp_268_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweepOp___boxed(lean_object* v_strict_286_, lean_object* v_S_287_, lean_object* v_st_288_, lean_object* v_o_289_){
_start:
{
uint8_t v_strict_boxed_290_; lean_object* v_res_291_; 
v_strict_boxed_290_ = lean_unbox(v_strict_286_);
v_res_291_ = lp_TensorEngine_TensorEngine_Rules_sweepOp(v_strict_boxed_290_, v_S_287_, v_st_288_, v_o_289_);
lean_dec(v_S_287_);
return v_res_291_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0(uint8_t v_strict_292_, lean_object* v_S_293_, lean_object* v_x_294_, lean_object* v_x_295_){
_start:
{
if (lean_obj_tag(v_x_295_) == 0)
{
lean_object* v___x_296_; 
v___x_296_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_296_, 0, v_x_294_);
return v___x_296_;
}
else
{
lean_object* v_head_297_; lean_object* v_tail_298_; lean_object* v___x_299_; 
v_head_297_ = lean_ctor_get(v_x_295_, 0);
lean_inc(v_head_297_);
v_tail_298_ = lean_ctor_get(v_x_295_, 1);
lean_inc(v_tail_298_);
lean_dec_ref_known(v_x_295_, 2);
v___x_299_ = lp_TensorEngine_TensorEngine_Rules_sweepOp(v_strict_292_, v_S_293_, v_x_294_, v_head_297_);
if (lean_obj_tag(v___x_299_) == 0)
{
lean_dec(v_tail_298_);
return v___x_299_;
}
else
{
lean_object* v_val_300_; 
v_val_300_ = lean_ctor_get(v___x_299_, 0);
lean_inc(v_val_300_);
lean_dec_ref_known(v___x_299_, 1);
v_x_294_ = v_val_300_;
v_x_295_ = v_tail_298_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0___boxed(lean_object* v_strict_302_, lean_object* v_S_303_, lean_object* v_x_304_, lean_object* v_x_305_){
_start:
{
uint8_t v_strict_boxed_306_; lean_object* v_res_307_; 
v_strict_boxed_306_ = lean_unbox(v_strict_302_);
v_res_307_ = lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0(v_strict_boxed_306_, v_S_303_, v_x_304_, v_x_305_);
lean_dec(v_S_303_);
return v_res_307_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweep(uint8_t v_strict_308_, lean_object* v_ops_309_, lean_object* v_env_310_, lean_object* v_S_311_){
_start:
{
lean_object* v___x_312_; lean_object* v___x_313_; 
lean_inc(v_S_311_);
v___x_312_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_312_, 0, v_env_310_);
lean_ctor_set(v___x_312_, 1, v_S_311_);
v___x_313_ = lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_sweep_spec__0(v_strict_308_, v_S_311_, v___x_312_, v_ops_309_);
lean_dec(v_S_311_);
return v___x_313_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sweep___boxed(lean_object* v_strict_314_, lean_object* v_ops_315_, lean_object* v_env_316_, lean_object* v_S_317_){
_start:
{
uint8_t v_strict_boxed_318_; lean_object* v_res_319_; 
v_strict_boxed_318_ = lean_unbox(v_strict_314_);
v_res_319_ = lp_TensorEngine_TensorEngine_Rules_sweep(v_strict_boxed_318_, v_ops_315_, v_env_316_, v_S_317_);
return v_res_319_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0(lean_object* v_x_320_, lean_object* v_x_321_){
_start:
{
if (lean_obj_tag(v_x_320_) == 0)
{
if (lean_obj_tag(v_x_321_) == 0)
{
uint8_t v___x_322_; 
v___x_322_ = 1;
return v___x_322_;
}
else
{
uint8_t v___x_323_; 
v___x_323_ = 0;
return v___x_323_;
}
}
else
{
if (lean_obj_tag(v_x_321_) == 0)
{
uint8_t v___x_324_; 
v___x_324_ = 0;
return v___x_324_;
}
else
{
lean_object* v_val_325_; lean_object* v_val_326_; uint8_t v___x_327_; 
v_val_325_ = lean_ctor_get(v_x_320_, 0);
v_val_326_ = lean_ctor_get(v_x_321_, 0);
v___x_327_ = lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(v_val_325_, v_val_326_);
return v___x_327_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0___boxed(lean_object* v_x_328_, lean_object* v_x_329_){
_start:
{
uint8_t v_res_330_; lean_object* v_r_331_; 
v_res_330_ = lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0(v_x_328_, v_x_329_);
lean_dec(v_x_329_);
lean_dec(v_x_328_);
v_r_331_ = lean_box(v_res_330_);
return v_r_331_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0(lean_object* v_x_332_, lean_object* v_x_333_){
_start:
{
if (lean_obj_tag(v_x_332_) == 0)
{
if (lean_obj_tag(v_x_333_) == 0)
{
uint8_t v___x_334_; 
v___x_334_ = 1;
return v___x_334_;
}
else
{
uint8_t v___x_335_; 
v___x_335_ = 0;
return v___x_335_;
}
}
else
{
if (lean_obj_tag(v_x_333_) == 0)
{
uint8_t v___x_336_; 
v___x_336_ = 0;
return v___x_336_;
}
else
{
lean_object* v_head_337_; lean_object* v_tail_338_; lean_object* v_head_339_; lean_object* v_tail_340_; uint8_t v___y_342_; lean_object* v_fst_344_; lean_object* v_snd_345_; lean_object* v_fst_346_; lean_object* v_snd_347_; uint8_t v___x_348_; 
v_head_337_ = lean_ctor_get(v_x_332_, 0);
v_tail_338_ = lean_ctor_get(v_x_332_, 1);
v_head_339_ = lean_ctor_get(v_x_333_, 0);
v_tail_340_ = lean_ctor_get(v_x_333_, 1);
v_fst_344_ = lean_ctor_get(v_head_337_, 0);
v_snd_345_ = lean_ctor_get(v_head_337_, 1);
v_fst_346_ = lean_ctor_get(v_head_339_, 0);
v_snd_347_ = lean_ctor_get(v_head_339_, 1);
v___x_348_ = lean_string_dec_eq(v_fst_344_, v_fst_346_);
if (v___x_348_ == 0)
{
v___y_342_ = v___x_348_;
goto v___jp_341_;
}
else
{
uint8_t v___x_349_; 
v___x_349_ = lp_TensorEngine_Option_instBEq_beq___at___00List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0_spec__0(v_snd_345_, v_snd_347_);
v___y_342_ = v___x_349_;
goto v___jp_341_;
}
v___jp_341_:
{
if (v___y_342_ == 0)
{
return v___y_342_;
}
else
{
v_x_332_ = v_tail_338_;
v_x_333_ = v_tail_340_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0___boxed(lean_object* v_x_350_, lean_object* v_x_351_){
_start:
{
uint8_t v_res_352_; lean_object* v_r_353_; 
v_res_352_ = lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0(v_x_350_, v_x_351_);
lean_dec(v_x_351_);
lean_dec(v_x_350_);
v_r_353_ = lean_box(v_res_352_);
return v_r_353_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evaluateStreams(uint8_t v_strict_354_, lean_object* v_ops_355_, lean_object* v_env_356_, lean_object* v_x_357_, lean_object* v_x_358_, lean_object* v_x_359_){
_start:
{
lean_object* v_zero_360_; uint8_t v_isZero_361_; 
v_zero_360_ = lean_unsigned_to_nat(0u);
v_isZero_361_ = lean_nat_dec_eq(v_x_357_, v_zero_360_);
if (v_isZero_361_ == 1)
{
uint8_t v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; lean_object* v___x_367_; 
lean_dec(v_x_357_);
lean_dec(v_ops_355_);
v___x_362_ = 0;
v___x_363_ = lean_box(v___x_362_);
v___x_364_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_364_, 0, v___x_363_);
lean_ctor_set(v___x_364_, 1, v_x_359_);
v___x_365_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_365_, 0, v_x_358_);
lean_ctor_set(v___x_365_, 1, v___x_364_);
v___x_366_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_366_, 0, v_env_356_);
lean_ctor_set(v___x_366_, 1, v___x_365_);
v___x_367_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_367_, 0, v___x_366_);
return v___x_367_;
}
else
{
lean_object* v___x_368_; 
lean_inc(v_x_358_);
lean_inc(v_env_356_);
lean_inc(v_ops_355_);
v___x_368_ = lp_TensorEngine_TensorEngine_Rules_sweep(v_strict_354_, v_ops_355_, v_env_356_, v_x_358_);
if (lean_obj_tag(v___x_368_) == 0)
{
lean_object* v___x_369_; 
lean_dec(v_x_359_);
lean_dec(v_x_358_);
lean_dec(v_x_357_);
lean_dec(v_env_356_);
lean_dec(v_ops_355_);
v___x_369_ = lean_box(0);
return v___x_369_;
}
else
{
lean_object* v_val_370_; lean_object* v___x_372_; uint8_t v_isShared_373_; uint8_t v_isSharedCheck_407_; 
v_val_370_ = lean_ctor_get(v___x_368_, 0);
v_isSharedCheck_407_ = !lean_is_exclusive(v___x_368_);
if (v_isSharedCheck_407_ == 0)
{
v___x_372_ = v___x_368_;
v_isShared_373_ = v_isSharedCheck_407_;
goto v_resetjp_371_;
}
else
{
lean_inc(v_val_370_);
lean_dec(v___x_368_);
v___x_372_ = lean_box(0);
v_isShared_373_ = v_isSharedCheck_407_;
goto v_resetjp_371_;
}
v_resetjp_371_:
{
lean_object* v_fst_374_; lean_object* v_snd_375_; lean_object* v___x_377_; uint8_t v_isShared_378_; uint8_t v_isSharedCheck_406_; 
v_fst_374_ = lean_ctor_get(v_val_370_, 0);
v_snd_375_ = lean_ctor_get(v_val_370_, 1);
v_isSharedCheck_406_ = !lean_is_exclusive(v_val_370_);
if (v_isSharedCheck_406_ == 0)
{
v___x_377_ = v_val_370_;
v_isShared_378_ = v_isSharedCheck_406_;
goto v_resetjp_376_;
}
else
{
lean_inc(v_snd_375_);
lean_inc(v_fst_374_);
lean_dec(v_val_370_);
v___x_377_ = lean_box(0);
v_isShared_378_ = v_isSharedCheck_406_;
goto v_resetjp_376_;
}
v_resetjp_376_:
{
uint8_t v___x_379_; 
v___x_379_ = lp_TensorEngine_List_beq___at___00TensorEngine_Rules_evaluateStreams_spec__0(v_snd_375_, v_x_358_);
if (v___x_379_ == 0)
{
lean_object* v_one_380_; lean_object* v_n_381_; uint8_t v___x_382_; 
lean_dec(v_x_358_);
v_one_380_ = lean_unsigned_to_nat(1u);
v_n_381_ = lean_nat_sub(v_x_357_, v_one_380_);
lean_dec(v_x_357_);
v___x_382_ = lean_nat_dec_eq(v_n_381_, v_zero_360_);
if (v___x_382_ == 0)
{
lean_object* v___x_383_; 
lean_del_object(v___x_377_);
lean_dec(v_fst_374_);
lean_del_object(v___x_372_);
v___x_383_ = lean_nat_add(v_x_359_, v_one_380_);
lean_dec(v_x_359_);
v_x_357_ = v_n_381_;
v_x_358_ = v_snd_375_;
v_x_359_ = v___x_383_;
goto _start;
}
else
{
lean_object* v___x_385_; lean_object* v___x_386_; lean_object* v___x_388_; 
lean_dec(v_n_381_);
lean_dec(v_env_356_);
lean_dec(v_ops_355_);
v___x_385_ = lean_nat_add(v_x_359_, v_one_380_);
lean_dec(v_x_359_);
v___x_386_ = lean_box(v___x_379_);
if (v_isShared_378_ == 0)
{
lean_ctor_set(v___x_377_, 1, v___x_385_);
lean_ctor_set(v___x_377_, 0, v___x_386_);
v___x_388_ = v___x_377_;
goto v_reusejp_387_;
}
else
{
lean_object* v_reuseFailAlloc_394_; 
v_reuseFailAlloc_394_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_394_, 0, v___x_386_);
lean_ctor_set(v_reuseFailAlloc_394_, 1, v___x_385_);
v___x_388_ = v_reuseFailAlloc_394_;
goto v_reusejp_387_;
}
v_reusejp_387_:
{
lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_392_; 
v___x_389_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_389_, 0, v_snd_375_);
lean_ctor_set(v___x_389_, 1, v___x_388_);
v___x_390_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_390_, 0, v_fst_374_);
lean_ctor_set(v___x_390_, 1, v___x_389_);
if (v_isShared_373_ == 0)
{
lean_ctor_set(v___x_372_, 0, v___x_390_);
v___x_392_ = v___x_372_;
goto v_reusejp_391_;
}
else
{
lean_object* v_reuseFailAlloc_393_; 
v_reuseFailAlloc_393_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_393_, 0, v___x_390_);
v___x_392_ = v_reuseFailAlloc_393_;
goto v_reusejp_391_;
}
v_reusejp_391_:
{
return v___x_392_;
}
}
}
}
else
{
lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; lean_object* v___x_399_; 
lean_dec(v_snd_375_);
lean_dec(v_x_357_);
lean_dec(v_env_356_);
lean_dec(v_ops_355_);
v___x_395_ = lean_unsigned_to_nat(1u);
v___x_396_ = lean_nat_add(v_x_359_, v___x_395_);
lean_dec(v_x_359_);
v___x_397_ = lean_box(v___x_379_);
if (v_isShared_378_ == 0)
{
lean_ctor_set(v___x_377_, 1, v___x_396_);
lean_ctor_set(v___x_377_, 0, v___x_397_);
v___x_399_ = v___x_377_;
goto v_reusejp_398_;
}
else
{
lean_object* v_reuseFailAlloc_405_; 
v_reuseFailAlloc_405_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_405_, 0, v___x_397_);
lean_ctor_set(v_reuseFailAlloc_405_, 1, v___x_396_);
v___x_399_ = v_reuseFailAlloc_405_;
goto v_reusejp_398_;
}
v_reusejp_398_:
{
lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_403_; 
v___x_400_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_400_, 0, v_x_358_);
lean_ctor_set(v___x_400_, 1, v___x_399_);
v___x_401_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_401_, 0, v_fst_374_);
lean_ctor_set(v___x_401_, 1, v___x_400_);
if (v_isShared_373_ == 0)
{
lean_ctor_set(v___x_372_, 0, v___x_401_);
v___x_403_ = v___x_372_;
goto v_reusejp_402_;
}
else
{
lean_object* v_reuseFailAlloc_404_; 
v_reuseFailAlloc_404_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_404_, 0, v___x_401_);
v___x_403_ = v_reuseFailAlloc_404_;
goto v_reusejp_402_;
}
v_reusejp_402_:
{
return v___x_403_;
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evaluateStreams___boxed(lean_object* v_strict_408_, lean_object* v_ops_409_, lean_object* v_env_410_, lean_object* v_x_411_, lean_object* v_x_412_, lean_object* v_x_413_){
_start:
{
uint8_t v_strict_boxed_414_; lean_object* v_res_415_; 
v_strict_boxed_414_ = lean_unbox(v_strict_408_);
v_res_415_ = lp_TensorEngine_TensorEngine_Rules_evaluateStreams(v_strict_boxed_414_, v_ops_409_, v_env_410_, v_x_411_, v_x_412_, v_x_413_);
return v_res_415_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Graph(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Model(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Values(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Sweep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Graph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Model(builtin);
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
