// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Sweep
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.ChannelBridge public import TensorEngine.Proofs.RuleCheck.SweepHyp public import TensorEngine.Rules.Examples public import TensorEngine.Rules.Sweep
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__3_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__3_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__7_splitter___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__7_splitter(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__1_splitter___redArg(lean_object* v_x_1_, lean_object* v_h__1_2_, lean_object* v_h__2_3_){
_start:
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v___x_4_; lean_object* v___x_5_; 
lean_dec(v_h__2_3_);
v___x_4_ = lean_box(0);
v___x_5_ = lean_apply_1(v_h__1_2_, v___x_4_);
return v___x_5_;
}
else
{
lean_object* v_val_6_; lean_object* v___x_7_; 
lean_dec(v_h__1_2_);
v_val_6_ = lean_ctor_get(v_x_1_, 0);
lean_inc(v_val_6_);
lean_dec_ref_known(v_x_1_, 1);
v___x_7_ = lean_apply_1(v_h__2_3_, v_val_6_);
return v___x_7_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__1_splitter(lean_object* v_motive_8_, lean_object* v_x_9_, lean_object* v_h__1_10_, lean_object* v_h__2_11_){
_start:
{
if (lean_obj_tag(v_x_9_) == 0)
{
lean_object* v___x_12_; lean_object* v___x_13_; 
lean_dec(v_h__2_11_);
v___x_12_ = lean_box(0);
v___x_13_ = lean_apply_1(v_h__1_10_, v___x_12_);
return v___x_13_;
}
else
{
lean_object* v_val_14_; lean_object* v___x_15_; 
lean_dec(v_h__1_10_);
v_val_14_ = lean_ctor_get(v_x_9_, 0);
lean_inc(v_val_14_);
lean_dec_ref_known(v_x_9_, 1);
v___x_15_ = lean_apply_1(v_h__2_11_, v_val_14_);
return v___x_15_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__3_splitter___redArg(lean_object* v_x_16_, lean_object* v_h__1_17_, lean_object* v_h__2_18_){
_start:
{
if (lean_obj_tag(v_x_16_) == 0)
{
lean_object* v___x_19_; lean_object* v___x_20_; 
lean_dec(v_h__1_17_);
v___x_19_ = lean_box(0);
v___x_20_ = lean_apply_1(v_h__2_18_, v___x_19_);
return v___x_20_;
}
else
{
lean_object* v_val_21_; lean_object* v___x_22_; 
lean_dec(v_h__2_18_);
v_val_21_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_val_21_);
lean_dec_ref_known(v_x_16_, 1);
v___x_22_ = lean_apply_1(v_h__1_17_, v_val_21_);
return v___x_22_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__3_splitter(lean_object* v_motive_23_, lean_object* v_x_24_, lean_object* v_h__1_25_, lean_object* v_h__2_26_){
_start:
{
if (lean_obj_tag(v_x_24_) == 0)
{
lean_object* v___x_27_; lean_object* v___x_28_; 
lean_dec(v_h__1_25_);
v___x_27_ = lean_box(0);
v___x_28_ = lean_apply_1(v_h__2_26_, v___x_27_);
return v___x_28_;
}
else
{
lean_object* v_val_29_; lean_object* v___x_30_; 
lean_dec(v_h__2_26_);
v_val_29_ = lean_ctor_get(v_x_24_, 0);
lean_inc(v_val_29_);
lean_dec_ref_known(v_x_24_, 1);
v___x_30_ = lean_apply_1(v_h__1_25_, v_val_29_);
return v___x_30_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___redArg(lean_object* v_x_31_, lean_object* v_x_32_, lean_object* v_x_33_, lean_object* v_h__1_34_, lean_object* v_h__2_35_){
_start:
{
lean_object* v_zero_36_; uint8_t v_isZero_37_; 
v_zero_36_ = lean_unsigned_to_nat(0u);
v_isZero_37_ = lean_nat_dec_eq(v_x_31_, v_zero_36_);
if (v_isZero_37_ == 1)
{
lean_object* v___x_38_; 
lean_dec(v_h__2_35_);
v___x_38_ = lean_apply_2(v_h__1_34_, v_x_32_, v_x_33_);
return v___x_38_;
}
else
{
lean_object* v_one_39_; lean_object* v_n_40_; lean_object* v___x_41_; 
lean_dec(v_h__1_34_);
v_one_39_ = lean_unsigned_to_nat(1u);
v_n_40_ = lean_nat_sub(v_x_31_, v_one_39_);
v___x_41_ = lean_apply_3(v_h__2_35_, v_n_40_, v_x_32_, v_x_33_);
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___redArg___boxed(lean_object* v_x_42_, lean_object* v_x_43_, lean_object* v_x_44_, lean_object* v_h__1_45_, lean_object* v_h__2_46_){
_start:
{
lean_object* v_res_47_; 
v_res_47_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___redArg(v_x_42_, v_x_43_, v_x_44_, v_h__1_45_, v_h__2_46_);
lean_dec(v_x_42_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter(lean_object* v_motive_48_, lean_object* v_x_49_, lean_object* v_x_50_, lean_object* v_x_51_, lean_object* v_h__1_52_, lean_object* v_h__2_53_){
_start:
{
lean_object* v_zero_54_; uint8_t v_isZero_55_; 
v_zero_54_ = lean_unsigned_to_nat(0u);
v_isZero_55_ = lean_nat_dec_eq(v_x_49_, v_zero_54_);
if (v_isZero_55_ == 1)
{
lean_object* v___x_56_; 
lean_dec(v_h__2_53_);
v___x_56_ = lean_apply_2(v_h__1_52_, v_x_50_, v_x_51_);
return v___x_56_;
}
else
{
lean_object* v_one_57_; lean_object* v_n_58_; lean_object* v___x_59_; 
lean_dec(v_h__1_52_);
v_one_57_ = lean_unsigned_to_nat(1u);
v_n_58_ = lean_nat_sub(v_x_49_, v_one_57_);
v___x_59_ = lean_apply_3(v_h__2_53_, v_n_58_, v_x_50_, v_x_51_);
return v___x_59_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter___boxed(lean_object* v_motive_60_, lean_object* v_x_61_, lean_object* v_x_62_, lean_object* v_x_63_, lean_object* v_h__1_64_, lean_object* v_h__2_65_){
_start:
{
lean_object* v_res_66_; 
v_res_66_ = lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_evaluateStreams_match__1_splitter(v_motive_60_, v_x_61_, v_x_62_, v_x_63_, v_h__1_64_, v_h__2_65_);
lean_dec(v_x_61_);
return v_res_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__7_splitter___redArg(lean_object* v_x_67_, lean_object* v_h__1_68_){
_start:
{
lean_object* v_fst_69_; lean_object* v_snd_70_; lean_object* v___x_71_; 
v_fst_69_ = lean_ctor_get(v_x_67_, 0);
lean_inc(v_fst_69_);
v_snd_70_ = lean_ctor_get(v_x_67_, 1);
lean_inc(v_snd_70_);
lean_dec_ref(v_x_67_);
v___x_71_ = lean_apply_2(v_h__1_68_, v_fst_69_, v_snd_70_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_sweepOp_match__7_splitter(lean_object* v_motive_72_, lean_object* v_x_73_, lean_object* v_h__1_74_){
_start:
{
lean_object* v_fst_75_; lean_object* v_snd_76_; lean_object* v___x_77_; 
v_fst_75_ = lean_ctor_get(v_x_73_, 0);
lean_inc(v_fst_75_);
v_snd_76_ = lean_ctor_get(v_x_73_, 1);
lean_inc(v_snd_76_);
lean_dec_ref(v_x_73_);
v___x_77_ = lean_apply_2(v_h__1_74_, v_fst_75_, v_snd_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_nodeRun_match__1_splitter___redArg(lean_object* v_x_78_, lean_object* v_x_79_, lean_object* v_h__1_80_, lean_object* v_h__2_81_){
_start:
{
if (lean_obj_tag(v_x_78_) == 1)
{
if (lean_obj_tag(v_x_79_) == 1)
{
lean_object* v_a_82_; lean_object* v_a_83_; lean_object* v_fst_84_; lean_object* v_snd_85_; lean_object* v_fst_86_; lean_object* v_snd_87_; lean_object* v_snd_88_; lean_object* v_fst_89_; lean_object* v_fst_90_; lean_object* v_snd_91_; lean_object* v___x_92_; 
v_a_82_ = lean_ctor_get(v_x_78_, 0);
lean_inc(v_a_82_);
lean_dec_ref_known(v_x_78_, 1);
lean_dec(v_h__2_81_);
v_a_83_ = lean_ctor_get(v_x_79_, 0);
lean_inc(v_a_83_);
lean_dec_ref_known(v_x_79_, 1);
v_fst_84_ = lean_ctor_get(v_a_83_, 0);
lean_inc(v_fst_84_);
v_snd_85_ = lean_ctor_get(v_fst_84_, 1);
lean_inc(v_snd_85_);
v_fst_86_ = lean_ctor_get(v_a_82_, 0);
lean_inc(v_fst_86_);
v_snd_87_ = lean_ctor_get(v_a_82_, 1);
lean_inc(v_snd_87_);
lean_dec(v_a_82_);
v_snd_88_ = lean_ctor_get(v_a_83_, 1);
lean_inc(v_snd_88_);
lean_dec(v_a_83_);
v_fst_89_ = lean_ctor_get(v_fst_84_, 0);
lean_inc(v_fst_89_);
lean_dec(v_fst_84_);
v_fst_90_ = lean_ctor_get(v_snd_85_, 0);
lean_inc(v_fst_90_);
v_snd_91_ = lean_ctor_get(v_snd_85_, 1);
lean_inc(v_snd_91_);
lean_dec(v_snd_85_);
v___x_92_ = lean_apply_6(v_h__1_80_, v_fst_86_, v_snd_87_, v_fst_89_, v_fst_90_, v_snd_91_, v_snd_88_);
return v___x_92_;
}
else
{
lean_object* v___x_93_; 
lean_dec(v_h__1_80_);
v___x_93_ = lean_apply_3(v_h__2_81_, v_x_78_, v_x_79_, lean_box(0));
return v___x_93_;
}
}
else
{
lean_object* v___x_94_; 
lean_dec(v_h__1_80_);
v___x_94_ = lean_apply_3(v_h__2_81_, v_x_78_, v_x_79_, lean_box(0));
return v___x_94_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_nodeRun_match__1_splitter(lean_object* v_motive_95_, lean_object* v_x_96_, lean_object* v_x_97_, lean_object* v_h__1_98_, lean_object* v_h__2_99_){
_start:
{
if (lean_obj_tag(v_x_96_) == 1)
{
if (lean_obj_tag(v_x_97_) == 1)
{
lean_object* v_a_100_; lean_object* v_a_101_; lean_object* v_fst_102_; lean_object* v_snd_103_; lean_object* v_fst_104_; lean_object* v_snd_105_; lean_object* v_snd_106_; lean_object* v_fst_107_; lean_object* v_fst_108_; lean_object* v_snd_109_; lean_object* v___x_110_; 
v_a_100_ = lean_ctor_get(v_x_96_, 0);
lean_inc(v_a_100_);
lean_dec_ref_known(v_x_96_, 1);
lean_dec(v_h__2_99_);
v_a_101_ = lean_ctor_get(v_x_97_, 0);
lean_inc(v_a_101_);
lean_dec_ref_known(v_x_97_, 1);
v_fst_102_ = lean_ctor_get(v_a_101_, 0);
lean_inc(v_fst_102_);
v_snd_103_ = lean_ctor_get(v_fst_102_, 1);
lean_inc(v_snd_103_);
v_fst_104_ = lean_ctor_get(v_a_100_, 0);
lean_inc(v_fst_104_);
v_snd_105_ = lean_ctor_get(v_a_100_, 1);
lean_inc(v_snd_105_);
lean_dec(v_a_100_);
v_snd_106_ = lean_ctor_get(v_a_101_, 1);
lean_inc(v_snd_106_);
lean_dec(v_a_101_);
v_fst_107_ = lean_ctor_get(v_fst_102_, 0);
lean_inc(v_fst_107_);
lean_dec(v_fst_102_);
v_fst_108_ = lean_ctor_get(v_snd_103_, 0);
lean_inc(v_fst_108_);
v_snd_109_ = lean_ctor_get(v_snd_103_, 1);
lean_inc(v_snd_109_);
lean_dec(v_snd_103_);
v___x_110_ = lean_apply_6(v_h__1_98_, v_fst_104_, v_snd_105_, v_fst_107_, v_fst_108_, v_snd_109_, v_snd_106_);
return v___x_110_;
}
else
{
lean_object* v___x_111_; 
lean_dec(v_h__1_98_);
v___x_111_ = lean_apply_3(v_h__2_99_, v_x_96_, v_x_97_, lean_box(0));
return v___x_111_;
}
}
else
{
lean_object* v___x_112_; 
lean_dec(v_h__1_98_);
v___x_112_ = lean_apply_3(v_h__2_99_, v_x_96_, v_x_97_, lean_box(0));
return v___x_112_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_forwardNode_match__1_splitter___redArg(lean_object* v_x_113_, lean_object* v_h__1_114_, lean_object* v_h__2_115_){
_start:
{
if (lean_obj_tag(v_x_113_) == 0)
{
lean_object* v_a_116_; lean_object* v___x_117_; 
lean_dec(v_h__1_114_);
v_a_116_ = lean_ctor_get(v_x_113_, 0);
lean_inc(v_a_116_);
lean_dec_ref_known(v_x_113_, 1);
v___x_117_ = lean_apply_1(v_h__2_115_, v_a_116_);
return v___x_117_;
}
else
{
lean_object* v_a_118_; lean_object* v_fst_119_; lean_object* v_snd_120_; lean_object* v___x_121_; 
lean_dec(v_h__2_115_);
v_a_118_ = lean_ctor_get(v_x_113_, 0);
lean_inc(v_a_118_);
lean_dec_ref_known(v_x_113_, 1);
v_fst_119_ = lean_ctor_get(v_a_118_, 0);
lean_inc(v_fst_119_);
v_snd_120_ = lean_ctor_get(v_a_118_, 1);
lean_inc(v_snd_120_);
lean_dec(v_a_118_);
v___x_121_ = lean_apply_2(v_h__1_114_, v_fst_119_, v_snd_120_);
return v___x_121_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Sweep_0__TensorEngine_Rules_forwardNode_match__1_splitter(lean_object* v_motive_122_, lean_object* v_x_123_, lean_object* v_h__1_124_, lean_object* v_h__2_125_){
_start:
{
if (lean_obj_tag(v_x_123_) == 0)
{
lean_object* v_a_126_; lean_object* v___x_127_; 
lean_dec(v_h__1_124_);
v_a_126_ = lean_ctor_get(v_x_123_, 0);
lean_inc(v_a_126_);
lean_dec_ref_known(v_x_123_, 1);
v___x_127_ = lean_apply_1(v_h__2_125_, v_a_126_);
return v___x_127_;
}
else
{
lean_object* v_a_128_; lean_object* v_fst_129_; lean_object* v_snd_130_; lean_object* v___x_131_; 
lean_dec(v_h__2_125_);
v_a_128_ = lean_ctor_get(v_x_123_, 0);
lean_inc(v_a_128_);
lean_dec_ref_known(v_x_123_, 1);
v_fst_129_ = lean_ctor_get(v_a_128_, 0);
lean_inc(v_fst_129_);
v_snd_130_ = lean_ctor_get(v_a_128_, 1);
lean_inc(v_snd_130_);
lean_dec(v_a_128_);
v___x_131_ = lean_apply_2(v_h__1_124_, v_fst_129_, v_snd_130_);
return v___x_131_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridge(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepHyp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Examples(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Sweep(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Sweep(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ChannelBridge(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_SweepHyp(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Examples(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Sweep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
