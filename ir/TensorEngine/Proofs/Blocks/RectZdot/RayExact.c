// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.RectZdot.RayExact
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Blocks.PLx public import TensorEngine.Proofs.Blocks.RectZdot.Ray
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict___redArg(lean_object* v_Ws_1_, lean_object* v_x_2_){
_start:
{
lean_object* v_snd_3_; lean_object* v_fst_4_; lean_object* v___x_6_; uint8_t v_isShared_7_; uint8_t v_isSharedCheck_21_; 
v_snd_3_ = lean_ctor_get(v_x_2_, 1);
v_fst_4_ = lean_ctor_get(v_x_2_, 0);
v_isSharedCheck_21_ = !lean_is_exclusive(v_x_2_);
if (v_isSharedCheck_21_ == 0)
{
v___x_6_ = v_x_2_;
v_isShared_7_ = v_isSharedCheck_21_;
goto v_resetjp_5_;
}
else
{
lean_inc(v_snd_3_);
lean_inc(v_fst_4_);
lean_dec(v_x_2_);
v___x_6_ = lean_box(0);
v_isShared_7_ = v_isSharedCheck_21_;
goto v_resetjp_5_;
}
v_resetjp_5_:
{
lean_object* v_fst_8_; lean_object* v_snd_9_; lean_object* v___x_11_; uint8_t v_isShared_12_; uint8_t v_isSharedCheck_20_; 
v_fst_8_ = lean_ctor_get(v_snd_3_, 0);
v_snd_9_ = lean_ctor_get(v_snd_3_, 1);
v_isSharedCheck_20_ = !lean_is_exclusive(v_snd_3_);
if (v_isSharedCheck_20_ == 0)
{
v___x_11_ = v_snd_3_;
v_isShared_12_ = v_isSharedCheck_20_;
goto v_resetjp_10_;
}
else
{
lean_inc(v_snd_9_);
lean_inc(v_fst_8_);
lean_dec(v_snd_3_);
v___x_11_ = lean_box(0);
v_isShared_12_ = v_isSharedCheck_20_;
goto v_resetjp_10_;
}
v_resetjp_10_:
{
lean_object* v___x_14_; 
if (v_isShared_12_ == 0)
{
v___x_14_ = v___x_11_;
goto v_reusejp_13_;
}
else
{
lean_object* v_reuseFailAlloc_19_; 
v_reuseFailAlloc_19_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_19_, 0, v_fst_8_);
lean_ctor_set(v_reuseFailAlloc_19_, 1, v_snd_9_);
v___x_14_ = v_reuseFailAlloc_19_;
goto v_reusejp_13_;
}
v_reusejp_13_:
{
lean_object* v___x_16_; 
if (v_isShared_7_ == 0)
{
lean_ctor_set(v___x_6_, 1, v___x_14_);
v___x_16_ = v___x_6_;
goto v_reusejp_15_;
}
else
{
lean_object* v_reuseFailAlloc_18_; 
v_reuseFailAlloc_18_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_18_, 0, v_fst_4_);
lean_ctor_set(v_reuseFailAlloc_18_, 1, v___x_14_);
v___x_16_ = v_reuseFailAlloc_18_;
goto v_reusejp_15_;
}
v_reusejp_15_:
{
lean_object* v___x_17_; 
v___x_17_ = lean_apply_1(v_Ws_1_, v___x_16_);
return v___x_17_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict(lean_object* v_P_22_, lean_object* v_n_23_, lean_object* v_N_24_, lean_object* v_hn_25_, lean_object* v_Ws_26_, lean_object* v_x_27_){
_start:
{
lean_object* v___x_28_; 
v___x_28_ = lp_TensorEngine_TensorEngine_Blocks_cRestrict___redArg(v_Ws_26_, v_x_27_);
return v___x_28_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_cRestrict___boxed(lean_object* v_P_29_, lean_object* v_n_30_, lean_object* v_N_31_, lean_object* v_hn_32_, lean_object* v_Ws_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_TensorEngine_Blocks_cRestrict(v_P_29_, v_n_30_, v_N_31_, v_hn_32_, v_Ws_33_, v_x_34_);
lean_dec(v_N_31_);
lean_dec_ref(v_n_30_);
lean_dec_ref(v_P_29_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(lean_object* v_x_36_, lean_object* v_h__1_37_, lean_object* v_h__2_38_){
_start:
{
lean_object* v_zero_39_; uint8_t v_isZero_40_; 
v_zero_39_ = lean_unsigned_to_nat(0u);
v_isZero_40_ = lean_nat_dec_eq(v_x_36_, v_zero_39_);
if (v_isZero_40_ == 1)
{
lean_object* v___x_41_; lean_object* v___x_42_; 
lean_dec(v_h__2_38_);
v___x_41_ = lean_box(0);
v___x_42_ = lean_apply_1(v_h__1_37_, v___x_41_);
return v___x_42_;
}
else
{
lean_object* v_one_43_; lean_object* v_n_44_; lean_object* v___x_45_; 
lean_dec(v_h__1_37_);
v_one_43_ = lean_unsigned_to_nat(1u);
v_n_44_ = lean_nat_sub(v_x_36_, v_one_43_);
v___x_45_ = lean_apply_1(v_h__2_38_, v_n_44_);
return v___x_45_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg___boxed(lean_object* v_x_46_, lean_object* v_h__1_47_, lean_object* v_h__2_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___redArg(v_x_46_, v_h__1_47_, v_h__2_48_);
lean_dec(v_x_46_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(lean_object* v_motive_50_, lean_object* v_x_51_, lean_object* v_h__1_52_, lean_object* v_h__2_53_){
_start:
{
lean_object* v_zero_54_; uint8_t v_isZero_55_; 
v_zero_54_ = lean_unsigned_to_nat(0u);
v_isZero_55_ = lean_nat_dec_eq(v_x_51_, v_zero_54_);
if (v_isZero_55_ == 1)
{
lean_object* v___x_56_; lean_object* v___x_57_; 
lean_dec(v_h__2_53_);
v___x_56_ = lean_box(0);
v___x_57_ = lean_apply_1(v_h__1_52_, v___x_56_);
return v___x_57_;
}
else
{
lean_object* v_one_58_; lean_object* v_n_59_; lean_object* v___x_60_; 
lean_dec(v_h__1_52_);
v_one_58_ = lean_unsigned_to_nat(1u);
v_n_59_ = lean_nat_sub(v_x_51_, v_one_58_);
v___x_60_ = lean_apply_1(v_h__2_53_, v_n_59_);
return v___x_60_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter___boxed(lean_object* v_motive_61_, lean_object* v_x_62_, lean_object* v_h__1_63_, lean_object* v_h__2_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Programs_GenX_gvarsT_match__1_splitter(v_motive_61_, v_x_62_, v_h__1_63_, v_h__2_64_);
lean_dec(v_x_62_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___redArg(lean_object* v_x_66_, lean_object* v_h__1_67_, lean_object* v_h__2_68_){
_start:
{
lean_object* v_zero_69_; uint8_t v_isZero_70_; 
v_zero_69_ = lean_unsigned_to_nat(0u);
v_isZero_70_ = lean_nat_dec_eq(v_x_66_, v_zero_69_);
if (v_isZero_70_ == 1)
{
lean_object* v___x_71_; lean_object* v___x_72_; 
lean_dec(v_h__2_68_);
v___x_71_ = lean_box(0);
v___x_72_ = lean_apply_1(v_h__1_67_, v___x_71_);
return v___x_72_;
}
else
{
lean_object* v_one_73_; lean_object* v_n_74_; lean_object* v___x_75_; 
lean_dec(v_h__1_67_);
v_one_73_ = lean_unsigned_to_nat(1u);
v_n_74_ = lean_nat_sub(v_x_66_, v_one_73_);
v___x_75_ = lean_apply_1(v_h__2_68_, v_n_74_);
return v___x_75_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___redArg___boxed(lean_object* v_x_76_, lean_object* v_h__1_77_, lean_object* v_h__2_78_){
_start:
{
lean_object* v_res_79_; 
v_res_79_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___redArg(v_x_76_, v_h__1_77_, v_h__2_78_);
lean_dec(v_x_76_);
return v_res_79_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter(lean_object* v_motive_80_, lean_object* v_x_81_, lean_object* v_h__1_82_, lean_object* v_h__2_83_){
_start:
{
lean_object* v_zero_84_; uint8_t v_isZero_85_; 
v_zero_84_ = lean_unsigned_to_nat(0u);
v_isZero_85_ = lean_nat_dec_eq(v_x_81_, v_zero_84_);
if (v_isZero_85_ == 1)
{
lean_object* v___x_86_; lean_object* v___x_87_; 
lean_dec(v_h__2_83_);
v___x_86_ = lean_box(0);
v___x_87_ = lean_apply_1(v_h__1_82_, v___x_86_);
return v___x_87_;
}
else
{
lean_object* v_one_88_; lean_object* v_n_89_; lean_object* v___x_90_; 
lean_dec(v_h__1_82_);
v_one_88_ = lean_unsigned_to_nat(1u);
v_n_89_ = lean_nat_sub(v_x_81_, v_one_88_);
v___x_90_ = lean_apply_1(v_h__2_83_, v_n_89_);
return v___x_90_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter___boxed(lean_object* v_motive_91_, lean_object* v_x_92_, lean_object* v_h__1_93_, lean_object* v_h__2_94_){
_start:
{
lean_object* v_res_95_; 
v_res_95_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_cvars_match__1_splitter(v_motive_91_, v_x_92_, v_h__1_93_, v_h__2_94_);
lean_dec(v_x_92_);
return v_res_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___redArg(lean_object* v_x_96_, lean_object* v_h__1_97_, lean_object* v_h__2_98_){
_start:
{
lean_object* v_zero_99_; uint8_t v_isZero_100_; 
v_zero_99_ = lean_unsigned_to_nat(0u);
v_isZero_100_ = lean_nat_dec_eq(v_x_96_, v_zero_99_);
if (v_isZero_100_ == 1)
{
lean_object* v___x_101_; lean_object* v___x_102_; 
lean_dec(v_h__2_98_);
v___x_101_ = lean_box(0);
v___x_102_ = lean_apply_1(v_h__1_97_, v___x_101_);
return v___x_102_;
}
else
{
lean_object* v_one_103_; lean_object* v_n_104_; lean_object* v___x_105_; 
lean_dec(v_h__1_97_);
v_one_103_ = lean_unsigned_to_nat(1u);
v_n_104_ = lean_nat_sub(v_x_96_, v_one_103_);
v___x_105_ = lean_apply_1(v_h__2_98_, v_n_104_);
return v___x_105_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___redArg___boxed(lean_object* v_x_106_, lean_object* v_h__1_107_, lean_object* v_h__2_108_){
_start:
{
lean_object* v_res_109_; 
v_res_109_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___redArg(v_x_106_, v_h__1_107_, v_h__2_108_);
lean_dec(v_x_106_);
return v_res_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter(lean_object* v_motive_110_, lean_object* v_x_111_, lean_object* v_h__1_112_, lean_object* v_h__2_113_){
_start:
{
lean_object* v_zero_114_; uint8_t v_isZero_115_; 
v_zero_114_ = lean_unsigned_to_nat(0u);
v_isZero_115_ = lean_nat_dec_eq(v_x_111_, v_zero_114_);
if (v_isZero_115_ == 1)
{
lean_object* v___x_116_; lean_object* v___x_117_; 
lean_dec(v_h__2_113_);
v___x_116_ = lean_box(0);
v___x_117_ = lean_apply_1(v_h__1_112_, v___x_116_);
return v___x_117_;
}
else
{
lean_object* v_one_118_; lean_object* v_n_119_; lean_object* v___x_120_; 
lean_dec(v_h__1_112_);
v_one_118_ = lean_unsigned_to_nat(1u);
v_n_119_ = lean_nat_sub(v_x_111_, v_one_118_);
v___x_120_ = lean_apply_1(v_h__2_113_, v_n_119_);
return v___x_120_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter___boxed(lean_object* v_motive_121_, lean_object* v_x_122_, lean_object* v_h__1_123_, lean_object* v_h__2_124_){
_start:
{
lean_object* v_res_125_; 
v_res_125_ = lp_TensorEngine___private_TensorEngine_Proofs_Blocks_RectZdot_RayExact_0__TensorEngine_Blocks_bvars_match__1_splitter(v_motive_121_, v_x_122_, v_h__1_123_, v_h__2_124_);
lean_dec(v_x_122_);
return v_res_125_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_Ray(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_RayExact(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_RectZdot_Ray(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
