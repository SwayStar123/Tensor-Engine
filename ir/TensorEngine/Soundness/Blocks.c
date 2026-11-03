// Lean compiler output
// Module: TensorEngine.Soundness.Blocks
// Imports: public import Init public meta import Init public import Mathlib.Probability.ProductMeasure public import TensorEngine.Proofs.Programs.Stability.OpNorm public import TensorEngine.Soundness.Rates public import TensorEngine.Soundness.RatesBasic public import TensorEngine.Soundness.Vec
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
lean_object* lp_mathlib_Fin_snoc___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
lean_object* lp_mathlib_Equiv_piCongrLeft___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_sumAssoc(lean_object*, lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* l_Sum_elim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Sum_elim___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_symm___redArg(lean_object*);
lean_object* lp_mathlib_Equiv_sumPiEquivProdPi(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Equiv_trans___redArg(lean_object*, lean_object*);
lean_object* l_Fin_lastCases___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__2(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_resp___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_resp(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_splitOut_spec__0___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_splitOut_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_splitOut_spec__1(lean_object*);
static lean_once_cell_t lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2;
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_splitOut_spec__3(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg___lam__0(lean_object* v_i_1_, lean_object* v_z_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v_i_1_);
lean_ctor_set(v___x_4_, 1, v_a_3_);
v___x_5_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_5_, 0, v___x_4_);
v___x_6_ = lean_apply_1(v_z_2_, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg(lean_object* v_d_7_, lean_object* v_z_8_, lean_object* v_i_9_, lean_object* v_i_10_){
_start:
{
lean_object* v___f_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
lean_inc(v_z_8_);
lean_inc(v_i_9_);
v___f_11_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg___lam__0), 3, 2);
lean_closure_set(v___f_11_, 0, v_i_9_);
lean_closure_set(v___f_11_, 1, v_z_8_);
v___x_12_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_12_, 0, v_i_9_);
v___x_13_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
v___x_14_ = lean_apply_1(v_z_8_, v___x_13_);
v___x_15_ = lp_mathlib_Fin_snoc___redArg(v_d_7_, v___f_11_, v___x_14_, v_i_10_);
lean_dec(v___x_14_);
return v___x_15_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg___boxed(lean_object* v_d_16_, lean_object* v_z_17_, lean_object* v_i_18_, lean_object* v_i_19_){
_start:
{
lean_object* v_res_20_; 
v_res_20_ = lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg(v_d_16_, v_z_17_, v_i_18_, v_i_19_);
lean_dec(v_d_16_);
return v_res_20_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf(lean_object* v_d_21_, lean_object* v_n_22_, lean_object* v_z_23_, lean_object* v_i_24_, lean_object* v_i_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_TensorEngine_TensorEngine_Soundness_rowsOf___redArg(v_d_21_, v_z_23_, v_i_24_, v_i_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_rowsOf___boxed(lean_object* v_d_27_, lean_object* v_n_28_, lean_object* v_z_29_, lean_object* v_i_30_, lean_object* v_i_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Soundness_rowsOf(v_d_27_, v_n_28_, v_z_29_, v_i_30_, v_i_31_);
lean_dec(v_n_28_);
lean_dec(v_d_27_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__0(lean_object* v_d_33_, lean_object* v_x_34_){
_start:
{
if (lean_obj_tag(v_x_34_) == 0)
{
lean_object* v_val_35_; lean_object* v_fst_36_; lean_object* v_snd_37_; lean_object* v___x_39_; uint8_t v_isShared_40_; uint8_t v_isSharedCheck_44_; 
lean_dec(v_d_33_);
v_val_35_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_val_35_);
lean_dec_ref_known(v_x_34_, 1);
v_fst_36_ = lean_ctor_get(v_val_35_, 0);
v_snd_37_ = lean_ctor_get(v_val_35_, 1);
v_isSharedCheck_44_ = !lean_is_exclusive(v_val_35_);
if (v_isSharedCheck_44_ == 0)
{
v___x_39_ = v_val_35_;
v_isShared_40_ = v_isSharedCheck_44_;
goto v_resetjp_38_;
}
else
{
lean_inc(v_snd_37_);
lean_inc(v_fst_36_);
lean_dec(v_val_35_);
v___x_39_ = lean_box(0);
v_isShared_40_ = v_isSharedCheck_44_;
goto v_resetjp_38_;
}
v_resetjp_38_:
{
lean_object* v___x_42_; 
if (v_isShared_40_ == 0)
{
v___x_42_ = v___x_39_;
goto v_reusejp_41_;
}
else
{
lean_object* v_reuseFailAlloc_43_; 
v_reuseFailAlloc_43_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_43_, 0, v_fst_36_);
lean_ctor_set(v_reuseFailAlloc_43_, 1, v_snd_37_);
v___x_42_ = v_reuseFailAlloc_43_;
goto v_reusejp_41_;
}
v_reusejp_41_:
{
return v___x_42_;
}
}
}
else
{
lean_object* v_val_45_; lean_object* v_val_46_; lean_object* v___x_47_; 
v_val_45_ = lean_ctor_get(v_x_34_, 0);
lean_inc(v_val_45_);
lean_dec_ref_known(v_x_34_, 1);
v_val_46_ = lean_ctor_get(v_val_45_, 0);
lean_inc(v_val_46_);
lean_dec(v_val_45_);
v___x_47_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_47_, 0, v_val_46_);
lean_ctor_set(v___x_47_, 1, v_d_33_);
return v___x_47_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__1(lean_object* v_fst_48_, lean_object* v_a_49_){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; 
v___x_50_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_50_, 0, v_fst_48_);
lean_ctor_set(v___x_50_, 1, v_a_49_);
v___x_51_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_51_, 0, v___x_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__2(lean_object* v_d_52_, lean_object* v_p_53_){
_start:
{
lean_object* v_fst_54_; lean_object* v_snd_55_; lean_object* v___f_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
v_fst_54_ = lean_ctor_get(v_p_53_, 0);
lean_inc_n(v_fst_54_, 2);
v_snd_55_ = lean_ctor_get(v_p_53_, 1);
lean_inc(v_snd_55_);
lean_dec_ref(v_p_53_);
v___f_56_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__1), 2, 1);
lean_closure_set(v___f_56_, 0, v_fst_54_);
v___x_57_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_57_, 0, v_fst_54_);
v___x_58_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
v___x_59_ = l_Fin_lastCases___redArg(v_d_52_, v___x_58_, v___f_56_, v_snd_55_);
lean_dec(v_snd_55_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg(lean_object* v_d_60_){
_start:
{
lean_object* v___f_61_; lean_object* v___f_62_; lean_object* v___x_63_; 
lean_inc(v_d_60_);
v___f_61_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__0), 2, 1);
lean_closure_set(v___f_61_, 0, v_d_60_);
v___f_62_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg___lam__2), 2, 1);
lean_closure_set(v___f_62_, 0, v_d_60_);
v___x_63_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_63_, 0, v___f_61_);
lean_ctor_set(v___x_63_, 1, v___f_62_);
return v___x_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex(lean_object* v_d_64_, lean_object* v_n_65_){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___redArg(v_d_64_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex___boxed(lean_object* v_d_67_, lean_object* v_n_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex(v_d_67_, v_n_68_);
lean_dec(v_n_68_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter___redArg(lean_object* v_x_70_, lean_object* v_h__1_71_, lean_object* v_h__2_72_, lean_object* v_h__3_73_){
_start:
{
if (lean_obj_tag(v_x_70_) == 0)
{
lean_object* v_val_74_; lean_object* v_fst_75_; lean_object* v_snd_76_; lean_object* v___x_77_; 
lean_dec(v_h__3_73_);
lean_dec(v_h__2_72_);
v_val_74_ = lean_ctor_get(v_x_70_, 0);
lean_inc(v_val_74_);
lean_dec_ref_known(v_x_70_, 1);
v_fst_75_ = lean_ctor_get(v_val_74_, 0);
lean_inc(v_fst_75_);
v_snd_76_ = lean_ctor_get(v_val_74_, 1);
lean_inc(v_snd_76_);
lean_dec(v_val_74_);
v___x_77_ = lean_apply_2(v_h__1_71_, v_fst_75_, v_snd_76_);
return v___x_77_;
}
else
{
lean_object* v_val_78_; 
lean_dec(v_h__1_71_);
v_val_78_ = lean_ctor_get(v_x_70_, 0);
lean_inc(v_val_78_);
lean_dec_ref_known(v_x_70_, 1);
if (lean_obj_tag(v_val_78_) == 0)
{
lean_object* v_val_79_; lean_object* v_snd_80_; lean_object* v_fst_81_; lean_object* v_fst_82_; lean_object* v_snd_83_; lean_object* v___x_84_; 
lean_dec(v_h__3_73_);
v_val_79_ = lean_ctor_get(v_val_78_, 0);
lean_inc(v_val_79_);
lean_dec_ref_known(v_val_78_, 1);
v_snd_80_ = lean_ctor_get(v_val_79_, 1);
lean_inc(v_snd_80_);
v_fst_81_ = lean_ctor_get(v_val_79_, 0);
lean_inc(v_fst_81_);
lean_dec(v_val_79_);
v_fst_82_ = lean_ctor_get(v_snd_80_, 0);
lean_inc(v_fst_82_);
v_snd_83_ = lean_ctor_get(v_snd_80_, 1);
lean_inc(v_snd_83_);
lean_dec(v_snd_80_);
v___x_84_ = lean_apply_3(v_h__2_72_, v_fst_81_, v_fst_82_, v_snd_83_);
return v___x_84_;
}
else
{
lean_object* v_val_85_; lean_object* v___x_86_; 
lean_dec(v_h__2_72_);
v_val_85_ = lean_ctor_get(v_val_78_, 0);
lean_inc(v_val_85_);
lean_dec_ref_known(v_val_78_, 1);
v___x_86_ = lean_apply_1(v_h__3_73_, v_val_85_);
return v___x_86_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter(lean_object* v_d_87_, lean_object* v_n_88_, lean_object* v_motive_89_, lean_object* v_x_90_, lean_object* v_h__1_91_, lean_object* v_h__2_92_, lean_object* v_h__3_93_){
_start:
{
if (lean_obj_tag(v_x_90_) == 0)
{
lean_object* v_val_94_; lean_object* v_fst_95_; lean_object* v_snd_96_; lean_object* v___x_97_; 
lean_dec(v_h__3_93_);
lean_dec(v_h__2_92_);
v_val_94_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_val_94_);
lean_dec_ref_known(v_x_90_, 1);
v_fst_95_ = lean_ctor_get(v_val_94_, 0);
lean_inc(v_fst_95_);
v_snd_96_ = lean_ctor_get(v_val_94_, 1);
lean_inc(v_snd_96_);
lean_dec(v_val_94_);
v___x_97_ = lean_apply_2(v_h__1_91_, v_fst_95_, v_snd_96_);
return v___x_97_;
}
else
{
lean_object* v_val_98_; 
lean_dec(v_h__1_91_);
v_val_98_ = lean_ctor_get(v_x_90_, 0);
lean_inc(v_val_98_);
lean_dec_ref_known(v_x_90_, 1);
if (lean_obj_tag(v_val_98_) == 0)
{
lean_object* v_val_99_; lean_object* v_snd_100_; lean_object* v_fst_101_; lean_object* v_fst_102_; lean_object* v_snd_103_; lean_object* v___x_104_; 
lean_dec(v_h__3_93_);
v_val_99_ = lean_ctor_get(v_val_98_, 0);
lean_inc(v_val_99_);
lean_dec_ref_known(v_val_98_, 1);
v_snd_100_ = lean_ctor_get(v_val_99_, 1);
lean_inc(v_snd_100_);
v_fst_101_ = lean_ctor_get(v_val_99_, 0);
lean_inc(v_fst_101_);
lean_dec(v_val_99_);
v_fst_102_ = lean_ctor_get(v_snd_100_, 0);
lean_inc(v_fst_102_);
v_snd_103_ = lean_ctor_get(v_snd_100_, 1);
lean_inc(v_snd_103_);
lean_dec(v_snd_100_);
v___x_104_ = lean_apply_3(v_h__2_92_, v_fst_101_, v_fst_102_, v_snd_103_);
return v___x_104_;
}
else
{
lean_object* v_val_105_; lean_object* v___x_106_; 
lean_dec(v_h__2_92_);
v_val_105_ = lean_ctor_get(v_val_98_, 0);
lean_inc(v_val_105_);
lean_dec_ref_known(v_val_98_, 1);
v___x_106_ = lean_apply_1(v_h__3_93_, v_val_105_);
return v___x_106_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter___boxed(lean_object* v_d_107_, lean_object* v_n_108_, lean_object* v_motive_109_, lean_object* v_x_110_, lean_object* v_h__1_111_, lean_object* v_h__2_112_, lean_object* v_h__3_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_rowIndex_match__1_splitter(v_d_107_, v_n_108_, v_motive_109_, v_x_110_, v_h__1_111_, v_h__2_112_, v_h__3_113_);
lean_dec(v_n_108_);
lean_dec(v_d_107_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter___redArg(lean_object* v_x_115_, lean_object* v_h__1_116_, lean_object* v_h__2_117_, lean_object* v_h__3_118_){
_start:
{
if (lean_obj_tag(v_x_115_) == 0)
{
lean_object* v_val_119_; lean_object* v___x_120_; 
lean_dec(v_h__3_118_);
lean_dec(v_h__2_117_);
v_val_119_ = lean_ctor_get(v_x_115_, 0);
lean_inc(v_val_119_);
lean_dec_ref_known(v_x_115_, 1);
v___x_120_ = lean_apply_1(v_h__1_116_, v_val_119_);
return v___x_120_;
}
else
{
lean_object* v_val_121_; 
lean_dec(v_h__1_116_);
v_val_121_ = lean_ctor_get(v_x_115_, 0);
lean_inc(v_val_121_);
lean_dec_ref_known(v_x_115_, 1);
if (lean_obj_tag(v_val_121_) == 0)
{
lean_object* v_val_122_; lean_object* v_snd_123_; lean_object* v_fst_124_; lean_object* v_fst_125_; lean_object* v_snd_126_; lean_object* v___x_127_; 
lean_dec(v_h__3_118_);
v_val_122_ = lean_ctor_get(v_val_121_, 0);
lean_inc(v_val_122_);
lean_dec_ref_known(v_val_121_, 1);
v_snd_123_ = lean_ctor_get(v_val_122_, 1);
lean_inc(v_snd_123_);
v_fst_124_ = lean_ctor_get(v_val_122_, 0);
lean_inc(v_fst_124_);
lean_dec(v_val_122_);
v_fst_125_ = lean_ctor_get(v_snd_123_, 0);
lean_inc(v_fst_125_);
v_snd_126_ = lean_ctor_get(v_snd_123_, 1);
lean_inc(v_snd_126_);
lean_dec(v_snd_123_);
v___x_127_ = lean_apply_3(v_h__2_117_, v_fst_124_, v_fst_125_, v_snd_126_);
return v___x_127_;
}
else
{
lean_object* v_val_128_; lean_object* v___x_129_; 
lean_dec(v_h__2_117_);
v_val_128_ = lean_ctor_get(v_val_121_, 0);
lean_inc(v_val_128_);
lean_dec_ref_known(v_val_121_, 1);
v___x_129_ = lean_apply_1(v_h__3_118_, v_val_128_);
return v___x_129_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter(lean_object* v_k_130_, lean_object* v_d_131_, lean_object* v_n_132_, lean_object* v_motive_133_, lean_object* v_x_134_, lean_object* v_h__1_135_, lean_object* v_h__2_136_, lean_object* v_h__3_137_){
_start:
{
if (lean_obj_tag(v_x_134_) == 0)
{
lean_object* v_val_138_; lean_object* v___x_139_; 
lean_dec(v_h__3_137_);
lean_dec(v_h__2_136_);
v_val_138_ = lean_ctor_get(v_x_134_, 0);
lean_inc(v_val_138_);
lean_dec_ref_known(v_x_134_, 1);
v___x_139_ = lean_apply_1(v_h__1_135_, v_val_138_);
return v___x_139_;
}
else
{
lean_object* v_val_140_; 
lean_dec(v_h__1_135_);
v_val_140_ = lean_ctor_get(v_x_134_, 0);
lean_inc(v_val_140_);
lean_dec_ref_known(v_x_134_, 1);
if (lean_obj_tag(v_val_140_) == 0)
{
lean_object* v_val_141_; lean_object* v_snd_142_; lean_object* v_fst_143_; lean_object* v_fst_144_; lean_object* v_snd_145_; lean_object* v___x_146_; 
lean_dec(v_h__3_137_);
v_val_141_ = lean_ctor_get(v_val_140_, 0);
lean_inc(v_val_141_);
lean_dec_ref_known(v_val_140_, 1);
v_snd_142_ = lean_ctor_get(v_val_141_, 1);
lean_inc(v_snd_142_);
v_fst_143_ = lean_ctor_get(v_val_141_, 0);
lean_inc(v_fst_143_);
lean_dec(v_val_141_);
v_fst_144_ = lean_ctor_get(v_snd_142_, 0);
lean_inc(v_fst_144_);
v_snd_145_ = lean_ctor_get(v_snd_142_, 1);
lean_inc(v_snd_145_);
lean_dec(v_snd_142_);
v___x_146_ = lean_apply_3(v_h__2_136_, v_fst_143_, v_fst_144_, v_snd_145_);
return v___x_146_;
}
else
{
lean_object* v_val_147_; lean_object* v___x_148_; 
lean_dec(v_h__2_136_);
v_val_147_ = lean_ctor_get(v_val_140_, 0);
lean_inc(v_val_147_);
lean_dec_ref_known(v_val_140_, 1);
v___x_148_ = lean_apply_1(v_h__3_137_, v_val_147_);
return v___x_148_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter___boxed(lean_object* v_k_149_, lean_object* v_d_150_, lean_object* v_n_151_, lean_object* v_motive_152_, lean_object* v_x_153_, lean_object* v_h__1_154_, lean_object* v_h__2_155_, lean_object* v_h__3_156_){
_start:
{
lean_object* v_res_157_; 
v_res_157_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_layer_match__1_splitter(v_k_149_, v_d_150_, v_n_151_, v_motive_152_, v_x_153_, v_h__1_154_, v_h__2_155_, v_h__3_156_);
lean_dec(v_n_151_);
lean_dec(v_d_150_);
lean_dec(v_k_149_);
return v_res_157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_resp___lam__0(lean_object* v_w_158_, lean_object* v_x_159_, lean_object* v_a_160_){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___f_163_; 
lean_inc(v_a_160_);
v___x_161_ = lean_apply_1(v_w_158_, v_a_160_);
v___x_162_ = lean_apply_1(v_x_159_, v_a_160_);
v___f_163_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_163_, 0, v___x_161_);
lean_closure_set(v___f_163_, 1, v___x_162_);
return v___f_163_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_resp(lean_object* v_d_164_, lean_object* v_x_165_, lean_object* v_w_166_){
_start:
{
lean_object* v___f_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
v___f_167_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_resp___lam__0), 3, 2);
lean_closure_set(v___f_167_, 0, v_w_166_);
lean_closure_set(v___f_167_, 1, v_x_165_);
v___x_168_ = l_List_finRange(v_d_164_);
v___x_169_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_168_, v___f_167_);
return v___x_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__0(lean_object* v_x_170_, lean_object* v_a_171_){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; 
v___x_172_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_172_, 0, v_a_171_);
v___x_173_ = lean_apply_1(v_x_170_, v___x_172_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__1(lean_object* v_x_174_, lean_object* v_b_175_){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_176_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_176_, 0, v_b_175_);
v___x_177_ = lean_apply_1(v_x_174_, v___x_176_);
return v___x_177_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2(lean_object* v_x_178_){
_start:
{
lean_object* v___x_179_; 
v___x_179_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2___boxed(lean_object* v_x_180_){
_start:
{
lean_object* v_res_181_; 
v_res_181_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__2(v_x_180_);
lean_dec(v_x_180_);
return v_res_181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg(lean_object* v_x_183_, lean_object* v_a_184_){
_start:
{
lean_object* v___f_185_; lean_object* v___f_186_; lean_object* v___f_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
lean_inc(v_x_183_);
v___f_185_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__0), 2, 1);
lean_closure_set(v___f_185_, 0, v_x_183_);
v___f_186_ = lean_alloc_closure((void*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___lam__1), 2, 1);
lean_closure_set(v___f_186_, 0, v_x_183_);
v___f_187_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg___closed__0));
v___x_188_ = lean_alloc_closure((void*)(l_Sum_elim), 6, 5);
lean_closure_set(v___x_188_, 0, lean_box(0));
lean_closure_set(v___x_188_, 1, lean_box(0));
lean_closure_set(v___x_188_, 2, lean_box(0));
lean_closure_set(v___x_188_, 3, v___f_186_);
lean_closure_set(v___x_188_, 4, v___f_187_);
v___x_189_ = l_Sum_elim___redArg(v___f_185_, v___x_188_, v_a_184_);
return v___x_189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend(lean_object* v_k_190_, lean_object* v_d_191_, lean_object* v_n_192_, lean_object* v_x_193_, lean_object* v_a_194_){
_start:
{
lean_object* v___x_195_; 
v___x_195_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___redArg(v_x_193_, v_a_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend___boxed(lean_object* v_k_196_, lean_object* v_d_197_, lean_object* v_n_198_, lean_object* v_x_199_, lean_object* v_a_200_){
_start:
{
lean_object* v_res_201_; 
v_res_201_ = lp_TensorEngine___private_TensorEngine_Soundness_Blocks_0__TensorEngine_Soundness_extend(v_k_196_, v_d_197_, v_n_198_, v_x_199_, v_a_200_);
lean_dec(v_n_198_);
lean_dec(v_d_197_);
lean_dec(v_k_196_);
return v_res_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_splitOut_spec__0___redArg(lean_object* v_f_202_){
_start:
{
lean_object* v___x_203_; 
v___x_203_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_202_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_piCongrLeft___at___00TensorEngine_Soundness_splitOut_spec__0(lean_object* v_00_u03b4_204_, lean_object* v_f_205_){
_start:
{
lean_object* v___x_206_; 
v___x_206_ = lp_mathlib_Equiv_piCongrLeft___redArg(v_f_205_);
return v___x_206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_symm___at___00TensorEngine_Soundness_splitOut_spec__1(lean_object* v_ab_207_){
_start:
{
lean_object* v___x_208_; 
v___x_208_ = lp_mathlib_Equiv_symm___redArg(v_ab_207_);
return v___x_208_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0(void){
_start:
{
lean_object* v___x_209_; 
v___x_209_ = lp_mathlib_Equiv_sumPiEquivProdPi(lean_box(0), lean_box(0), lean_box(0));
return v___x_209_;
}
}
static lean_object* _init_lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2(void){
_start:
{
lean_object* v___x_210_; 
v___x_210_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0, &lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0);
return v___x_210_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_MeasurableEquiv_trans___at___00TensorEngine_Soundness_splitOut_spec__3(lean_object* v_ab_211_, lean_object* v_bc_212_){
_start:
{
lean_object* v___x_213_; 
v___x_213_ = lp_mathlib_Equiv_trans___redArg(v_ab_211_, v_bc_212_);
return v___x_213_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0(void){
_start:
{
lean_object* v___x_214_; 
v___x_214_ = lp_mathlib_Equiv_sumAssoc(lean_box(0), lean_box(0), lean_box(0));
return v___x_214_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1(void){
_start:
{
lean_object* v___x_215_; lean_object* v___x_216_; 
v___x_215_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0, &lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0_once, _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__0);
v___x_216_ = lp_mathlib_Equiv_piCongrLeft___redArg(v___x_215_);
return v___x_216_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2(void){
_start:
{
lean_object* v___x_217_; lean_object* v___x_218_; 
v___x_217_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1, &lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1_once, _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__1);
v___x_218_ = lp_mathlib_Equiv_symm___redArg(v___x_217_);
return v___x_218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3(void){
_start:
{
lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; 
v___x_219_ = lean_obj_once(&lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0, &lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0_once, _init_lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2___closed__0);
v___x_220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2, &lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2_once, _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__2);
v___x_221_ = lp_mathlib_Equiv_trans___redArg(v___x_220_, v___x_219_);
return v___x_221_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut(lean_object* v_k_222_, lean_object* v_d_223_, lean_object* v_n_224_){
_start:
{
lean_object* v___x_225_; 
v___x_225_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3, &lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3_once, _init_lp_TensorEngine_TensorEngine_Soundness_splitOut___closed__3);
return v___x_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_splitOut___boxed(lean_object* v_k_226_, lean_object* v_d_227_, lean_object* v_n_228_){
_start:
{
lean_object* v_res_229_; 
v_res_229_ = lp_TensorEngine_TensorEngine_Soundness_splitOut(v_k_226_, v_d_227_, v_n_228_);
lean_dec(v_n_228_);
lean_dec(v_d_227_);
lean_dec(v_k_226_);
return v_res_229_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_ProductMeasure(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Rates(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_RatesBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Vec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Blocks(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_ProductMeasure(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Stability_OpNorm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Rates(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_RatesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Vec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2 = _init_lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2();
lean_mark_persistent(lp_TensorEngine_MeasurableEquiv_sumPiEquivProdPi___at___00TensorEngine_Soundness_splitOut_spec__2);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
