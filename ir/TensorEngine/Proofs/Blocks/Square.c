// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.Square
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Blocks.Block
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
lean_object* lean_nat_mod(lean_object*, lean_object*);
lean_object* lp_mathlib_finProdFinEquiv___redArg(lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0___boxed, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*1, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1___boxed, .m_arity = 2, .m_num_fixed = 1, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg___lam__0(lean_object* v_D_1_, lean_object* v_w_2_, lean_object* v_a_3_, lean_object* v_b_4_){
_start:
{
lean_object* v___x_5_; lean_object* v_toFun_6_; lean_object* v_toFun_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_17_; 
v___x_5_ = lp_mathlib_finProdFinEquiv___redArg(v_D_1_);
v_toFun_6_ = lean_ctor_get(v___x_5_, 0);
lean_inc(v_toFun_6_);
v_toFun_7_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_17_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_17_ == 0)
{
lean_object* v_unused_18_; 
v_unused_18_ = lean_ctor_get(v___x_5_, 1);
lean_dec(v_unused_18_);
v___x_9_ = v___x_5_;
v_isShared_10_ = v_isSharedCheck_17_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_toFun_7_);
lean_dec(v___x_5_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_17_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___x_12_; 
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 1, v_a_3_);
lean_ctor_set(v___x_9_, 0, v_w_2_);
v___x_12_ = v___x_9_;
goto v_reusejp_11_;
}
else
{
lean_object* v_reuseFailAlloc_16_; 
v_reuseFailAlloc_16_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_16_, 0, v_w_2_);
lean_ctor_set(v_reuseFailAlloc_16_, 1, v_a_3_);
v___x_12_ = v_reuseFailAlloc_16_;
goto v_reusejp_11_;
}
v_reusejp_11_:
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_13_ = lean_apply_1(v_toFun_6_, v___x_12_);
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v___x_13_);
lean_ctor_set(v___x_14_, 1, v_b_4_);
v___x_15_ = lean_apply_1(v_toFun_7_, v___x_14_);
return v___x_15_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg(lean_object* v_D_19_, lean_object* v_M_20_, lean_object* v_dO_21_, lean_object* v_dI_22_, lean_object* v_mat_23_, lean_object* v_tr_24_, lean_object* v_00_u03c3_25_, lean_object* v_00_u03a6_26_, lean_object* v_00_u03a8_27_){
_start:
{
lean_object* v___f_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
lean_inc(v_D_19_);
v___f_28_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg___lam__0), 4, 1);
lean_closure_set(v___f_28_, 0, v_D_19_);
v___x_29_ = lean_nat_mul(v_M_20_, v_D_19_);
v___x_30_ = lean_nat_mul(v___x_29_, v_D_19_);
lean_dec(v_D_19_);
lean_dec(v___x_29_);
v___x_31_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_31_, 0, v_M_20_);
lean_ctor_set(v___x_31_, 1, v_dO_21_);
lean_ctor_set(v___x_31_, 2, v_dI_22_);
lean_ctor_set(v___x_31_, 3, v_mat_23_);
lean_ctor_set(v___x_31_, 4, v_tr_24_);
lean_ctor_set(v___x_31_, 5, v_00_u03c3_25_);
lean_ctor_set(v___x_31_, 6, v_00_u03a6_26_);
lean_ctor_set(v___x_31_, 7, v_00_u03a8_27_);
lean_ctor_set(v___x_31_, 8, v___x_30_);
lean_ctor_set(v___x_31_, 9, v___f_28_);
return v___x_31_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27(lean_object* v_D_32_, lean_object* v_M_33_, lean_object* v_dO_34_, lean_object* v_dI_35_, lean_object* v_mat_36_, lean_object* v_tr_37_, lean_object* v_00_u03c3_38_, lean_object* v_00_u03a6_39_, lean_object* v_00_u03a8_40_, lean_object* v_hD_41_, lean_object* v_hO_42_, lean_object* v_hI_43_){
_start:
{
lean_object* v___f_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
lean_inc(v_D_32_);
v___f_44_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_Spec_mk_x27___redArg___lam__0), 4, 1);
lean_closure_set(v___f_44_, 0, v_D_32_);
v___x_45_ = lean_nat_mul(v_M_33_, v_D_32_);
v___x_46_ = lean_nat_mul(v___x_45_, v_D_32_);
lean_dec(v_D_32_);
lean_dec(v___x_45_);
v___x_47_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_47_, 0, v_M_33_);
lean_ctor_set(v___x_47_, 1, v_dO_34_);
lean_ctor_set(v___x_47_, 2, v_dI_35_);
lean_ctor_set(v___x_47_, 3, v_mat_36_);
lean_ctor_set(v___x_47_, 4, v_tr_37_);
lean_ctor_set(v___x_47_, 5, v_00_u03c3_38_);
lean_ctor_set(v___x_47_, 6, v_00_u03a6_39_);
lean_ctor_set(v___x_47_, 7, v_00_u03a8_40_);
lean_ctor_set(v___x_47_, 8, v___x_46_);
lean_ctor_set(v___x_47_, 9, v___f_44_);
return v___x_47_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0(lean_object* v_w_48_, lean_object* v_x_49_, lean_object* v_x_50_){
_start:
{
lean_inc(v_w_48_);
return v_w_48_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0___boxed(lean_object* v_w_51_, lean_object* v_x_52_, lean_object* v_x_53_){
_start:
{
lean_object* v_res_54_; 
v_res_54_ = lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__0(v_w_51_, v_x_52_, v_x_53_);
lean_dec(v_x_53_);
lean_dec(v_x_52_);
lean_dec(v_w_51_);
return v_res_54_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1(lean_object* v___x_55_, lean_object* v_x_56_){
_start:
{
lean_inc(v___x_55_);
return v___x_55_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1___boxed(lean_object* v___x_57_, lean_object* v_x_58_){
_start:
{
lean_object* v_res_59_; 
v_res_59_ = lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__1(v___x_57_, v_x_58_);
lean_dec(v_x_58_);
lean_dec(v___x_57_);
return v_res_59_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2(lean_object* v___x_60_, lean_object* v_u_61_, lean_object* v_t_62_){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_63_ = lean_unsigned_to_nat(0u);
v___x_64_ = lean_nat_mod(v___x_63_, v___x_60_);
v___x_65_ = lean_apply_2(v_u_61_, v_t_62_, v___x_64_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2___boxed(lean_object* v___x_66_, lean_object* v_u_67_, lean_object* v_t_68_){
_start:
{
lean_object* v_res_69_; 
v_res_69_ = lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2(v___x_66_, v_u_67_, v_t_68_);
lean_dec(v___x_66_);
return v_res_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3(lean_object* v___x_70_, lean_object* v_00_u03c6_71_, lean_object* v_k_72_, lean_object* v_m_73_, lean_object* v_u_74_, lean_object* v_x_75_){
_start:
{
lean_object* v___f_76_; lean_object* v___x_77_; 
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2___boxed), 3, 2);
lean_closure_set(v___f_76_, 0, v___x_70_);
lean_closure_set(v___f_76_, 1, v_u_74_);
v___x_77_ = lean_apply_3(v_00_u03c6_71_, v_k_72_, v_m_73_, v___f_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3___boxed(lean_object* v___x_78_, lean_object* v_00_u03c6_79_, lean_object* v_k_80_, lean_object* v_m_81_, lean_object* v_u_82_, lean_object* v_x_83_){
_start:
{
lean_object* v_res_84_; 
v_res_84_ = lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3(v___x_78_, v_00_u03c6_79_, v_k_80_, v_m_81_, v_u_82_, v_x_83_);
lean_dec(v_x_83_);
return v_res_84_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__5(lean_object* v___x_85_, lean_object* v_00_u03c8_86_, lean_object* v_k_87_, lean_object* v_m_88_, lean_object* v_u_89_){
_start:
{
lean_object* v___f_90_; lean_object* v___x_91_; 
v___f_90_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__2___boxed), 3, 2);
lean_closure_set(v___f_90_, 0, v___x_85_);
lean_closure_set(v___f_90_, 1, v_u_89_);
v___x_91_ = lean_apply_3(v_00_u03c8_86_, v_k_87_, v_m_88_, v___f_90_);
return v___x_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_squareSpec(lean_object* v_M_95_, lean_object* v_mat_96_, lean_object* v_tr_97_, lean_object* v_00_u03c3_98_, lean_object* v_00_u03c6_99_, lean_object* v_00_u03c8_100_){
_start:
{
lean_object* v___f_101_; lean_object* v___x_102_; lean_object* v___f_103_; lean_object* v___f_104_; lean_object* v___f_105_; lean_object* v___x_106_; 
v___f_101_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__0));
v___x_102_ = lean_unsigned_to_nat(1u);
v___f_103_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___closed__1));
v___f_104_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__3___boxed), 6, 2);
lean_closure_set(v___f_104_, 0, v___x_102_);
lean_closure_set(v___f_104_, 1, v_00_u03c6_99_);
v___f_105_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_squareSpec___lam__5), 5, 2);
lean_closure_set(v___f_105_, 0, v___x_102_);
lean_closure_set(v___f_105_, 1, v_00_u03c8_100_);
lean_inc(v_M_95_);
v___x_106_ = lean_alloc_ctor(0, 10, 0);
lean_ctor_set(v___x_106_, 0, v_M_95_);
lean_ctor_set(v___x_106_, 1, v___f_103_);
lean_ctor_set(v___x_106_, 2, v___f_103_);
lean_ctor_set(v___x_106_, 3, v_mat_96_);
lean_ctor_set(v___x_106_, 4, v_tr_97_);
lean_ctor_set(v___x_106_, 5, v_00_u03c3_98_);
lean_ctor_set(v___x_106_, 6, v___f_104_);
lean_ctor_set(v___x_106_, 7, v___f_105_);
lean_ctor_set(v___x_106_, 8, v_M_95_);
lean_ctor_set(v___x_106_, 9, v___f_101_);
return v___x_106_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = lean_unsigned_to_nat(1u);
v___x_108_ = lean_unsigned_to_nat(0u);
v___x_109_ = lean_nat_mod(v___x_108_, v___x_107_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0(lean_object* v_r_110_, lean_object* v_e_111_){
_start:
{
lean_object* v___x_112_; lean_object* v___x_113_; 
v___x_112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0);
v___x_113_ = lean_apply_2(v_r_110_, v_e_111_, v___x_112_);
return v___x_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg(lean_object* v_F_114_, lean_object* v_r_115_){
_start:
{
lean_object* v___f_116_; lean_object* v___x_117_; 
v___f_116_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0), 2, 1);
lean_closure_set(v___f_116_, 0, v_r_115_);
v___x_117_ = lean_apply_1(v_F_114_, v___f_116_);
return v___x_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest(lean_object* v_K_118_, lean_object* v_F_119_, lean_object* v_r_120_){
_start:
{
lean_object* v___x_121_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg(v_F_119_, v_r_120_);
return v___x_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_sqTest___boxed(lean_object* v_K_122_, lean_object* v_F_123_, lean_object* v_r_124_){
_start:
{
lean_object* v_res_125_; 
v_res_125_ = lp_TensorEngine_TensorEngine_Blocks_sqTest(v_K_122_, v_F_123_, v_r_124_);
lean_dec(v_K_122_);
return v_res_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm___redArg(lean_object* v_B_126_, lean_object* v_i_127_, lean_object* v_e_128_){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0, &lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Blocks_sqTest___redArg___lam__0___closed__0);
v___x_130_ = lean_apply_3(v_B_126_, v_i_127_, v_e_128_, v___x_129_);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm(lean_object* v_n_131_, lean_object* v_K_132_, lean_object* v_B_133_, lean_object* v_i_134_, lean_object* v_e_135_){
_start:
{
lean_object* v___x_136_; 
v___x_136_ = lp_TensorEngine_TensorEngine_Blocks_unasm___redArg(v_B_133_, v_i_134_, v_e_135_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_unasm___boxed(lean_object* v_n_137_, lean_object* v_K_138_, lean_object* v_B_139_, lean_object* v_i_140_, lean_object* v_e_141_){
_start:
{
lean_object* v_res_142_; 
v_res_142_ = lp_TensorEngine_TensorEngine_Blocks_unasm(v_n_137_, v_K_138_, v_B_139_, v_i_140_, v_e_141_);
lean_dec(v_K_138_);
lean_dec(v_n_137_);
return v_res_142_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Block(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_Square(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_Block(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
