// Lean compiler output
// Module: TensorEngine.Proofs.ErfBridge.Alg
// Imports: public import Init public meta import Init public import Mathlib.Basic.Real.Basic public import TensorEngine.OpsReal.Gelu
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
lean_object* l_Id_instMonad___lam__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* l_List_foldl___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__6(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__3(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Id_instMonad___lam__2___boxed(lean_object*, lean_object*);
lean_object* l___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* l_List_range_x27TR_go(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__0, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__1___boxed, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__1_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__2___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__2_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__3, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__3_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__4___boxed, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__4_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__5___boxed, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__5_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Id_instMonad___lam__6, .m_arity = 4, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*5 + 0, .m_other = 5, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(40) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__10_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(300) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_erfPos___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_erfPos(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorSt___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorSt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfFrom___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfFrom(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfSt___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfSt(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___lam__0(lean_object* v_inst_1_, lean_object* v_inst_2_, lean_object* v_inst_3_, lean_object* v_t2_4_, lean_object* v_inst_5_, lean_object* v_inst_6_, lean_object* v_inst_7_, lean_object* v_a_8_, lean_object* v_x_9_, lean_object* v___y_10_){
_start:
{
lean_object* v_fst_11_; lean_object* v_snd_12_; lean_object* v___x_14_; uint8_t v_isShared_15_; uint8_t v_isSharedCheck_31_; 
v_fst_11_ = lean_ctor_get(v___y_10_, 0);
v_snd_12_ = lean_ctor_get(v___y_10_, 1);
v_isSharedCheck_31_ = !lean_is_exclusive(v___y_10_);
if (v_isSharedCheck_31_ == 0)
{
v___x_14_ = v___y_10_;
v_isShared_15_ = v_isSharedCheck_31_;
goto v_resetjp_13_;
}
else
{
lean_inc(v_snd_12_);
lean_inc(v_fst_11_);
lean_dec(v___y_10_);
v___x_14_ = lean_box(0);
v_isShared_15_ = v_isSharedCheck_31_;
goto v_resetjp_13_;
}
v_resetjp_13_:
{
lean_object* v_ofNat_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; lean_object* v___x_25_; lean_object* v___x_26_; lean_object* v___x_28_; 
v_ofNat_16_ = lean_ctor_get(v_inst_1_, 0);
lean_inc_n(v_ofNat_16_, 2);
lean_dec_ref(v_inst_1_);
v___x_17_ = lean_apply_1(v_ofNat_16_, v_a_8_);
v___x_18_ = lean_apply_1(v_inst_2_, v_fst_11_);
lean_inc(v_inst_3_);
v___x_19_ = lean_apply_2(v_inst_3_, v___x_18_, v_t2_4_);
lean_inc(v_inst_5_);
lean_inc(v___x_17_);
v___x_20_ = lean_apply_2(v_inst_5_, v___x_19_, v___x_17_);
v___x_21_ = lean_unsigned_to_nat(2u);
v___x_22_ = lean_apply_1(v_ofNat_16_, v___x_21_);
v___x_23_ = lean_apply_2(v_inst_3_, v___x_22_, v___x_17_);
lean_inc(v_inst_6_);
v___x_24_ = lean_apply_2(v_inst_6_, v___x_23_, v_inst_7_);
lean_inc(v___x_20_);
v___x_25_ = lean_apply_2(v_inst_5_, v___x_20_, v___x_24_);
v___x_26_ = lean_apply_2(v_inst_6_, v_snd_12_, v___x_25_);
if (v_isShared_15_ == 0)
{
lean_ctor_set(v___x_14_, 1, v___x_26_);
lean_ctor_set(v___x_14_, 0, v___x_20_);
v___x_28_ = v___x_14_;
goto v_reusejp_27_;
}
else
{
lean_object* v_reuseFailAlloc_30_; 
v_reuseFailAlloc_30_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_30_, 0, v___x_20_);
lean_ctor_set(v_reuseFailAlloc_30_, 1, v___x_26_);
v___x_28_ = v_reuseFailAlloc_30_;
goto v_reusejp_27_;
}
v_reusejp_27_:
{
lean_object* v___x_29_; 
v___x_29_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_29_, 0, v___x_28_);
return v___x_29_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg(lean_object* v_inst_54_, lean_object* v_inst_55_, lean_object* v_inst_56_, lean_object* v_inst_57_, lean_object* v_inst_58_, lean_object* v_inst_59_, lean_object* v_t_60_){
_start:
{
lean_object* v___x_61_; lean_object* v_t2_62_; lean_object* v___f_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v_snd_68_; 
v___x_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__9));
lean_inc(v_inst_56_);
lean_inc_n(v_t_60_, 3);
v_t2_62_ = lean_apply_2(v_inst_56_, v_t_60_, v_t_60_);
v___f_63_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___lam__0), 10, 7);
lean_closure_set(v___f_63_, 0, v_inst_54_);
lean_closure_set(v___f_63_, 1, v_inst_58_);
lean_closure_set(v___f_63_, 2, v_inst_56_);
lean_closure_set(v___f_63_, 3, v_t2_62_);
lean_closure_set(v___f_63_, 4, v_inst_57_);
lean_closure_set(v___f_63_, 5, v_inst_55_);
lean_closure_set(v___f_63_, 6, v_inst_59_);
v___x_64_ = lean_unsigned_to_nat(1u);
v___x_65_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__10));
v___x_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_66_, 0, v_t_60_);
lean_ctor_set(v___x_66_, 1, v_t_60_);
v___x_67_ = l___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___redArg(v___x_61_, v___x_65_, v___f_63_, v___x_66_, v___x_64_);
v_snd_68_ = lean_ctor_get(v___x_67_, 1);
lean_inc(v_snd_68_);
lean_dec(v___x_67_);
return v_snd_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop(lean_object* v_00_u03b1_69_, lean_object* v_inst_70_, lean_object* v_inst_71_, lean_object* v_inst_72_, lean_object* v_inst_73_, lean_object* v_inst_74_, lean_object* v_inst_75_, lean_object* v_t_76_){
_start:
{
lean_object* v___x_77_; 
v___x_77_ = lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg(v_inst_70_, v_inst_71_, v_inst_72_, v_inst_73_, v_inst_74_, v_inst_75_, v_t_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0(lean_object* v_inst_78_, lean_object* v___x_79_, lean_object* v_inst_80_, lean_object* v_inst_81_, lean_object* v_t_82_, lean_object* v_a_83_, lean_object* v_x_84_, lean_object* v___y_85_){
_start:
{
lean_object* v_ofNat_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; 
v_ofNat_86_ = lean_ctor_get(v_inst_78_, 0);
lean_inc_n(v_ofNat_86_, 2);
lean_dec_ref(v_inst_78_);
v___x_87_ = lean_nat_sub(v___x_79_, v_a_83_);
v___x_88_ = lean_apply_1(v_ofNat_86_, v___x_87_);
v___x_89_ = lean_unsigned_to_nat(2u);
v___x_90_ = lean_apply_1(v_ofNat_86_, v___x_89_);
lean_inc(v_inst_80_);
v___x_91_ = lean_apply_2(v_inst_80_, v___x_88_, v___x_90_);
v___x_92_ = lean_apply_2(v_inst_80_, v___x_91_, v___y_85_);
v___x_93_ = lean_apply_2(v_inst_81_, v_t_82_, v___x_92_);
v___x_94_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_94_, 0, v___x_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0___boxed(lean_object* v_inst_95_, lean_object* v___x_96_, lean_object* v_inst_97_, lean_object* v_inst_98_, lean_object* v_t_99_, lean_object* v_a_100_, lean_object* v_x_101_, lean_object* v___y_102_){
_start:
{
lean_object* v_res_103_; 
v_res_103_ = lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0(v_inst_95_, v___x_96_, v_inst_97_, v_inst_98_, v_t_99_, v_a_100_, v_x_101_, v___y_102_);
lean_dec(v_a_100_);
lean_dec(v___x_96_);
return v_res_103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg(lean_object* v_inst_108_, lean_object* v_inst_109_, lean_object* v_inst_110_, lean_object* v_t_111_){
_start:
{
lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___f_115_; lean_object* v___x_116_; lean_object* v___x_117_; 
v___x_112_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg___closed__9));
v___x_113_ = lean_unsigned_to_nat(0u);
v___x_114_ = lean_unsigned_to_nat(300u);
lean_inc(v_t_111_);
v___f_115_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___lam__0___boxed), 8, 5);
lean_closure_set(v___f_115_, 0, v_inst_108_);
lean_closure_set(v___f_115_, 1, v___x_114_);
lean_closure_set(v___f_115_, 2, v_inst_110_);
lean_closure_set(v___f_115_, 3, v_inst_109_);
lean_closure_set(v___f_115_, 4, v_t_111_);
v___x_116_ = ((lean_object*)(lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg___closed__0));
v___x_117_ = l___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___redArg(v___x_112_, v___x_116_, v___f_115_, v_t_111_, v___x_113_);
return v___x_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfLoop(lean_object* v_00_u03b1_118_, lean_object* v_inst_119_, lean_object* v_inst_120_, lean_object* v_inst_121_, lean_object* v_t_122_){
_start:
{
lean_object* v___x_123_; 
v___x_123_ = lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg(v_inst_119_, v_inst_120_, v_inst_121_, v_t_122_);
return v___x_123_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_erfPos___redArg(lean_object* v_inst_124_, lean_object* v_inst_125_, lean_object* v_inst_126_, lean_object* v_inst_127_, lean_object* v_inst_128_, lean_object* v_inst_129_, lean_object* v_inst_130_, lean_object* v_inst_131_, lean_object* v_inst_132_, lean_object* v_t_133_){
_start:
{
lean_object* v___x_134_; uint8_t v___x_135_; 
lean_inc_ref(v_inst_131_);
lean_inc(v_inst_130_);
lean_inc(v_t_133_);
v___x_134_ = lean_apply_2(v_inst_131_, v_t_133_, v_inst_130_);
v___x_135_ = lean_unbox(v___x_134_);
if (v___x_135_ == 0)
{
lean_object* v_ofNat_136_; lean_object* v_sqrt_137_; lean_object* v_exp_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; uint8_t v___x_142_; 
v_ofNat_136_ = lean_ctor_get(v_inst_124_, 0);
v_sqrt_137_ = lean_ctor_get(v_inst_124_, 1);
v_exp_138_ = lean_ctor_get(v_inst_124_, 2);
v___x_139_ = lean_unsigned_to_nat(6u);
lean_inc(v_ofNat_136_);
v___x_140_ = lean_apply_1(v_ofNat_136_, v___x_139_);
lean_inc(v_t_133_);
v___x_141_ = lean_apply_2(v_inst_131_, v_t_133_, v___x_140_);
v___x_142_ = lean_unbox(v___x_141_);
if (v___x_142_ == 0)
{
lean_dec(v_t_133_);
lean_dec_ref(v_inst_132_);
lean_dec(v_inst_129_);
lean_dec(v_inst_128_);
lean_dec(v_inst_127_);
lean_dec(v_inst_126_);
lean_dec(v_inst_125_);
lean_dec_ref(v_inst_124_);
return v_inst_130_;
}
else
{
lean_object* v___x_143_; lean_object* v_pi_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
lean_inc_n(v_t_133_, 2);
v___x_143_ = lean_apply_2(v_inst_127_, v_t_133_, v_t_133_);
v_pi_144_ = lean_ctor_get(v_inst_132_, 0);
lean_inc(v_pi_144_);
lean_dec_ref(v_inst_132_);
v___x_145_ = lean_apply_1(v_inst_129_, v___x_143_);
lean_inc(v_exp_138_);
v___x_146_ = lean_apply_1(v_exp_138_, v___x_145_);
lean_inc(v_sqrt_137_);
v___x_147_ = lean_apply_1(v_sqrt_137_, v_pi_144_);
lean_inc_n(v_inst_128_, 2);
v___x_148_ = lean_apply_2(v_inst_128_, v___x_146_, v___x_147_);
v___x_149_ = lp_TensorEngine_TensorEngine_ErfBridge_cfLoop___redArg(v_inst_124_, v_inst_125_, v_inst_128_, v_t_133_);
v___x_150_ = lean_apply_2(v_inst_128_, v___x_148_, v___x_149_);
v___x_151_ = lean_apply_2(v_inst_126_, v_inst_130_, v___x_150_);
return v___x_151_;
}
}
else
{
lean_object* v_ofNat_152_; lean_object* v_sqrt_153_; lean_object* v_pi_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
lean_dec_ref(v_inst_131_);
lean_dec(v_inst_126_);
v_ofNat_152_ = lean_ctor_get(v_inst_124_, 0);
v_sqrt_153_ = lean_ctor_get(v_inst_124_, 1);
v_pi_154_ = lean_ctor_get(v_inst_132_, 0);
lean_inc(v_pi_154_);
lean_dec_ref(v_inst_132_);
v___x_155_ = lean_unsigned_to_nat(2u);
lean_inc(v_ofNat_152_);
v___x_156_ = lean_apply_1(v_ofNat_152_, v___x_155_);
lean_inc(v_sqrt_153_);
v___x_157_ = lean_apply_1(v_sqrt_153_, v_pi_154_);
lean_inc(v_inst_128_);
v___x_158_ = lean_apply_2(v_inst_128_, v___x_156_, v___x_157_);
lean_inc(v_inst_127_);
v___x_159_ = lp_TensorEngine_TensorEngine_ErfBridge_taylorLoop___redArg(v_inst_124_, v_inst_125_, v_inst_127_, v_inst_128_, v_inst_129_, v_inst_130_, v_t_133_);
v___x_160_ = lean_apply_2(v_inst_127_, v___x_158_, v___x_159_);
return v___x_160_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_erfPos(lean_object* v_00_u03b1_161_, lean_object* v_inst_162_, lean_object* v_inst_163_, lean_object* v_inst_164_, lean_object* v_inst_165_, lean_object* v_inst_166_, lean_object* v_inst_167_, lean_object* v_inst_168_, lean_object* v_inst_169_, lean_object* v_inst_170_, lean_object* v_inst_171_, lean_object* v_t_172_){
_start:
{
lean_object* v___x_173_; 
v___x_173_ = lp_TensorEngine_TensorEngine_ErfBridge_erfPos___redArg(v_inst_162_, v_inst_163_, v_inst_164_, v_inst_165_, v_inst_166_, v_inst_167_, v_inst_168_, v_inst_170_, v_inst_171_, v_t_172_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorStep___redArg(lean_object* v_inst_174_, lean_object* v_inst_175_, lean_object* v_inst_176_, lean_object* v_inst_177_, lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_t2_180_, lean_object* v_as_181_, lean_object* v_n_182_){
_start:
{
lean_object* v_fst_183_; lean_object* v_snd_184_; lean_object* v___x_186_; uint8_t v_isShared_187_; uint8_t v_isSharedCheck_202_; 
v_fst_183_ = lean_ctor_get(v_as_181_, 0);
v_snd_184_ = lean_ctor_get(v_as_181_, 1);
v_isSharedCheck_202_ = !lean_is_exclusive(v_as_181_);
if (v_isSharedCheck_202_ == 0)
{
v___x_186_ = v_as_181_;
v_isShared_187_ = v_isSharedCheck_202_;
goto v_resetjp_185_;
}
else
{
lean_inc(v_snd_184_);
lean_inc(v_fst_183_);
lean_dec(v_as_181_);
v___x_186_ = lean_box(0);
v_isShared_187_ = v_isSharedCheck_202_;
goto v_resetjp_185_;
}
v_resetjp_185_:
{
lean_object* v_ofNat_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_200_; 
v_ofNat_188_ = lean_ctor_get(v_inst_174_, 0);
lean_inc_n(v_ofNat_188_, 2);
lean_dec_ref(v_inst_174_);
v___x_189_ = lean_apply_1(v_inst_178_, v_fst_183_);
lean_inc(v_inst_176_);
v___x_190_ = lean_apply_2(v_inst_176_, v___x_189_, v_t2_180_);
v___x_191_ = lean_apply_1(v_ofNat_188_, v_n_182_);
lean_inc(v_inst_177_);
lean_inc(v___x_191_);
v___x_192_ = lean_apply_2(v_inst_177_, v___x_190_, v___x_191_);
v___x_193_ = lean_unsigned_to_nat(2u);
v___x_194_ = lean_apply_1(v_ofNat_188_, v___x_193_);
v___x_195_ = lean_apply_2(v_inst_176_, v___x_194_, v___x_191_);
lean_inc(v_inst_175_);
v___x_196_ = lean_apply_2(v_inst_175_, v___x_195_, v_inst_179_);
lean_inc(v___x_192_);
v___x_197_ = lean_apply_2(v_inst_177_, v___x_192_, v___x_196_);
v___x_198_ = lean_apply_2(v_inst_175_, v_snd_184_, v___x_197_);
if (v_isShared_187_ == 0)
{
lean_ctor_set(v___x_186_, 1, v___x_198_);
lean_ctor_set(v___x_186_, 0, v___x_192_);
v___x_200_ = v___x_186_;
goto v_reusejp_199_;
}
else
{
lean_object* v_reuseFailAlloc_201_; 
v_reuseFailAlloc_201_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_201_, 0, v___x_192_);
lean_ctor_set(v_reuseFailAlloc_201_, 1, v___x_198_);
v___x_200_ = v_reuseFailAlloc_201_;
goto v_reusejp_199_;
}
v_reusejp_199_:
{
return v___x_200_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorStep(lean_object* v_00_u03b1_203_, lean_object* v_inst_204_, lean_object* v_inst_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_inst_208_, lean_object* v_inst_209_, lean_object* v_t2_210_, lean_object* v_as_211_, lean_object* v_n_212_){
_start:
{
lean_object* v___x_213_; 
v___x_213_ = lp_TensorEngine_TensorEngine_ErfBridge_taylorStep___redArg(v_inst_204_, v_inst_205_, v_inst_206_, v_inst_207_, v_inst_208_, v_inst_209_, v_t2_210_, v_as_211_, v_n_212_);
return v___x_213_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorSt___redArg(lean_object* v_inst_214_, lean_object* v_inst_215_, lean_object* v_inst_216_, lean_object* v_inst_217_, lean_object* v_inst_218_, lean_object* v_inst_219_, lean_object* v_t_220_, lean_object* v_n_221_){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; 
lean_inc(v_inst_216_);
lean_inc_n(v_t_220_, 3);
v___x_222_ = lean_apply_2(v_inst_216_, v_t_220_, v_t_220_);
v___x_223_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_ErfBridge_taylorStep), 10, 8);
lean_closure_set(v___x_223_, 0, lean_box(0));
lean_closure_set(v___x_223_, 1, v_inst_214_);
lean_closure_set(v___x_223_, 2, v_inst_215_);
lean_closure_set(v___x_223_, 3, v_inst_216_);
lean_closure_set(v___x_223_, 4, v_inst_217_);
lean_closure_set(v___x_223_, 5, v_inst_218_);
lean_closure_set(v___x_223_, 6, v_inst_219_);
lean_closure_set(v___x_223_, 7, v___x_222_);
v___x_224_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_224_, 0, v_t_220_);
lean_ctor_set(v___x_224_, 1, v_t_220_);
v___x_225_ = lean_unsigned_to_nat(1u);
v___x_226_ = lean_nat_add(v___x_225_, v_n_221_);
v___x_227_ = lean_box(0);
v___x_228_ = l_List_range_x27TR_go(v___x_225_, v_n_221_, v___x_226_, v___x_227_);
v___x_229_ = l_List_foldl___redArg(v___x_223_, v___x_224_, v___x_228_);
return v___x_229_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_taylorSt(lean_object* v_00_u03b1_230_, lean_object* v_inst_231_, lean_object* v_inst_232_, lean_object* v_inst_233_, lean_object* v_inst_234_, lean_object* v_inst_235_, lean_object* v_inst_236_, lean_object* v_t_237_, lean_object* v_n_238_){
_start:
{
lean_object* v___x_239_; 
v___x_239_ = lp_TensorEngine_TensorEngine_ErfBridge_taylorSt___redArg(v_inst_231_, v_inst_232_, v_inst_233_, v_inst_234_, v_inst_235_, v_inst_236_, v_t_237_, v_n_238_);
return v___x_239_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg(lean_object* v_inst_240_, lean_object* v_inst_241_, lean_object* v_inst_242_, lean_object* v_t_243_, lean_object* v_N_244_, lean_object* v_f_245_, lean_object* v_i_246_){
_start:
{
lean_object* v_ofNat_247_; lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; 
v_ofNat_247_ = lean_ctor_get(v_inst_240_, 0);
lean_inc_n(v_ofNat_247_, 2);
lean_dec_ref(v_inst_240_);
v___x_248_ = lean_nat_sub(v_N_244_, v_i_246_);
v___x_249_ = lean_apply_1(v_ofNat_247_, v___x_248_);
v___x_250_ = lean_unsigned_to_nat(2u);
v___x_251_ = lean_apply_1(v_ofNat_247_, v___x_250_);
lean_inc(v_inst_242_);
v___x_252_ = lean_apply_2(v_inst_242_, v___x_249_, v___x_251_);
v___x_253_ = lean_apply_2(v_inst_242_, v___x_252_, v_f_245_);
v___x_254_ = lean_apply_2(v_inst_241_, v_t_243_, v___x_253_);
return v___x_254_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg___boxed(lean_object* v_inst_255_, lean_object* v_inst_256_, lean_object* v_inst_257_, lean_object* v_t_258_, lean_object* v_N_259_, lean_object* v_f_260_, lean_object* v_i_261_){
_start:
{
lean_object* v_res_262_; 
v_res_262_ = lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg(v_inst_255_, v_inst_256_, v_inst_257_, v_t_258_, v_N_259_, v_f_260_, v_i_261_);
lean_dec(v_i_261_);
lean_dec(v_N_259_);
return v_res_262_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep(lean_object* v_00_u03b1_263_, lean_object* v_inst_264_, lean_object* v_inst_265_, lean_object* v_inst_266_, lean_object* v_t_267_, lean_object* v_N_268_, lean_object* v_f_269_, lean_object* v_i_270_){
_start:
{
lean_object* v___x_271_; 
v___x_271_ = lp_TensorEngine_TensorEngine_ErfBridge_cfStep___redArg(v_inst_264_, v_inst_265_, v_inst_266_, v_t_267_, v_N_268_, v_f_269_, v_i_270_);
return v___x_271_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfStep___boxed(lean_object* v_00_u03b1_272_, lean_object* v_inst_273_, lean_object* v_inst_274_, lean_object* v_inst_275_, lean_object* v_t_276_, lean_object* v_N_277_, lean_object* v_f_278_, lean_object* v_i_279_){
_start:
{
lean_object* v_res_280_; 
v_res_280_ = lp_TensorEngine_TensorEngine_ErfBridge_cfStep(v_00_u03b1_272_, v_inst_273_, v_inst_274_, v_inst_275_, v_t_276_, v_N_277_, v_f_278_, v_i_279_);
lean_dec(v_i_279_);
lean_dec(v_N_277_);
return v_res_280_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfFrom___redArg(lean_object* v_inst_281_, lean_object* v_inst_282_, lean_object* v_inst_283_, lean_object* v_t_284_, lean_object* v_N_285_, lean_object* v_p_286_, lean_object* v_n_287_){
_start:
{
lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_288_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_ErfBridge_cfStep___boxed), 8, 6);
lean_closure_set(v___x_288_, 0, lean_box(0));
lean_closure_set(v___x_288_, 1, v_inst_281_);
lean_closure_set(v___x_288_, 2, v_inst_282_);
lean_closure_set(v___x_288_, 3, v_inst_283_);
lean_closure_set(v___x_288_, 4, v_t_284_);
lean_closure_set(v___x_288_, 5, v_N_285_);
v___x_289_ = l_List_range(v_n_287_);
v___x_290_ = l_List_foldl___redArg(v___x_288_, v_p_286_, v___x_289_);
return v___x_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfFrom(lean_object* v_00_u03b1_291_, lean_object* v_inst_292_, lean_object* v_inst_293_, lean_object* v_inst_294_, lean_object* v_t_295_, lean_object* v_N_296_, lean_object* v_p_297_, lean_object* v_n_298_){
_start:
{
lean_object* v___x_299_; 
v___x_299_ = lp_TensorEngine_TensorEngine_ErfBridge_cfFrom___redArg(v_inst_292_, v_inst_293_, v_inst_294_, v_t_295_, v_N_296_, v_p_297_, v_n_298_);
return v___x_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfSt___redArg(lean_object* v_inst_300_, lean_object* v_inst_301_, lean_object* v_inst_302_, lean_object* v_t_303_, lean_object* v_N_304_, lean_object* v_n_305_){
_start:
{
lean_object* v___x_306_; 
lean_inc(v_t_303_);
v___x_306_ = lp_TensorEngine_TensorEngine_ErfBridge_cfFrom___redArg(v_inst_300_, v_inst_301_, v_inst_302_, v_t_303_, v_N_304_, v_t_303_, v_n_305_);
return v___x_306_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_ErfBridge_cfSt(lean_object* v_00_u03b1_307_, lean_object* v_inst_308_, lean_object* v_inst_309_, lean_object* v_inst_310_, lean_object* v_t_311_, lean_object* v_N_312_, lean_object* v_n_313_){
_start:
{
lean_object* v___x_314_; 
lean_inc(v_t_311_);
v___x_314_ = lp_TensorEngine_TensorEngine_ErfBridge_cfFrom___redArg(v_inst_308_, v_inst_309_, v_inst_310_, v_t_311_, v_N_312_, v_t_311_, v_n_313_);
return v___x_314_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Basic_Real_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_OpsReal_Gelu(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_ErfBridge_Alg(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Basic_Real_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_OpsReal_Gelu(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
