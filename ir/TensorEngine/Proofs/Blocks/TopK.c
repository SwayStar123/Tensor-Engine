// Lean compiler output
// Module: TensorEngine.Proofs.Blocks.TopK
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Blocks.PLx public import TensorEngine.Proofs.Blocks.PwBlock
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
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* lp_mathlib_Multiset_map___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_(lean_object*, lean_object*, lean_object*);
lean_object* l_List_foldrTR___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
size_t lean_usize_of_nat(lean_object*);
uint8_t lean_usize_dec_eq(size_t, size_t);
size_t lean_usize_sub(size_t, size_t);
lean_object* lean_array_uget_borrowed(lean_object*, size_t);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lp_mathlib_Finset_powerset___redArg(lean_object*);
lean_object* lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(lean_object*, lean_object*);
lean_object* l_instDecidableEqFin___boxed(lean_object*, lean_object*, lean_object*);
uint8_t lp_mathlib_Multiset_decidableMem___aux__1___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA___lam__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg___boxed(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___closed__0 = (const lean_object*)&lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_, .m_arity = 3, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_plainGate(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE___lam__0(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Blocks_fnE___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Blocks_fnE___lam__0, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Blocks_fnE___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA___lam__0(lean_object* v_s_1_, lean_object* v_a_2_){
_start:
{
lean_object* v___x_3_; 
v___x_3_ = lean_apply_1(v_s_1_, v_a_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA___lam__1(lean_object* v_s_4_, lean_object* v_a_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___f_8_; lean_object* v___f_9_; 
v___x_6_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_7_ = lean_apply_1(v_s_4_, v_a_5_);
v___f_8_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_4282658333____hygCtx___hyg_2_), 2, 1);
lean_closure_set(v___f_8_, 0, v___x_7_);
v___f_9_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_2153608522____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_9_, 0, v___x_6_);
lean_closure_set(v___f_9_, 1, v___f_8_);
return v___f_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5(lean_object* v_as_10_, size_t v_i_11_, size_t v_stop_12_, lean_object* v_b_13_){
_start:
{
uint8_t v___x_14_; 
v___x_14_ = lean_usize_dec_eq(v_i_11_, v_stop_12_);
if (v___x_14_ == 0)
{
size_t v___x_15_; size_t v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_15_ = ((size_t)1ULL);
v___x_16_ = lean_usize_sub(v_i_11_, v___x_15_);
v___x_17_ = lean_array_uget_borrowed(v_as_10_, v___x_16_);
lean_inc(v___x_17_);
v___x_18_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_18_, 0, v___x_17_);
lean_ctor_set(v___x_18_, 1, v_b_13_);
v_i_11_ = v___x_16_;
v_b_13_ = v___x_18_;
goto _start;
}
else
{
return v_b_13_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5___boxed(lean_object* v_as_20_, lean_object* v_i_21_, lean_object* v_stop_22_, lean_object* v_b_23_){
_start:
{
size_t v_i_boxed_24_; size_t v_stop_boxed_25_; lean_object* v_res_26_; 
v_i_boxed_24_ = lean_unbox_usize(v_i_21_);
lean_dec(v_i_21_);
v_stop_boxed_25_ = lean_unbox_usize(v_stop_22_);
lean_dec(v_stop_22_);
v_res_26_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5(v_as_20_, v_i_boxed_24_, v_stop_boxed_25_, v_b_23_);
lean_dec_ref(v_as_20_);
return v_res_26_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg(lean_object* v_l_27_, lean_object* v_a_28_, lean_object* v_a_29_, lean_object* v_a_30_){
_start:
{
if (lean_obj_tag(v_a_29_) == 0)
{
lean_dec_ref(v_a_30_);
lean_inc(v_l_27_);
return v_l_27_;
}
else
{
lean_object* v_head_31_; lean_object* v_tail_32_; uint8_t v___x_33_; 
v_head_31_ = lean_ctor_get(v_a_29_, 0);
lean_inc(v_head_31_);
v_tail_32_ = lean_ctor_get(v_a_29_, 1);
lean_inc(v_tail_32_);
lean_dec_ref_known(v_a_29_, 2);
v___x_33_ = lean_nat_dec_eq(v_head_31_, v_a_28_);
if (v___x_33_ == 0)
{
lean_object* v___x_34_; 
v___x_34_ = lean_array_push(v_a_30_, v_head_31_);
v_a_29_ = v_tail_32_;
v_a_30_ = v___x_34_;
goto _start;
}
else
{
lean_object* v___x_36_; lean_object* v___x_37_; uint8_t v___x_38_; 
lean_dec(v_head_31_);
v___x_36_ = lean_array_get_size(v_a_30_);
v___x_37_ = lean_unsigned_to_nat(0u);
v___x_38_ = lean_nat_dec_lt(v___x_37_, v___x_36_);
if (v___x_38_ == 0)
{
lean_dec_ref(v_a_30_);
return v_tail_32_;
}
else
{
size_t v___x_39_; size_t v___x_40_; lean_object* v___x_41_; 
v___x_39_ = lean_usize_of_nat(v___x_36_);
v___x_40_ = ((size_t)0ULL);
v___x_41_ = lp_TensorEngine___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00__private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4_spec__5(v_a_30_, v___x_39_, v___x_40_, v_tail_32_);
lean_dec_ref(v_a_30_);
return v___x_41_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg___boxed(lean_object* v_l_42_, lean_object* v_a_43_, lean_object* v_a_44_, lean_object* v_a_45_){
_start:
{
lean_object* v_res_46_; 
v_res_46_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg(v_l_42_, v_a_43_, v_a_44_, v_a_45_);
lean_dec(v_a_43_);
lean_dec(v_l_42_);
return v_res_46_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg(lean_object* v_a_47_, lean_object* v_x_48_){
_start:
{
if (lean_obj_tag(v_x_48_) == 0)
{
uint8_t v___x_49_; 
v___x_49_ = 0;
return v___x_49_;
}
else
{
lean_object* v_head_50_; lean_object* v_tail_51_; uint8_t v___x_52_; 
v_head_50_ = lean_ctor_get(v_x_48_, 0);
v_tail_51_ = lean_ctor_get(v_x_48_, 1);
v___x_52_ = lean_nat_dec_eq(v_a_47_, v_head_50_);
if (v___x_52_ == 0)
{
v_x_48_ = v_tail_51_;
goto _start;
}
else
{
return v___x_52_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg___boxed(lean_object* v_a_54_, lean_object* v_x_55_){
_start:
{
uint8_t v_res_56_; lean_object* v_r_57_; 
v_res_56_ = lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg(v_a_54_, v_x_55_);
lean_dec(v_x_55_);
lean_dec(v_a_54_);
v_r_57_ = lean_box(v_res_56_);
return v_r_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2(lean_object* v_N_60_, lean_object* v_x_61_, lean_object* v_x_62_){
_start:
{
if (lean_obj_tag(v_x_62_) == 0)
{
return v_x_61_;
}
else
{
lean_object* v_head_63_; lean_object* v_tail_64_; uint8_t v___x_65_; 
v_head_63_ = lean_ctor_get(v_x_62_, 0);
v_tail_64_ = lean_ctor_get(v_x_62_, 1);
v___x_65_ = lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg(v_head_63_, v_x_61_);
if (v___x_65_ == 0)
{
v_x_62_ = v_tail_64_;
goto _start;
}
else
{
lean_object* v___x_67_; lean_object* v___x_68_; 
v___x_67_ = ((lean_object*)(lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___closed__0));
lean_inc(v_x_61_);
v___x_68_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg(v_x_61_, v_head_63_, v_x_61_, v___x_67_);
lean_dec(v_x_61_);
v_x_61_ = v___x_68_;
v_x_62_ = v_tail_64_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2___boxed(lean_object* v_N_70_, lean_object* v_x_71_, lean_object* v_x_72_){
_start:
{
lean_object* v_res_73_; 
v_res_73_ = lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2(v_N_70_, v_x_71_, v_x_72_);
lean_dec(v_x_72_);
lean_dec(v_N_70_);
return v_res_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1(lean_object* v_N_74_, lean_object* v_s_75_, lean_object* v_t_76_){
_start:
{
lean_object* v___x_77_; 
v___x_77_ = lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2(v_N_74_, v_s_75_, v_t_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1___boxed(lean_object* v_N_78_, lean_object* v_s_79_, lean_object* v_t_80_){
_start:
{
lean_object* v_res_81_; 
v_res_81_ = lp_TensorEngine_Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1(v_N_78_, v_s_79_, v_t_80_);
lean_dec(v_t_80_);
lean_dec(v_N_78_);
return v_res_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0(lean_object* v_s_83_){
_start:
{
lean_object* v___f_84_; lean_object* v___x_85_; lean_object* v___x_86_; 
v___f_84_ = ((lean_object*)(lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0___closed__0));
v___x_85_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_6358291____hygCtx___hyg_2_;
v___x_86_ = l_List_foldrTR___redArg(v___f_84_, v___x_85_, v_s_83_);
return v___x_86_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0___redArg(lean_object* v_s_87_, lean_object* v_f_88_){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = lp_mathlib_Multiset_map___redArg(v_f_88_, v_s_87_);
v___x_90_ = lp_TensorEngine_Multiset_prod___at___00Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0_spec__0(v___x_89_);
return v___x_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_chiA(lean_object* v_N_91_, lean_object* v_A_92_, lean_object* v_s_93_){
_start:
{
lean_object* v___f_94_; lean_object* v___f_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___f_100_; 
lean_inc(v_s_93_);
v___f_94_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_chiA___lam__0), 2, 1);
lean_closure_set(v___f_94_, 0, v_s_93_);
v___f_95_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_chiA___lam__1), 2, 1);
lean_closure_set(v___f_95_, 0, v_s_93_);
lean_inc(v_A_92_);
v___x_96_ = lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0___redArg(v_A_92_, v___f_94_);
lean_inc(v_N_91_);
v___x_97_ = l_List_finRange(v_N_91_);
v___x_98_ = lp_TensorEngine_List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2(v_N_91_, v___x_97_, v_A_92_);
lean_dec(v_A_92_);
lean_dec(v_N_91_);
v___x_99_ = lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0___redArg(v___x_98_, v___f_95_);
v___f_100_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_100_, 0, v___x_96_);
lean_closure_set(v___f_100_, 1, v___x_99_);
return v___f_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0(lean_object* v_00_u03b9_101_, lean_object* v_s_102_, lean_object* v_f_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_Finset_prod___at___00TensorEngine_Blocks_chiA_spec__0___redArg(v_s_102_, v_f_103_);
return v___x_104_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3(lean_object* v_N_105_, lean_object* v_a_106_, lean_object* v_x_107_){
_start:
{
uint8_t v___x_108_; 
v___x_108_ = lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___redArg(v_a_106_, v_x_107_);
return v___x_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3___boxed(lean_object* v_N_109_, lean_object* v_a_110_, lean_object* v_x_111_){
_start:
{
uint8_t v_res_112_; lean_object* v_r_113_; 
v_res_112_ = lp_TensorEngine_List_elem___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__3(v_N_109_, v_a_110_, v_x_111_);
lean_dec(v_x_111_);
lean_dec(v_a_110_);
lean_dec(v_N_109_);
v_r_113_ = lean_box(v_res_112_);
return v_r_113_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4(lean_object* v_N_114_, lean_object* v_l_115_, lean_object* v_a_116_, lean_object* v_a_117_, lean_object* v_a_118_){
_start:
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___redArg(v_l_115_, v_a_116_, v_a_117_, v_a_118_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4___boxed(lean_object* v_N_120_, lean_object* v_l_121_, lean_object* v_a_122_, lean_object* v_a_123_, lean_object* v_a_124_){
_start:
{
lean_object* v_res_125_; 
v_res_125_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_eraseTR_go___at___00List_diff___at___00Multiset_sub___at___00TensorEngine_Blocks_chiA_spec__1_spec__2_spec__4(v_N_120_, v_l_121_, v_a_122_, v_a_123_, v_a_124_);
lean_dec(v_a_122_);
lean_dec(v_l_121_);
lean_dec(v_N_120_);
return v_res_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__0(lean_object* v_x_126_, lean_object* v_a_127_){
_start:
{
lean_object* v___x_128_; 
v___x_128_ = lean_apply_1(v_x_126_, v_a_127_);
return v___x_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1(lean_object* v_N_129_, lean_object* v_x_130_, lean_object* v_a_131_){
_start:
{
lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_132_ = lean_nat_add(v_N_129_, v_a_131_);
v___x_133_ = lean_apply_1(v_x_130_, v___x_132_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1___boxed(lean_object* v_N_134_, lean_object* v_x_135_, lean_object* v_a_136_){
_start:
{
lean_object* v_res_137_; 
v_res_137_ = lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1(v_N_134_, v_x_135_, v_a_136_);
lean_dec(v_a_136_);
lean_dec(v_N_134_);
return v_res_137_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__2(lean_object* v_N_138_, lean_object* v___f_139_, lean_object* v_h_140_, lean_object* v_e_141_, lean_object* v___f_142_, lean_object* v_A_143_){
_start:
{
lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___f_146_; 
lean_inc(v_A_143_);
v___x_144_ = lp_TensorEngine_TensorEngine_Blocks_chiA(v_N_138_, v_A_143_, v___f_139_);
v___x_145_ = lean_apply_3(v_h_140_, v_A_143_, v_e_141_, v___f_142_);
v___f_146_ = lean_alloc_closure((void*)(lp_mathlib_Real_definition___lam__0_00___x40_Mathlib_Basic_Real_Basic_1745762101____hygCtx___hyg_2_), 3, 2);
lean_closure_set(v___f_146_, 0, v___x_144_);
lean_closure_set(v___f_146_, 1, v___x_145_);
return v___f_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_gateMix(lean_object* v_N_147_, lean_object* v_h_148_, lean_object* v_e_149_, lean_object* v_x_150_){
_start:
{
lean_object* v___f_151_; lean_object* v___f_152_; lean_object* v___f_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
lean_inc(v_x_150_);
v___f_151_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__0), 2, 1);
lean_closure_set(v___f_151_, 0, v_x_150_);
lean_inc_n(v_N_147_, 2);
v___f_152_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__1___boxed), 3, 2);
lean_closure_set(v___f_152_, 0, v_N_147_);
lean_closure_set(v___f_152_, 1, v_x_150_);
v___f_153_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Blocks_gateMix___lam__2), 6, 5);
lean_closure_set(v___f_153_, 0, v_N_147_);
lean_closure_set(v___f_153_, 1, v___f_151_);
lean_closure_set(v___f_153_, 2, v_h_148_);
lean_closure_set(v___f_153_, 3, v_e_149_);
lean_closure_set(v___f_153_, 4, v___f_152_);
v___x_154_ = l_List_finRange(v_N_147_);
v___x_155_ = lp_mathlib_Finset_powerset___redArg(v___x_154_);
v___x_156_ = lp_TensorEngine_Finset_sum___at___00TensorEngine_Programs_mv_spec__0___redArg(v___x_155_, v___f_153_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_plainGate(lean_object* v_N_157_, lean_object* v_w_158_, lean_object* v_A_159_, lean_object* v_e_160_, lean_object* v_r_161_){
_start:
{
lean_object* v___x_162_; uint8_t v___x_163_; 
v___x_162_ = lean_alloc_closure((void*)(l_instDecidableEqFin___boxed), 3, 1);
lean_closure_set(v___x_162_, 0, v_N_157_);
lean_inc(v_e_160_);
v___x_163_ = lp_mathlib_Multiset_decidableMem___aux__1___redArg(v___x_162_, v_e_160_, v_A_159_);
if (v___x_163_ == 0)
{
lean_object* v___x_164_; 
lean_dec(v_r_161_);
lean_dec(v_e_160_);
lean_dec(v_w_158_);
v___x_164_ = lp_mathlib_Real_definition_00___x40_Mathlib_Basic_Real_Basic_3335671075____hygCtx___hyg_2_;
return v___x_164_;
}
else
{
lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_165_ = lean_apply_1(v_r_161_, v_e_160_);
v___x_166_ = lean_apply_1(v_w_158_, v___x_165_);
return v___x_166_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE___lam__0(lean_object* v_j_167_){
_start:
{
lean_object* v___x_168_; 
v___x_168_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_168_, 0, v_j_167_);
return v___x_168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Blocks_fnE(lean_object* v_d_170_, lean_object* v_g_171_){
_start:
{
lean_object* v___f_172_; lean_object* v___x_173_; 
v___f_172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Blocks_fnE___closed__0));
v___x_173_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_173_, 0, v_d_170_);
lean_ctor_set(v___x_173_, 1, v_g_171_);
lean_ctor_set(v___x_173_, 2, v___f_172_);
return v___x_173_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_PwBlock(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Blocks_TopK(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_PLx(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Blocks_PwBlock(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
