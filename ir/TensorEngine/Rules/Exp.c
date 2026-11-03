// Lean compiler output
// Module: TensorEngine.Rules.Exp
// Imports: public import Init public meta import Init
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
uint8_t lean_string_dec_lt(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* l_String_decEq___boxed(lean_object*, lean_object*);
lean_object* l_List_eraseDupsBy___redArg(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_to_list(lean_object*);
uint8_t l_instDecidableEqRat_decEq(lean_object*, lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Rat_mul(lean_object*, lean_object*);
uint8_t l_Rat_instDecidableLe(lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_add(lean_object*, lean_object*);
lean_object* l_Rat_sub(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_Int_repr(lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
uint8_t l_List_isEmpty___redArg(lean_object*);
lean_object* l_String_intercalate(lean_object*, lean_object*);
lean_object* l_List_MergeSort_Internal_mergeSortTR_u2082___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_get(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_get___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_axes_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_axes(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_insertSorted(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_isort(lean_object*);
static const lean_closure_object lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_String_decEq___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxes(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_Exp_build_spec__0(lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_Exp_build___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_build___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_build___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_build(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_one;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_add___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Rat_add, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_add___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_sub___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)l_Rat_sub, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_sub___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max___lam__0(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_max___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Exp_max___lam__0, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_max___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min___lam__0(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_min___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Exp_min___lam__0, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_min___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_instAdd___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Exp_add, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_instAdd___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_instAdd___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_instAdd = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_instAdd___closed__0_value;
static const lean_closure_object lp_TensorEngine_TensorEngine_Rules_Exp_instSub___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Rules_Exp_sub, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_instSub___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_instSub___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_instSub = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_instSub___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_le___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_Exp_maxList_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Exp_ratToString___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "/"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_ratToString___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_ratToString___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_ratToString(lean_object*);
static const lean_string_object lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ":"};
static const lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_toStr(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0(lean_object* v_a_1_, lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = lean_box(0);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v_fst_6_; uint8_t v___x_7_; 
v_head_4_ = lean_ctor_get(v_x_2_, 0);
v_tail_5_ = lean_ctor_get(v_x_2_, 1);
v_fst_6_ = lean_ctor_get(v_head_4_, 0);
v___x_7_ = lean_string_dec_eq(v_fst_6_, v_a_1_);
if (v___x_7_ == 0)
{
v_x_2_ = v_tail_5_;
goto _start;
}
else
{
lean_object* v___x_9_; 
lean_inc(v_head_4_);
v___x_9_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_9_, 0, v_head_4_);
return v___x_9_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0___boxed(lean_object* v_a_10_, lean_object* v_x_11_){
_start:
{
lean_object* v_res_12_; 
v_res_12_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0(v_a_10_, v_x_11_);
lean_dec(v_x_11_);
lean_dec_ref(v_a_10_);
return v_res_12_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_13_ = lean_unsigned_to_nat(0u);
v___x_14_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_13_);
return v___x_14_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_get(lean_object* v_e_15_, lean_object* v_a_16_){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0(v_a_16_, v_e_15_);
if (lean_obj_tag(v___x_17_) == 0)
{
lean_object* v___x_18_; 
v___x_18_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0, &lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0);
return v___x_18_;
}
else
{
lean_object* v_val_19_; lean_object* v_snd_20_; 
v_val_19_ = lean_ctor_get(v___x_17_, 0);
lean_inc(v_val_19_);
lean_dec_ref_known(v___x_17_, 1);
v_snd_20_ = lean_ctor_get(v_val_19_, 1);
lean_inc(v_snd_20_);
lean_dec(v_val_19_);
return v_snd_20_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_get___boxed(lean_object* v_e_21_, lean_object* v_a_22_){
_start:
{
lean_object* v_res_23_; 
v_res_23_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_e_21_, v_a_22_);
lean_dec_ref(v_a_22_);
lean_dec(v_e_21_);
return v_res_23_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_axes_spec__0(lean_object* v_a_24_, lean_object* v_a_25_){
_start:
{
if (lean_obj_tag(v_a_24_) == 0)
{
lean_object* v___x_26_; 
v___x_26_ = l_List_reverse___redArg(v_a_25_);
return v___x_26_;
}
else
{
lean_object* v_head_27_; lean_object* v_tail_28_; lean_object* v___x_30_; uint8_t v_isShared_31_; uint8_t v_isSharedCheck_37_; 
v_head_27_ = lean_ctor_get(v_a_24_, 0);
v_tail_28_ = lean_ctor_get(v_a_24_, 1);
v_isSharedCheck_37_ = !lean_is_exclusive(v_a_24_);
if (v_isSharedCheck_37_ == 0)
{
v___x_30_ = v_a_24_;
v_isShared_31_ = v_isSharedCheck_37_;
goto v_resetjp_29_;
}
else
{
lean_inc(v_tail_28_);
lean_inc(v_head_27_);
lean_dec(v_a_24_);
v___x_30_ = lean_box(0);
v_isShared_31_ = v_isSharedCheck_37_;
goto v_resetjp_29_;
}
v_resetjp_29_:
{
lean_object* v_fst_32_; lean_object* v___x_34_; 
v_fst_32_ = lean_ctor_get(v_head_27_, 0);
lean_inc(v_fst_32_);
lean_dec(v_head_27_);
if (v_isShared_31_ == 0)
{
lean_ctor_set(v___x_30_, 1, v_a_25_);
lean_ctor_set(v___x_30_, 0, v_fst_32_);
v___x_34_ = v___x_30_;
goto v_reusejp_33_;
}
else
{
lean_object* v_reuseFailAlloc_36_; 
v_reuseFailAlloc_36_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_36_, 0, v_fst_32_);
lean_ctor_set(v_reuseFailAlloc_36_, 1, v_a_25_);
v___x_34_ = v_reuseFailAlloc_36_;
goto v_reusejp_33_;
}
v_reusejp_33_:
{
v_a_24_ = v_tail_28_;
v_a_25_ = v___x_34_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_axes(lean_object* v_e_38_){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; 
v___x_39_ = lean_box(0);
v___x_40_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_axes_spec__0(v_e_38_, v___x_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_insertSorted(lean_object* v_a_41_, lean_object* v_x_42_){
_start:
{
if (lean_obj_tag(v_x_42_) == 0)
{
lean_object* v___x_43_; 
v___x_43_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_43_, 0, v_a_41_);
lean_ctor_set(v___x_43_, 1, v_x_42_);
return v___x_43_;
}
else
{
lean_object* v_head_44_; lean_object* v_tail_45_; uint8_t v___x_46_; 
v_head_44_ = lean_ctor_get(v_x_42_, 0);
v_tail_45_ = lean_ctor_get(v_x_42_, 1);
v___x_46_ = lean_string_dec_lt(v_head_44_, v_a_41_);
if (v___x_46_ == 0)
{
lean_object* v___x_47_; 
v___x_47_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_47_, 0, v_a_41_);
lean_ctor_set(v___x_47_, 1, v_x_42_);
return v___x_47_;
}
else
{
lean_object* v___x_49_; uint8_t v_isShared_50_; uint8_t v_isSharedCheck_55_; 
lean_inc(v_tail_45_);
lean_inc(v_head_44_);
v_isSharedCheck_55_ = !lean_is_exclusive(v_x_42_);
if (v_isSharedCheck_55_ == 0)
{
lean_object* v_unused_56_; lean_object* v_unused_57_; 
v_unused_56_ = lean_ctor_get(v_x_42_, 1);
lean_dec(v_unused_56_);
v_unused_57_ = lean_ctor_get(v_x_42_, 0);
lean_dec(v_unused_57_);
v___x_49_ = v_x_42_;
v_isShared_50_ = v_isSharedCheck_55_;
goto v_resetjp_48_;
}
else
{
lean_dec(v_x_42_);
v___x_49_ = lean_box(0);
v_isShared_50_ = v_isSharedCheck_55_;
goto v_resetjp_48_;
}
v_resetjp_48_:
{
lean_object* v___x_51_; lean_object* v___x_53_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Rules_Exp_insertSorted(v_a_41_, v_tail_45_);
if (v_isShared_50_ == 0)
{
lean_ctor_set(v___x_49_, 1, v___x_51_);
v___x_53_ = v___x_49_;
goto v_reusejp_52_;
}
else
{
lean_object* v_reuseFailAlloc_54_; 
v_reuseFailAlloc_54_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_54_, 0, v_head_44_);
lean_ctor_set(v_reuseFailAlloc_54_, 1, v___x_51_);
v___x_53_ = v_reuseFailAlloc_54_;
goto v_reusejp_52_;
}
v_reusejp_52_:
{
return v___x_53_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_isort(lean_object* v_x_58_){
_start:
{
if (lean_obj_tag(v_x_58_) == 0)
{
return v_x_58_;
}
else
{
lean_object* v_head_59_; lean_object* v_tail_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v_head_59_ = lean_ctor_get(v_x_58_, 0);
lean_inc(v_head_59_);
v_tail_60_ = lean_ctor_get(v_x_58_, 1);
lean_inc(v_tail_60_);
lean_dec_ref_known(v_x_58_, 2);
v___x_61_ = lp_TensorEngine_TensorEngine_Rules_Exp_isort(v_tail_60_);
v___x_62_ = lp_TensorEngine_TensorEngine_Rules_Exp_insertSorted(v_head_59_, v___x_61_);
return v___x_62_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0(lean_object* v_as_64_){
_start:
{
lean_object* v___f_65_; lean_object* v___x_66_; 
v___f_65_ = ((lean_object*)(lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0___closed__0));
v___x_66_ = l_List_eraseDupsBy___redArg(v___f_65_, v_as_64_);
return v___x_66_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxes(lean_object* v_axes_67_){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_68_ = lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0(v_axes_67_);
v___x_69_ = lp_TensorEngine_TensorEngine_Rules_Exp_isort(v___x_68_);
return v___x_69_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0(lean_object* v_a_70_, lean_object* v_b_71_){
_start:
{
uint8_t v___x_72_; 
v___x_72_ = lean_string_dec_lt(v_b_71_, v_a_70_);
if (v___x_72_ == 0)
{
uint8_t v___x_73_; 
v___x_73_ = 1;
return v___x_73_;
}
else
{
uint8_t v___x_74_; 
v___x_74_ = 0;
return v___x_74_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0___boxed(lean_object* v_a_75_, lean_object* v_b_76_){
_start:
{
uint8_t v_res_77_; lean_object* v_r_78_; 
v_res_77_ = lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___lam__0(v_a_75_, v_b_76_);
lean_dec_ref(v_b_76_);
lean_dec_ref(v_a_75_);
v_r_78_ = lean_box(v_res_77_);
return v_r_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge(lean_object* v_axes_80_){
_start:
{
lean_object* v___f_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v___f_81_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_sortAxesMerge___closed__0));
v___x_82_ = lp_TensorEngine_List_eraseDups___at___00TensorEngine_Rules_Exp_sortAxes_spec__0(v_axes_80_);
v___x_83_ = l_List_MergeSort_Internal_mergeSortTR_u2082___redArg(v___x_82_, v___f_81_);
return v___x_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_Exp_build_spec__0(lean_object* v_f_84_, lean_object* v_a_85_, lean_object* v_a_86_){
_start:
{
if (lean_obj_tag(v_a_85_) == 0)
{
lean_object* v___x_87_; 
lean_dec_ref(v_f_84_);
v___x_87_ = lean_array_to_list(v_a_86_);
return v___x_87_;
}
else
{
lean_object* v_head_88_; lean_object* v_tail_89_; lean_object* v___x_91_; uint8_t v_isShared_92_; uint8_t v_isSharedCheck_102_; 
v_head_88_ = lean_ctor_get(v_a_85_, 0);
v_tail_89_ = lean_ctor_get(v_a_85_, 1);
v_isSharedCheck_102_ = !lean_is_exclusive(v_a_85_);
if (v_isSharedCheck_102_ == 0)
{
v___x_91_ = v_a_85_;
v_isShared_92_ = v_isSharedCheck_102_;
goto v_resetjp_90_;
}
else
{
lean_inc(v_tail_89_);
lean_inc(v_head_88_);
lean_dec(v_a_85_);
v___x_91_ = lean_box(0);
v_isShared_92_ = v_isSharedCheck_102_;
goto v_resetjp_90_;
}
v_resetjp_90_:
{
lean_object* v___x_93_; lean_object* v___x_94_; uint8_t v___x_95_; 
lean_inc_ref(v_f_84_);
lean_inc(v_head_88_);
v___x_93_ = lean_apply_1(v_f_84_, v_head_88_);
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0, &lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0);
v___x_95_ = l_instDecidableEqRat_decEq(v___x_93_, v___x_94_);
if (v___x_95_ == 0)
{
lean_object* v___x_97_; 
if (v_isShared_92_ == 0)
{
lean_ctor_set_tag(v___x_91_, 0);
lean_ctor_set(v___x_91_, 1, v___x_93_);
v___x_97_ = v___x_91_;
goto v_reusejp_96_;
}
else
{
lean_object* v_reuseFailAlloc_100_; 
v_reuseFailAlloc_100_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_100_, 0, v_head_88_);
lean_ctor_set(v_reuseFailAlloc_100_, 1, v___x_93_);
v___x_97_ = v_reuseFailAlloc_100_;
goto v_reusejp_96_;
}
v_reusejp_96_:
{
lean_object* v___x_98_; 
v___x_98_ = lean_array_push(v_a_86_, v___x_97_);
v_a_85_ = v_tail_89_;
v_a_86_ = v___x_98_;
goto _start;
}
}
else
{
lean_dec_ref(v___x_93_);
lean_del_object(v___x_91_);
lean_dec(v_head_88_);
v_a_85_ = v_tail_89_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_build(lean_object* v_axes_105_, lean_object* v_f_106_){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = lp_TensorEngine_TensorEngine_Rules_Exp_sortAxes(v_axes_105_);
v___x_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_build___closed__0));
v___x_109_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_Exp_build_spec__0(v_f_106_, v___x_107_, v___x_108_);
return v___x_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0(lean_object* v_e_110_, lean_object* v_g_111_, lean_object* v_op_112_, lean_object* v_a_113_){
_start:
{
lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_114_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_e_110_, v_a_113_);
v___x_115_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_g_111_, v_a_113_);
v___x_116_ = lean_apply_2(v_op_112_, v___x_114_, v___x_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0___boxed(lean_object* v_e_117_, lean_object* v_g_118_, lean_object* v_op_119_, lean_object* v_a_120_){
_start:
{
lean_object* v_res_121_; 
v_res_121_ = lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0(v_e_117_, v_g_118_, v_op_119_, v_a_120_);
lean_dec_ref(v_a_120_);
lean_dec(v_g_118_);
lean_dec(v_e_117_);
return v_res_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_combine(lean_object* v_op_122_, lean_object* v_e_123_, lean_object* v_g_124_){
_start:
{
lean_object* v___f_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
lean_inc(v_g_124_);
lean_inc(v_e_123_);
v___f_125_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Exp_combine___lam__0___boxed), 4, 3);
lean_closure_set(v___f_125_, 0, v_e_123_);
lean_closure_set(v___f_125_, 1, v_g_124_);
lean_closure_set(v___f_125_, 2, v_op_122_);
v___x_126_ = lp_TensorEngine_TensorEngine_Rules_Exp_axes(v_e_123_);
v___x_127_ = lp_TensorEngine_TensorEngine_Rules_Exp_axes(v_g_124_);
v___x_128_ = l_List_appendTR___redArg(v___x_126_, v___x_127_);
v___x_129_ = lp_TensorEngine_TensorEngine_Rules_Exp_build(v___x_128_, v___f_125_);
return v___x_129_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Exp_one(void){
_start:
{
lean_object* v___x_130_; 
v___x_130_ = lean_box(0);
return v___x_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object* v_e_132_, lean_object* v_g_133_){
_start:
{
lean_object* v___f_134_; lean_object* v___x_135_; 
v___f_134_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_add___closed__0));
v___x_135_ = lp_TensorEngine_TensorEngine_Rules_Exp_combine(v___f_134_, v_e_132_, v_g_133_);
return v___x_135_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object* v_e_137_, lean_object* v_g_138_){
_start:
{
lean_object* v___f_139_; lean_object* v___x_140_; 
v___f_139_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_sub___closed__0));
v___x_140_ = lp_TensorEngine_TensorEngine_Rules_Exp_combine(v___f_139_, v_e_137_, v_g_138_);
return v___x_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max___lam__0(lean_object* v_x_141_, lean_object* v_y_142_){
_start:
{
uint8_t v___x_143_; 
lean_inc_ref(v_y_142_);
lean_inc_ref(v_x_141_);
v___x_143_ = l_Rat_instDecidableLe(v_x_141_, v_y_142_);
if (v___x_143_ == 0)
{
lean_dec_ref(v_y_142_);
return v_x_141_;
}
else
{
lean_dec_ref(v_x_141_);
return v_y_142_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max(lean_object* v_e_145_, lean_object* v_g_146_){
_start:
{
lean_object* v___f_147_; lean_object* v___x_148_; 
v___f_147_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_max___closed__0));
v___x_148_ = lp_TensorEngine_TensorEngine_Rules_Exp_combine(v___f_147_, v_e_145_, v_g_146_);
return v___x_148_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min___lam__0(lean_object* v_x_149_, lean_object* v_y_150_){
_start:
{
uint8_t v___x_151_; 
lean_inc_ref(v_y_150_);
lean_inc_ref(v_x_149_);
v___x_151_ = l_Rat_instDecidableLe(v_x_149_, v_y_150_);
if (v___x_151_ == 0)
{
lean_dec_ref(v_x_149_);
return v_y_150_;
}
else
{
lean_dec_ref(v_y_150_);
return v_x_149_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min(lean_object* v_e_153_, lean_object* v_g_154_){
_start:
{
lean_object* v___f_155_; lean_object* v___x_156_; 
v___f_155_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_min___closed__0));
v___x_156_ = lp_TensorEngine_TensorEngine_Rules_Exp_combine(v___f_155_, v_e_153_, v_g_154_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0(lean_object* v_e_157_, lean_object* v_k_158_, lean_object* v_a_159_){
_start:
{
lean_object* v___x_160_; lean_object* v___x_161_; 
v___x_160_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_e_157_, v_a_159_);
v___x_161_ = l_Rat_mul(v_k_158_, v___x_160_);
return v___x_161_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0___boxed(lean_object* v_e_162_, lean_object* v_k_163_, lean_object* v_a_164_){
_start:
{
lean_object* v_res_165_; 
v_res_165_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0(v_e_162_, v_k_163_, v_a_164_);
lean_dec_ref(v_a_164_);
lean_dec_ref(v_k_163_);
lean_dec(v_e_162_);
return v_res_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object* v_k_166_, lean_object* v_e_167_){
_start:
{
lean_object* v___f_168_; lean_object* v___x_169_; lean_object* v___x_170_; 
lean_inc(v_e_167_);
v___f_168_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Exp_smul___lam__0___boxed), 3, 2);
lean_closure_set(v___f_168_, 0, v_e_167_);
lean_closure_set(v___f_168_, 1, v_k_166_);
v___x_169_ = lp_TensorEngine_TensorEngine_Rules_Exp_axes(v_e_167_);
v___x_170_ = lp_TensorEngine_TensorEngine_Rules_Exp_build(v___x_169_, v___f_168_);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_171_ = lean_unsigned_to_nat(1u);
v___x_172_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_171_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0, &lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__0);
v___x_174_ = l_Rat_neg(v___x_173_);
return v___x_174_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg(lean_object* v_e_175_){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1, &lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Exp_neg___closed__1);
v___x_177_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_176_, v_e_175_);
return v___x_177_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0(lean_object* v_e_182_, lean_object* v_g_183_, lean_object* v_x_184_){
_start:
{
if (lean_obj_tag(v_x_184_) == 0)
{
uint8_t v___x_185_; 
v___x_185_ = 1;
return v___x_185_;
}
else
{
lean_object* v_head_186_; lean_object* v_tail_187_; lean_object* v___x_188_; lean_object* v___x_189_; uint8_t v___x_190_; 
v_head_186_ = lean_ctor_get(v_x_184_, 0);
v_tail_187_ = lean_ctor_get(v_x_184_, 1);
v___x_188_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_e_182_, v_head_186_);
v___x_189_ = lp_TensorEngine_TensorEngine_Rules_Exp_get(v_g_183_, v_head_186_);
v___x_190_ = l_Rat_instDecidableLe(v___x_188_, v___x_189_);
if (v___x_190_ == 0)
{
return v___x_190_;
}
else
{
v_x_184_ = v_tail_187_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0___boxed(lean_object* v_e_192_, lean_object* v_g_193_, lean_object* v_x_194_){
_start:
{
uint8_t v_res_195_; lean_object* v_r_196_; 
v_res_195_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0(v_e_192_, v_g_193_, v_x_194_);
lean_dec(v_x_194_);
lean_dec(v_g_193_);
lean_dec(v_e_192_);
v_r_196_ = lean_box(v_res_195_);
return v_r_196_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object* v_e_197_, lean_object* v_g_198_){
_start:
{
lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; uint8_t v___x_202_; 
lean_inc(v_e_197_);
v___x_199_ = lp_TensorEngine_TensorEngine_Rules_Exp_axes(v_e_197_);
lean_inc(v_g_198_);
v___x_200_ = lp_TensorEngine_TensorEngine_Rules_Exp_axes(v_g_198_);
v___x_201_ = l_List_appendTR___redArg(v___x_199_, v___x_200_);
v___x_202_ = lp_TensorEngine_List_all___at___00TensorEngine_Rules_Exp_le_spec__0(v_e_197_, v_g_198_, v___x_201_);
lean_dec(v___x_201_);
lean_dec(v_g_198_);
lean_dec(v_e_197_);
return v___x_202_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_le___boxed(lean_object* v_e_203_, lean_object* v_g_204_){
_start:
{
uint8_t v_res_205_; lean_object* v_r_206_; 
v_res_205_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_e_203_, v_g_204_);
v_r_206_ = lean_box(v_res_205_);
return v_r_206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_Exp_maxList_spec__0(lean_object* v_x_207_, lean_object* v_x_208_){
_start:
{
if (lean_obj_tag(v_x_208_) == 0)
{
return v_x_207_;
}
else
{
lean_object* v_head_209_; lean_object* v_tail_210_; lean_object* v___x_211_; 
v_head_209_ = lean_ctor_get(v_x_208_, 0);
lean_inc(v_head_209_);
v_tail_210_ = lean_ctor_get(v_x_208_, 1);
lean_inc(v_tail_210_);
lean_dec_ref_known(v_x_208_, 2);
v___x_211_ = lp_TensorEngine_TensorEngine_Rules_Exp_max(v_x_207_, v_head_209_);
v_x_207_ = v___x_211_;
v_x_208_ = v_tail_210_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object* v_x_213_){
_start:
{
if (lean_obj_tag(v_x_213_) == 0)
{
lean_object* v___x_214_; 
v___x_214_ = lean_box(0);
return v___x_214_;
}
else
{
lean_object* v_head_215_; lean_object* v_tail_216_; lean_object* v___x_217_; lean_object* v___x_218_; 
v_head_215_ = lean_ctor_get(v_x_213_, 0);
lean_inc(v_head_215_);
v_tail_216_ = lean_ctor_get(v_x_213_, 1);
lean_inc(v_tail_216_);
lean_dec_ref_known(v_x_213_, 2);
v___x_217_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_Exp_maxList_spec__0(v_head_215_, v_tail_216_);
v___x_218_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_218_, 0, v___x_217_);
return v___x_218_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0(lean_object* v_pairs_219_, lean_object* v_a_220_){
_start:
{
lean_object* v___x_221_; lean_object* v___x_222_; 
v___x_221_ = l_List_reverse___redArg(v_pairs_219_);
v___x_222_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Exp_get_spec__0(v_a_220_, v___x_221_);
lean_dec(v___x_221_);
if (lean_obj_tag(v___x_222_) == 0)
{
lean_object* v___x_223_; 
v___x_223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0, &lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Exp_get___closed__0);
return v___x_223_;
}
else
{
lean_object* v_val_224_; lean_object* v_snd_225_; 
v_val_224_ = lean_ctor_get(v___x_222_, 0);
lean_inc(v_val_224_);
lean_dec_ref_known(v___x_222_, 1);
v_snd_225_ = lean_ctor_get(v_val_224_, 1);
lean_inc(v_snd_225_);
lean_dec(v_val_224_);
return v_snd_225_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0___boxed(lean_object* v_pairs_226_, lean_object* v_a_227_){
_start:
{
lean_object* v_res_228_; 
v_res_228_ = lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0(v_pairs_226_, v_a_227_);
lean_dec_ref(v_a_227_);
return v_res_228_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize(lean_object* v_pairs_229_){
_start:
{
lean_object* v___f_230_; lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; 
lean_inc(v_pairs_229_);
v___f_230_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Exp_normalize___lam__0___boxed), 2, 1);
lean_closure_set(v___f_230_, 0, v_pairs_229_);
v___x_231_ = lean_box(0);
v___x_232_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_axes_spec__0(v_pairs_229_, v___x_231_);
v___x_233_ = lp_TensorEngine_TensorEngine_Rules_Exp_build(v___x_232_, v___f_230_);
return v___x_233_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_ratToString(lean_object* v_q_235_){
_start:
{
lean_object* v_num_236_; lean_object* v_den_237_; lean_object* v___x_238_; uint8_t v___x_239_; 
v_num_236_ = lean_ctor_get(v_q_235_, 0);
lean_inc(v_num_236_);
v_den_237_ = lean_ctor_get(v_q_235_, 1);
lean_inc(v_den_237_);
lean_dec_ref(v_q_235_);
v___x_238_ = lean_unsigned_to_nat(1u);
v___x_239_ = lean_nat_dec_eq(v_den_237_, v___x_238_);
if (v___x_239_ == 0)
{
lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; 
v___x_240_ = l_Int_repr(v_num_236_);
lean_dec(v_num_236_);
v___x_241_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_ratToString___closed__0));
v___x_242_ = lean_string_append(v___x_240_, v___x_241_);
v___x_243_ = l_Nat_reprFast(v_den_237_);
v___x_244_ = lean_string_append(v___x_242_, v___x_243_);
lean_dec_ref(v___x_243_);
return v___x_244_;
}
else
{
lean_object* v___x_245_; 
lean_dec(v_den_237_);
v___x_245_ = l_Int_repr(v_num_236_);
lean_dec(v_num_236_);
return v___x_245_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0(lean_object* v_a_247_, lean_object* v_a_248_){
_start:
{
if (lean_obj_tag(v_a_247_) == 0)
{
lean_object* v___x_249_; 
v___x_249_ = l_List_reverse___redArg(v_a_248_);
return v___x_249_;
}
else
{
lean_object* v_head_250_; lean_object* v_tail_251_; lean_object* v___x_253_; uint8_t v_isShared_254_; uint8_t v_isSharedCheck_265_; 
v_head_250_ = lean_ctor_get(v_a_247_, 0);
v_tail_251_ = lean_ctor_get(v_a_247_, 1);
v_isSharedCheck_265_ = !lean_is_exclusive(v_a_247_);
if (v_isSharedCheck_265_ == 0)
{
v___x_253_ = v_a_247_;
v_isShared_254_ = v_isSharedCheck_265_;
goto v_resetjp_252_;
}
else
{
lean_inc(v_tail_251_);
lean_inc(v_head_250_);
lean_dec(v_a_247_);
v___x_253_ = lean_box(0);
v_isShared_254_ = v_isSharedCheck_265_;
goto v_resetjp_252_;
}
v_resetjp_252_:
{
lean_object* v_fst_255_; lean_object* v_snd_256_; lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; lean_object* v___x_262_; 
v_fst_255_ = lean_ctor_get(v_head_250_, 0);
lean_inc(v_fst_255_);
v_snd_256_ = lean_ctor_get(v_head_250_, 1);
lean_inc(v_snd_256_);
lean_dec(v_head_250_);
v___x_257_ = ((lean_object*)(lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0___closed__0));
v___x_258_ = lean_string_append(v_fst_255_, v___x_257_);
v___x_259_ = lp_TensorEngine_TensorEngine_Rules_Exp_ratToString(v_snd_256_);
v___x_260_ = lean_string_append(v___x_258_, v___x_259_);
lean_dec_ref(v___x_259_);
if (v_isShared_254_ == 0)
{
lean_ctor_set(v___x_253_, 1, v_a_248_);
lean_ctor_set(v___x_253_, 0, v___x_260_);
v___x_262_ = v___x_253_;
goto v_reusejp_261_;
}
else
{
lean_object* v_reuseFailAlloc_264_; 
v_reuseFailAlloc_264_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_264_, 0, v___x_260_);
lean_ctor_set(v_reuseFailAlloc_264_, 1, v_a_248_);
v___x_262_ = v_reuseFailAlloc_264_;
goto v_reusejp_261_;
}
v_reusejp_261_:
{
v_a_247_ = v_tail_251_;
v_a_248_ = v___x_262_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_toStr(lean_object* v_e_268_){
_start:
{
uint8_t v___x_269_; 
v___x_269_ = l_List_isEmpty___redArg(v_e_268_);
if (v___x_269_ == 0)
{
lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; lean_object* v___x_273_; 
v___x_270_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__0));
v___x_271_ = lean_box(0);
v___x_272_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Exp_toStr_spec__0(v_e_268_, v___x_271_);
v___x_273_ = l_String_intercalate(v___x_270_, v___x_272_);
return v___x_273_;
}
else
{
lean_object* v___x_274_; 
lean_dec(v_e_268_);
v___x_274_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Exp_toStr___closed__1));
return v___x_274_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Exp(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_Exp_one = _init_lp_TensorEngine_TensorEngine_Rules_Exp_one();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Exp_one);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
