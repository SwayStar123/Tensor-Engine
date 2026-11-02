// Lean compiler output
// Module: PrimCheck.Parse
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
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
double lean_float_of_nat(lean_object*);
lean_object* lean_array_fget_borrowed(lean_object*, lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
uint64_t lean_float_to_bits(double);
lean_object* lean_uint64_to_nat(uint64_t);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* lean_string_utf8_byte_size(lean_object*);
lean_object* l_String_Slice_toNat_x3f(lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint64_t lean_uint64_of_nat(lean_object*);
double lean_float_of_bits(uint64_t);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_get_stdin();
lean_object* lean_get_stdout();
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_String_Slice_Pos_revSkipWhile___at___00String_trimRight_spec__0(lean_object*, lean_object*);
lean_object* l_String_Slice_toString(lean_object*);
lean_object* l_String_splitOnAux(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* l_String_intercalate(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* l_IO_FS_Stream_putStrLn(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_PrimCheck_token___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "unexpected end of input"};
static const lean_object* lp_TensorEngine_PrimCheck_token___closed__0 = (const lean_object*)&lp_TensorEngine_PrimCheck_token___closed__0_value;
static const lean_ctor_object lp_TensorEngine_PrimCheck_token___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_PrimCheck_token___closed__0_value)}};
static const lean_object* lp_TensorEngine_PrimCheck_token___closed__1 = (const lean_object*)&lp_TensorEngine_PrimCheck_token___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_token(lean_object*);
static const lean_string_object lp_TensorEngine_PrimCheck_nat___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 33, .m_capacity = 33, .m_length = 32, .m_data = "expected a natural number, got '"};
static const lean_object* lp_TensorEngine_PrimCheck_nat___closed__0 = (const lean_object*)&lp_TensorEngine_PrimCheck_nat___closed__0_value;
static const lean_string_object lp_TensorEngine_PrimCheck_nat___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_PrimCheck_nat___closed__1 = (const lean_object*)&lp_TensorEngine_PrimCheck_nat___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
static lean_once_cell_t lp_TensorEngine_PrimCheck_float___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_PrimCheck_float___closed__0;
static const lean_string_object lp_TensorEngine_PrimCheck_float___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 25, .m_capacity = 25, .m_length = 24, .m_data = " is not a 64-bit pattern"};
static const lean_object* lp_TensorEngine_PrimCheck_float___closed__1 = (const lean_object*)&lp_TensorEngine_PrimCheck_float___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
LEAN_EXPORT double lp_TensorEngine_PrimCheck_vector___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_vector___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_PrimCheck_vector___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_PrimCheck_vector___closed__0 = (const lean_object*)&lp_TensorEngine_PrimCheck_vector___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_PrimCheck_matrix___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_flatten_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00PrimCheck_flatten_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_values(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_evalLine_spec__1(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_PrimCheck_evalLine___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "error: "};
static const lean_object* lp_TensorEngine_PrimCheck_evalLine___closed__0 = (const lean_object*)&lp_TensorEngine_PrimCheck_evalLine___closed__0_value;
static const lean_string_object lp_TensorEngine_PrimCheck_evalLine___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = " "};
static const lean_object* lp_TensorEngine_PrimCheck_evalLine___closed__1 = (const lean_object*)&lp_TensorEngine_PrimCheck_evalLine___closed__1_value;
static const lean_string_object lp_TensorEngine_PrimCheck_evalLine___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = " unused tokens"};
static const lean_object* lp_TensorEngine_PrimCheck_evalLine___closed__2 = (const lean_object*)&lp_TensorEngine_PrimCheck_evalLine___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_evalLine(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_evalLine___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_loop(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_loop___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_mainWith___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_token(lean_object* v_a_4_){
_start:
{
if (lean_obj_tag(v_a_4_) == 0)
{
lean_object* v___x_5_; 
v___x_5_ = ((lean_object*)(lp_TensorEngine_PrimCheck_token___closed__1));
return v___x_5_;
}
else
{
lean_object* v_head_6_; lean_object* v_tail_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_15_; 
v_head_6_ = lean_ctor_get(v_a_4_, 0);
v_tail_7_ = lean_ctor_get(v_a_4_, 1);
v_isSharedCheck_15_ = !lean_is_exclusive(v_a_4_);
if (v_isSharedCheck_15_ == 0)
{
v___x_9_ = v_a_4_;
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_tail_7_);
lean_inc(v_head_6_);
lean_dec(v_a_4_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_15_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
lean_object* v___x_12_; 
if (v_isShared_10_ == 0)
{
lean_ctor_set_tag(v___x_9_, 0);
v___x_12_ = v___x_9_;
goto v_reusejp_11_;
}
else
{
lean_object* v_reuseFailAlloc_14_; 
v_reuseFailAlloc_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_14_, 0, v_head_6_);
lean_ctor_set(v_reuseFailAlloc_14_, 1, v_tail_7_);
v___x_12_ = v_reuseFailAlloc_14_;
goto v_reusejp_11_;
}
v_reusejp_11_:
{
lean_object* v___x_13_; 
v___x_13_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
return v___x_13_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_nat(lean_object* v_a_18_){
_start:
{
lean_object* v___x_19_; 
v___x_19_ = lp_TensorEngine_PrimCheck_token(v_a_18_);
if (lean_obj_tag(v___x_19_) == 0)
{
lean_object* v_a_20_; lean_object* v___x_22_; uint8_t v_isShared_23_; uint8_t v_isSharedCheck_27_; 
v_a_20_ = lean_ctor_get(v___x_19_, 0);
v_isSharedCheck_27_ = !lean_is_exclusive(v___x_19_);
if (v_isSharedCheck_27_ == 0)
{
v___x_22_ = v___x_19_;
v_isShared_23_ = v_isSharedCheck_27_;
goto v_resetjp_21_;
}
else
{
lean_inc(v_a_20_);
lean_dec(v___x_19_);
v___x_22_ = lean_box(0);
v_isShared_23_ = v_isSharedCheck_27_;
goto v_resetjp_21_;
}
v_resetjp_21_:
{
lean_object* v___x_25_; 
if (v_isShared_23_ == 0)
{
v___x_25_ = v___x_22_;
goto v_reusejp_24_;
}
else
{
lean_object* v_reuseFailAlloc_26_; 
v_reuseFailAlloc_26_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_26_, 0, v_a_20_);
v___x_25_ = v_reuseFailAlloc_26_;
goto v_reusejp_24_;
}
v_reusejp_24_:
{
return v___x_25_;
}
}
}
else
{
lean_object* v_a_28_; lean_object* v___x_30_; uint8_t v_isShared_31_; uint8_t v_isSharedCheck_56_; 
v_a_28_ = lean_ctor_get(v___x_19_, 0);
v_isSharedCheck_56_ = !lean_is_exclusive(v___x_19_);
if (v_isSharedCheck_56_ == 0)
{
v___x_30_ = v___x_19_;
v_isShared_31_ = v_isSharedCheck_56_;
goto v_resetjp_29_;
}
else
{
lean_inc(v_a_28_);
lean_dec(v___x_19_);
v___x_30_ = lean_box(0);
v_isShared_31_ = v_isSharedCheck_56_;
goto v_resetjp_29_;
}
v_resetjp_29_:
{
lean_object* v_fst_32_; lean_object* v_snd_33_; lean_object* v___x_35_; uint8_t v_isShared_36_; uint8_t v_isSharedCheck_55_; 
v_fst_32_ = lean_ctor_get(v_a_28_, 0);
v_snd_33_ = lean_ctor_get(v_a_28_, 1);
v_isSharedCheck_55_ = !lean_is_exclusive(v_a_28_);
if (v_isSharedCheck_55_ == 0)
{
v___x_35_ = v_a_28_;
v_isShared_36_ = v_isSharedCheck_55_;
goto v_resetjp_34_;
}
else
{
lean_inc(v_snd_33_);
lean_inc(v_fst_32_);
lean_dec(v_a_28_);
v___x_35_ = lean_box(0);
v_isShared_36_ = v_isSharedCheck_55_;
goto v_resetjp_34_;
}
v_resetjp_34_:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
v___x_37_ = lean_unsigned_to_nat(0u);
v___x_38_ = lean_string_utf8_byte_size(v_fst_32_);
lean_inc(v_fst_32_);
v___x_39_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_39_, 0, v_fst_32_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
lean_ctor_set(v___x_39_, 2, v___x_38_);
v___x_40_ = l_String_Slice_toNat_x3f(v___x_39_);
lean_dec_ref_known(v___x_39_, 3);
if (lean_obj_tag(v___x_40_) == 0)
{
lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_46_; 
lean_del_object(v___x_35_);
lean_dec(v_snd_33_);
v___x_41_ = ((lean_object*)(lp_TensorEngine_PrimCheck_nat___closed__0));
v___x_42_ = lean_string_append(v___x_41_, v_fst_32_);
lean_dec(v_fst_32_);
v___x_43_ = ((lean_object*)(lp_TensorEngine_PrimCheck_nat___closed__1));
v___x_44_ = lean_string_append(v___x_42_, v___x_43_);
if (v_isShared_31_ == 0)
{
lean_ctor_set_tag(v___x_30_, 0);
lean_ctor_set(v___x_30_, 0, v___x_44_);
v___x_46_ = v___x_30_;
goto v_reusejp_45_;
}
else
{
lean_object* v_reuseFailAlloc_47_; 
v_reuseFailAlloc_47_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_47_, 0, v___x_44_);
v___x_46_ = v_reuseFailAlloc_47_;
goto v_reusejp_45_;
}
v_reusejp_45_:
{
return v___x_46_;
}
}
else
{
lean_object* v_val_48_; lean_object* v___x_50_; 
lean_dec(v_fst_32_);
v_val_48_ = lean_ctor_get(v___x_40_, 0);
lean_inc(v_val_48_);
lean_dec_ref_known(v___x_40_, 1);
if (v_isShared_36_ == 0)
{
lean_ctor_set(v___x_35_, 0, v_val_48_);
v___x_50_ = v___x_35_;
goto v_reusejp_49_;
}
else
{
lean_object* v_reuseFailAlloc_54_; 
v_reuseFailAlloc_54_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_54_, 0, v_val_48_);
lean_ctor_set(v_reuseFailAlloc_54_, 1, v_snd_33_);
v___x_50_ = v_reuseFailAlloc_54_;
goto v_reusejp_49_;
}
v_reusejp_49_:
{
lean_object* v___x_52_; 
if (v_isShared_31_ == 0)
{
lean_ctor_set(v___x_30_, 0, v___x_50_);
v___x_52_ = v___x_30_;
goto v_reusejp_51_;
}
else
{
lean_object* v_reuseFailAlloc_53_; 
v_reuseFailAlloc_53_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_53_, 0, v___x_50_);
v___x_52_ = v_reuseFailAlloc_53_;
goto v_reusejp_51_;
}
v_reusejp_51_:
{
return v___x_52_;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_PrimCheck_float___closed__0(void){
_start:
{
lean_object* v___x_57_; 
v___x_57_ = lean_cstr_to_nat("18446744073709551616");
return v___x_57_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_float(lean_object* v_a_59_){
_start:
{
lean_object* v___x_60_; 
v___x_60_ = lp_TensorEngine_PrimCheck_nat(v_a_59_);
if (lean_obj_tag(v___x_60_) == 0)
{
lean_object* v_a_61_; lean_object* v___x_63_; uint8_t v_isShared_64_; uint8_t v_isSharedCheck_68_; 
v_a_61_ = lean_ctor_get(v___x_60_, 0);
v_isSharedCheck_68_ = !lean_is_exclusive(v___x_60_);
if (v_isSharedCheck_68_ == 0)
{
v___x_63_ = v___x_60_;
v_isShared_64_ = v_isSharedCheck_68_;
goto v_resetjp_62_;
}
else
{
lean_inc(v_a_61_);
lean_dec(v___x_60_);
v___x_63_ = lean_box(0);
v_isShared_64_ = v_isSharedCheck_68_;
goto v_resetjp_62_;
}
v_resetjp_62_:
{
lean_object* v___x_66_; 
if (v_isShared_64_ == 0)
{
v___x_66_ = v___x_63_;
goto v_reusejp_65_;
}
else
{
lean_object* v_reuseFailAlloc_67_; 
v_reuseFailAlloc_67_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_67_, 0, v_a_61_);
v___x_66_ = v_reuseFailAlloc_67_;
goto v_reusejp_65_;
}
v_reusejp_65_:
{
return v___x_66_;
}
}
}
else
{
lean_object* v_a_69_; lean_object* v___x_71_; uint8_t v_isShared_72_; uint8_t v_isSharedCheck_96_; 
v_a_69_ = lean_ctor_get(v___x_60_, 0);
v_isSharedCheck_96_ = !lean_is_exclusive(v___x_60_);
if (v_isSharedCheck_96_ == 0)
{
v___x_71_ = v___x_60_;
v_isShared_72_ = v_isSharedCheck_96_;
goto v_resetjp_70_;
}
else
{
lean_inc(v_a_69_);
lean_dec(v___x_60_);
v___x_71_ = lean_box(0);
v_isShared_72_ = v_isSharedCheck_96_;
goto v_resetjp_70_;
}
v_resetjp_70_:
{
lean_object* v_fst_73_; lean_object* v_snd_74_; lean_object* v___x_76_; uint8_t v_isShared_77_; uint8_t v_isSharedCheck_95_; 
v_fst_73_ = lean_ctor_get(v_a_69_, 0);
v_snd_74_ = lean_ctor_get(v_a_69_, 1);
v_isSharedCheck_95_ = !lean_is_exclusive(v_a_69_);
if (v_isSharedCheck_95_ == 0)
{
v___x_76_ = v_a_69_;
v_isShared_77_ = v_isSharedCheck_95_;
goto v_resetjp_75_;
}
else
{
lean_inc(v_snd_74_);
lean_inc(v_fst_73_);
lean_dec(v_a_69_);
v___x_76_ = lean_box(0);
v_isShared_77_ = v_isSharedCheck_95_;
goto v_resetjp_75_;
}
v_resetjp_75_:
{
lean_object* v___x_78_; uint8_t v___x_79_; 
v___x_78_ = lean_obj_once(&lp_TensorEngine_PrimCheck_float___closed__0, &lp_TensorEngine_PrimCheck_float___closed__0_once, _init_lp_TensorEngine_PrimCheck_float___closed__0);
v___x_79_ = lean_nat_dec_le(v___x_78_, v_fst_73_);
if (v___x_79_ == 0)
{
uint64_t v___x_80_; double v___x_81_; lean_object* v___x_82_; lean_object* v___x_84_; 
v___x_80_ = lean_uint64_of_nat(v_fst_73_);
lean_dec(v_fst_73_);
v___x_81_ = lean_float_of_bits(v___x_80_);
v___x_82_ = lean_box_float(v___x_81_);
if (v_isShared_77_ == 0)
{
lean_ctor_set(v___x_76_, 0, v___x_82_);
v___x_84_ = v___x_76_;
goto v_reusejp_83_;
}
else
{
lean_object* v_reuseFailAlloc_88_; 
v_reuseFailAlloc_88_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_88_, 0, v___x_82_);
lean_ctor_set(v_reuseFailAlloc_88_, 1, v_snd_74_);
v___x_84_ = v_reuseFailAlloc_88_;
goto v_reusejp_83_;
}
v_reusejp_83_:
{
lean_object* v___x_86_; 
if (v_isShared_72_ == 0)
{
lean_ctor_set(v___x_71_, 0, v___x_84_);
v___x_86_ = v___x_71_;
goto v_reusejp_85_;
}
else
{
lean_object* v_reuseFailAlloc_87_; 
v_reuseFailAlloc_87_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_87_, 0, v___x_84_);
v___x_86_ = v_reuseFailAlloc_87_;
goto v_reusejp_85_;
}
v_reusejp_85_:
{
return v___x_86_;
}
}
}
else
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_93_; 
lean_del_object(v___x_76_);
lean_dec(v_snd_74_);
v___x_89_ = l_Nat_reprFast(v_fst_73_);
v___x_90_ = ((lean_object*)(lp_TensorEngine_PrimCheck_float___closed__1));
v___x_91_ = lean_string_append(v___x_89_, v___x_90_);
if (v_isShared_72_ == 0)
{
lean_ctor_set_tag(v___x_71_, 0);
lean_ctor_set(v___x_71_, 0, v___x_91_);
v___x_93_ = v___x_71_;
goto v_reusejp_92_;
}
else
{
lean_object* v_reuseFailAlloc_94_; 
v_reuseFailAlloc_94_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_94_, 0, v___x_91_);
v___x_93_ = v_reuseFailAlloc_94_;
goto v_reusejp_92_;
}
v_reusejp_92_:
{
return v___x_93_;
}
}
}
}
}
}
}
LEAN_EXPORT double lp_TensorEngine_PrimCheck_vector___lam__0(lean_object* v_fst_97_, lean_object* v___x_98_, lean_object* v_i_99_){
_start:
{
lean_object* v___x_100_; uint8_t v___x_101_; 
v___x_100_ = lean_array_get_size(v_fst_97_);
v___x_101_ = lean_nat_dec_lt(v_i_99_, v___x_100_);
if (v___x_101_ == 0)
{
double v___x_102_; 
v___x_102_ = lean_float_of_nat(v___x_98_);
return v___x_102_;
}
else
{
lean_object* v___x_103_; double v___x_104_; 
lean_dec(v___x_98_);
v___x_103_ = lean_array_fget_borrowed(v_fst_97_, v_i_99_);
v___x_104_ = lean_unbox_float(v___x_103_);
return v___x_104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_vector___lam__0___boxed(lean_object* v_fst_105_, lean_object* v___x_106_, lean_object* v_i_107_){
_start:
{
double v_res_108_; lean_object* v_r_109_; 
v_res_108_ = lp_TensorEngine_PrimCheck_vector___lam__0(v_fst_105_, v___x_106_, v_i_107_);
lean_dec(v_i_107_);
lean_dec_ref(v_fst_105_);
v_r_109_ = lean_box_float(v_res_108_);
return v_r_109_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg(lean_object* v_range_110_, lean_object* v_b_111_, lean_object* v_i_112_, lean_object* v___y_113_){
_start:
{
lean_object* v_stop_114_; lean_object* v_step_115_; uint8_t v___x_116_; 
v_stop_114_ = lean_ctor_get(v_range_110_, 1);
v_step_115_ = lean_ctor_get(v_range_110_, 2);
v___x_116_ = lean_nat_dec_lt(v_i_112_, v_stop_114_);
if (v___x_116_ == 0)
{
lean_object* v___x_117_; lean_object* v___x_118_; 
lean_dec(v_i_112_);
v___x_117_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_117_, 0, v_b_111_);
lean_ctor_set(v___x_117_, 1, v___y_113_);
v___x_118_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
return v___x_118_;
}
else
{
lean_object* v___x_119_; 
v___x_119_ = lp_TensorEngine_PrimCheck_float(v___y_113_);
if (lean_obj_tag(v___x_119_) == 0)
{
lean_object* v_a_120_; lean_object* v___x_122_; uint8_t v_isShared_123_; uint8_t v_isSharedCheck_127_; 
lean_dec(v_i_112_);
lean_dec_ref(v_b_111_);
v_a_120_ = lean_ctor_get(v___x_119_, 0);
v_isSharedCheck_127_ = !lean_is_exclusive(v___x_119_);
if (v_isSharedCheck_127_ == 0)
{
v___x_122_ = v___x_119_;
v_isShared_123_ = v_isSharedCheck_127_;
goto v_resetjp_121_;
}
else
{
lean_inc(v_a_120_);
lean_dec(v___x_119_);
v___x_122_ = lean_box(0);
v_isShared_123_ = v_isSharedCheck_127_;
goto v_resetjp_121_;
}
v_resetjp_121_:
{
lean_object* v___x_125_; 
if (v_isShared_123_ == 0)
{
v___x_125_ = v___x_122_;
goto v_reusejp_124_;
}
else
{
lean_object* v_reuseFailAlloc_126_; 
v_reuseFailAlloc_126_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_126_, 0, v_a_120_);
v___x_125_ = v_reuseFailAlloc_126_;
goto v_reusejp_124_;
}
v_reusejp_124_:
{
return v___x_125_;
}
}
}
else
{
lean_object* v_a_128_; lean_object* v_fst_129_; lean_object* v_snd_130_; lean_object* v___x_131_; lean_object* v___x_132_; 
v_a_128_ = lean_ctor_get(v___x_119_, 0);
lean_inc(v_a_128_);
lean_dec_ref_known(v___x_119_, 1);
v_fst_129_ = lean_ctor_get(v_a_128_, 0);
lean_inc(v_fst_129_);
v_snd_130_ = lean_ctor_get(v_a_128_, 1);
lean_inc(v_snd_130_);
lean_dec(v_a_128_);
v___x_131_ = lean_array_push(v_b_111_, v_fst_129_);
v___x_132_ = lean_nat_add(v_i_112_, v_step_115_);
lean_dec(v_i_112_);
v_b_111_ = v___x_131_;
v_i_112_ = v___x_132_;
v___y_113_ = v_snd_130_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg___boxed(lean_object* v_range_134_, lean_object* v_b_135_, lean_object* v_i_136_, lean_object* v___y_137_){
_start:
{
lean_object* v_res_138_; 
v_res_138_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg(v_range_134_, v_b_135_, v_i_136_, v___y_137_);
lean_dec_ref(v_range_134_);
return v_res_138_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_vector(lean_object* v_n_141_, lean_object* v_a_142_){
_start:
{
lean_object* v___x_143_; lean_object* v_xs_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v___x_143_ = lean_unsigned_to_nat(0u);
v_xs_144_ = ((lean_object*)(lp_TensorEngine_PrimCheck_vector___closed__0));
v___x_145_ = lean_unsigned_to_nat(1u);
v___x_146_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_146_, 0, v___x_143_);
lean_ctor_set(v___x_146_, 1, v_n_141_);
lean_ctor_set(v___x_146_, 2, v___x_145_);
v___x_147_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg(v___x_146_, v_xs_144_, v___x_143_, v_a_142_);
lean_dec_ref_known(v___x_146_, 3);
if (lean_obj_tag(v___x_147_) == 0)
{
lean_object* v_a_148_; lean_object* v___x_150_; uint8_t v_isShared_151_; uint8_t v_isSharedCheck_155_; 
v_a_148_ = lean_ctor_get(v___x_147_, 0);
v_isSharedCheck_155_ = !lean_is_exclusive(v___x_147_);
if (v_isSharedCheck_155_ == 0)
{
v___x_150_ = v___x_147_;
v_isShared_151_ = v_isSharedCheck_155_;
goto v_resetjp_149_;
}
else
{
lean_inc(v_a_148_);
lean_dec(v___x_147_);
v___x_150_ = lean_box(0);
v_isShared_151_ = v_isSharedCheck_155_;
goto v_resetjp_149_;
}
v_resetjp_149_:
{
lean_object* v___x_153_; 
if (v_isShared_151_ == 0)
{
v___x_153_ = v___x_150_;
goto v_reusejp_152_;
}
else
{
lean_object* v_reuseFailAlloc_154_; 
v_reuseFailAlloc_154_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_154_, 0, v_a_148_);
v___x_153_ = v_reuseFailAlloc_154_;
goto v_reusejp_152_;
}
v_reusejp_152_:
{
return v___x_153_;
}
}
}
else
{
lean_object* v_a_156_; lean_object* v___x_158_; uint8_t v_isShared_159_; uint8_t v_isSharedCheck_173_; 
v_a_156_ = lean_ctor_get(v___x_147_, 0);
v_isSharedCheck_173_ = !lean_is_exclusive(v___x_147_);
if (v_isSharedCheck_173_ == 0)
{
v___x_158_ = v___x_147_;
v_isShared_159_ = v_isSharedCheck_173_;
goto v_resetjp_157_;
}
else
{
lean_inc(v_a_156_);
lean_dec(v___x_147_);
v___x_158_ = lean_box(0);
v_isShared_159_ = v_isSharedCheck_173_;
goto v_resetjp_157_;
}
v_resetjp_157_:
{
lean_object* v_fst_160_; lean_object* v_snd_161_; lean_object* v___x_163_; uint8_t v_isShared_164_; uint8_t v_isSharedCheck_172_; 
v_fst_160_ = lean_ctor_get(v_a_156_, 0);
v_snd_161_ = lean_ctor_get(v_a_156_, 1);
v_isSharedCheck_172_ = !lean_is_exclusive(v_a_156_);
if (v_isSharedCheck_172_ == 0)
{
v___x_163_ = v_a_156_;
v_isShared_164_ = v_isSharedCheck_172_;
goto v_resetjp_162_;
}
else
{
lean_inc(v_snd_161_);
lean_inc(v_fst_160_);
lean_dec(v_a_156_);
v___x_163_ = lean_box(0);
v_isShared_164_ = v_isSharedCheck_172_;
goto v_resetjp_162_;
}
v_resetjp_162_:
{
lean_object* v___f_165_; lean_object* v___x_167_; 
v___f_165_ = lean_alloc_closure((void*)(lp_TensorEngine_PrimCheck_vector___lam__0___boxed), 3, 2);
lean_closure_set(v___f_165_, 0, v_fst_160_);
lean_closure_set(v___f_165_, 1, v___x_143_);
if (v_isShared_164_ == 0)
{
lean_ctor_set(v___x_163_, 0, v___f_165_);
v___x_167_ = v___x_163_;
goto v_reusejp_166_;
}
else
{
lean_object* v_reuseFailAlloc_171_; 
v_reuseFailAlloc_171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_171_, 0, v___f_165_);
lean_ctor_set(v_reuseFailAlloc_171_, 1, v_snd_161_);
v___x_167_ = v_reuseFailAlloc_171_;
goto v_reusejp_166_;
}
v_reusejp_166_:
{
lean_object* v___x_169_; 
if (v_isShared_159_ == 0)
{
lean_ctor_set(v___x_158_, 0, v___x_167_);
v___x_169_ = v___x_158_;
goto v_reusejp_168_;
}
else
{
lean_object* v_reuseFailAlloc_170_; 
v_reuseFailAlloc_170_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_170_, 0, v___x_167_);
v___x_169_ = v_reuseFailAlloc_170_;
goto v_reusejp_168_;
}
v_reusejp_168_:
{
return v___x_169_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0(lean_object* v_range_174_, lean_object* v_b_175_, lean_object* v_i_176_, lean_object* v_hs_177_, lean_object* v_hl_178_, lean_object* v___y_179_){
_start:
{
lean_object* v___x_180_; 
v___x_180_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___redArg(v_range_174_, v_b_175_, v_i_176_, v___y_179_);
return v___x_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0___boxed(lean_object* v_range_181_, lean_object* v_b_182_, lean_object* v_i_183_, lean_object* v_hs_184_, lean_object* v_hl_185_, lean_object* v___y_186_){
_start:
{
lean_object* v_res_187_; 
v_res_187_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00PrimCheck_vector_spec__0(v_range_181_, v_b_182_, v_i_183_, v_hs_184_, v_hl_185_, v___y_186_);
lean_dec_ref(v_range_181_);
return v_res_187_;
}
}
LEAN_EXPORT double lp_TensorEngine_PrimCheck_matrix___lam__0(lean_object* v_n_188_, lean_object* v_fst_189_, lean_object* v_i_190_, lean_object* v_j_191_){
_start:
{
lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; double v___x_195_; 
v___x_192_ = lean_nat_mul(v_i_190_, v_n_188_);
v___x_193_ = lean_nat_add(v___x_192_, v_j_191_);
lean_dec(v___x_192_);
v___x_194_ = lean_apply_1(v_fst_189_, v___x_193_);
v___x_195_ = lean_unbox_float(v___x_194_);
lean_dec_ref(v___x_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix___lam__0___boxed(lean_object* v_n_196_, lean_object* v_fst_197_, lean_object* v_i_198_, lean_object* v_j_199_){
_start:
{
double v_res_200_; lean_object* v_r_201_; 
v_res_200_ = lp_TensorEngine_PrimCheck_matrix___lam__0(v_n_196_, v_fst_197_, v_i_198_, v_j_199_);
lean_dec(v_j_199_);
lean_dec(v_i_198_);
lean_dec(v_n_196_);
v_r_201_ = lean_box_float(v_res_200_);
return v_r_201_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object* v_m_202_, lean_object* v_n_203_, lean_object* v_a_204_){
_start:
{
lean_object* v___x_205_; lean_object* v___x_206_; 
v___x_205_ = lean_nat_mul(v_m_202_, v_n_203_);
v___x_206_ = lp_TensorEngine_PrimCheck_vector(v___x_205_, v_a_204_);
if (lean_obj_tag(v___x_206_) == 0)
{
lean_object* v_a_207_; lean_object* v___x_209_; uint8_t v_isShared_210_; uint8_t v_isSharedCheck_214_; 
lean_dec(v_n_203_);
v_a_207_ = lean_ctor_get(v___x_206_, 0);
v_isSharedCheck_214_ = !lean_is_exclusive(v___x_206_);
if (v_isSharedCheck_214_ == 0)
{
v___x_209_ = v___x_206_;
v_isShared_210_ = v_isSharedCheck_214_;
goto v_resetjp_208_;
}
else
{
lean_inc(v_a_207_);
lean_dec(v___x_206_);
v___x_209_ = lean_box(0);
v_isShared_210_ = v_isSharedCheck_214_;
goto v_resetjp_208_;
}
v_resetjp_208_:
{
lean_object* v___x_212_; 
if (v_isShared_210_ == 0)
{
v___x_212_ = v___x_209_;
goto v_reusejp_211_;
}
else
{
lean_object* v_reuseFailAlloc_213_; 
v_reuseFailAlloc_213_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_213_, 0, v_a_207_);
v___x_212_ = v_reuseFailAlloc_213_;
goto v_reusejp_211_;
}
v_reusejp_211_:
{
return v___x_212_;
}
}
}
else
{
lean_object* v_a_215_; lean_object* v___x_217_; uint8_t v_isShared_218_; uint8_t v_isSharedCheck_232_; 
v_a_215_ = lean_ctor_get(v___x_206_, 0);
v_isSharedCheck_232_ = !lean_is_exclusive(v___x_206_);
if (v_isSharedCheck_232_ == 0)
{
v___x_217_ = v___x_206_;
v_isShared_218_ = v_isSharedCheck_232_;
goto v_resetjp_216_;
}
else
{
lean_inc(v_a_215_);
lean_dec(v___x_206_);
v___x_217_ = lean_box(0);
v_isShared_218_ = v_isSharedCheck_232_;
goto v_resetjp_216_;
}
v_resetjp_216_:
{
lean_object* v_fst_219_; lean_object* v_snd_220_; lean_object* v___x_222_; uint8_t v_isShared_223_; uint8_t v_isSharedCheck_231_; 
v_fst_219_ = lean_ctor_get(v_a_215_, 0);
v_snd_220_ = lean_ctor_get(v_a_215_, 1);
v_isSharedCheck_231_ = !lean_is_exclusive(v_a_215_);
if (v_isSharedCheck_231_ == 0)
{
v___x_222_ = v_a_215_;
v_isShared_223_ = v_isSharedCheck_231_;
goto v_resetjp_221_;
}
else
{
lean_inc(v_snd_220_);
lean_inc(v_fst_219_);
lean_dec(v_a_215_);
v___x_222_ = lean_box(0);
v_isShared_223_ = v_isSharedCheck_231_;
goto v_resetjp_221_;
}
v_resetjp_221_:
{
lean_object* v___f_224_; lean_object* v___x_226_; 
v___f_224_ = lean_alloc_closure((void*)(lp_TensorEngine_PrimCheck_matrix___lam__0___boxed), 4, 2);
lean_closure_set(v___f_224_, 0, v_n_203_);
lean_closure_set(v___f_224_, 1, v_fst_219_);
if (v_isShared_223_ == 0)
{
lean_ctor_set(v___x_222_, 0, v___f_224_);
v___x_226_ = v___x_222_;
goto v_reusejp_225_;
}
else
{
lean_object* v_reuseFailAlloc_230_; 
v_reuseFailAlloc_230_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_230_, 0, v___f_224_);
lean_ctor_set(v_reuseFailAlloc_230_, 1, v_snd_220_);
v___x_226_ = v_reuseFailAlloc_230_;
goto v_reusejp_225_;
}
v_reusejp_225_:
{
lean_object* v___x_228_; 
if (v_isShared_218_ == 0)
{
lean_ctor_set(v___x_217_, 0, v___x_226_);
v___x_228_ = v___x_217_;
goto v_reusejp_227_;
}
else
{
lean_object* v_reuseFailAlloc_229_; 
v_reuseFailAlloc_229_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_229_, 0, v___x_226_);
v___x_228_ = v_reuseFailAlloc_229_;
goto v_reusejp_227_;
}
v_reusejp_227_:
{
return v___x_228_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_matrix___boxed(lean_object* v_m_233_, lean_object* v_n_234_, lean_object* v_a_235_){
_start:
{
lean_object* v_res_236_; 
v_res_236_ = lp_TensorEngine_PrimCheck_matrix(v_m_233_, v_n_234_, v_a_235_);
lean_dec(v_m_233_);
return v_res_236_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_flatten_spec__0(lean_object* v___x_237_, lean_object* v_a_238_, lean_object* v_a_239_){
_start:
{
if (lean_obj_tag(v_a_238_) == 0)
{
lean_object* v___x_240_; 
lean_dec_ref(v___x_237_);
v___x_240_ = l_List_reverse___redArg(v_a_239_);
return v___x_240_;
}
else
{
lean_object* v_head_241_; lean_object* v_tail_242_; lean_object* v___x_244_; uint8_t v_isShared_245_; uint8_t v_isSharedCheck_251_; 
v_head_241_ = lean_ctor_get(v_a_238_, 0);
v_tail_242_ = lean_ctor_get(v_a_238_, 1);
v_isSharedCheck_251_ = !lean_is_exclusive(v_a_238_);
if (v_isSharedCheck_251_ == 0)
{
v___x_244_ = v_a_238_;
v_isShared_245_ = v_isSharedCheck_251_;
goto v_resetjp_243_;
}
else
{
lean_inc(v_tail_242_);
lean_inc(v_head_241_);
lean_dec(v_a_238_);
v___x_244_ = lean_box(0);
v_isShared_245_ = v_isSharedCheck_251_;
goto v_resetjp_243_;
}
v_resetjp_243_:
{
lean_object* v___x_246_; lean_object* v___x_248_; 
lean_inc_ref(v___x_237_);
v___x_246_ = lean_apply_1(v___x_237_, v_head_241_);
if (v_isShared_245_ == 0)
{
lean_ctor_set(v___x_244_, 1, v_a_239_);
lean_ctor_set(v___x_244_, 0, v___x_246_);
v___x_248_ = v___x_244_;
goto v_reusejp_247_;
}
else
{
lean_object* v_reuseFailAlloc_250_; 
v_reuseFailAlloc_250_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_250_, 0, v___x_246_);
lean_ctor_set(v_reuseFailAlloc_250_, 1, v_a_239_);
v___x_248_ = v_reuseFailAlloc_250_;
goto v_reusejp_247_;
}
v_reusejp_247_:
{
v_a_238_ = v_tail_242_;
v_a_239_ = v___x_248_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00PrimCheck_flatten_spec__1(lean_object* v_y_252_, lean_object* v_n_253_, lean_object* v_a_254_, lean_object* v_a_255_){
_start:
{
if (lean_obj_tag(v_a_254_) == 0)
{
lean_object* v___x_256_; 
lean_dec(v_n_253_);
lean_dec_ref(v_y_252_);
v___x_256_ = lean_array_to_list(v_a_255_);
return v___x_256_;
}
else
{
lean_object* v_head_257_; lean_object* v_tail_258_; lean_object* v___x_259_; lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___x_263_; 
v_head_257_ = lean_ctor_get(v_a_254_, 0);
lean_inc(v_head_257_);
v_tail_258_ = lean_ctor_get(v_a_254_, 1);
lean_inc(v_tail_258_);
lean_dec_ref_known(v_a_254_, 2);
lean_inc_ref(v_y_252_);
v___x_259_ = lean_apply_1(v_y_252_, v_head_257_);
lean_inc(v_n_253_);
v___x_260_ = l_List_finRange(v_n_253_);
v___x_261_ = lean_box(0);
v___x_262_ = lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_flatten_spec__0(v___x_259_, v___x_260_, v___x_261_);
v___x_263_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_255_, v___x_262_);
v_a_254_ = v_tail_258_;
v_a_255_ = v___x_263_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object* v_m_265_, lean_object* v_n_266_, lean_object* v_y_267_){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
v___x_268_ = l_List_finRange(v_m_265_);
v___x_269_ = ((lean_object*)(lp_TensorEngine_PrimCheck_vector___closed__0));
v___x_270_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00PrimCheck_flatten_spec__1(v_y_267_, v_n_266_, v___x_268_, v___x_269_);
return v___x_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_values(lean_object* v_n_271_, lean_object* v_y_272_){
_start:
{
lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_273_ = l_List_finRange(v_n_271_);
v___x_274_ = lean_box(0);
v___x_275_ = lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_flatten_spec__0(v_y_272_, v___x_273_, v___x_274_);
return v___x_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_evalLine_spec__1(lean_object* v_a_276_, lean_object* v_a_277_){
_start:
{
if (lean_obj_tag(v_a_276_) == 0)
{
lean_object* v___x_278_; 
v___x_278_ = l_List_reverse___redArg(v_a_277_);
return v___x_278_;
}
else
{
lean_object* v_head_279_; lean_object* v_tail_280_; lean_object* v___x_282_; uint8_t v_isShared_283_; uint8_t v_isSharedCheck_292_; 
v_head_279_ = lean_ctor_get(v_a_276_, 0);
v_tail_280_ = lean_ctor_get(v_a_276_, 1);
v_isSharedCheck_292_ = !lean_is_exclusive(v_a_276_);
if (v_isSharedCheck_292_ == 0)
{
v___x_282_ = v_a_276_;
v_isShared_283_ = v_isSharedCheck_292_;
goto v_resetjp_281_;
}
else
{
lean_inc(v_tail_280_);
lean_inc(v_head_279_);
lean_dec(v_a_276_);
v___x_282_ = lean_box(0);
v_isShared_283_ = v_isSharedCheck_292_;
goto v_resetjp_281_;
}
v_resetjp_281_:
{
double v___x_284_; uint64_t v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_289_; 
v___x_284_ = lean_unbox_float(v_head_279_);
lean_dec(v_head_279_);
v___x_285_ = lean_float_to_bits(v___x_284_);
v___x_286_ = lean_uint64_to_nat(v___x_285_);
v___x_287_ = l_Nat_reprFast(v___x_286_);
if (v_isShared_283_ == 0)
{
lean_ctor_set(v___x_282_, 1, v_a_277_);
lean_ctor_set(v___x_282_, 0, v___x_287_);
v___x_289_ = v___x_282_;
goto v_reusejp_288_;
}
else
{
lean_object* v_reuseFailAlloc_291_; 
v_reuseFailAlloc_291_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_291_, 0, v___x_287_);
lean_ctor_set(v_reuseFailAlloc_291_, 1, v_a_277_);
v___x_289_ = v_reuseFailAlloc_291_;
goto v_reusejp_288_;
}
v_reusejp_288_:
{
v_a_276_ = v_tail_280_;
v_a_277_ = v___x_289_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0(lean_object* v_a_294_, lean_object* v_a_295_){
_start:
{
if (lean_obj_tag(v_a_294_) == 0)
{
lean_object* v___x_296_; 
v___x_296_ = l_List_reverse___redArg(v_a_295_);
return v___x_296_;
}
else
{
lean_object* v_head_297_; lean_object* v_tail_298_; lean_object* v___x_300_; uint8_t v_isShared_301_; uint8_t v_isSharedCheck_309_; 
v_head_297_ = lean_ctor_get(v_a_294_, 0);
v_tail_298_ = lean_ctor_get(v_a_294_, 1);
v_isSharedCheck_309_ = !lean_is_exclusive(v_a_294_);
if (v_isSharedCheck_309_ == 0)
{
v___x_300_ = v_a_294_;
v_isShared_301_ = v_isSharedCheck_309_;
goto v_resetjp_299_;
}
else
{
lean_inc(v_tail_298_);
lean_inc(v_head_297_);
lean_dec(v_a_294_);
v___x_300_ = lean_box(0);
v_isShared_301_ = v_isSharedCheck_309_;
goto v_resetjp_299_;
}
v_resetjp_299_:
{
lean_object* v___x_302_; uint8_t v___x_303_; 
v___x_302_ = ((lean_object*)(lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0___closed__0));
v___x_303_ = lean_string_dec_eq(v_head_297_, v___x_302_);
if (v___x_303_ == 0)
{
lean_object* v___x_305_; 
if (v_isShared_301_ == 0)
{
lean_ctor_set(v___x_300_, 1, v_a_295_);
v___x_305_ = v___x_300_;
goto v_reusejp_304_;
}
else
{
lean_object* v_reuseFailAlloc_307_; 
v_reuseFailAlloc_307_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_307_, 0, v_head_297_);
lean_ctor_set(v_reuseFailAlloc_307_, 1, v_a_295_);
v___x_305_ = v_reuseFailAlloc_307_;
goto v_reusejp_304_;
}
v_reusejp_304_:
{
v_a_294_ = v_tail_298_;
v_a_295_ = v___x_305_;
goto _start;
}
}
else
{
lean_del_object(v___x_300_);
lean_dec(v_head_297_);
v_a_294_ = v_tail_298_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_evalLine(lean_object* v_run_313_, lean_object* v_line_314_){
_start:
{
lean_object* v_a_316_; lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v_toks_323_; lean_object* v___x_324_; 
v___x_319_ = ((lean_object*)(lp_TensorEngine_PrimCheck_evalLine___closed__1));
v___x_320_ = lean_unsigned_to_nat(0u);
v___x_321_ = lean_box(0);
v___x_322_ = l_String_splitOnAux(v_line_314_, v___x_319_, v___x_320_, v___x_320_, v___x_320_, v___x_321_);
v_toks_323_ = lp_TensorEngine_List_filterTR_loop___at___00PrimCheck_evalLine_spec__0(v___x_322_, v___x_321_);
v___x_324_ = lp_TensorEngine_PrimCheck_token(v_toks_323_);
if (lean_obj_tag(v___x_324_) == 0)
{
lean_object* v_a_325_; 
lean_dec_ref(v_run_313_);
v_a_325_ = lean_ctor_get(v___x_324_, 0);
lean_inc(v_a_325_);
lean_dec_ref_known(v___x_324_, 1);
v_a_316_ = v_a_325_;
goto v___jp_315_;
}
else
{
lean_object* v_a_326_; lean_object* v_fst_327_; lean_object* v_snd_328_; lean_object* v___x_329_; 
v_a_326_ = lean_ctor_get(v___x_324_, 0);
lean_inc(v_a_326_);
lean_dec_ref_known(v___x_324_, 1);
v_fst_327_ = lean_ctor_get(v_a_326_, 0);
lean_inc(v_fst_327_);
v_snd_328_ = lean_ctor_get(v_a_326_, 1);
lean_inc(v_snd_328_);
lean_dec(v_a_326_);
v___x_329_ = lean_apply_2(v_run_313_, v_fst_327_, v_snd_328_);
if (lean_obj_tag(v___x_329_) == 0)
{
lean_object* v_a_330_; 
v_a_330_ = lean_ctor_get(v___x_329_, 0);
lean_inc(v_a_330_);
lean_dec_ref_known(v___x_329_, 1);
v_a_316_ = v_a_330_;
goto v___jp_315_;
}
else
{
lean_object* v_a_331_; lean_object* v_snd_332_; 
v_a_331_ = lean_ctor_get(v___x_329_, 0);
lean_inc(v_a_331_);
lean_dec_ref_known(v___x_329_, 1);
v_snd_332_ = lean_ctor_get(v_a_331_, 1);
lean_inc(v_snd_332_);
if (lean_obj_tag(v_snd_332_) == 0)
{
lean_object* v_fst_333_; lean_object* v___x_334_; lean_object* v___x_335_; 
v_fst_333_ = lean_ctor_get(v_a_331_, 0);
lean_inc(v_fst_333_);
lean_dec(v_a_331_);
v___x_334_ = lp_TensorEngine_List_mapTR_loop___at___00PrimCheck_evalLine_spec__1(v_fst_333_, v_snd_332_);
v___x_335_ = l_String_intercalate(v___x_319_, v___x_334_);
return v___x_335_;
}
else
{
lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; 
lean_dec(v_a_331_);
v___x_336_ = ((lean_object*)(lp_TensorEngine_PrimCheck_evalLine___closed__0));
v___x_337_ = l_List_lengthTR___redArg(v_snd_332_);
lean_dec(v_snd_332_);
v___x_338_ = l_Nat_reprFast(v___x_337_);
v___x_339_ = lean_string_append(v___x_336_, v___x_338_);
lean_dec_ref(v___x_338_);
v___x_340_ = ((lean_object*)(lp_TensorEngine_PrimCheck_evalLine___closed__2));
v___x_341_ = lean_string_append(v___x_339_, v___x_340_);
return v___x_341_;
}
}
}
v___jp_315_:
{
lean_object* v___x_317_; lean_object* v___x_318_; 
v___x_317_ = ((lean_object*)(lp_TensorEngine_PrimCheck_evalLine___closed__0));
v___x_318_ = lean_string_append(v___x_317_, v_a_316_);
lean_dec_ref(v_a_316_);
return v___x_318_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_evalLine___boxed(lean_object* v_run_342_, lean_object* v_line_343_){
_start:
{
lean_object* v_res_344_; 
v_res_344_ = lp_TensorEngine_PrimCheck_evalLine(v_run_342_, v_line_343_);
lean_dec_ref(v_line_343_);
return v_res_344_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_loop(lean_object* v_run_345_, lean_object* v_stdin_346_, lean_object* v_stdout_347_){
_start:
{
lean_object* v_getLine_349_; lean_object* v___x_350_; 
v_getLine_349_ = lean_ctor_get(v_stdin_346_, 3);
lean_inc_ref(v_getLine_349_);
v___x_350_ = lean_apply_1(v_getLine_349_, lean_box(0));
if (lean_obj_tag(v___x_350_) == 0)
{
lean_object* v_a_351_; lean_object* v___x_353_; uint8_t v_isShared_354_; uint8_t v_isSharedCheck_375_; 
v_a_351_ = lean_ctor_get(v___x_350_, 0);
v_isSharedCheck_375_ = !lean_is_exclusive(v___x_350_);
if (v_isSharedCheck_375_ == 0)
{
v___x_353_ = v___x_350_;
v_isShared_354_ = v_isSharedCheck_375_;
goto v_resetjp_352_;
}
else
{
lean_inc(v_a_351_);
lean_dec(v___x_350_);
v___x_353_ = lean_box(0);
v_isShared_354_ = v_isSharedCheck_375_;
goto v_resetjp_352_;
}
v_resetjp_352_:
{
lean_object* v___x_355_; lean_object* v___x_356_; uint8_t v___x_357_; 
v___x_355_ = lean_string_utf8_byte_size(v_a_351_);
v___x_356_ = lean_unsigned_to_nat(0u);
v___x_357_ = lean_nat_dec_eq(v___x_355_, v___x_356_);
if (v___x_357_ == 0)
{
lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_368_; uint8_t v___x_369_; 
lean_del_object(v___x_353_);
lean_inc(v_a_351_);
v___x_358_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_358_, 0, v_a_351_);
lean_ctor_set(v___x_358_, 1, v___x_356_);
lean_ctor_set(v___x_358_, 2, v___x_355_);
v___x_359_ = l_String_Slice_Pos_revSkipWhile___at___00String_trimRight_spec__0(v___x_358_, v___x_355_);
lean_dec_ref_known(v___x_358_, 3);
v___x_360_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_360_, 0, v_a_351_);
lean_ctor_set(v___x_360_, 1, v___x_356_);
lean_ctor_set(v___x_360_, 2, v___x_359_);
v___x_361_ = l_String_Slice_toString(v___x_360_);
lean_dec_ref_known(v___x_360_, 3);
v___x_368_ = lean_string_utf8_byte_size(v___x_361_);
v___x_369_ = lean_nat_dec_eq(v___x_368_, v___x_356_);
if (v___x_369_ == 0)
{
goto v___jp_362_;
}
else
{
if (v___x_357_ == 0)
{
lean_dec_ref(v___x_361_);
goto _start;
}
else
{
goto v___jp_362_;
}
}
v___jp_362_:
{
lean_object* v___x_363_; lean_object* v___x_364_; 
lean_inc_ref(v_run_345_);
v___x_363_ = lp_TensorEngine_PrimCheck_evalLine(v_run_345_, v___x_361_);
lean_dec_ref(v___x_361_);
lean_inc_ref(v_stdout_347_);
v___x_364_ = l_IO_FS_Stream_putStrLn(v_stdout_347_, v___x_363_);
if (lean_obj_tag(v___x_364_) == 0)
{
lean_object* v_flush_365_; lean_object* v___x_366_; 
lean_dec_ref_known(v___x_364_, 1);
v_flush_365_ = lean_ctor_get(v_stdout_347_, 0);
lean_inc_ref(v_flush_365_);
v___x_366_ = lean_apply_1(v_flush_365_, lean_box(0));
if (lean_obj_tag(v___x_366_) == 0)
{
lean_dec_ref_known(v___x_366_, 1);
goto _start;
}
else
{
lean_dec_ref(v_stdout_347_);
lean_dec_ref(v_stdin_346_);
lean_dec_ref(v_run_345_);
return v___x_366_;
}
}
else
{
lean_dec_ref(v_stdout_347_);
lean_dec_ref(v_stdin_346_);
lean_dec_ref(v_run_345_);
return v___x_364_;
}
}
}
else
{
lean_object* v___x_371_; lean_object* v___x_373_; 
lean_dec(v_a_351_);
lean_dec_ref(v_stdout_347_);
lean_dec_ref(v_stdin_346_);
lean_dec_ref(v_run_345_);
v___x_371_ = lean_box(0);
if (v_isShared_354_ == 0)
{
lean_ctor_set(v___x_353_, 0, v___x_371_);
v___x_373_ = v___x_353_;
goto v_reusejp_372_;
}
else
{
lean_object* v_reuseFailAlloc_374_; 
v_reuseFailAlloc_374_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_374_, 0, v___x_371_);
v___x_373_ = v_reuseFailAlloc_374_;
goto v_reusejp_372_;
}
v_reusejp_372_:
{
return v___x_373_;
}
}
}
}
else
{
lean_object* v_a_376_; lean_object* v___x_378_; uint8_t v_isShared_379_; uint8_t v_isSharedCheck_383_; 
lean_dec_ref(v_stdout_347_);
lean_dec_ref(v_stdin_346_);
lean_dec_ref(v_run_345_);
v_a_376_ = lean_ctor_get(v___x_350_, 0);
v_isSharedCheck_383_ = !lean_is_exclusive(v___x_350_);
if (v_isSharedCheck_383_ == 0)
{
v___x_378_ = v___x_350_;
v_isShared_379_ = v_isSharedCheck_383_;
goto v_resetjp_377_;
}
else
{
lean_inc(v_a_376_);
lean_dec(v___x_350_);
v___x_378_ = lean_box(0);
v_isShared_379_ = v_isSharedCheck_383_;
goto v_resetjp_377_;
}
v_resetjp_377_:
{
lean_object* v___x_381_; 
if (v_isShared_379_ == 0)
{
v___x_381_ = v___x_378_;
goto v_reusejp_380_;
}
else
{
lean_object* v_reuseFailAlloc_382_; 
v_reuseFailAlloc_382_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_382_, 0, v_a_376_);
v___x_381_ = v_reuseFailAlloc_382_;
goto v_reusejp_380_;
}
v_reusejp_380_:
{
return v___x_381_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_loop___boxed(lean_object* v_run_384_, lean_object* v_stdin_385_, lean_object* v_stdout_386_, lean_object* v_a_387_){
_start:
{
lean_object* v_res_388_; 
v_res_388_ = lp_TensorEngine_PrimCheck_loop(v_run_384_, v_stdin_385_, v_stdout_386_);
return v_res_388_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object* v_run_389_){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; 
v___x_391_ = lean_get_stdin();
v___x_392_ = lean_get_stdout();
v___x_393_ = lp_TensorEngine_PrimCheck_loop(v_run_389_, v___x_391_, v___x_392_);
return v___x_393_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_PrimCheck_mainWith___boxed(lean_object* v_run_394_, lean_object* v_a_395_){
_start:
{
lean_object* v_res_396_; 
v_res_396_ = lp_TensorEngine_PrimCheck_mainWith(v_run_394_);
return v_res_396_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
