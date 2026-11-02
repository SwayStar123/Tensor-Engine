// Lean compiler output
// Module: TensorEngine.Rules.Parse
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
lean_object* lean_nat_mul(lean_object*, lean_object*);
lean_object* lean_uint32_to_nat(uint32_t);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_uint32_dec_le(uint32_t, uint32_t);
uint8_t lean_uint32_dec_eq(uint32_t, uint32_t);
lean_object* lean_string_data(lean_object*);
lean_object* lean_nat_to_int(lean_object*);
lean_object* lean_int_neg(lean_object*);
lean_object* l_Rat_ofInt(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_mkRat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0___boxed(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_parseNatChars___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_parseNatChars___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_parseNatChars___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseNatChars(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseNatChars___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseIntChars(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseIntChars___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_splitSlash(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseRat(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0(lean_object* v_x_1_, lean_object* v_x_2_){
_start:
{
if (lean_obj_tag(v_x_2_) == 0)
{
return v_x_1_;
}
else
{
if (lean_obj_tag(v_x_1_) == 0)
{
lean_object* v_tail_3_; 
v_tail_3_ = lean_ctor_get(v_x_2_, 1);
v_x_2_ = v_tail_3_;
goto _start;
}
else
{
lean_object* v_head_5_; lean_object* v_tail_6_; lean_object* v_val_7_; lean_object* v___x_9_; uint8_t v_isShared_10_; uint8_t v_isSharedCheck_32_; 
v_head_5_ = lean_ctor_get(v_x_2_, 0);
v_tail_6_ = lean_ctor_get(v_x_2_, 1);
v_val_7_ = lean_ctor_get(v_x_1_, 0);
v_isSharedCheck_32_ = !lean_is_exclusive(v_x_1_);
if (v_isSharedCheck_32_ == 0)
{
v___x_9_ = v_x_1_;
v_isShared_10_ = v_isSharedCheck_32_;
goto v_resetjp_8_;
}
else
{
lean_inc(v_val_7_);
lean_dec(v_x_1_);
v___x_9_ = lean_box(0);
v_isShared_10_ = v_isSharedCheck_32_;
goto v_resetjp_8_;
}
v_resetjp_8_:
{
uint8_t v___y_12_; uint32_t v___x_26_; uint32_t v___x_27_; uint8_t v___x_28_; 
v___x_26_ = 48;
v___x_27_ = lean_unbox_uint32(v_head_5_);
v___x_28_ = lean_uint32_dec_le(v___x_26_, v___x_27_);
if (v___x_28_ == 0)
{
v___y_12_ = v___x_28_;
goto v___jp_11_;
}
else
{
uint32_t v___x_29_; uint32_t v___x_30_; uint8_t v___x_31_; 
v___x_29_ = 57;
v___x_30_ = lean_unbox_uint32(v_head_5_);
v___x_31_ = lean_uint32_dec_le(v___x_30_, v___x_29_);
v___y_12_ = v___x_31_;
goto v___jp_11_;
}
v___jp_11_:
{
if (v___y_12_ == 0)
{
lean_object* v___x_13_; 
lean_del_object(v___x_9_);
lean_dec(v_val_7_);
v___x_13_ = lean_box(0);
v_x_1_ = v___x_13_;
v_x_2_ = v_tail_6_;
goto _start;
}
else
{
lean_object* v___x_15_; lean_object* v___x_16_; uint32_t v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_23_; 
v___x_15_ = lean_unsigned_to_nat(10u);
v___x_16_ = lean_nat_mul(v___x_15_, v_val_7_);
lean_dec(v_val_7_);
v___x_17_ = lean_unbox_uint32(v_head_5_);
v___x_18_ = lean_uint32_to_nat(v___x_17_);
v___x_19_ = lean_unsigned_to_nat(48u);
v___x_20_ = lean_nat_sub(v___x_18_, v___x_19_);
lean_dec(v___x_18_);
v___x_21_ = lean_nat_add(v___x_16_, v___x_20_);
lean_dec(v___x_20_);
lean_dec(v___x_16_);
if (v_isShared_10_ == 0)
{
lean_ctor_set(v___x_9_, 0, v___x_21_);
v___x_23_ = v___x_9_;
goto v_reusejp_22_;
}
else
{
lean_object* v_reuseFailAlloc_25_; 
v_reuseFailAlloc_25_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_25_, 0, v___x_21_);
v___x_23_ = v_reuseFailAlloc_25_;
goto v_reusejp_22_;
}
v_reusejp_22_:
{
v_x_1_ = v___x_23_;
v_x_2_ = v_tail_6_;
goto _start;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0___boxed(lean_object* v_x_33_, lean_object* v_x_34_){
_start:
{
lean_object* v_res_35_; 
v_res_35_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0(v_x_33_, v_x_34_);
lean_dec(v_x_34_);
return v_res_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseNatChars(lean_object* v_x_38_){
_start:
{
if (lean_obj_tag(v_x_38_) == 0)
{
lean_object* v___x_39_; 
v___x_39_ = lean_box(0);
return v___x_39_;
}
else
{
lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_40_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_parseNatChars___closed__0));
v___x_41_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_parseNatChars_spec__0(v___x_40_, v_x_38_);
return v___x_41_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseNatChars___boxed(lean_object* v_x_42_){
_start:
{
lean_object* v_res_43_; 
v_res_43_ = lp_TensorEngine_TensorEngine_Rules_parseNatChars(v_x_42_);
lean_dec(v_x_42_);
return v_res_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseIntChars(lean_object* v_x_44_){
_start:
{
lean_object* v_cs_46_; 
if (lean_obj_tag(v_x_44_) == 1)
{
lean_object* v_head_58_; lean_object* v_tail_59_; uint32_t v___x_60_; uint32_t v___x_61_; uint8_t v___x_62_; 
v_head_58_ = lean_ctor_get(v_x_44_, 0);
v_tail_59_ = lean_ctor_get(v_x_44_, 1);
v___x_60_ = 45;
v___x_61_ = lean_unbox_uint32(v_head_58_);
v___x_62_ = lean_uint32_dec_eq(v___x_61_, v___x_60_);
if (v___x_62_ == 0)
{
v_cs_46_ = v_x_44_;
goto v___jp_45_;
}
else
{
lean_object* v___x_63_; 
v___x_63_ = lp_TensorEngine_TensorEngine_Rules_parseNatChars(v_tail_59_);
if (lean_obj_tag(v___x_63_) == 0)
{
lean_object* v___x_64_; 
v___x_64_ = lean_box(0);
return v___x_64_;
}
else
{
lean_object* v_val_65_; lean_object* v___x_67_; uint8_t v_isShared_68_; uint8_t v_isSharedCheck_74_; 
v_val_65_ = lean_ctor_get(v___x_63_, 0);
v_isSharedCheck_74_ = !lean_is_exclusive(v___x_63_);
if (v_isSharedCheck_74_ == 0)
{
v___x_67_ = v___x_63_;
v_isShared_68_ = v_isSharedCheck_74_;
goto v_resetjp_66_;
}
else
{
lean_inc(v_val_65_);
lean_dec(v___x_63_);
v___x_67_ = lean_box(0);
v_isShared_68_ = v_isSharedCheck_74_;
goto v_resetjp_66_;
}
v_resetjp_66_:
{
lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_72_; 
v___x_69_ = lean_nat_to_int(v_val_65_);
v___x_70_ = lean_int_neg(v___x_69_);
lean_dec(v___x_69_);
if (v_isShared_68_ == 0)
{
lean_ctor_set(v___x_67_, 0, v___x_70_);
v___x_72_ = v___x_67_;
goto v_reusejp_71_;
}
else
{
lean_object* v_reuseFailAlloc_73_; 
v_reuseFailAlloc_73_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_73_, 0, v___x_70_);
v___x_72_ = v_reuseFailAlloc_73_;
goto v_reusejp_71_;
}
v_reusejp_71_:
{
return v___x_72_;
}
}
}
}
}
else
{
v_cs_46_ = v_x_44_;
goto v___jp_45_;
}
v___jp_45_:
{
lean_object* v___x_47_; 
v___x_47_ = lp_TensorEngine_TensorEngine_Rules_parseNatChars(v_cs_46_);
if (lean_obj_tag(v___x_47_) == 0)
{
lean_object* v___x_48_; 
v___x_48_ = lean_box(0);
return v___x_48_;
}
else
{
lean_object* v_val_49_; lean_object* v___x_51_; uint8_t v_isShared_52_; uint8_t v_isSharedCheck_57_; 
v_val_49_ = lean_ctor_get(v___x_47_, 0);
v_isSharedCheck_57_ = !lean_is_exclusive(v___x_47_);
if (v_isSharedCheck_57_ == 0)
{
v___x_51_ = v___x_47_;
v_isShared_52_ = v_isSharedCheck_57_;
goto v_resetjp_50_;
}
else
{
lean_inc(v_val_49_);
lean_dec(v___x_47_);
v___x_51_ = lean_box(0);
v_isShared_52_ = v_isSharedCheck_57_;
goto v_resetjp_50_;
}
v_resetjp_50_:
{
lean_object* v___x_53_; lean_object* v___x_55_; 
v___x_53_ = lean_nat_to_int(v_val_49_);
if (v_isShared_52_ == 0)
{
lean_ctor_set(v___x_51_, 0, v___x_53_);
v___x_55_ = v___x_51_;
goto v_reusejp_54_;
}
else
{
lean_object* v_reuseFailAlloc_56_; 
v_reuseFailAlloc_56_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_56_, 0, v___x_53_);
v___x_55_ = v_reuseFailAlloc_56_;
goto v_reusejp_54_;
}
v_reusejp_54_:
{
return v___x_55_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseIntChars___boxed(lean_object* v_x_75_){
_start:
{
lean_object* v_res_76_; 
v_res_76_ = lp_TensorEngine_TensorEngine_Rules_parseIntChars(v_x_75_);
lean_dec(v_x_75_);
return v_res_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_splitSlash(lean_object* v_x_77_){
_start:
{
if (lean_obj_tag(v_x_77_) == 0)
{
lean_object* v___x_78_; lean_object* v___x_79_; 
v___x_78_ = lean_box(0);
v___x_79_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_79_, 0, v_x_77_);
lean_ctor_set(v___x_79_, 1, v___x_78_);
return v___x_79_;
}
else
{
lean_object* v_head_80_; lean_object* v_tail_81_; lean_object* v___x_83_; uint8_t v_isShared_84_; uint8_t v_isSharedCheck_104_; 
v_head_80_ = lean_ctor_get(v_x_77_, 0);
v_tail_81_ = lean_ctor_get(v_x_77_, 1);
v_isSharedCheck_104_ = !lean_is_exclusive(v_x_77_);
if (v_isSharedCheck_104_ == 0)
{
v___x_83_ = v_x_77_;
v_isShared_84_ = v_isSharedCheck_104_;
goto v_resetjp_82_;
}
else
{
lean_inc(v_tail_81_);
lean_inc(v_head_80_);
lean_dec(v_x_77_);
v___x_83_ = lean_box(0);
v_isShared_84_ = v_isSharedCheck_104_;
goto v_resetjp_82_;
}
v_resetjp_82_:
{
uint32_t v___x_85_; uint32_t v___x_86_; uint8_t v___x_87_; 
v___x_85_ = 47;
v___x_86_ = lean_unbox_uint32(v_head_80_);
v___x_87_ = lean_uint32_dec_eq(v___x_86_, v___x_85_);
if (v___x_87_ == 0)
{
lean_object* v___x_88_; lean_object* v_fst_89_; lean_object* v_snd_90_; lean_object* v___x_92_; uint8_t v_isShared_93_; uint8_t v_isSharedCheck_100_; 
v___x_88_ = lp_TensorEngine_TensorEngine_Rules_splitSlash(v_tail_81_);
v_fst_89_ = lean_ctor_get(v___x_88_, 0);
v_snd_90_ = lean_ctor_get(v___x_88_, 1);
v_isSharedCheck_100_ = !lean_is_exclusive(v___x_88_);
if (v_isSharedCheck_100_ == 0)
{
v___x_92_ = v___x_88_;
v_isShared_93_ = v_isSharedCheck_100_;
goto v_resetjp_91_;
}
else
{
lean_inc(v_snd_90_);
lean_inc(v_fst_89_);
lean_dec(v___x_88_);
v___x_92_ = lean_box(0);
v_isShared_93_ = v_isSharedCheck_100_;
goto v_resetjp_91_;
}
v_resetjp_91_:
{
lean_object* v___x_95_; 
if (v_isShared_84_ == 0)
{
lean_ctor_set(v___x_83_, 1, v_fst_89_);
v___x_95_ = v___x_83_;
goto v_reusejp_94_;
}
else
{
lean_object* v_reuseFailAlloc_99_; 
v_reuseFailAlloc_99_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_99_, 0, v_head_80_);
lean_ctor_set(v_reuseFailAlloc_99_, 1, v_fst_89_);
v___x_95_ = v_reuseFailAlloc_99_;
goto v_reusejp_94_;
}
v_reusejp_94_:
{
lean_object* v___x_97_; 
if (v_isShared_93_ == 0)
{
lean_ctor_set(v___x_92_, 0, v___x_95_);
v___x_97_ = v___x_92_;
goto v_reusejp_96_;
}
else
{
lean_object* v_reuseFailAlloc_98_; 
v_reuseFailAlloc_98_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_98_, 0, v___x_95_);
lean_ctor_set(v_reuseFailAlloc_98_, 1, v_snd_90_);
v___x_97_ = v_reuseFailAlloc_98_;
goto v_reusejp_96_;
}
v_reusejp_96_:
{
return v___x_97_;
}
}
}
}
else
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
lean_del_object(v___x_83_);
lean_dec(v_head_80_);
v___x_101_ = lean_box(0);
v___x_102_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_102_, 0, v_tail_81_);
v___x_103_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_103_, 0, v___x_101_);
lean_ctor_set(v___x_103_, 1, v___x_102_);
return v___x_103_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_parseRat(lean_object* v_s_105_){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v_snd_108_; 
v___x_106_ = lean_string_data(v_s_105_);
v___x_107_ = lp_TensorEngine_TensorEngine_Rules_splitSlash(v___x_106_);
v_snd_108_ = lean_ctor_get(v___x_107_, 1);
lean_inc(v_snd_108_);
if (lean_obj_tag(v_snd_108_) == 0)
{
lean_object* v_fst_109_; lean_object* v___x_110_; 
v_fst_109_ = lean_ctor_get(v___x_107_, 0);
lean_inc(v_fst_109_);
lean_dec_ref(v___x_107_);
v___x_110_ = lp_TensorEngine_TensorEngine_Rules_parseIntChars(v_fst_109_);
lean_dec(v_fst_109_);
if (lean_obj_tag(v___x_110_) == 0)
{
lean_object* v___x_111_; 
v___x_111_ = lean_box(0);
return v___x_111_;
}
else
{
lean_object* v_val_112_; lean_object* v___x_114_; uint8_t v_isShared_115_; uint8_t v_isSharedCheck_120_; 
v_val_112_ = lean_ctor_get(v___x_110_, 0);
v_isSharedCheck_120_ = !lean_is_exclusive(v___x_110_);
if (v_isSharedCheck_120_ == 0)
{
v___x_114_ = v___x_110_;
v_isShared_115_ = v_isSharedCheck_120_;
goto v_resetjp_113_;
}
else
{
lean_inc(v_val_112_);
lean_dec(v___x_110_);
v___x_114_ = lean_box(0);
v_isShared_115_ = v_isSharedCheck_120_;
goto v_resetjp_113_;
}
v_resetjp_113_:
{
lean_object* v___x_116_; lean_object* v___x_118_; 
v___x_116_ = l_Rat_ofInt(v_val_112_);
if (v_isShared_115_ == 0)
{
lean_ctor_set(v___x_114_, 0, v___x_116_);
v___x_118_ = v___x_114_;
goto v_reusejp_117_;
}
else
{
lean_object* v_reuseFailAlloc_119_; 
v_reuseFailAlloc_119_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_119_, 0, v___x_116_);
v___x_118_ = v_reuseFailAlloc_119_;
goto v_reusejp_117_;
}
v_reusejp_117_:
{
return v___x_118_;
}
}
}
}
else
{
lean_object* v_fst_121_; lean_object* v_val_122_; lean_object* v___x_123_; 
v_fst_121_ = lean_ctor_get(v___x_107_, 0);
lean_inc(v_fst_121_);
lean_dec_ref(v___x_107_);
v_val_122_ = lean_ctor_get(v_snd_108_, 0);
lean_inc(v_val_122_);
lean_dec_ref_known(v_snd_108_, 1);
v___x_123_ = lp_TensorEngine_TensorEngine_Rules_parseIntChars(v_fst_121_);
lean_dec(v_fst_121_);
if (lean_obj_tag(v___x_123_) == 1)
{
lean_object* v_val_124_; lean_object* v___x_125_; 
v_val_124_ = lean_ctor_get(v___x_123_, 0);
lean_inc(v_val_124_);
lean_dec_ref_known(v___x_123_, 1);
v___x_125_ = lp_TensorEngine_TensorEngine_Rules_parseNatChars(v_val_122_);
lean_dec(v_val_122_);
if (lean_obj_tag(v___x_125_) == 1)
{
lean_object* v_val_126_; lean_object* v___x_128_; uint8_t v_isShared_129_; uint8_t v_isSharedCheck_137_; 
v_val_126_ = lean_ctor_get(v___x_125_, 0);
v_isSharedCheck_137_ = !lean_is_exclusive(v___x_125_);
if (v_isSharedCheck_137_ == 0)
{
v___x_128_ = v___x_125_;
v_isShared_129_ = v_isSharedCheck_137_;
goto v_resetjp_127_;
}
else
{
lean_inc(v_val_126_);
lean_dec(v___x_125_);
v___x_128_ = lean_box(0);
v_isShared_129_ = v_isSharedCheck_137_;
goto v_resetjp_127_;
}
v_resetjp_127_:
{
lean_object* v___x_130_; uint8_t v___x_131_; 
v___x_130_ = lean_unsigned_to_nat(0u);
v___x_131_ = lean_nat_dec_eq(v_val_126_, v___x_130_);
if (v___x_131_ == 0)
{
lean_object* v___x_132_; lean_object* v___x_134_; 
v___x_132_ = l_mkRat(v_val_124_, v_val_126_);
if (v_isShared_129_ == 0)
{
lean_ctor_set(v___x_128_, 0, v___x_132_);
v___x_134_ = v___x_128_;
goto v_reusejp_133_;
}
else
{
lean_object* v_reuseFailAlloc_135_; 
v_reuseFailAlloc_135_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_135_, 0, v___x_132_);
v___x_134_ = v_reuseFailAlloc_135_;
goto v_reusejp_133_;
}
v_reusejp_133_:
{
return v___x_134_;
}
}
else
{
lean_object* v___x_136_; 
lean_del_object(v___x_128_);
lean_dec(v_val_126_);
lean_dec(v_val_124_);
v___x_136_ = lean_box(0);
return v___x_136_;
}
}
}
else
{
lean_object* v___x_138_; 
lean_dec(v___x_125_);
lean_dec(v_val_124_);
v___x_138_ = lean_box(0);
return v___x_138_;
}
}
else
{
lean_object* v___x_139_; 
lean_dec(v___x_123_);
lean_dec(v_val_122_);
v___x_139_ = lean_box(0);
return v___x_139_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Parse(uint8_t builtin) {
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
