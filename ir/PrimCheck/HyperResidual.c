// Lean compiler output
// Module: PrimCheck.HyperResidual
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.HyperResidual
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
double lean_float_of_nat(lean_object*);
lean_object* l_List_finRange(lean_object*);
double lean_float_add(double, double);
double lean_float_mul(double, double);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_vector(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hyperUpdate"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0(lean_object* v_mixing_1_, lean_object* v_k_2_, lean_object* v_stream_3_, lean_object* v_c_4_, lean_object* v_j_5_){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; double v___x_8_; double v___x_9_; double v___x_10_; 
lean_inc(v_j_5_);
v___x_6_ = lean_apply_2(v_mixing_1_, v_j_5_, v_k_2_);
v___x_7_ = lean_apply_2(v_stream_3_, v_j_5_, v_c_4_);
v___x_8_ = lean_unbox_float(v___x_6_);
lean_dec_ref(v___x_6_);
v___x_9_ = lean_unbox_float(v___x_7_);
lean_dec_ref(v___x_7_);
v___x_10_ = lean_float_mul(v___x_8_, v___x_9_);
return v___x_10_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0___boxed(lean_object* v_mixing_11_, lean_object* v_k_12_, lean_object* v_stream_13_, lean_object* v_c_14_, lean_object* v_j_15_){
_start:
{
double v_res_16_; lean_object* v_r_17_; 
v_res_16_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0(v_mixing_11_, v_k_12_, v_stream_13_, v_c_14_, v_j_15_);
v_r_17_ = lean_box_float(v_res_16_);
return v_r_17_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1(lean_object* v_f_18_, double v_x_19_, lean_object* v_x_20_){
_start:
{
if (lean_obj_tag(v_x_20_) == 0)
{
lean_dec_ref(v_f_18_);
return v_x_19_;
}
else
{
lean_object* v_head_21_; lean_object* v_tail_22_; lean_object* v___x_23_; double v___x_24_; double v___x_25_; 
v_head_21_ = lean_ctor_get(v_x_20_, 0);
lean_inc(v_head_21_);
v_tail_22_ = lean_ctor_get(v_x_20_, 1);
lean_inc(v_tail_22_);
lean_dec_ref_known(v_x_20_, 2);
lean_inc_ref(v_f_18_);
v___x_23_ = lean_apply_1(v_f_18_, v_head_21_);
v___x_24_ = lean_unbox_float(v___x_23_);
lean_dec_ref(v___x_23_);
v___x_25_ = lean_float_add(v_x_19_, v___x_24_);
v_x_19_ = v___x_25_;
v_x_20_ = v_tail_22_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1___boxed(lean_object* v_f_27_, lean_object* v_x_28_, lean_object* v_x_29_){
_start:
{
double v_x_1542__boxed_30_; double v_res_31_; lean_object* v_r_32_; 
v_x_1542__boxed_30_ = lean_unbox_float(v_x_28_);
lean_dec_ref(v_x_28_);
v_res_31_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1(v_f_27_, v_x_1542__boxed_30_, v_x_29_);
v_r_32_ = lean_box_float(v_res_31_);
return v_r_32_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0(void){
_start:
{
lean_object* v___x_33_; double v___x_34_; 
v___x_33_ = lean_unsigned_to_nat(0u);
v___x_34_ = lean_float_of_nat(v___x_33_);
return v___x_34_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0(lean_object* v_n_35_, lean_object* v_f_36_){
_start:
{
double v___x_37_; lean_object* v___x_38_; double v___x_39_; 
v___x_37_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___closed__0);
v___x_38_ = l_List_finRange(v_n_35_);
v___x_39_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0_spec__1(v_f_36_, v___x_37_, v___x_38_);
return v___x_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0___boxed(lean_object* v_n_40_, lean_object* v_f_41_){
_start:
{
double v_res_42_; lean_object* v_r_43_; 
v_res_42_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0(v_n_40_, v_f_41_);
v_r_43_ = lean_box_float(v_res_42_);
return v_r_43_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg(lean_object* v_n_44_, double v_factor_45_, lean_object* v_stream_46_, lean_object* v_mixing_47_, lean_object* v_write_48_, lean_object* v_branch_49_, lean_object* v_k_50_, lean_object* v_c_51_){
_start:
{
lean_object* v___f_52_; double v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; double v___x_56_; double v___x_57_; double v___x_58_; double v___x_59_; double v___x_60_; 
lean_inc(v_c_51_);
lean_inc(v_k_50_);
v___f_52_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___lam__0___boxed), 5, 4);
lean_closure_set(v___f_52_, 0, v_mixing_47_);
lean_closure_set(v___f_52_, 1, v_k_50_);
lean_closure_set(v___f_52_, 2, v_stream_46_);
lean_closure_set(v___f_52_, 3, v_c_51_);
v___x_53_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_hyperUpdate___at___00run_spec__0_spec__0(v_n_44_, v___f_52_);
v___x_54_ = lean_apply_1(v_write_48_, v_k_50_);
v___x_55_ = lean_apply_1(v_branch_49_, v_c_51_);
v___x_56_ = lean_unbox_float(v___x_54_);
lean_dec_ref(v___x_54_);
v___x_57_ = lean_unbox_float(v___x_55_);
lean_dec_ref(v___x_55_);
v___x_58_ = lean_float_mul(v___x_56_, v___x_57_);
v___x_59_ = lean_float_mul(v_factor_45_, v___x_58_);
v___x_60_ = lean_float_add(v___x_53_, v___x_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg___boxed(lean_object* v_n_61_, lean_object* v_factor_62_, lean_object* v_stream_63_, lean_object* v_mixing_64_, lean_object* v_write_65_, lean_object* v_branch_66_, lean_object* v_k_67_, lean_object* v_c_68_){
_start:
{
double v_factor_boxed_69_; double v_res_70_; lean_object* v_r_71_; 
v_factor_boxed_69_ = lean_unbox_float(v_factor_62_);
lean_dec_ref(v_factor_62_);
v_res_70_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg(v_n_61_, v_factor_boxed_69_, v_stream_63_, v_mixing_64_, v_write_65_, v_branch_66_, v_k_67_, v_c_68_);
v_r_71_ = lean_box_float(v_res_70_);
return v_r_71_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_72_, double v_fst_73_, lean_object* v_fst_74_, lean_object* v_fst_75_, lean_object* v_fst_76_, lean_object* v_fst_77_, lean_object* v___y_78_, lean_object* v___y_79_){
_start:
{
double v___x_80_; 
v___x_80_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg(v_fst_72_, v_fst_73_, v_fst_74_, v_fst_75_, v_fst_76_, v_fst_77_, v___y_78_, v___y_79_);
return v___x_80_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_81_, lean_object* v_fst_82_, lean_object* v_fst_83_, lean_object* v_fst_84_, lean_object* v_fst_85_, lean_object* v_fst_86_, lean_object* v___y_87_, lean_object* v___y_88_){
_start:
{
double v_fst_1591__boxed_89_; double v_res_90_; lean_object* v_r_91_; 
v_fst_1591__boxed_89_ = lean_unbox_float(v_fst_82_);
lean_dec_ref(v_fst_82_);
v_res_90_ = lp_TensorEngine_run___lam__0(v_fst_81_, v_fst_1591__boxed_89_, v_fst_83_, v_fst_84_, v_fst_85_, v_fst_86_, v___y_87_, v___y_88_);
v_r_91_ = lean_box_float(v_res_90_);
return v_r_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_95_, lean_object* v_a_96_){
_start:
{
lean_object* v___x_97_; uint8_t v___x_98_; 
v___x_97_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_98_ = lean_string_dec_eq(v_x_95_, v___x_97_);
if (v___x_98_ == 0)
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
lean_dec(v_a_96_);
v___x_99_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_100_ = lean_string_append(v___x_99_, v_x_95_);
v___x_101_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_102_ = lean_string_append(v___x_100_, v___x_101_);
v___x_103_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_103_, 0, v___x_102_);
return v___x_103_;
}
else
{
lean_object* v___x_104_; 
v___x_104_ = lp_TensorEngine_PrimCheck_nat(v_a_96_);
if (lean_obj_tag(v___x_104_) == 0)
{
lean_object* v_a_105_; lean_object* v___x_107_; uint8_t v_isShared_108_; uint8_t v_isSharedCheck_112_; 
v_a_105_ = lean_ctor_get(v___x_104_, 0);
v_isSharedCheck_112_ = !lean_is_exclusive(v___x_104_);
if (v_isSharedCheck_112_ == 0)
{
v___x_107_ = v___x_104_;
v_isShared_108_ = v_isSharedCheck_112_;
goto v_resetjp_106_;
}
else
{
lean_inc(v_a_105_);
lean_dec(v___x_104_);
v___x_107_ = lean_box(0);
v_isShared_108_ = v_isSharedCheck_112_;
goto v_resetjp_106_;
}
v_resetjp_106_:
{
lean_object* v___x_110_; 
if (v_isShared_108_ == 0)
{
v___x_110_ = v___x_107_;
goto v_reusejp_109_;
}
else
{
lean_object* v_reuseFailAlloc_111_; 
v_reuseFailAlloc_111_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_111_, 0, v_a_105_);
v___x_110_ = v_reuseFailAlloc_111_;
goto v_reusejp_109_;
}
v_reusejp_109_:
{
return v___x_110_;
}
}
}
else
{
lean_object* v_a_113_; lean_object* v_fst_114_; lean_object* v_snd_115_; lean_object* v___x_116_; 
v_a_113_ = lean_ctor_get(v___x_104_, 0);
lean_inc(v_a_113_);
lean_dec_ref_known(v___x_104_, 1);
v_fst_114_ = lean_ctor_get(v_a_113_, 0);
lean_inc(v_fst_114_);
v_snd_115_ = lean_ctor_get(v_a_113_, 1);
lean_inc(v_snd_115_);
lean_dec(v_a_113_);
v___x_116_ = lp_TensorEngine_PrimCheck_nat(v_snd_115_);
if (lean_obj_tag(v___x_116_) == 0)
{
lean_object* v_a_117_; lean_object* v___x_119_; uint8_t v_isShared_120_; uint8_t v_isSharedCheck_124_; 
lean_dec(v_fst_114_);
v_a_117_ = lean_ctor_get(v___x_116_, 0);
v_isSharedCheck_124_ = !lean_is_exclusive(v___x_116_);
if (v_isSharedCheck_124_ == 0)
{
v___x_119_ = v___x_116_;
v_isShared_120_ = v_isSharedCheck_124_;
goto v_resetjp_118_;
}
else
{
lean_inc(v_a_117_);
lean_dec(v___x_116_);
v___x_119_ = lean_box(0);
v_isShared_120_ = v_isSharedCheck_124_;
goto v_resetjp_118_;
}
v_resetjp_118_:
{
lean_object* v___x_122_; 
if (v_isShared_120_ == 0)
{
v___x_122_ = v___x_119_;
goto v_reusejp_121_;
}
else
{
lean_object* v_reuseFailAlloc_123_; 
v_reuseFailAlloc_123_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_123_, 0, v_a_117_);
v___x_122_ = v_reuseFailAlloc_123_;
goto v_reusejp_121_;
}
v_reusejp_121_:
{
return v___x_122_;
}
}
}
else
{
lean_object* v_a_125_; lean_object* v_fst_126_; lean_object* v_snd_127_; lean_object* v___x_128_; 
v_a_125_ = lean_ctor_get(v___x_116_, 0);
lean_inc(v_a_125_);
lean_dec_ref_known(v___x_116_, 1);
v_fst_126_ = lean_ctor_get(v_a_125_, 0);
lean_inc(v_fst_126_);
v_snd_127_ = lean_ctor_get(v_a_125_, 1);
lean_inc(v_snd_127_);
lean_dec(v_a_125_);
v___x_128_ = lp_TensorEngine_PrimCheck_float(v_snd_127_);
if (lean_obj_tag(v___x_128_) == 0)
{
lean_object* v_a_129_; lean_object* v___x_131_; uint8_t v_isShared_132_; uint8_t v_isSharedCheck_136_; 
lean_dec(v_fst_126_);
lean_dec(v_fst_114_);
v_a_129_ = lean_ctor_get(v___x_128_, 0);
v_isSharedCheck_136_ = !lean_is_exclusive(v___x_128_);
if (v_isSharedCheck_136_ == 0)
{
v___x_131_ = v___x_128_;
v_isShared_132_ = v_isSharedCheck_136_;
goto v_resetjp_130_;
}
else
{
lean_inc(v_a_129_);
lean_dec(v___x_128_);
v___x_131_ = lean_box(0);
v_isShared_132_ = v_isSharedCheck_136_;
goto v_resetjp_130_;
}
v_resetjp_130_:
{
lean_object* v___x_134_; 
if (v_isShared_132_ == 0)
{
v___x_134_ = v___x_131_;
goto v_reusejp_133_;
}
else
{
lean_object* v_reuseFailAlloc_135_; 
v_reuseFailAlloc_135_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_135_, 0, v_a_129_);
v___x_134_ = v_reuseFailAlloc_135_;
goto v_reusejp_133_;
}
v_reusejp_133_:
{
return v___x_134_;
}
}
}
else
{
lean_object* v_a_137_; lean_object* v_fst_138_; lean_object* v_snd_139_; lean_object* v___x_140_; 
v_a_137_ = lean_ctor_get(v___x_128_, 0);
lean_inc(v_a_137_);
lean_dec_ref_known(v___x_128_, 1);
v_fst_138_ = lean_ctor_get(v_a_137_, 0);
lean_inc(v_fst_138_);
v_snd_139_ = lean_ctor_get(v_a_137_, 1);
lean_inc(v_snd_139_);
lean_dec(v_a_137_);
lean_inc(v_fst_126_);
v___x_140_ = lp_TensorEngine_PrimCheck_matrix(v_fst_114_, v_fst_126_, v_snd_139_);
if (lean_obj_tag(v___x_140_) == 0)
{
lean_object* v_a_141_; lean_object* v___x_143_; uint8_t v_isShared_144_; uint8_t v_isSharedCheck_148_; 
lean_dec(v_fst_138_);
lean_dec(v_fst_126_);
lean_dec(v_fst_114_);
v_a_141_ = lean_ctor_get(v___x_140_, 0);
v_isSharedCheck_148_ = !lean_is_exclusive(v___x_140_);
if (v_isSharedCheck_148_ == 0)
{
v___x_143_ = v___x_140_;
v_isShared_144_ = v_isSharedCheck_148_;
goto v_resetjp_142_;
}
else
{
lean_inc(v_a_141_);
lean_dec(v___x_140_);
v___x_143_ = lean_box(0);
v_isShared_144_ = v_isSharedCheck_148_;
goto v_resetjp_142_;
}
v_resetjp_142_:
{
lean_object* v___x_146_; 
if (v_isShared_144_ == 0)
{
v___x_146_ = v___x_143_;
goto v_reusejp_145_;
}
else
{
lean_object* v_reuseFailAlloc_147_; 
v_reuseFailAlloc_147_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_147_, 0, v_a_141_);
v___x_146_ = v_reuseFailAlloc_147_;
goto v_reusejp_145_;
}
v_reusejp_145_:
{
return v___x_146_;
}
}
}
else
{
lean_object* v_a_149_; lean_object* v_fst_150_; lean_object* v_snd_151_; lean_object* v___x_152_; 
v_a_149_ = lean_ctor_get(v___x_140_, 0);
lean_inc(v_a_149_);
lean_dec_ref_known(v___x_140_, 1);
v_fst_150_ = lean_ctor_get(v_a_149_, 0);
lean_inc(v_fst_150_);
v_snd_151_ = lean_ctor_get(v_a_149_, 1);
lean_inc(v_snd_151_);
lean_dec(v_a_149_);
lean_inc(v_fst_114_);
v___x_152_ = lp_TensorEngine_PrimCheck_matrix(v_fst_114_, v_fst_114_, v_snd_151_);
if (lean_obj_tag(v___x_152_) == 0)
{
lean_object* v_a_153_; lean_object* v___x_155_; uint8_t v_isShared_156_; uint8_t v_isSharedCheck_160_; 
lean_dec(v_fst_150_);
lean_dec(v_fst_138_);
lean_dec(v_fst_126_);
lean_dec(v_fst_114_);
v_a_153_ = lean_ctor_get(v___x_152_, 0);
v_isSharedCheck_160_ = !lean_is_exclusive(v___x_152_);
if (v_isSharedCheck_160_ == 0)
{
v___x_155_ = v___x_152_;
v_isShared_156_ = v_isSharedCheck_160_;
goto v_resetjp_154_;
}
else
{
lean_inc(v_a_153_);
lean_dec(v___x_152_);
v___x_155_ = lean_box(0);
v_isShared_156_ = v_isSharedCheck_160_;
goto v_resetjp_154_;
}
v_resetjp_154_:
{
lean_object* v___x_158_; 
if (v_isShared_156_ == 0)
{
v___x_158_ = v___x_155_;
goto v_reusejp_157_;
}
else
{
lean_object* v_reuseFailAlloc_159_; 
v_reuseFailAlloc_159_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_159_, 0, v_a_153_);
v___x_158_ = v_reuseFailAlloc_159_;
goto v_reusejp_157_;
}
v_reusejp_157_:
{
return v___x_158_;
}
}
}
else
{
lean_object* v_a_161_; lean_object* v_fst_162_; lean_object* v_snd_163_; lean_object* v___x_164_; 
v_a_161_ = lean_ctor_get(v___x_152_, 0);
lean_inc(v_a_161_);
lean_dec_ref_known(v___x_152_, 1);
v_fst_162_ = lean_ctor_get(v_a_161_, 0);
lean_inc(v_fst_162_);
v_snd_163_ = lean_ctor_get(v_a_161_, 1);
lean_inc(v_snd_163_);
lean_dec(v_a_161_);
lean_inc(v_fst_114_);
v___x_164_ = lp_TensorEngine_PrimCheck_vector(v_fst_114_, v_snd_163_);
if (lean_obj_tag(v___x_164_) == 0)
{
lean_object* v_a_165_; lean_object* v___x_167_; uint8_t v_isShared_168_; uint8_t v_isSharedCheck_172_; 
lean_dec(v_fst_162_);
lean_dec(v_fst_150_);
lean_dec(v_fst_138_);
lean_dec(v_fst_126_);
lean_dec(v_fst_114_);
v_a_165_ = lean_ctor_get(v___x_164_, 0);
v_isSharedCheck_172_ = !lean_is_exclusive(v___x_164_);
if (v_isSharedCheck_172_ == 0)
{
v___x_167_ = v___x_164_;
v_isShared_168_ = v_isSharedCheck_172_;
goto v_resetjp_166_;
}
else
{
lean_inc(v_a_165_);
lean_dec(v___x_164_);
v___x_167_ = lean_box(0);
v_isShared_168_ = v_isSharedCheck_172_;
goto v_resetjp_166_;
}
v_resetjp_166_:
{
lean_object* v___x_170_; 
if (v_isShared_168_ == 0)
{
v___x_170_ = v___x_167_;
goto v_reusejp_169_;
}
else
{
lean_object* v_reuseFailAlloc_171_; 
v_reuseFailAlloc_171_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_171_, 0, v_a_165_);
v___x_170_ = v_reuseFailAlloc_171_;
goto v_reusejp_169_;
}
v_reusejp_169_:
{
return v___x_170_;
}
}
}
else
{
lean_object* v_a_173_; lean_object* v_fst_174_; lean_object* v_snd_175_; lean_object* v___x_176_; 
v_a_173_ = lean_ctor_get(v___x_164_, 0);
lean_inc(v_a_173_);
lean_dec_ref_known(v___x_164_, 1);
v_fst_174_ = lean_ctor_get(v_a_173_, 0);
lean_inc(v_fst_174_);
v_snd_175_ = lean_ctor_get(v_a_173_, 1);
lean_inc(v_snd_175_);
lean_dec(v_a_173_);
lean_inc(v_fst_126_);
v___x_176_ = lp_TensorEngine_PrimCheck_vector(v_fst_126_, v_snd_175_);
if (lean_obj_tag(v___x_176_) == 0)
{
lean_object* v_a_177_; lean_object* v___x_179_; uint8_t v_isShared_180_; uint8_t v_isSharedCheck_184_; 
lean_dec(v_fst_174_);
lean_dec(v_fst_162_);
lean_dec(v_fst_150_);
lean_dec(v_fst_138_);
lean_dec(v_fst_126_);
lean_dec(v_fst_114_);
v_a_177_ = lean_ctor_get(v___x_176_, 0);
v_isSharedCheck_184_ = !lean_is_exclusive(v___x_176_);
if (v_isSharedCheck_184_ == 0)
{
v___x_179_ = v___x_176_;
v_isShared_180_ = v_isSharedCheck_184_;
goto v_resetjp_178_;
}
else
{
lean_inc(v_a_177_);
lean_dec(v___x_176_);
v___x_179_ = lean_box(0);
v_isShared_180_ = v_isSharedCheck_184_;
goto v_resetjp_178_;
}
v_resetjp_178_:
{
lean_object* v___x_182_; 
if (v_isShared_180_ == 0)
{
v___x_182_ = v___x_179_;
goto v_reusejp_181_;
}
else
{
lean_object* v_reuseFailAlloc_183_; 
v_reuseFailAlloc_183_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_183_, 0, v_a_177_);
v___x_182_ = v_reuseFailAlloc_183_;
goto v_reusejp_181_;
}
v_reusejp_181_:
{
return v___x_182_;
}
}
}
else
{
lean_object* v_a_185_; lean_object* v___x_187_; uint8_t v_isShared_188_; uint8_t v_isSharedCheck_203_; 
v_a_185_ = lean_ctor_get(v___x_176_, 0);
v_isSharedCheck_203_ = !lean_is_exclusive(v___x_176_);
if (v_isSharedCheck_203_ == 0)
{
v___x_187_ = v___x_176_;
v_isShared_188_ = v_isSharedCheck_203_;
goto v_resetjp_186_;
}
else
{
lean_inc(v_a_185_);
lean_dec(v___x_176_);
v___x_187_ = lean_box(0);
v_isShared_188_ = v_isSharedCheck_203_;
goto v_resetjp_186_;
}
v_resetjp_186_:
{
lean_object* v_fst_189_; lean_object* v_snd_190_; lean_object* v___x_192_; uint8_t v_isShared_193_; uint8_t v_isSharedCheck_202_; 
v_fst_189_ = lean_ctor_get(v_a_185_, 0);
v_snd_190_ = lean_ctor_get(v_a_185_, 1);
v_isSharedCheck_202_ = !lean_is_exclusive(v_a_185_);
if (v_isSharedCheck_202_ == 0)
{
v___x_192_ = v_a_185_;
v_isShared_193_ = v_isSharedCheck_202_;
goto v_resetjp_191_;
}
else
{
lean_inc(v_snd_190_);
lean_inc(v_fst_189_);
lean_dec(v_a_185_);
v___x_192_ = lean_box(0);
v_isShared_193_ = v_isSharedCheck_202_;
goto v_resetjp_191_;
}
v_resetjp_191_:
{
lean_object* v___f_194_; lean_object* v___x_195_; lean_object* v___x_197_; 
lean_inc(v_fst_114_);
v___f_194_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 8, 6);
lean_closure_set(v___f_194_, 0, v_fst_114_);
lean_closure_set(v___f_194_, 1, v_fst_138_);
lean_closure_set(v___f_194_, 2, v_fst_150_);
lean_closure_set(v___f_194_, 3, v_fst_162_);
lean_closure_set(v___f_194_, 4, v_fst_174_);
lean_closure_set(v___f_194_, 5, v_fst_189_);
v___x_195_ = lp_TensorEngine_PrimCheck_flatten(v_fst_114_, v_fst_126_, v___f_194_);
if (v_isShared_193_ == 0)
{
lean_ctor_set(v___x_192_, 0, v___x_195_);
v___x_197_ = v___x_192_;
goto v_reusejp_196_;
}
else
{
lean_object* v_reuseFailAlloc_201_; 
v_reuseFailAlloc_201_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_201_, 0, v___x_195_);
lean_ctor_set(v_reuseFailAlloc_201_, 1, v_snd_190_);
v___x_197_ = v_reuseFailAlloc_201_;
goto v_reusejp_196_;
}
v_reusejp_196_:
{
lean_object* v___x_199_; 
if (v_isShared_188_ == 0)
{
lean_ctor_set(v___x_187_, 0, v___x_197_);
v___x_199_ = v___x_187_;
goto v_reusejp_198_;
}
else
{
lean_object* v_reuseFailAlloc_200_; 
v_reuseFailAlloc_200_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_200_, 0, v___x_197_);
v___x_199_ = v_reuseFailAlloc_200_;
goto v_reusejp_198_;
}
v_reusejp_198_:
{
return v___x_199_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_204_, lean_object* v_a_205_){
_start:
{
lean_object* v_res_206_; 
v_res_206_ = lp_TensorEngine_run(v_x_204_, v_a_205_);
lean_dec_ref(v_x_204_);
return v_res_206_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0(lean_object* v_n_207_, lean_object* v_d_208_, double v_factor_209_, lean_object* v_stream_210_, lean_object* v_mixing_211_, lean_object* v_write_212_, lean_object* v_branch_213_, lean_object* v_k_214_, lean_object* v_c_215_){
_start:
{
double v___x_216_; 
v___x_216_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___redArg(v_n_207_, v_factor_209_, v_stream_210_, v_mixing_211_, v_write_212_, v_branch_213_, v_k_214_, v_c_215_);
return v___x_216_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0___boxed(lean_object* v_n_217_, lean_object* v_d_218_, lean_object* v_factor_219_, lean_object* v_stream_220_, lean_object* v_mixing_221_, lean_object* v_write_222_, lean_object* v_branch_223_, lean_object* v_k_224_, lean_object* v_c_225_){
_start:
{
double v_factor_boxed_226_; double v_res_227_; lean_object* v_r_228_; 
v_factor_boxed_226_ = lean_unbox_float(v_factor_219_);
lean_dec_ref(v_factor_219_);
v_res_227_ = lp_TensorEngine_TensorEngine_Ops_hyperUpdate___at___00run_spec__0(v_n_217_, v_d_218_, v_factor_boxed_226_, v_stream_220_, v_mixing_221_, v_write_222_, v_branch_223_, v_k_224_, v_c_225_);
lean_dec(v_d_218_);
v_r_228_ = lean_box_float(v_res_227_);
return v_r_228_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_231_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_232_ = lp_TensorEngine_PrimCheck_mainWith(v___x_231_);
return v___x_232_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_233_){
_start:
{
lean_object* v_res_234_; 
v_res_234_ = _lean_main();
return v_res_234_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_HyperResidual(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_HyperResidual(uint8_t builtin) {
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
res = initialize_TensorEngine_PrimCheck_Parse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Ops_HyperResidual(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
char ** lean_setup_args(int argc, char ** argv);
#if defined(WIN32) || defined(_WIN32)
#include <windows.h>
#endif
lean_object* run_main(int argc, char ** argv) {
    return _lean_main();
}
int main(int argc, char ** argv) {
#if defined(WIN32) || defined(_WIN32)
  SetErrorMode(SEM_FAILCRITICALERRORS);
  SetConsoleOutputCP(CP_UTF8);
#endif
  lean_object* res;
  argv = lean_setup_args(argc, argv);
  res = initialize_TensorEngine_PrimCheck_HyperResidual(1 /* builtin */);
  lean_io_mark_end_initialization();
  if (lean_io_result_is_ok(res)) {
    lean_dec_ref(res);
    lean_init_task_manager();
    res = lean_run_main(&run_main, argc, argv);
  }
  lean_finalize_task_manager();
  if (lean_io_result_is_ok(res)) {
    int ret = 0;
    lean_dec_ref(res);
    return ret;
  } else {
    lean_io_result_show_error(res);
    lean_dec_ref(res);
    return 1;
  }
}
#ifdef __cplusplus
}
#endif
