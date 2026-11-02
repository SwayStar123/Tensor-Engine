// Lean compiler output
// Module: TensorEngine.Ops.Gelu
// Imports: public import Init public meta import Init public import TensorEngine.Ops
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
double lean_float_mul(double, double);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
double lean_float_negate(double);
double lean_float_div(double, double);
double lean_float_add(double, double);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
uint8_t lean_float_decLt(double, double);
uint8_t lean_float_isnan(double);
double fabs(double);
double exp(double);
double l_Float_ofScientific(lean_object*, uint8_t, lean_object*);
double sqrt(double);
double lean_float_sub(double, double);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_floatPi;
static lean_once_cell_t lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0;
static lean_once_cell_t lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg(double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(40) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___closed__0_value;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_erfTaylorSum(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0(double, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg(double, lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Ops_erfcContFrac___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(300) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Ops_erfcContFrac___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_erfcContFrac___closed__0_value;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_erfcContFrac(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_erfcContFrac___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0(double, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_floatErf(double);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_floatErf___boxed(lean_object*);
static const lean_closure_object lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_TensorEngine_Ops_floatErf___boxed, .m_arity = 1, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static double _init_lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0(void){
_start:
{
lean_object* v___x_1_; uint8_t v___x_2_; lean_object* v___x_3_; double v___x_4_; 
v___x_1_ = lean_unsigned_to_nat(15u);
v___x_2_ = 1;
v___x_3_ = lean_cstr_to_nat("3141592653589793");
v___x_4_ = l_Float_ofScientific(v___x_3_, v___x_2_, v___x_1_);
return v___x_4_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_floatPi(void){
_start:
{
double v___x_5_; 
v___x_5_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0, &lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_floatPi___closed__0);
return v___x_5_;
}
}
static double _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0(void){
_start:
{
lean_object* v___x_6_; double v___x_7_; 
v___x_6_ = lean_unsigned_to_nat(2u);
v___x_7_ = lean_float_of_nat(v___x_6_);
return v___x_7_;
}
}
static double _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1(void){
_start:
{
lean_object* v___x_8_; double v___x_9_; 
v___x_8_ = lean_unsigned_to_nat(1u);
v___x_9_ = lean_float_of_nat(v___x_8_);
return v___x_9_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg(double v_t2_10_, lean_object* v_range_11_, lean_object* v_b_12_, lean_object* v_i_13_){
_start:
{
lean_object* v_stop_14_; lean_object* v_step_15_; uint8_t v___x_16_; 
v_stop_14_ = lean_ctor_get(v_range_11_, 1);
v_step_15_ = lean_ctor_get(v_range_11_, 2);
v___x_16_ = lean_nat_dec_lt(v_i_13_, v_stop_14_);
if (v___x_16_ == 0)
{
lean_dec(v_i_13_);
return v_b_12_;
}
else
{
lean_object* v_fst_17_; lean_object* v_snd_18_; lean_object* v___x_20_; uint8_t v_isShared_21_; uint8_t v_isSharedCheck_41_; 
v_fst_17_ = lean_ctor_get(v_b_12_, 0);
v_snd_18_ = lean_ctor_get(v_b_12_, 1);
v_isSharedCheck_41_ = !lean_is_exclusive(v_b_12_);
if (v_isSharedCheck_41_ == 0)
{
v___x_20_ = v_b_12_;
v_isShared_21_ = v_isSharedCheck_41_;
goto v_resetjp_19_;
}
else
{
lean_inc(v_snd_18_);
lean_inc(v_fst_17_);
lean_dec(v_b_12_);
v___x_20_ = lean_box(0);
v_isShared_21_ = v_isSharedCheck_41_;
goto v_resetjp_19_;
}
v_resetjp_19_:
{
double v___x_22_; double v___x_23_; double v___x_24_; double v___x_25_; double v___x_26_; double v___x_27_; double v___x_28_; double v___x_29_; double v___x_30_; double v___x_31_; double v___x_32_; double v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_37_; 
lean_inc(v_i_13_);
v___x_22_ = lean_float_of_nat(v_i_13_);
v___x_23_ = lean_unbox_float(v_fst_17_);
lean_dec(v_fst_17_);
v___x_24_ = lean_float_negate(v___x_23_);
v___x_25_ = lean_float_mul(v___x_24_, v_t2_10_);
v___x_26_ = lean_float_div(v___x_25_, v___x_22_);
v___x_27_ = lean_float_once(&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0, &lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0_once, _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0);
v___x_28_ = lean_float_mul(v___x_27_, v___x_22_);
v___x_29_ = lean_float_once(&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1, &lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1_once, _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1);
v___x_30_ = lean_float_add(v___x_28_, v___x_29_);
v___x_31_ = lean_float_div(v___x_26_, v___x_30_);
v___x_32_ = lean_unbox_float(v_snd_18_);
lean_dec(v_snd_18_);
v___x_33_ = lean_float_add(v___x_32_, v___x_31_);
v___x_34_ = lean_box_float(v___x_26_);
v___x_35_ = lean_box_float(v___x_33_);
if (v_isShared_21_ == 0)
{
lean_ctor_set(v___x_20_, 1, v___x_35_);
lean_ctor_set(v___x_20_, 0, v___x_34_);
v___x_37_ = v___x_20_;
goto v_reusejp_36_;
}
else
{
lean_object* v_reuseFailAlloc_40_; 
v_reuseFailAlloc_40_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_40_, 0, v___x_34_);
lean_ctor_set(v_reuseFailAlloc_40_, 1, v___x_35_);
v___x_37_ = v_reuseFailAlloc_40_;
goto v_reusejp_36_;
}
v_reusejp_36_:
{
lean_object* v___x_38_; 
v___x_38_ = lean_nat_add(v_i_13_, v_step_15_);
lean_dec(v_i_13_);
v_b_12_ = v___x_37_;
v_i_13_ = v___x_38_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___boxed(lean_object* v_t2_42_, lean_object* v_range_43_, lean_object* v_b_44_, lean_object* v_i_45_){
_start:
{
double v_t2_boxed_46_; lean_object* v_res_47_; 
v_t2_boxed_46_ = lean_unbox_float(v_t2_42_);
lean_dec_ref(v_t2_42_);
v_res_47_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg(v_t2_boxed_46_, v_range_43_, v_b_44_, v_i_45_);
lean_dec_ref(v_range_43_);
return v_res_47_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_erfTaylorSum(double v_t_51_){
_start:
{
double v_t2_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v_snd_59_; double v___x_60_; 
v_t2_52_ = lean_float_mul(v_t_51_, v_t_51_);
v___x_53_ = lean_unsigned_to_nat(1u);
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___closed__0));
v___x_55_ = lean_box_float(v_t_51_);
v___x_56_ = lean_box_float(v_t_51_);
v___x_57_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_57_, 0, v___x_55_);
lean_ctor_set(v___x_57_, 1, v___x_56_);
v___x_58_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg(v_t2_52_, v___x_54_, v___x_57_, v___x_53_);
v_snd_59_ = lean_ctor_get(v___x_58_, 1);
lean_inc(v_snd_59_);
lean_dec_ref(v___x_58_);
v___x_60_ = lean_unbox_float(v_snd_59_);
lean_dec(v_snd_59_);
return v___x_60_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_erfTaylorSum___boxed(lean_object* v_t_61_){
_start:
{
double v_t_boxed_62_; double v_res_63_; lean_object* v_r_64_; 
v_t_boxed_62_ = lean_unbox_float(v_t_61_);
lean_dec_ref(v_t_61_);
v_res_63_ = lp_TensorEngine_TensorEngine_Ops_erfTaylorSum(v_t_boxed_62_);
v_r_64_ = lean_box_float(v_res_63_);
return v_r_64_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0(double v_t2_65_, lean_object* v_range_66_, lean_object* v_b_67_, lean_object* v_i_68_, lean_object* v_hs_69_, lean_object* v_hl_70_){
_start:
{
lean_object* v___x_71_; 
v___x_71_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg(v_t2_65_, v_range_66_, v_b_67_, v_i_68_);
return v___x_71_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___boxed(lean_object* v_t2_72_, lean_object* v_range_73_, lean_object* v_b_74_, lean_object* v_i_75_, lean_object* v_hs_76_, lean_object* v_hl_77_){
_start:
{
double v_t2_boxed_78_; lean_object* v_res_79_; 
v_t2_boxed_78_ = lean_unbox_float(v_t2_72_);
lean_dec_ref(v_t2_72_);
v_res_79_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0(v_t2_boxed_78_, v_range_73_, v_b_74_, v_i_75_, v_hs_76_, v_hl_77_);
lean_dec_ref(v_range_73_);
return v_res_79_;
}
}
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg(double v_t_80_, lean_object* v_range_81_, double v_b_82_, lean_object* v_i_83_){
_start:
{
lean_object* v_stop_84_; lean_object* v_step_85_; uint8_t v___x_86_; 
v_stop_84_ = lean_ctor_get(v_range_81_, 1);
v_step_85_ = lean_ctor_get(v_range_81_, 2);
v___x_86_ = lean_nat_dec_lt(v_i_83_, v_stop_84_);
if (v___x_86_ == 0)
{
lean_dec(v_i_83_);
return v_b_82_;
}
else
{
lean_object* v___x_87_; lean_object* v___x_88_; double v___x_89_; double v___x_90_; double v___x_91_; double v___x_92_; double v___x_93_; lean_object* v___x_94_; 
v___x_87_ = lean_unsigned_to_nat(300u);
v___x_88_ = lean_nat_sub(v___x_87_, v_i_83_);
v___x_89_ = lean_float_of_nat(v___x_88_);
v___x_90_ = lean_float_once(&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0, &lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0_once, _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0);
v___x_91_ = lean_float_div(v___x_89_, v___x_90_);
v___x_92_ = lean_float_div(v___x_91_, v_b_82_);
v___x_93_ = lean_float_add(v_t_80_, v___x_92_);
v___x_94_ = lean_nat_add(v_i_83_, v_step_85_);
lean_dec(v_i_83_);
v_b_82_ = v___x_93_;
v_i_83_ = v___x_94_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg___boxed(lean_object* v_t_96_, lean_object* v_range_97_, lean_object* v_b_98_, lean_object* v_i_99_){
_start:
{
double v_t_boxed_100_; double v_b_boxed_101_; double v_res_102_; lean_object* v_r_103_; 
v_t_boxed_100_ = lean_unbox_float(v_t_96_);
lean_dec_ref(v_t_96_);
v_b_boxed_101_ = lean_unbox_float(v_b_98_);
lean_dec_ref(v_b_98_);
v_res_102_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg(v_t_boxed_100_, v_range_97_, v_b_boxed_101_, v_i_99_);
lean_dec_ref(v_range_97_);
v_r_103_ = lean_box_float(v_res_102_);
return v_r_103_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_erfcContFrac(double v_t_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; double v___x_111_; 
v___x_109_ = lean_unsigned_to_nat(0u);
v___x_110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_erfcContFrac___closed__0));
v___x_111_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg(v_t_108_, v___x_110_, v_t_108_, v___x_109_);
return v___x_111_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_erfcContFrac___boxed(lean_object* v_t_112_){
_start:
{
double v_t_boxed_113_; double v_res_114_; lean_object* v_r_115_; 
v_t_boxed_113_ = lean_unbox_float(v_t_112_);
lean_dec_ref(v_t_112_);
v_res_114_ = lp_TensorEngine_TensorEngine_Ops_erfcContFrac(v_t_boxed_113_);
v_r_115_ = lean_box_float(v_res_114_);
return v_r_115_;
}
}
LEAN_EXPORT double lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0(double v_t_116_, lean_object* v_range_117_, double v_b_118_, lean_object* v_i_119_, lean_object* v_hs_120_, lean_object* v_hl_121_){
_start:
{
double v___x_122_; 
v___x_122_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___redArg(v_t_116_, v_range_117_, v_b_118_, v_i_119_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0___boxed(lean_object* v_t_123_, lean_object* v_range_124_, lean_object* v_b_125_, lean_object* v_i_126_, lean_object* v_hs_127_, lean_object* v_hl_128_){
_start:
{
double v_t_boxed_129_; double v_b_boxed_130_; double v_res_131_; lean_object* v_r_132_; 
v_t_boxed_129_ = lean_unbox_float(v_t_123_);
lean_dec_ref(v_t_123_);
v_b_boxed_130_ = lean_unbox_float(v_b_125_);
lean_dec_ref(v_b_125_);
v_res_131_ = lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfcContFrac_spec__0(v_t_boxed_129_, v_range_124_, v_b_boxed_130_, v_i_126_, v_hs_127_, v_hl_128_);
lean_dec_ref(v_range_124_);
v_r_132_ = lean_box_float(v_res_131_);
return v_r_132_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0(void){
_start:
{
lean_object* v___x_133_; double v___x_134_; 
v___x_133_ = lean_unsigned_to_nat(0u);
v___x_134_ = lean_float_of_nat(v___x_133_);
return v___x_134_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1(void){
_start:
{
lean_object* v___x_135_; double v___x_136_; 
v___x_135_ = lean_unsigned_to_nat(6u);
v___x_136_ = lean_float_of_nat(v___x_135_);
return v___x_136_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2(void){
_start:
{
double v___x_137_; double v___x_138_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Ops_floatPi;
v___x_138_ = sqrt(v___x_137_);
return v___x_138_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3(void){
_start:
{
double v___x_139_; double v___x_140_; double v___x_141_; 
v___x_139_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2, &lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2);
v___x_140_ = lean_float_once(&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0, &lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0_once, _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__0);
v___x_141_ = lean_float_div(v___x_140_, v___x_139_);
return v___x_141_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_floatErf(double v_x_142_){
_start:
{
double v___y_144_; uint8_t v___x_148_; 
v___x_148_ = lean_float_isnan(v_x_142_);
if (v___x_148_ == 0)
{
double v_t_149_; double v___x_150_; uint8_t v___x_151_; 
v_t_149_ = fabs(v_x_142_);
v___x_150_ = lean_float_once(&lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1, &lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1_once, _init_lp_TensorEngine___private_Init_Data_Range_Basic_0__Std_Legacy_Range_forIn_x27_loop___at___00TensorEngine_Ops_erfTaylorSum_spec__0___redArg___closed__1);
v___x_151_ = lean_float_decLt(v_t_149_, v___x_150_);
if (v___x_151_ == 0)
{
double v___x_152_; uint8_t v___x_153_; 
v___x_152_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1, &lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__1);
v___x_153_ = lean_float_decLt(v_t_149_, v___x_152_);
if (v___x_153_ == 0)
{
v___y_144_ = v___x_150_;
goto v___jp_143_;
}
else
{
double v___x_154_; double v___x_155_; double v___x_156_; double v___x_157_; double v___x_158_; double v___x_159_; double v___x_160_; double v___x_161_; 
v___x_154_ = lean_float_mul(v_t_149_, v_t_149_);
v___x_155_ = lean_float_negate(v___x_154_);
v___x_156_ = exp(v___x_155_);
v___x_157_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2, &lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__2);
v___x_158_ = lean_float_div(v___x_156_, v___x_157_);
v___x_159_ = lp_TensorEngine_TensorEngine_Ops_erfcContFrac(v_t_149_);
v___x_160_ = lean_float_div(v___x_158_, v___x_159_);
v___x_161_ = lean_float_sub(v___x_150_, v___x_160_);
v___y_144_ = v___x_161_;
goto v___jp_143_;
}
}
else
{
double v___x_162_; double v___x_163_; double v___x_164_; 
v___x_162_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3, &lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3_once, _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__3);
v___x_163_ = lp_TensorEngine_TensorEngine_Ops_erfTaylorSum(v_t_149_);
v___x_164_ = lean_float_mul(v___x_162_, v___x_163_);
v___y_144_ = v___x_164_;
goto v___jp_143_;
}
}
else
{
return v_x_142_;
}
v___jp_143_:
{
double v___x_145_; uint8_t v___x_146_; 
v___x_145_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0, &lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_floatErf___closed__0);
v___x_146_ = lean_float_decLt(v_x_142_, v___x_145_);
if (v___x_146_ == 0)
{
return v___y_144_;
}
else
{
double v___x_147_; 
v___x_147_ = lean_float_negate(v___y_144_);
return v___x_147_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_floatErf___boxed(lean_object* v_x_165_){
_start:
{
double v_x_boxed_166_; double v_res_167_; lean_object* v_r_168_; 
v_x_boxed_166_ = lean_unbox_float(v_x_165_);
lean_dec_ref(v_x_165_);
v_res_167_ = lp_TensorEngine_TensorEngine_Ops_floatErf(v_x_boxed_166_);
v_r_168_ = lean_box_float(v_res_167_);
return v_r_168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1(void){
_start:
{
double v___x_170_; lean_object* v___x_171_; 
v___x_170_ = lp_TensorEngine_TensorEngine_Ops_floatPi;
v___x_171_ = lean_box_float(v___x_170_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__0));
v___x_173_ = lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1;
v___x_174_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_174_, 0, v___x_173_);
lean_ctor_set(v___x_174_, 1, v___x_172_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat(void){
_start:
{
lean_object* v___x_175_; 
v___x_175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1, &lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1_once, _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1);
return v___x_175_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu___redArg(lean_object* v_inst_176_, lean_object* v_inst_177_, lean_object* v_inst_178_, lean_object* v_inst_179_, lean_object* v_inst_180_, lean_object* v_inst_181_, lean_object* v_x_182_){
_start:
{
lean_object* v_ofNat_183_; lean_object* v_sqrt_184_; lean_object* v_erf_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; 
v_ofNat_183_ = lean_ctor_get(v_inst_180_, 0);
lean_inc(v_ofNat_183_);
v_sqrt_184_ = lean_ctor_get(v_inst_180_, 1);
lean_inc(v_sqrt_184_);
lean_dec_ref(v_inst_180_);
v_erf_185_ = lean_ctor_get(v_inst_181_, 1);
lean_inc(v_erf_185_);
lean_dec_ref(v_inst_181_);
v___x_186_ = lean_unsigned_to_nat(2u);
v___x_187_ = lean_apply_1(v_ofNat_183_, v___x_186_);
lean_inc(v_inst_176_);
v___x_188_ = lean_apply_2(v_inst_179_, v_inst_176_, v___x_187_);
lean_inc_n(v_inst_178_, 2);
lean_inc(v___x_188_);
lean_inc(v_x_182_);
v___x_189_ = lean_apply_2(v_inst_178_, v_x_182_, v___x_188_);
v___x_190_ = lean_apply_1(v_sqrt_184_, v___x_188_);
v___x_191_ = lean_apply_2(v_inst_178_, v_x_182_, v___x_190_);
v___x_192_ = lean_apply_1(v_erf_185_, v___x_191_);
v___x_193_ = lean_apply_2(v_inst_177_, v_inst_176_, v___x_192_);
v___x_194_ = lean_apply_2(v_inst_178_, v___x_189_, v___x_193_);
return v___x_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_gelu(lean_object* v_00_u03b1_195_, lean_object* v_inst_196_, lean_object* v_inst_197_, lean_object* v_inst_198_, lean_object* v_inst_199_, lean_object* v_inst_200_, lean_object* v_inst_201_, lean_object* v_x_202_){
_start:
{
lean_object* v___x_203_; 
v___x_203_ = lp_TensorEngine_TensorEngine_Ops_gelu___redArg(v_inst_196_, v_inst_197_, v_inst_198_, v_inst_199_, v_inst_200_, v_inst_201_, v_x_202_);
return v___x_203_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp___redArg(lean_object* v_inst_204_, lean_object* v_inst_205_, lean_object* v_inst_206_, lean_object* v_inst_207_, lean_object* v_inst_208_, lean_object* v_inst_209_, lean_object* v_inst_210_, lean_object* v_dy_211_, lean_object* v_x_212_){
_start:
{
lean_object* v_ofNat_213_; lean_object* v_sqrt_214_; lean_object* v_exp_215_; lean_object* v_pi_216_; lean_object* v_erf_217_; lean_object* v___x_218_; lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; 
v_ofNat_213_ = lean_ctor_get(v_inst_209_, 0);
lean_inc(v_ofNat_213_);
v_sqrt_214_ = lean_ctor_get(v_inst_209_, 1);
lean_inc_n(v_sqrt_214_, 2);
v_exp_215_ = lean_ctor_get(v_inst_209_, 2);
lean_inc(v_exp_215_);
lean_dec_ref(v_inst_209_);
v_pi_216_ = lean_ctor_get(v_inst_210_, 0);
lean_inc(v_pi_216_);
v_erf_217_ = lean_ctor_get(v_inst_210_, 1);
lean_inc(v_erf_217_);
lean_dec_ref(v_inst_210_);
v___x_218_ = lean_unsigned_to_nat(2u);
v___x_219_ = lean_apply_1(v_ofNat_213_, v___x_218_);
lean_inc(v_inst_207_);
lean_inc(v___x_219_);
lean_inc(v_inst_204_);
v___x_220_ = lean_apply_2(v_inst_207_, v_inst_204_, v___x_219_);
lean_inc_n(v___x_220_, 3);
v___x_221_ = lean_apply_1(v_sqrt_214_, v___x_220_);
lean_inc_n(v_inst_206_, 8);
lean_inc(v___x_221_);
lean_inc_n(v_x_212_, 3);
v___x_222_ = lean_apply_2(v_inst_206_, v_x_212_, v___x_221_);
v___x_223_ = lean_apply_1(v_erf_217_, v___x_222_);
lean_inc(v_inst_205_);
v___x_224_ = lean_apply_2(v_inst_205_, v_inst_204_, v___x_223_);
v___x_225_ = lean_apply_2(v_inst_206_, v___x_220_, v___x_224_);
v___x_226_ = lean_apply_1(v_sqrt_214_, v_pi_216_);
v___x_227_ = lean_apply_2(v_inst_207_, v___x_219_, v___x_226_);
v___x_228_ = lean_apply_2(v_inst_206_, v___x_227_, v___x_221_);
v___x_229_ = lean_apply_2(v_inst_206_, v___x_228_, v___x_220_);
v___x_230_ = lean_apply_2(v_inst_206_, v_x_212_, v_x_212_);
v___x_231_ = lean_apply_1(v_inst_208_, v___x_220_);
v___x_232_ = lean_apply_2(v_inst_206_, v___x_230_, v___x_231_);
v___x_233_ = lean_apply_1(v_exp_215_, v___x_232_);
v___x_234_ = lean_apply_2(v_inst_206_, v___x_229_, v___x_233_);
v___x_235_ = lean_apply_2(v_inst_206_, v_x_212_, v___x_234_);
v___x_236_ = lean_apply_2(v_inst_205_, v___x_225_, v___x_235_);
v___x_237_ = lean_apply_2(v_inst_206_, v_dy_211_, v___x_236_);
return v___x_237_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_geluVjp(lean_object* v_00_u03b1_238_, lean_object* v_inst_239_, lean_object* v_inst_240_, lean_object* v_inst_241_, lean_object* v_inst_242_, lean_object* v_inst_243_, lean_object* v_inst_244_, lean_object* v_inst_245_, lean_object* v_dy_246_, lean_object* v_x_247_){
_start:
{
lean_object* v___x_248_; 
v___x_248_ = lp_TensorEngine_TensorEngine_Ops_geluVjp___redArg(v_inst_239_, v_inst_240_, v_inst_241_, v_inst_242_, v_inst_243_, v_inst_244_, v_inst_245_, v_dy_246_, v_x_247_);
return v___x_248_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Ops_Gelu(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Ops_floatPi = _init_lp_TensorEngine_TensorEngine_Ops_floatPi();
lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1 = _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat___closed__1___boxed__const__1);
lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat = _init_lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Ops_instScalarErfFloat);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
