// Lean compiler output
// Module: PrimCheck.Sinkhorn
// Imports: public import Init public meta import Init public import PrimCheck.Parse public import TensorEngine.Ops.Sinkhorn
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
double lean_float_div(double, double);
uint8_t lean_float_decLe(double, double);
double lean_float_sub(double, double);
double exp(double);
lean_object* lean_nat_sub(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_nat(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_matrix(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_flatten(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_PrimCheck_float(lean_object*);
lean_object* lp_TensorEngine_PrimCheck_mainWith(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3___boxed(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0;
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1(lean_object*, double, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5(lean_object*, double, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0(lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object*, lean_object*, double, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_run___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "sinkhorn"};
static const lean_object* lp_TensorEngine_run___closed__0 = (const lean_object*)&lp_TensorEngine_run___closed__0_value;
static const lean_string_object lp_TensorEngine_run___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_run___closed__1 = (const lean_object*)&lp_TensorEngine_run___closed__1_value;
static const lean_string_object lp_TensorEngine_run___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "unknown op '"};
static const lean_object* lp_TensorEngine_run___closed__2 = (const lean_object*)&lp_TensorEngine_run___closed__2_value;
static const lean_string_object lp_TensorEngine_run___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_run___closed__3 = (const lean_object*)&lp_TensorEngine_run___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_TensorEngine_main___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_TensorEngine_run___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_TensorEngine_main___closed__0 = (const lean_object*)&lp_TensorEngine_main___closed__0_value;
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0(lean_object* v_x_1_, double v___x_2_, lean_object* v_k_3_){
_start:
{
lean_object* v___x_4_; double v___x_5_; double v___x_6_; double v___x_7_; 
v___x_4_ = lean_apply_1(v_x_1_, v_k_3_);
v___x_5_ = lean_unbox_float(v___x_4_);
lean_dec_ref(v___x_4_);
v___x_6_ = lean_float_sub(v___x_5_, v___x_2_);
v___x_7_ = exp(v___x_6_);
return v___x_7_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0___boxed(lean_object* v_x_8_, lean_object* v___x_9_, lean_object* v_k_10_){
_start:
{
double v___x_1972__boxed_11_; double v_res_12_; lean_object* v_r_13_; 
v___x_1972__boxed_11_ = lean_unbox_float(v___x_9_);
lean_dec_ref(v___x_9_);
v_res_12_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0(v_x_8_, v___x_1972__boxed_11_, v_k_10_);
v_r_13_ = lean_box_float(v_res_12_);
return v_r_13_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3(lean_object* v_f_14_, double v_x_15_, lean_object* v_x_16_){
_start:
{
if (lean_obj_tag(v_x_16_) == 0)
{
lean_dec_ref(v_f_14_);
return v_x_15_;
}
else
{
lean_object* v_head_17_; lean_object* v_tail_18_; lean_object* v___x_19_; double v___x_20_; double v___x_21_; 
v_head_17_ = lean_ctor_get(v_x_16_, 0);
lean_inc(v_head_17_);
v_tail_18_ = lean_ctor_get(v_x_16_, 1);
lean_inc(v_tail_18_);
lean_dec_ref_known(v_x_16_, 2);
lean_inc_ref(v_f_14_);
v___x_19_ = lean_apply_1(v_f_14_, v_head_17_);
v___x_20_ = lean_unbox_float(v___x_19_);
lean_dec_ref(v___x_19_);
v___x_21_ = lean_float_add(v_x_15_, v___x_20_);
v_x_15_ = v___x_21_;
v_x_16_ = v_tail_18_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3___boxed(lean_object* v_f_23_, lean_object* v_x_24_, lean_object* v_x_25_){
_start:
{
double v_x_1983__boxed_26_; double v_res_27_; lean_object* v_r_28_; 
v_x_1983__boxed_26_ = lean_unbox_float(v_x_24_);
lean_dec_ref(v_x_24_);
v_res_27_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3(v_f_23_, v_x_1983__boxed_26_, v_x_25_);
v_r_28_ = lean_box_float(v_res_27_);
return v_r_28_;
}
}
static double _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0(void){
_start:
{
lean_object* v___x_29_; double v___x_30_; 
v___x_29_ = lean_unsigned_to_nat(0u);
v___x_30_ = lean_float_of_nat(v___x_29_);
return v___x_30_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(lean_object* v_n_31_, lean_object* v_f_32_){
_start:
{
double v___x_33_; lean_object* v___x_34_; double v___x_35_; 
v___x_33_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0);
v___x_34_ = l_List_finRange(v_n_31_);
v___x_35_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1_spec__3(v_f_32_, v___x_33_, v___x_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___boxed(lean_object* v_n_36_, lean_object* v_f_37_){
_start:
{
double v_res_38_; lean_object* v_r_39_; 
v_res_38_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(v_n_36_, v_f_37_);
v_r_39_ = lean_box_float(v_res_38_);
return v_r_39_;
}
}
LEAN_EXPORT double lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1(lean_object* v_x_40_, double v_x_41_, lean_object* v_x_42_){
_start:
{
if (lean_obj_tag(v_x_42_) == 0)
{
lean_dec_ref(v_x_40_);
return v_x_41_;
}
else
{
lean_object* v_head_43_; lean_object* v_tail_44_; lean_object* v___x_45_; double v___x_46_; uint8_t v___x_47_; 
v_head_43_ = lean_ctor_get(v_x_42_, 0);
lean_inc(v_head_43_);
v_tail_44_ = lean_ctor_get(v_x_42_, 1);
lean_inc(v_tail_44_);
lean_dec_ref_known(v_x_42_, 2);
lean_inc_ref(v_x_40_);
v___x_45_ = lean_apply_1(v_x_40_, v_head_43_);
v___x_46_ = lean_unbox_float(v___x_45_);
v___x_47_ = lean_float_decLe(v_x_41_, v___x_46_);
if (v___x_47_ == 0)
{
lean_dec_ref(v___x_45_);
v_x_42_ = v_tail_44_;
goto _start;
}
else
{
double v___x_49_; 
v___x_49_ = lean_unbox_float(v___x_45_);
lean_dec_ref(v___x_45_);
v_x_41_ = v___x_49_;
v_x_42_ = v_tail_44_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1___boxed(lean_object* v_x_51_, lean_object* v_x_52_, lean_object* v_x_53_){
_start:
{
double v_x_2013__boxed_54_; double v_res_55_; lean_object* v_r_56_; 
v_x_2013__boxed_54_ = lean_unbox_float(v_x_52_);
lean_dec_ref(v_x_52_);
v_res_55_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1(v_x_51_, v_x_2013__boxed_54_, v_x_53_);
v_r_56_ = lean_box_float(v_res_55_);
return v_r_56_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0(lean_object* v_n_57_, lean_object* v_x_58_){
_start:
{
lean_object* v___x_59_; 
v___x_59_ = l_List_finRange(v_n_57_);
if (lean_obj_tag(v___x_59_) == 0)
{
double v___x_60_; 
lean_dec_ref(v_x_58_);
v___x_60_ = lean_float_once(&lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0, &lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0_once, _init_lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1___closed__0);
return v___x_60_;
}
else
{
lean_object* v_head_61_; lean_object* v_tail_62_; lean_object* v___x_63_; double v___x_64_; double v___x_65_; 
v_head_61_ = lean_ctor_get(v___x_59_, 0);
lean_inc(v_head_61_);
v_tail_62_ = lean_ctor_get(v___x_59_, 1);
lean_inc(v_tail_62_);
lean_dec_ref_known(v___x_59_, 2);
lean_inc_ref(v_x_58_);
v___x_63_ = lean_apply_1(v_x_58_, v_head_61_);
v___x_64_ = lean_unbox_float(v___x_63_);
lean_dec_ref(v___x_63_);
v___x_65_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0_spec__1(v_x_58_, v___x_64_, v_tail_62_);
return v___x_65_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0___boxed(lean_object* v_n_66_, lean_object* v_x_67_){
_start:
{
double v_res_68_; lean_object* v_r_69_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0(v_n_66_, v_x_67_);
v_r_69_ = lean_box_float(v_res_68_);
return v_r_69_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0(lean_object* v_n_70_, lean_object* v_x_71_, lean_object* v_j_72_){
_start:
{
lean_object* v___x_73_; double v___x_74_; lean_object* v___x_75_; lean_object* v___f_76_; double v___x_77_; double v___x_78_; double v___x_79_; double v___x_80_; double v___x_81_; 
lean_inc_ref_n(v_x_71_, 2);
v___x_73_ = lean_apply_1(v_x_71_, v_j_72_);
lean_inc(v_n_70_);
v___x_74_ = lp_TensorEngine_TensorEngine_Ops_maxFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__0(v_n_70_, v_x_71_);
v___x_75_ = lean_box_float(v___x_74_);
v___f_76_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___lam__0___boxed), 3, 2);
lean_closure_set(v___f_76_, 0, v_x_71_);
lean_closure_set(v___f_76_, 1, v___x_75_);
v___x_77_ = lean_unbox_float(v___x_73_);
lean_dec_ref(v___x_73_);
v___x_78_ = lean_float_sub(v___x_77_, v___x_74_);
v___x_79_ = exp(v___x_78_);
v___x_80_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(v_n_70_, v___f_76_);
v___x_81_ = lean_float_div(v___x_79_, v___x_80_);
return v___x_81_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0___boxed(lean_object* v_n_82_, lean_object* v_x_83_, lean_object* v_j_84_){
_start:
{
double v_res_85_; lean_object* v_r_86_; 
v_res_85_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0(v_n_82_, v_x_83_, v_j_84_);
v_r_86_ = lean_box_float(v_res_85_);
return v_r_86_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__0(lean_object* v_fst_87_, lean_object* v_fst_88_, lean_object* v_q_89_, lean_object* v___y_90_){
_start:
{
lean_object* v___x_91_; double v___x_92_; 
v___x_91_ = lean_apply_1(v_fst_87_, v_q_89_);
v___x_92_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0(v_fst_88_, v___x_91_, v___y_90_);
return v___x_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__0___boxed(lean_object* v_fst_93_, lean_object* v_fst_94_, lean_object* v_q_95_, lean_object* v___y_96_){
_start:
{
double v_res_97_; lean_object* v_r_98_; 
v_res_97_ = lp_TensorEngine_run___lam__0(v_fst_93_, v_fst_94_, v_q_95_, v___y_96_);
v_r_98_ = lean_box_float(v_res_97_);
return v_r_98_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0(lean_object* v_x_99_, lean_object* v_j_100_, lean_object* v_k_101_){
_start:
{
lean_object* v___x_102_; double v___x_103_; 
v___x_102_ = lean_apply_2(v_x_99_, v_k_101_, v_j_100_);
v___x_103_ = lean_unbox_float(v___x_102_);
lean_dec_ref(v___x_102_);
return v___x_103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0___boxed(lean_object* v_x_104_, lean_object* v_j_105_, lean_object* v_k_106_){
_start:
{
double v_res_107_; lean_object* v_r_108_; 
v_res_107_ = lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0(v_x_104_, v_j_105_, v_k_106_);
v_r_108_ = lean_box_float(v_res_107_);
return v_r_108_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4(lean_object* v_n_109_, double v_eps_110_, lean_object* v_x_111_, lean_object* v_i_112_, lean_object* v_j_113_){
_start:
{
lean_object* v___f_114_; lean_object* v___x_115_; double v___x_116_; double v___x_117_; double v___x_118_; double v___x_119_; 
lean_inc(v_j_113_);
lean_inc_ref(v_x_111_);
v___f_114_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___lam__0___boxed), 3, 2);
lean_closure_set(v___f_114_, 0, v_x_111_);
lean_closure_set(v___f_114_, 1, v_j_113_);
v___x_115_ = lean_apply_2(v_x_111_, v_i_112_, v_j_113_);
v___x_116_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(v_n_109_, v___f_114_);
v___x_117_ = lean_float_add(v___x_116_, v_eps_110_);
v___x_118_ = lean_unbox_float(v___x_115_);
lean_dec_ref(v___x_115_);
v___x_119_ = lean_float_div(v___x_118_, v___x_117_);
return v___x_119_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4___boxed(lean_object* v_n_120_, lean_object* v_eps_121_, lean_object* v_x_122_, lean_object* v_i_123_, lean_object* v_j_124_){
_start:
{
double v_eps_boxed_125_; double v_res_126_; lean_object* v_r_127_; 
v_eps_boxed_125_ = lean_unbox_float(v_eps_121_);
lean_dec_ref(v_eps_121_);
v_res_126_ = lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4(v_n_120_, v_eps_boxed_125_, v_x_122_, v_i_123_, v_j_124_);
v_r_127_ = lean_box_float(v_res_126_);
return v_r_127_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1(lean_object* v_n_128_, double v_eps_129_, lean_object* v___f_130_, lean_object* v___y_131_, lean_object* v___y_132_){
_start:
{
double v___x_133_; 
v___x_133_ = lp_TensorEngine_TensorEngine_Ops_sinkhornCols___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__4(v_n_128_, v_eps_129_, v___f_130_, v___y_131_, v___y_132_);
return v___x_133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1___boxed(lean_object* v_n_134_, lean_object* v_eps_135_, lean_object* v___f_136_, lean_object* v___y_137_, lean_object* v___y_138_){
_start:
{
double v_eps_boxed_139_; double v_res_140_; lean_object* v_r_141_; 
v_eps_boxed_139_ = lean_unbox_float(v_eps_135_);
lean_dec_ref(v_eps_135_);
v_res_140_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1(v_n_134_, v_eps_boxed_139_, v___f_136_, v___y_137_, v___y_138_);
v_r_141_ = lean_box_float(v_res_140_);
return v_r_141_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8(lean_object* v_n_142_, double v_eps_143_, lean_object* v_x_144_, lean_object* v_i_145_, lean_object* v_j_146_){
_start:
{
lean_object* v___x_147_; lean_object* v___x_148_; double v___x_149_; double v___x_150_; double v___x_151_; double v___x_152_; 
lean_inc_ref(v_x_144_);
lean_inc(v_i_145_);
v___x_147_ = lean_apply_2(v_x_144_, v_i_145_, v_j_146_);
v___x_148_ = lean_apply_1(v_x_144_, v_i_145_);
v___x_149_ = lp_TensorEngine_TensorEngine_Ops_sumFin___at___00TensorEngine_Ops_softmaxRow___at___00run_spec__0_spec__1(v_n_142_, v___x_148_);
v___x_150_ = lean_float_add(v___x_149_, v_eps_143_);
v___x_151_ = lean_unbox_float(v___x_147_);
lean_dec_ref(v___x_147_);
v___x_152_ = lean_float_div(v___x_151_, v___x_150_);
return v___x_152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8___boxed(lean_object* v_n_153_, lean_object* v_eps_154_, lean_object* v_x_155_, lean_object* v_i_156_, lean_object* v_j_157_){
_start:
{
double v_eps_boxed_158_; double v_res_159_; lean_object* v_r_160_; 
v_eps_boxed_158_ = lean_unbox_float(v_eps_154_);
lean_dec_ref(v_eps_154_);
v_res_159_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8(v_n_153_, v_eps_boxed_158_, v_x_155_, v_i_156_, v_j_157_);
v_r_160_ = lean_box_float(v_res_159_);
return v_r_160_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0(lean_object* v_n_161_, double v_eps_162_, lean_object* v_x_163_, lean_object* v___y_164_, lean_object* v___y_165_){
_start:
{
double v___x_166_; 
v___x_166_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRows___at___00TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5_spec__8(v_n_161_, v_eps_162_, v_x_163_, v___y_164_, v___y_165_);
return v___x_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0___boxed(lean_object* v_n_167_, lean_object* v_eps_168_, lean_object* v_x_169_, lean_object* v___y_170_, lean_object* v___y_171_){
_start:
{
double v_eps_boxed_172_; double v_res_173_; lean_object* v_r_174_; 
v_eps_boxed_172_ = lean_unbox_float(v_eps_168_);
lean_dec_ref(v_eps_168_);
v_res_173_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0(v_n_167_, v_eps_boxed_172_, v_x_169_, v___y_170_, v___y_171_);
v_r_174_ = lean_box_float(v_res_173_);
return v_r_174_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5(lean_object* v_n_175_, double v_eps_176_, lean_object* v_x_177_, lean_object* v_x_178_, lean_object* v_a_179_, lean_object* v_a_180_){
_start:
{
lean_object* v_zero_181_; uint8_t v_isZero_182_; 
v_zero_181_ = lean_unsigned_to_nat(0u);
v_isZero_182_ = lean_nat_dec_eq(v_x_177_, v_zero_181_);
if (v_isZero_182_ == 1)
{
lean_object* v___x_183_; double v___x_184_; 
lean_dec(v_x_177_);
lean_dec(v_n_175_);
v___x_183_ = lean_apply_2(v_x_178_, v_a_179_, v_a_180_);
v___x_184_ = lean_unbox_float(v___x_183_);
lean_dec_ref(v___x_183_);
return v___x_184_;
}
else
{
lean_object* v___x_185_; lean_object* v___f_186_; lean_object* v___x_187_; lean_object* v___f_188_; lean_object* v_one_189_; lean_object* v_n_190_; 
v___x_185_ = lean_box_float(v_eps_176_);
lean_inc_n(v_n_175_, 2);
v___f_186_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___lam__0___boxed), 5, 3);
lean_closure_set(v___f_186_, 0, v_n_175_);
lean_closure_set(v___f_186_, 1, v___x_185_);
lean_closure_set(v___f_186_, 2, v_x_178_);
v___x_187_ = lean_box_float(v_eps_176_);
v___f_188_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1___boxed), 5, 3);
lean_closure_set(v___f_188_, 0, v_n_175_);
lean_closure_set(v___f_188_, 1, v___x_187_);
lean_closure_set(v___f_188_, 2, v___f_186_);
v_one_189_ = lean_unsigned_to_nat(1u);
v_n_190_ = lean_nat_sub(v_x_177_, v_one_189_);
lean_dec(v_x_177_);
v_x_177_ = v_n_190_;
v_x_178_ = v___f_188_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5___boxed(lean_object* v_n_192_, lean_object* v_eps_193_, lean_object* v_x_194_, lean_object* v_x_195_, lean_object* v_a_196_, lean_object* v_a_197_){
_start:
{
double v_eps_boxed_198_; double v_res_199_; lean_object* v_r_200_; 
v_eps_boxed_198_ = lean_unbox_float(v_eps_193_);
lean_dec_ref(v_eps_193_);
v_res_199_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5(v_n_192_, v_eps_boxed_198_, v_x_194_, v_x_195_, v_a_196_, v_a_197_);
v_r_200_ = lean_box_float(v_res_199_);
return v_r_200_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3(lean_object* v_n_201_, double v_eps_202_, lean_object* v_x_203_, lean_object* v_i_204_, lean_object* v_j_205_){
_start:
{
lean_object* v___x_206_; double v___x_207_; double v___x_208_; 
v___x_206_ = lean_apply_1(v_x_203_, v_i_204_);
v___x_207_ = lp_TensorEngine_TensorEngine_Ops_softmaxRow___at___00run_spec__0(v_n_201_, v___x_206_, v_j_205_);
v___x_208_ = lean_float_add(v___x_207_, v_eps_202_);
return v___x_208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3___boxed(lean_object* v_n_209_, lean_object* v_eps_210_, lean_object* v_x_211_, lean_object* v_i_212_, lean_object* v_j_213_){
_start:
{
double v_eps_boxed_214_; double v_res_215_; lean_object* v_r_216_; 
v_eps_boxed_214_ = lean_unbox_float(v_eps_210_);
lean_dec_ref(v_eps_210_);
v_res_215_ = lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3(v_n_209_, v_eps_boxed_214_, v_x_211_, v_i_212_, v_j_213_);
v_r_216_ = lean_box_float(v_res_215_);
return v_r_216_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0(lean_object* v_n_217_, double v_eps_218_, lean_object* v_logits_219_, lean_object* v___y_220_, lean_object* v___y_221_){
_start:
{
double v___x_222_; 
v___x_222_ = lp_TensorEngine_TensorEngine_Ops_sinkhornSoftmax___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__3(v_n_217_, v_eps_218_, v_logits_219_, v___y_220_, v___y_221_);
return v___x_222_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0___boxed(lean_object* v_n_223_, lean_object* v_eps_224_, lean_object* v_logits_225_, lean_object* v___y_226_, lean_object* v___y_227_){
_start:
{
double v_eps_boxed_228_; double v_res_229_; lean_object* v_r_230_; 
v_eps_boxed_228_ = lean_unbox_float(v_eps_224_);
lean_dec_ref(v_eps_224_);
v_res_229_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0(v_n_223_, v_eps_boxed_228_, v_logits_225_, v___y_226_, v___y_227_);
v_r_230_ = lean_box_float(v_res_229_);
return v_r_230_;
}
}
LEAN_EXPORT double lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1(lean_object* v_n_231_, lean_object* v_iters_232_, double v_eps_233_, lean_object* v_logits_234_, lean_object* v_a_235_, lean_object* v_a_236_){
_start:
{
lean_object* v___x_237_; lean_object* v___f_238_; lean_object* v___x_239_; lean_object* v___f_240_; lean_object* v___x_241_; lean_object* v___x_242_; double v___x_243_; 
v___x_237_ = lean_box_float(v_eps_233_);
lean_inc_n(v_n_231_, 2);
v___f_238_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__0___boxed), 5, 3);
lean_closure_set(v___f_238_, 0, v_n_231_);
lean_closure_set(v___f_238_, 1, v___x_237_);
lean_closure_set(v___f_238_, 2, v_logits_234_);
v___x_239_ = lean_box_float(v_eps_233_);
v___f_240_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___lam__1___boxed), 5, 3);
lean_closure_set(v___f_240_, 0, v_n_231_);
lean_closure_set(v___f_240_, 1, v___x_239_);
lean_closure_set(v___f_240_, 2, v___f_238_);
v___x_241_ = lean_unsigned_to_nat(1u);
v___x_242_ = lean_nat_sub(v_iters_232_, v___x_241_);
v___x_243_ = lp_TensorEngine_TensorEngine_Ops_sinkhornRounds___at___00TensorEngine_Ops_sinkhorn___at___00run_spec__1_spec__5(v_n_231_, v_eps_233_, v___x_242_, v___f_240_, v_a_235_, v_a_236_);
return v___x_243_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1___boxed(lean_object* v_n_244_, lean_object* v_iters_245_, lean_object* v_eps_246_, lean_object* v_logits_247_, lean_object* v_a_248_, lean_object* v_a_249_){
_start:
{
double v_eps_boxed_250_; double v_res_251_; lean_object* v_r_252_; 
v_eps_boxed_250_ = lean_unbox_float(v_eps_246_);
lean_dec_ref(v_eps_246_);
v_res_251_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1(v_n_244_, v_iters_245_, v_eps_boxed_250_, v_logits_247_, v_a_248_, v_a_249_);
lean_dec(v_iters_245_);
v_r_252_ = lean_box_float(v_res_251_);
return v_r_252_;
}
}
LEAN_EXPORT double lp_TensorEngine_run___lam__1(lean_object* v_fst_253_, lean_object* v_fst_254_, double v_fst_255_, lean_object* v_fst_256_, lean_object* v___y_257_, lean_object* v___y_258_){
_start:
{
double v___x_259_; 
v___x_259_ = lp_TensorEngine_TensorEngine_Ops_sinkhorn___at___00run_spec__1(v_fst_253_, v_fst_254_, v_fst_255_, v_fst_256_, v___y_257_, v___y_258_);
return v___x_259_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run___lam__1___boxed(lean_object* v_fst_260_, lean_object* v_fst_261_, lean_object* v_fst_262_, lean_object* v_fst_263_, lean_object* v___y_264_, lean_object* v___y_265_){
_start:
{
double v_fst_2197__boxed_266_; double v_res_267_; lean_object* v_r_268_; 
v_fst_2197__boxed_266_ = lean_unbox_float(v_fst_262_);
lean_dec_ref(v_fst_262_);
v_res_267_ = lp_TensorEngine_run___lam__1(v_fst_260_, v_fst_261_, v_fst_2197__boxed_266_, v_fst_263_, v___y_264_, v___y_265_);
lean_dec(v_fst_261_);
v_r_268_ = lean_box_float(v_res_267_);
return v_r_268_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_run(lean_object* v_x_273_, lean_object* v_a_274_){
_start:
{
lean_object* v___x_275_; uint8_t v___x_276_; 
v___x_275_ = ((lean_object*)(lp_TensorEngine_run___closed__0));
v___x_276_ = lean_string_dec_eq(v_x_273_, v___x_275_);
if (v___x_276_ == 0)
{
lean_object* v___x_277_; uint8_t v___x_278_; 
v___x_277_ = ((lean_object*)(lp_TensorEngine_run___closed__1));
v___x_278_ = lean_string_dec_eq(v_x_273_, v___x_277_);
if (v___x_278_ == 0)
{
lean_object* v___x_279_; lean_object* v___x_280_; lean_object* v___x_281_; lean_object* v___x_282_; lean_object* v___x_283_; 
lean_dec(v_a_274_);
v___x_279_ = ((lean_object*)(lp_TensorEngine_run___closed__2));
v___x_280_ = lean_string_append(v___x_279_, v_x_273_);
v___x_281_ = ((lean_object*)(lp_TensorEngine_run___closed__3));
v___x_282_ = lean_string_append(v___x_280_, v___x_281_);
v___x_283_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_283_, 0, v___x_282_);
return v___x_283_;
}
else
{
lean_object* v___x_284_; 
v___x_284_ = lp_TensorEngine_PrimCheck_nat(v_a_274_);
if (lean_obj_tag(v___x_284_) == 0)
{
lean_object* v_a_285_; lean_object* v___x_287_; uint8_t v_isShared_288_; uint8_t v_isSharedCheck_292_; 
v_a_285_ = lean_ctor_get(v___x_284_, 0);
v_isSharedCheck_292_ = !lean_is_exclusive(v___x_284_);
if (v_isSharedCheck_292_ == 0)
{
v___x_287_ = v___x_284_;
v_isShared_288_ = v_isSharedCheck_292_;
goto v_resetjp_286_;
}
else
{
lean_inc(v_a_285_);
lean_dec(v___x_284_);
v___x_287_ = lean_box(0);
v_isShared_288_ = v_isSharedCheck_292_;
goto v_resetjp_286_;
}
v_resetjp_286_:
{
lean_object* v___x_290_; 
if (v_isShared_288_ == 0)
{
v___x_290_ = v___x_287_;
goto v_reusejp_289_;
}
else
{
lean_object* v_reuseFailAlloc_291_; 
v_reuseFailAlloc_291_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_291_, 0, v_a_285_);
v___x_290_ = v_reuseFailAlloc_291_;
goto v_reusejp_289_;
}
v_reusejp_289_:
{
return v___x_290_;
}
}
}
else
{
lean_object* v_a_293_; lean_object* v_fst_294_; lean_object* v_snd_295_; lean_object* v___x_296_; 
v_a_293_ = lean_ctor_get(v___x_284_, 0);
lean_inc(v_a_293_);
lean_dec_ref_known(v___x_284_, 1);
v_fst_294_ = lean_ctor_get(v_a_293_, 0);
lean_inc(v_fst_294_);
v_snd_295_ = lean_ctor_get(v_a_293_, 1);
lean_inc(v_snd_295_);
lean_dec(v_a_293_);
v___x_296_ = lp_TensorEngine_PrimCheck_nat(v_snd_295_);
if (lean_obj_tag(v___x_296_) == 0)
{
lean_object* v_a_297_; lean_object* v___x_299_; uint8_t v_isShared_300_; uint8_t v_isSharedCheck_304_; 
lean_dec(v_fst_294_);
v_a_297_ = lean_ctor_get(v___x_296_, 0);
v_isSharedCheck_304_ = !lean_is_exclusive(v___x_296_);
if (v_isSharedCheck_304_ == 0)
{
v___x_299_ = v___x_296_;
v_isShared_300_ = v_isSharedCheck_304_;
goto v_resetjp_298_;
}
else
{
lean_inc(v_a_297_);
lean_dec(v___x_296_);
v___x_299_ = lean_box(0);
v_isShared_300_ = v_isSharedCheck_304_;
goto v_resetjp_298_;
}
v_resetjp_298_:
{
lean_object* v___x_302_; 
if (v_isShared_300_ == 0)
{
v___x_302_ = v___x_299_;
goto v_reusejp_301_;
}
else
{
lean_object* v_reuseFailAlloc_303_; 
v_reuseFailAlloc_303_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_303_, 0, v_a_297_);
v___x_302_ = v_reuseFailAlloc_303_;
goto v_reusejp_301_;
}
v_reusejp_301_:
{
return v___x_302_;
}
}
}
else
{
lean_object* v_a_305_; lean_object* v_fst_306_; lean_object* v_snd_307_; lean_object* v___x_308_; 
v_a_305_ = lean_ctor_get(v___x_296_, 0);
lean_inc(v_a_305_);
lean_dec_ref_known(v___x_296_, 1);
v_fst_306_ = lean_ctor_get(v_a_305_, 0);
lean_inc_n(v_fst_306_, 2);
v_snd_307_ = lean_ctor_get(v_a_305_, 1);
lean_inc(v_snd_307_);
lean_dec(v_a_305_);
v___x_308_ = lp_TensorEngine_PrimCheck_matrix(v_fst_294_, v_fst_306_, v_snd_307_);
if (lean_obj_tag(v___x_308_) == 0)
{
lean_object* v_a_309_; lean_object* v___x_311_; uint8_t v_isShared_312_; uint8_t v_isSharedCheck_316_; 
lean_dec(v_fst_306_);
lean_dec(v_fst_294_);
v_a_309_ = lean_ctor_get(v___x_308_, 0);
v_isSharedCheck_316_ = !lean_is_exclusive(v___x_308_);
if (v_isSharedCheck_316_ == 0)
{
v___x_311_ = v___x_308_;
v_isShared_312_ = v_isSharedCheck_316_;
goto v_resetjp_310_;
}
else
{
lean_inc(v_a_309_);
lean_dec(v___x_308_);
v___x_311_ = lean_box(0);
v_isShared_312_ = v_isSharedCheck_316_;
goto v_resetjp_310_;
}
v_resetjp_310_:
{
lean_object* v___x_314_; 
if (v_isShared_312_ == 0)
{
v___x_314_ = v___x_311_;
goto v_reusejp_313_;
}
else
{
lean_object* v_reuseFailAlloc_315_; 
v_reuseFailAlloc_315_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_315_, 0, v_a_309_);
v___x_314_ = v_reuseFailAlloc_315_;
goto v_reusejp_313_;
}
v_reusejp_313_:
{
return v___x_314_;
}
}
}
else
{
lean_object* v_a_317_; lean_object* v___x_319_; uint8_t v_isShared_320_; uint8_t v_isSharedCheck_335_; 
v_a_317_ = lean_ctor_get(v___x_308_, 0);
v_isSharedCheck_335_ = !lean_is_exclusive(v___x_308_);
if (v_isSharedCheck_335_ == 0)
{
v___x_319_ = v___x_308_;
v_isShared_320_ = v_isSharedCheck_335_;
goto v_resetjp_318_;
}
else
{
lean_inc(v_a_317_);
lean_dec(v___x_308_);
v___x_319_ = lean_box(0);
v_isShared_320_ = v_isSharedCheck_335_;
goto v_resetjp_318_;
}
v_resetjp_318_:
{
lean_object* v_fst_321_; lean_object* v_snd_322_; lean_object* v___x_324_; uint8_t v_isShared_325_; uint8_t v_isSharedCheck_334_; 
v_fst_321_ = lean_ctor_get(v_a_317_, 0);
v_snd_322_ = lean_ctor_get(v_a_317_, 1);
v_isSharedCheck_334_ = !lean_is_exclusive(v_a_317_);
if (v_isSharedCheck_334_ == 0)
{
v___x_324_ = v_a_317_;
v_isShared_325_ = v_isSharedCheck_334_;
goto v_resetjp_323_;
}
else
{
lean_inc(v_snd_322_);
lean_inc(v_fst_321_);
lean_dec(v_a_317_);
v___x_324_ = lean_box(0);
v_isShared_325_ = v_isSharedCheck_334_;
goto v_resetjp_323_;
}
v_resetjp_323_:
{
lean_object* v___f_326_; lean_object* v___x_327_; lean_object* v___x_329_; 
lean_inc(v_fst_306_);
v___f_326_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__0___boxed), 4, 2);
lean_closure_set(v___f_326_, 0, v_fst_321_);
lean_closure_set(v___f_326_, 1, v_fst_306_);
v___x_327_ = lp_TensorEngine_PrimCheck_flatten(v_fst_294_, v_fst_306_, v___f_326_);
if (v_isShared_325_ == 0)
{
lean_ctor_set(v___x_324_, 0, v___x_327_);
v___x_329_ = v___x_324_;
goto v_reusejp_328_;
}
else
{
lean_object* v_reuseFailAlloc_333_; 
v_reuseFailAlloc_333_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_333_, 0, v___x_327_);
lean_ctor_set(v_reuseFailAlloc_333_, 1, v_snd_322_);
v___x_329_ = v_reuseFailAlloc_333_;
goto v_reusejp_328_;
}
v_reusejp_328_:
{
lean_object* v___x_331_; 
if (v_isShared_320_ == 0)
{
lean_ctor_set(v___x_319_, 0, v___x_329_);
v___x_331_ = v___x_319_;
goto v_reusejp_330_;
}
else
{
lean_object* v_reuseFailAlloc_332_; 
v_reuseFailAlloc_332_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_332_, 0, v___x_329_);
v___x_331_ = v_reuseFailAlloc_332_;
goto v_reusejp_330_;
}
v_reusejp_330_:
{
return v___x_331_;
}
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_336_; 
v___x_336_ = lp_TensorEngine_PrimCheck_nat(v_a_274_);
if (lean_obj_tag(v___x_336_) == 0)
{
lean_object* v_a_337_; lean_object* v___x_339_; uint8_t v_isShared_340_; uint8_t v_isSharedCheck_344_; 
v_a_337_ = lean_ctor_get(v___x_336_, 0);
v_isSharedCheck_344_ = !lean_is_exclusive(v___x_336_);
if (v_isSharedCheck_344_ == 0)
{
v___x_339_ = v___x_336_;
v_isShared_340_ = v_isSharedCheck_344_;
goto v_resetjp_338_;
}
else
{
lean_inc(v_a_337_);
lean_dec(v___x_336_);
v___x_339_ = lean_box(0);
v_isShared_340_ = v_isSharedCheck_344_;
goto v_resetjp_338_;
}
v_resetjp_338_:
{
lean_object* v___x_342_; 
if (v_isShared_340_ == 0)
{
v___x_342_ = v___x_339_;
goto v_reusejp_341_;
}
else
{
lean_object* v_reuseFailAlloc_343_; 
v_reuseFailAlloc_343_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_343_, 0, v_a_337_);
v___x_342_ = v_reuseFailAlloc_343_;
goto v_reusejp_341_;
}
v_reusejp_341_:
{
return v___x_342_;
}
}
}
else
{
lean_object* v_a_345_; lean_object* v_fst_346_; lean_object* v_snd_347_; lean_object* v___x_348_; 
v_a_345_ = lean_ctor_get(v___x_336_, 0);
lean_inc(v_a_345_);
lean_dec_ref_known(v___x_336_, 1);
v_fst_346_ = lean_ctor_get(v_a_345_, 0);
lean_inc(v_fst_346_);
v_snd_347_ = lean_ctor_get(v_a_345_, 1);
lean_inc(v_snd_347_);
lean_dec(v_a_345_);
v___x_348_ = lp_TensorEngine_PrimCheck_nat(v_snd_347_);
if (lean_obj_tag(v___x_348_) == 0)
{
lean_object* v_a_349_; lean_object* v___x_351_; uint8_t v_isShared_352_; uint8_t v_isSharedCheck_356_; 
lean_dec(v_fst_346_);
v_a_349_ = lean_ctor_get(v___x_348_, 0);
v_isSharedCheck_356_ = !lean_is_exclusive(v___x_348_);
if (v_isSharedCheck_356_ == 0)
{
v___x_351_ = v___x_348_;
v_isShared_352_ = v_isSharedCheck_356_;
goto v_resetjp_350_;
}
else
{
lean_inc(v_a_349_);
lean_dec(v___x_348_);
v___x_351_ = lean_box(0);
v_isShared_352_ = v_isSharedCheck_356_;
goto v_resetjp_350_;
}
v_resetjp_350_:
{
lean_object* v___x_354_; 
if (v_isShared_352_ == 0)
{
v___x_354_ = v___x_351_;
goto v_reusejp_353_;
}
else
{
lean_object* v_reuseFailAlloc_355_; 
v_reuseFailAlloc_355_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_355_, 0, v_a_349_);
v___x_354_ = v_reuseFailAlloc_355_;
goto v_reusejp_353_;
}
v_reusejp_353_:
{
return v___x_354_;
}
}
}
else
{
lean_object* v_a_357_; lean_object* v_fst_358_; lean_object* v_snd_359_; lean_object* v___x_360_; 
v_a_357_ = lean_ctor_get(v___x_348_, 0);
lean_inc(v_a_357_);
lean_dec_ref_known(v___x_348_, 1);
v_fst_358_ = lean_ctor_get(v_a_357_, 0);
lean_inc(v_fst_358_);
v_snd_359_ = lean_ctor_get(v_a_357_, 1);
lean_inc(v_snd_359_);
lean_dec(v_a_357_);
v___x_360_ = lp_TensorEngine_PrimCheck_float(v_snd_359_);
if (lean_obj_tag(v___x_360_) == 0)
{
lean_object* v_a_361_; lean_object* v___x_363_; uint8_t v_isShared_364_; uint8_t v_isSharedCheck_368_; 
lean_dec(v_fst_358_);
lean_dec(v_fst_346_);
v_a_361_ = lean_ctor_get(v___x_360_, 0);
v_isSharedCheck_368_ = !lean_is_exclusive(v___x_360_);
if (v_isSharedCheck_368_ == 0)
{
v___x_363_ = v___x_360_;
v_isShared_364_ = v_isSharedCheck_368_;
goto v_resetjp_362_;
}
else
{
lean_inc(v_a_361_);
lean_dec(v___x_360_);
v___x_363_ = lean_box(0);
v_isShared_364_ = v_isSharedCheck_368_;
goto v_resetjp_362_;
}
v_resetjp_362_:
{
lean_object* v___x_366_; 
if (v_isShared_364_ == 0)
{
v___x_366_ = v___x_363_;
goto v_reusejp_365_;
}
else
{
lean_object* v_reuseFailAlloc_367_; 
v_reuseFailAlloc_367_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_367_, 0, v_a_361_);
v___x_366_ = v_reuseFailAlloc_367_;
goto v_reusejp_365_;
}
v_reusejp_365_:
{
return v___x_366_;
}
}
}
else
{
lean_object* v_a_369_; lean_object* v_fst_370_; lean_object* v_snd_371_; lean_object* v___x_372_; 
v_a_369_ = lean_ctor_get(v___x_360_, 0);
lean_inc(v_a_369_);
lean_dec_ref_known(v___x_360_, 1);
v_fst_370_ = lean_ctor_get(v_a_369_, 0);
lean_inc(v_fst_370_);
v_snd_371_ = lean_ctor_get(v_a_369_, 1);
lean_inc(v_snd_371_);
lean_dec(v_a_369_);
lean_inc(v_fst_346_);
v___x_372_ = lp_TensorEngine_PrimCheck_matrix(v_fst_346_, v_fst_346_, v_snd_371_);
if (lean_obj_tag(v___x_372_) == 0)
{
lean_object* v_a_373_; lean_object* v___x_375_; uint8_t v_isShared_376_; uint8_t v_isSharedCheck_380_; 
lean_dec(v_fst_370_);
lean_dec(v_fst_358_);
lean_dec(v_fst_346_);
v_a_373_ = lean_ctor_get(v___x_372_, 0);
v_isSharedCheck_380_ = !lean_is_exclusive(v___x_372_);
if (v_isSharedCheck_380_ == 0)
{
v___x_375_ = v___x_372_;
v_isShared_376_ = v_isSharedCheck_380_;
goto v_resetjp_374_;
}
else
{
lean_inc(v_a_373_);
lean_dec(v___x_372_);
v___x_375_ = lean_box(0);
v_isShared_376_ = v_isSharedCheck_380_;
goto v_resetjp_374_;
}
v_resetjp_374_:
{
lean_object* v___x_378_; 
if (v_isShared_376_ == 0)
{
v___x_378_ = v___x_375_;
goto v_reusejp_377_;
}
else
{
lean_object* v_reuseFailAlloc_379_; 
v_reuseFailAlloc_379_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_379_, 0, v_a_373_);
v___x_378_ = v_reuseFailAlloc_379_;
goto v_reusejp_377_;
}
v_reusejp_377_:
{
return v___x_378_;
}
}
}
else
{
lean_object* v_a_381_; lean_object* v___x_383_; uint8_t v_isShared_384_; uint8_t v_isSharedCheck_399_; 
v_a_381_ = lean_ctor_get(v___x_372_, 0);
v_isSharedCheck_399_ = !lean_is_exclusive(v___x_372_);
if (v_isSharedCheck_399_ == 0)
{
v___x_383_ = v___x_372_;
v_isShared_384_ = v_isSharedCheck_399_;
goto v_resetjp_382_;
}
else
{
lean_inc(v_a_381_);
lean_dec(v___x_372_);
v___x_383_ = lean_box(0);
v_isShared_384_ = v_isSharedCheck_399_;
goto v_resetjp_382_;
}
v_resetjp_382_:
{
lean_object* v_fst_385_; lean_object* v_snd_386_; lean_object* v___x_388_; uint8_t v_isShared_389_; uint8_t v_isSharedCheck_398_; 
v_fst_385_ = lean_ctor_get(v_a_381_, 0);
v_snd_386_ = lean_ctor_get(v_a_381_, 1);
v_isSharedCheck_398_ = !lean_is_exclusive(v_a_381_);
if (v_isSharedCheck_398_ == 0)
{
v___x_388_ = v_a_381_;
v_isShared_389_ = v_isSharedCheck_398_;
goto v_resetjp_387_;
}
else
{
lean_inc(v_snd_386_);
lean_inc(v_fst_385_);
lean_dec(v_a_381_);
v___x_388_ = lean_box(0);
v_isShared_389_ = v_isSharedCheck_398_;
goto v_resetjp_387_;
}
v_resetjp_387_:
{
lean_object* v___f_390_; lean_object* v___x_391_; lean_object* v___x_393_; 
lean_inc_n(v_fst_346_, 2);
v___f_390_ = lean_alloc_closure((void*)(lp_TensorEngine_run___lam__1___boxed), 6, 4);
lean_closure_set(v___f_390_, 0, v_fst_346_);
lean_closure_set(v___f_390_, 1, v_fst_358_);
lean_closure_set(v___f_390_, 2, v_fst_370_);
lean_closure_set(v___f_390_, 3, v_fst_385_);
v___x_391_ = lp_TensorEngine_PrimCheck_flatten(v_fst_346_, v_fst_346_, v___f_390_);
if (v_isShared_389_ == 0)
{
lean_ctor_set(v___x_388_, 0, v___x_391_);
v___x_393_ = v___x_388_;
goto v_reusejp_392_;
}
else
{
lean_object* v_reuseFailAlloc_397_; 
v_reuseFailAlloc_397_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_397_, 0, v___x_391_);
lean_ctor_set(v_reuseFailAlloc_397_, 1, v_snd_386_);
v___x_393_ = v_reuseFailAlloc_397_;
goto v_reusejp_392_;
}
v_reusejp_392_:
{
lean_object* v___x_395_; 
if (v_isShared_384_ == 0)
{
lean_ctor_set(v___x_383_, 0, v___x_393_);
v___x_395_ = v___x_383_;
goto v_reusejp_394_;
}
else
{
lean_object* v_reuseFailAlloc_396_; 
v_reuseFailAlloc_396_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_396_, 0, v___x_393_);
v___x_395_ = v_reuseFailAlloc_396_;
goto v_reusejp_394_;
}
v_reusejp_394_:
{
return v___x_395_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_run___boxed(lean_object* v_x_400_, lean_object* v_a_401_){
_start:
{
lean_object* v_res_402_; 
v_res_402_ = lp_TensorEngine_run(v_x_400_, v_a_401_);
lean_dec_ref(v_x_400_);
return v_res_402_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_405_; lean_object* v___x_406_; 
v___x_405_ = ((lean_object*)(lp_TensorEngine_main___closed__0));
v___x_406_ = lp_TensorEngine_PrimCheck_mainWith(v___x_405_);
return v___x_406_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_407_){
_start:
{
lean_object* v_res_408_; 
v_res_408_ = _lean_main();
return v_res_408_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_PrimCheck_Parse(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Ops_Sinkhorn(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_PrimCheck_Sinkhorn(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Ops_Sinkhorn(builtin);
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
  res = initialize_TensorEngine_PrimCheck_Sinkhorn(1 /* builtin */);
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
