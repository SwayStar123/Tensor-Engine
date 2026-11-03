// Lean compiler output
// Module: TensorEngine.Soundness.Statement
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Calculus.ContDiff.Defs public import TensorEngine.Soundness.Defs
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
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_mod(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_List_finRange(lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_mathlib_Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Soundness_order_spec__0(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Soundness_order___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Soundness_order___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Soundness_order___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_order(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_order___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstar(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstar___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExpQ(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExpQ___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExp(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExp___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Soundness_order_spec__0(lean_object* v_a_1_, lean_object* v_a_2_){
_start:
{
if (lean_obj_tag(v_a_1_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = lean_array_to_list(v_a_2_);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_22_; 
v_head_4_ = lean_ctor_get(v_a_1_, 0);
v_tail_5_ = lean_ctor_get(v_a_1_, 1);
v_isSharedCheck_22_ = !lean_is_exclusive(v_a_1_);
if (v_isSharedCheck_22_ == 0)
{
v___x_7_ = v_a_1_;
v_isShared_8_ = v_isSharedCheck_22_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_tail_5_);
lean_inc(v_head_4_);
lean_dec(v_a_1_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_22_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
uint8_t v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; uint8_t v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_17_; 
v___x_9_ = 0;
v___x_10_ = lean_box(v___x_9_);
lean_inc(v_head_4_);
v___x_11_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_11_, 0, v_head_4_);
lean_ctor_set(v___x_11_, 1, v___x_10_);
v___x_12_ = 1;
v___x_13_ = lean_box(v___x_12_);
v___x_14_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_14_, 0, v_head_4_);
lean_ctor_set(v___x_14_, 1, v___x_13_);
v___x_15_ = lean_box(0);
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v___x_15_);
lean_ctor_set(v___x_7_, 0, v___x_14_);
v___x_17_ = v___x_7_;
goto v_reusejp_16_;
}
else
{
lean_object* v_reuseFailAlloc_21_; 
v_reuseFailAlloc_21_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_21_, 0, v___x_14_);
lean_ctor_set(v_reuseFailAlloc_21_, 1, v___x_15_);
v___x_17_ = v_reuseFailAlloc_21_;
goto v_reusejp_16_;
}
v_reusejp_16_:
{
lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_18_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_18_, 0, v___x_11_);
lean_ctor_set(v___x_18_, 1, v___x_17_);
v___x_19_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_2_, v___x_18_);
v_a_1_ = v_tail_5_;
v_a_2_ = v___x_19_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_order(lean_object* v_k_25_){
_start:
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_26_ = lean_unsigned_to_nat(1u);
v___x_27_ = lean_nat_add(v_k_25_, v___x_26_);
v___x_28_ = l_List_finRange(v___x_27_);
v___x_29_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Soundness_order___closed__0));
v___x_30_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Soundness_order_spec__0(v___x_28_, v___x_29_);
return v___x_30_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_order___boxed(lean_object* v_k_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_TensorEngine_TensorEngine_Soundness_order(v_k_31_);
lean_dec(v_k_31_);
return v_res_32_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_33_ = lean_unsigned_to_nat(1u);
v___x_34_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_33_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__0);
v___x_36_ = l_Rat_neg(v___x_35_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_37_ = lean_unsigned_to_nat(2u);
v___x_38_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_37_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3(void){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_39_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__2);
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1);
v___x_41_ = l_Rat_div(v___x_40_, v___x_39_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4(void){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_42_ = lean_unsigned_to_nat(0u);
v___x_43_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ(lean_object* v_k_44_, lean_object* v_x_45_){
_start:
{
lean_object* v_snd_46_; uint8_t v___x_47_; 
v_snd_46_ = lean_ctor_get(v_x_45_, 1);
v___x_47_ = lean_unbox(v_snd_46_);
if (v___x_47_ == 0)
{
lean_object* v_fst_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; uint8_t v___x_53_; 
v_fst_48_ = lean_ctor_get(v_x_45_, 0);
v___x_49_ = lean_unsigned_to_nat(1u);
v___x_50_ = lean_nat_add(v_k_44_, v___x_49_);
v___x_51_ = lean_unsigned_to_nat(0u);
v___x_52_ = lean_nat_mod(v___x_51_, v___x_50_);
lean_dec(v___x_50_);
v___x_53_ = lean_nat_dec_eq(v_fst_48_, v___x_52_);
lean_dec(v___x_52_);
if (v___x_53_ == 0)
{
uint8_t v___x_54_; 
v___x_54_ = lean_nat_dec_eq(v_fst_48_, v_k_44_);
if (v___x_54_ == 0)
{
lean_object* v___x_55_; 
v___x_55_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__3);
return v___x_55_;
}
else
{
lean_object* v___x_56_; 
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1);
return v___x_56_;
}
}
else
{
lean_object* v___x_57_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4);
return v___x_57_;
}
}
else
{
lean_object* v_fst_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; uint8_t v___x_63_; 
v_fst_58_ = lean_ctor_get(v_x_45_, 0);
v___x_59_ = lean_unsigned_to_nat(1u);
v___x_60_ = lean_nat_add(v_k_44_, v___x_59_);
v___x_61_ = lean_unsigned_to_nat(0u);
v___x_62_ = lean_nat_mod(v___x_61_, v___x_60_);
lean_dec(v___x_60_);
v___x_63_ = lean_nat_dec_eq(v_fst_58_, v___x_62_);
lean_dec(v___x_62_);
if (v___x_63_ == 0)
{
lean_object* v___x_64_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1);
return v___x_64_;
}
else
{
lean_object* v___x_65_; 
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4);
return v___x_65_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstarQ___boxed(lean_object* v_k_66_, lean_object* v_x_67_){
_start:
{
lean_object* v_res_68_; 
v_res_68_ = lp_TensorEngine_TensorEngine_Soundness_xstarQ(v_k_66_, v_x_67_);
lean_dec_ref(v_x_67_);
lean_dec(v_k_66_);
return v_res_68_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstar(lean_object* v_k_69_, lean_object* v_c_70_){
_start:
{
lean_object* v___x_71_; lean_object* v___f_72_; 
v___x_71_ = lp_TensorEngine_TensorEngine_Soundness_xstarQ(v_k_69_, v_c_70_);
v___f_72_ = lean_alloc_closure((void*)(lp_mathlib_Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_72_, 0, v___x_71_);
return v___f_72_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_xstar___boxed(lean_object* v_k_73_, lean_object* v_c_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_TensorEngine_Soundness_xstar(v_k_73_, v_c_74_);
lean_dec_ref(v_c_74_);
lean_dec(v_k_73_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExpQ(lean_object* v_k_76_, lean_object* v_l_77_){
_start:
{
uint8_t v___x_78_; 
v___x_78_ = lean_nat_dec_eq(v_l_77_, v_k_76_);
if (v___x_78_ == 0)
{
lean_object* v___x_79_; 
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__1);
return v___x_79_;
}
else
{
lean_object* v___x_80_; 
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4, &lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4_once, _init_lp_TensorEngine_TensorEngine_Soundness_xstarQ___closed__4);
return v___x_80_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExpQ___boxed(lean_object* v_k_81_, lean_object* v_l_82_){
_start:
{
lean_object* v_res_83_; 
v_res_83_ = lp_TensorEngine_TensorEngine_Soundness_gradExpQ(v_k_81_, v_l_82_);
lean_dec(v_l_82_);
lean_dec(v_k_81_);
return v_res_83_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExp(lean_object* v_k_84_, lean_object* v_l_85_){
_start:
{
lean_object* v___x_86_; lean_object* v___f_87_; 
v___x_86_ = lp_TensorEngine_TensorEngine_Soundness_gradExpQ(v_k_84_, v_l_85_);
v___f_87_ = lean_alloc_closure((void*)(lp_mathlib_Rat_cast___at___00Rat_cast___at___00MeasureTheory_SimpleFunc_ennrealRatEmbed_spec__0_spec__1___lam__0___boxed), 2, 1);
lean_closure_set(v___f_87_, 0, v___x_86_);
return v___f_87_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_gradExp___boxed(lean_object* v_k_88_, lean_object* v_l_89_){
_start:
{
lean_object* v_res_90_; 
v_res_90_ = lp_TensorEngine_TensorEngine_Soundness_gradExp(v_k_88_, v_l_89_);
lean_dec(v_l_89_);
lean_dec(v_k_88_);
return v_res_90_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp___redArg(lean_object* v_k_91_){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; 
v___x_92_ = lp_TensorEngine_TensorEngine_Soundness_order(v_k_91_);
v___x_93_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Soundness_xstar___boxed), 2, 1);
lean_closure_set(v___x_93_, 0, v_k_91_);
v___x_94_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_94_, 0, v___x_92_);
lean_ctor_set(v___x_94_, 1, v___x_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp(lean_object* v_k_95_, lean_object* v_d_96_, lean_object* v_S_97_){
_start:
{
lean_object* v___x_98_; 
v___x_98_ = lp_TensorEngine_TensorEngine_Soundness_mlp___redArg(v_k_95_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Soundness_mlp___boxed(lean_object* v_k_99_, lean_object* v_d_100_, lean_object* v_S_101_){
_start:
{
lean_object* v_res_102_; 
v_res_102_ = lp_TensorEngine_TensorEngine_Soundness_mlp(v_k_99_, v_d_100_, v_S_101_);
lean_dec_ref(v_S_101_);
lean_dec(v_d_100_);
return v_res_102_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Calculus_ContDiff_Defs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Soundness_Defs(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Soundness_Statement(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Calculus_ContDiff_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Soundness_Defs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
