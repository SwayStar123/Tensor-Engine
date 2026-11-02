// Lean compiler output
// Module: RuleCheckExe
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Protocol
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
lean_object* lean_string_utf8_byte_size(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* l_String_Slice_Pos_revSkipWhile___at___00String_trimRight_spec__0(lean_object*, lean_object*);
lean_object* l_String_Slice_toString(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine(lean_object*);
lean_object* l_IO_FS_Stream_putStrLn(lean_object*, lean_object*);
lean_object* lean_get_stdout();
lean_object* lean_get_stdin();
LEAN_EXPORT lean_object* lp_TensorEngine_loop(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_loop___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* _lean_main();
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_loop(lean_object* v_stdin_1_, lean_object* v_stdout_2_){
_start:
{
lean_object* v_getLine_4_; lean_object* v___x_5_; 
v_getLine_4_ = lean_ctor_get(v_stdin_1_, 3);
lean_inc_ref(v_getLine_4_);
v___x_5_ = lean_apply_1(v_getLine_4_, lean_box(0));
if (lean_obj_tag(v___x_5_) == 0)
{
lean_object* v_a_6_; lean_object* v___x_8_; uint8_t v_isShared_9_; uint8_t v_isSharedCheck_28_; 
v_a_6_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_28_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_28_ == 0)
{
v___x_8_ = v___x_5_;
v_isShared_9_ = v_isSharedCheck_28_;
goto v_resetjp_7_;
}
else
{
lean_inc(v_a_6_);
lean_dec(v___x_5_);
v___x_8_ = lean_box(0);
v_isShared_9_ = v_isSharedCheck_28_;
goto v_resetjp_7_;
}
v_resetjp_7_:
{
lean_object* v___x_10_; lean_object* v___x_11_; uint8_t v___x_12_; 
v___x_10_ = lean_string_utf8_byte_size(v_a_6_);
v___x_11_ = lean_unsigned_to_nat(0u);
v___x_12_ = lean_nat_dec_eq(v___x_10_, v___x_11_);
if (v___x_12_ == 0)
{
lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_21_; uint8_t v___x_22_; 
lean_del_object(v___x_8_);
lean_inc(v_a_6_);
v___x_13_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_13_, 0, v_a_6_);
lean_ctor_set(v___x_13_, 1, v___x_11_);
lean_ctor_set(v___x_13_, 2, v___x_10_);
v___x_14_ = l_String_Slice_Pos_revSkipWhile___at___00String_trimRight_spec__0(v___x_13_, v___x_10_);
lean_dec_ref_known(v___x_13_, 3);
v___x_15_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_15_, 0, v_a_6_);
lean_ctor_set(v___x_15_, 1, v___x_11_);
lean_ctor_set(v___x_15_, 2, v___x_14_);
v___x_16_ = l_String_Slice_toString(v___x_15_);
lean_dec_ref_known(v___x_15_, 3);
v___x_21_ = lean_string_utf8_byte_size(v___x_16_);
v___x_22_ = lean_nat_dec_eq(v___x_21_, v___x_11_);
if (v___x_22_ == 0)
{
goto v___jp_17_;
}
else
{
if (v___x_12_ == 0)
{
lean_dec_ref(v___x_16_);
goto _start;
}
else
{
goto v___jp_17_;
}
}
v___jp_17_:
{
lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_18_ = lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine(v___x_16_);
lean_dec_ref(v___x_16_);
lean_inc_ref(v_stdout_2_);
v___x_19_ = l_IO_FS_Stream_putStrLn(v_stdout_2_, v___x_18_);
if (lean_obj_tag(v___x_19_) == 0)
{
lean_dec_ref_known(v___x_19_, 1);
goto _start;
}
else
{
lean_dec_ref(v_stdout_2_);
lean_dec_ref(v_stdin_1_);
return v___x_19_;
}
}
}
else
{
lean_object* v___x_24_; lean_object* v___x_26_; 
lean_dec(v_a_6_);
lean_dec_ref(v_stdout_2_);
lean_dec_ref(v_stdin_1_);
v___x_24_ = lean_box(0);
if (v_isShared_9_ == 0)
{
lean_ctor_set(v___x_8_, 0, v___x_24_);
v___x_26_ = v___x_8_;
goto v_reusejp_25_;
}
else
{
lean_object* v_reuseFailAlloc_27_; 
v_reuseFailAlloc_27_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_27_, 0, v___x_24_);
v___x_26_ = v_reuseFailAlloc_27_;
goto v_reusejp_25_;
}
v_reusejp_25_:
{
return v___x_26_;
}
}
}
}
else
{
lean_object* v_a_29_; lean_object* v___x_31_; uint8_t v_isShared_32_; uint8_t v_isSharedCheck_36_; 
lean_dec_ref(v_stdout_2_);
lean_dec_ref(v_stdin_1_);
v_a_29_ = lean_ctor_get(v___x_5_, 0);
v_isSharedCheck_36_ = !lean_is_exclusive(v___x_5_);
if (v_isSharedCheck_36_ == 0)
{
v___x_31_ = v___x_5_;
v_isShared_32_ = v_isSharedCheck_36_;
goto v_resetjp_30_;
}
else
{
lean_inc(v_a_29_);
lean_dec(v___x_5_);
v___x_31_ = lean_box(0);
v_isShared_32_ = v_isSharedCheck_36_;
goto v_resetjp_30_;
}
v_resetjp_30_:
{
lean_object* v___x_34_; 
if (v_isShared_32_ == 0)
{
v___x_34_ = v___x_31_;
goto v_reusejp_33_;
}
else
{
lean_object* v_reuseFailAlloc_35_; 
v_reuseFailAlloc_35_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_35_, 0, v_a_29_);
v___x_34_ = v_reuseFailAlloc_35_;
goto v_reusejp_33_;
}
v_reusejp_33_:
{
return v___x_34_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_loop___boxed(lean_object* v_stdin_37_, lean_object* v_stdout_38_, lean_object* v_a_39_){
_start:
{
lean_object* v_res_40_; 
v_res_40_ = lp_TensorEngine_loop(v_stdin_37_, v_stdout_38_);
return v_res_40_;
}
}
LEAN_EXPORT lean_object* _lean_main(){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_42_ = lean_get_stdout();
v___x_43_ = lean_get_stdin();
lean_inc_ref(v___x_42_);
v___x_44_ = lp_TensorEngine_loop(v___x_43_, v___x_42_);
if (lean_obj_tag(v___x_44_) == 0)
{
lean_object* v_flush_45_; lean_object* v___x_46_; 
lean_dec_ref_known(v___x_44_, 1);
v_flush_45_ = lean_ctor_get(v___x_42_, 0);
lean_inc_ref(v_flush_45_);
lean_dec_ref(v___x_42_);
v___x_46_ = lean_apply_1(v_flush_45_, lean_box(0));
return v___x_46_;
}
else
{
lean_dec_ref(v___x_42_);
return v___x_44_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_main___boxed(lean_object* v_a_47_){
_start:
{
lean_object* v_res_48_; 
v_res_48_ = _lean_main();
return v_res_48_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Protocol(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_RuleCheckExe(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Protocol(builtin);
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
  res = initialize_TensorEngine_RuleCheckExe(1 /* builtin */);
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
