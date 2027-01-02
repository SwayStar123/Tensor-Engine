/* C entry points of the verified core's shared library (`tools/build_core.py`), bound by `tensor_engine/core.py`
   with ctypes. A reply is a handle on the Lean string (`te_core_request`, read with `te_core_text`) or byte array
   (`te_core_binary`, read with `te_core_bytes` and `te_core_size`); `te_core_release` it after reading. */
#include <lean/lean.h>

extern lean_object *te_core_call(lean_object *request);
extern lean_object *te_core_flat(lean_object *request);
extern lean_object *initialize_TensorEngine_TensorEngine_Core_Api(uint8_t builtin);
extern void lean_initialize_runtime_module(void);
extern void lean_initialize_thread(void);

static _Thread_local int thread_ready = 0;

LEAN_EXPORT int te_core_init(void) {
    lean_initialize_runtime_module();
    lean_object *res = initialize_TensorEngine_TensorEngine_Core_Api(1);
    int failed = !lean_io_result_is_ok(res);
    lean_dec_ref(res);
    if (failed) return 1;
    lean_io_mark_end_initialization();
    thread_ready = 1;
    return 0;
}

static void ready(void) {
    if (!thread_ready) {
        lean_initialize_thread();
        thread_ready = 1;
    }
}

/* The reply to `request` (`Core/Api.lean`); a thread the runtime has not seen is registered first. */
LEAN_EXPORT lean_object *te_core_request(const char *request, size_t size) {
    ready();
    return te_core_call(lean_mk_string_from_bytes(request, size));
}

/* The reply to a binary request (`Core/FlatApi.lean`). */
LEAN_EXPORT lean_object *te_core_binary(const uint8_t *request, size_t size) {
    ready();
    lean_object *bytes = lean_alloc_sarray(1, size, size);
    uint8_t *to = lean_sarray_cptr(bytes);
    for (size_t i = 0; i < size; i++) to[i] = request[i];
    return te_core_flat(bytes);
}

LEAN_EXPORT const char *te_core_text(lean_object *reply) { return lean_string_cstr(reply); }

LEAN_EXPORT const uint8_t *te_core_bytes(lean_object *reply) { return lean_sarray_cptr(reply); }

LEAN_EXPORT size_t te_core_size(lean_object *reply) { return lean_sarray_size(reply); }

LEAN_EXPORT void te_core_release(lean_object *reply) { lean_dec_ref(reply); }

/* The digest of the sources this library was built from (`tensor_engine/core_sources.py`). */
LEAN_EXPORT const char *te_core_sources(void) { return TE_CORE_SOURCES; }
