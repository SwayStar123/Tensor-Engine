/* C entry points of the verified core's shared library (`tools/build_core.py`), bound by `tensor_engine/core.py`
   with ctypes. A reply is a handle on the Lean string: read it with `te_core_text`, then `te_core_release` it. */
#include <lean/lean.h>

extern lean_object *te_core_call(lean_object *request);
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

/* The reply to `request` (`Core/Api.lean`); a thread the runtime has not seen is registered first. */
LEAN_EXPORT lean_object *te_core_request(const char *request, size_t size) {
    if (!thread_ready) {
        lean_initialize_thread();
        thread_ready = 1;
    }
    return te_core_call(lean_mk_string_from_bytes(request, size));
}

LEAN_EXPORT const char *te_core_text(lean_object *reply) { return lean_string_cstr(reply); }

LEAN_EXPORT void te_core_release(lean_object *reply) { lean_dec_ref(reply); }

/* The digest of the sources this library was built from (`tensor_engine/core_sources.py`). */
LEAN_EXPORT const char *te_core_sources(void) { return TE_CORE_SOURCES; }

/* The digest of the quadrature ops' sources, under which the quadrature table is read
   (`tensor_engine/quad_table.py`). Compiled in, so it survives a wheel repair's rewrite of the library. */
LEAN_EXPORT const char *te_core_quad_sources(void) { return TE_CORE_QUAD_SOURCES; }
