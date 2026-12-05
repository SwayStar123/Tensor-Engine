/* C entry points of the verified core's shared library (`tools/build_core.py`): plain char buffers in and out, so
   `tensor_engine/core.py` binds it with ctypes. */
#include <lean/lean.h>
#include <stdlib.h>
#include <string.h>

extern lean_object *te_core_call(lean_object *request);
extern lean_object *initialize_TensorEngine_TensorEngine_Core_Api(uint8_t builtin);

static _Thread_local int thread_ready = 0;

LEAN_EXPORT int te_core_init(void) {
    lean_initialize_runtime_module();
    lean_object *res = initialize_TensorEngine_TensorEngine_Core_Api(1);
    if (!lean_io_result_is_ok(res)) {
        lean_dec_ref(res);
        return 1;
    }
    lean_dec_ref(res);
    lean_io_mark_end_initialization();
    thread_ready = 1;
    return 0;
}

/* The reply to `request` (`Core/Api.lean`), allocated with malloc: release it with `te_core_free`. */
LEAN_EXPORT char *te_core_request(const char *request, size_t size) {
    if (!thread_ready) {
        lean_initialize_thread();
        thread_ready = 1;
    }
    lean_object *reply = te_core_call(lean_mk_string_from_bytes(request, size));
    size_t n = lean_string_size(reply);
    char *out = malloc(n);
    if (out) memcpy(out, lean_string_cstr(reply), n);
    lean_dec_ref(reply);
    return out;
}

LEAN_EXPORT void te_core_free(char *reply) { free(reply); }
