"""F200-D01: trace the five HF models through the public path and print Adam coefficient tables."""
import sys, warnings
from tests.test_community_model_corpus import (CASES, _t5, _whisper, _hf_vit, _causal_lm, SEQ2SEQ_INPUT,
                                               SPEECH_INPUT, IMAGE_INPUT, TOKEN_INPUT)
from tensor_engine import ADAM, derive_for, parameterize, trace, format_table, format_stated
warnings.simplefilter("ignore")
BUILDS = {
    "t5": (_t5, SEQ2SEQ_INPUT, {"tokens": "BT", "decoder_tokens": "BT"}, {}),
    "whisper": (_whisper(False), SPEECH_INPUT, {"features": "BCT", "decoder_tokens": "BT"}, {}),
    "vit": (_hf_vit, IMAGE_INPUT, {"image": "BCHW"}, {}),
    "llama": (_causal_lm("LlamaConfig"), TOKEN_INPUT, {"tokens": "BT"}, {}),
    "mistral": (_causal_lm("MistralConfig", sliding_window=2), TOKEN_INPUT, {"tokens": "BT"}, {}),
}
for name in (sys.argv[1:] if __name__ == "__main__" else ()):
    build, ex, lay, opt = BUILDS[name]
    print("=" * 30, name)
    try:
        t = trace(build, ex, (8, 16), lay, **opt)
    except Exception as e:
        print("REFUSED", type(e).__name__, e); continue
    d = derive_for(t.graph, ADAM)
    r = parameterize(d, ADAM)
    print(format_table(r))
    print(format_stated(d.stated))
    print("issues:", [type(i).__name__ + ":" + str(i)[:200] for i in d.issues])
