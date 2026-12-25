"""Tiny-config Hugging Face models as shipped (default config flags; only sizes shrunk), for the F200-C09 probes."""
import torch
import transformers
from torch import nn

from tensor_engine import CROSS_ENTROPY


class First(nn.Module):
    """The model's first output (logits): the only wrapper, since `trace` reads the first returned tensor."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


class Typed(nn.Module):
    """BERT with its token types passed explicitly (all zeros: the default the buffer supplies)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, token_type_ids=torch.zeros_like(tokens), return_dict=False)[0]


class Image(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image, return_dict=False)[0]


class Seq2Seq(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, decoder_tokens):
        return self.model(tokens, decoder_input_ids=decoder_tokens, return_dict=False)[0]


def bert(width, **kw):
    config = transformers.BertConfig(vocab_size=32, hidden_size=width, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=2 * width, max_position_embeddings=8, num_labels=3, **kw)
    return First(transformers.BertForSequenceClassification(config))


def bert_mlm(width, **kw):
    config = transformers.BertConfig(vocab_size=32, hidden_size=width, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=2 * width, max_position_embeddings=8, **kw)
    return First(transformers.BertForMaskedLM(config))


def bert_typed(width, **kw):
    return Typed(bert(width, **kw).model)


def gpt2(width, **kw):
    config = transformers.GPT2Config(vocab_size=32, n_embd=width, n_layer=1, n_head=2, n_positions=8, **kw)
    return First(transformers.GPT2LMHeadModel(config))


def t5(width, **kw):
    config = transformers.T5Config(vocab_size=32, d_model=width, d_kv=width // 2, d_ff=2 * width, num_layers=1,
                                   num_decoder_layers=1, num_heads=2, relative_attention_num_buckets=4,
                                   relative_attention_max_distance=8, decoder_start_token_id=0, **kw)
    return Seq2Seq(transformers.T5ForConditionalGeneration(config))


def vit(width, **kw):
    config = transformers.ViTConfig(image_size=8, patch_size=4, num_channels=3, hidden_size=width,
                                    num_hidden_layers=1, num_attention_heads=2, intermediate_size=2 * width,
                                    num_labels=3, **kw)
    return Image(transformers.ViTForImageClassification(config))


def llama(width, **kw):
    config = transformers.LlamaConfig(vocab_size=32, hidden_size=width, intermediate_size=2 * width,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=8, **kw)
    return First(transformers.LlamaForCausalLM(config))


TOKENS = lambda _m: (torch.randint(0, 32, (2, 4)),)  # noqa: E731
NODROP = {"bert": dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
          "bert_mlm": dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
          "bert_typed": dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
          "gpt2": dict(resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0),
          "t5": dict(dropout_rate=0.0),
          "vit": dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
          "llama": dict(attention_dropout=0.0)}
# name -> (build, example, layouts)
MODELS = {
    "bert": (bert, TOKENS, {"tokens": "BT"}),
    "bert_mlm": (bert_mlm, TOKENS, {"tokens": "BT"}),
    "bert_typed": (bert_typed, TOKENS, {"tokens": "BT"}),
    "gpt2": (gpt2, TOKENS, {"tokens": "BT"}),
    "t5": (t5, lambda _m: (torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 3))),
           {"tokens": "BT", "decoder_tokens": "BT"}),
    "vit": (vit, lambda _m: (torch.randn(2, 3, 8, 8),), {"image": "BCHW"}),
    "llama": (llama, TOKENS, {"tokens": "BT"}),
}
OBJECTIVE = CROSS_ENTROPY
