"""SYN-WO-1000 spike round 2: an attention function for the B70 that avoids torch 2.14.1+xpu's broken fp32 softmax
backward (wrong for row lengths 257-384 and many in 513-1025, some inf: r2-softmax-sweep). Registered as
"eager_decomposed": Granite's eager_attention_forward exactly, except the fp32 softmax is written as exp / sum, whose
backward never calls the softmax-backward kernel (r2-softmax-fix: rel err 1.7e-6 over lengths 257-600).
Use: model.set_attn_implementation("eager_decomposed") after importing this module."""
import torch
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.models.granite.modeling_granite import repeat_kv


def _softmax_fp32(x):
    x = x.float()
    e = (x - x.detach().amax(-1, keepdim=True)).exp()
    return e / e.sum(-1, keepdim=True)


def eager_decomposed(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = _softmax_fp32(attn_weights).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_weights


AttentionInterface.register("eager_decomposed", eager_decomposed)
# the mask builder is chosen by the same name; an unregistered name gets NO mask at all (masking_utils
# _preprocess_mask_arguments), i.e. no causal mask on a prefill. Same additive mask as "eager".
AttentionMaskInterface.register("eager_decomposed", eager_mask)
