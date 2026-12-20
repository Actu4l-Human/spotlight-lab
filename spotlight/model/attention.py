"""CPU-only SmolLM2-135M attention probe. Never generate tokens or load remote code."""
from hashlib import sha256
import math
import torch
import torch.nn.functional as F


def rotary(x, angles):
    a, b = x.chunk(2, dim=-1)
    c, s = angles.cos(), angles.sin()
    return torch.cat([a*c-b*s, b*c+a*s], dim=-1)


def pool(weights, spans):
    starts, ends = torch.tensor(spans).T
    acc = F.pad(weights.cumsum(0), (1, 0))
    mass = acc[ends] - acc[starts]
    return mass, mass / (ends-starts).clamp_min(1)


class Attention:
    def __init__(self, path):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        file = path / 'model.safetensors'
        if sha256(file.read_bytes()).hexdigest() != '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1':
            raise ValueError('SmolLM2-135M checkpoint mismatch')
        self.w = {k: v.float() for k,v in load_file(file).items()}
        self.tokenizer = Tokenizer.from_file(str(path/'tokenizer.json'))

    def encode(self, req):
        tokens, spans = [0], []
        def add(text):
            tokens.extend(self.tokenizer.encode(text, add_special_tokens=False).ids)
        add(req['source']+'\n')
        for item in req['items']:
            start = len(tokens)
            add(item)
            spans.append((start, len(tokens)))
            add('\n')
        start = len(tokens)
        add((req['state'].get('intent') or '')+'\n'+req['questions']['line']['probe'])
        return tokens, spans, start

    @torch.inference_mode()
    def score(self, encoded, depth):
        tokens, spans, start = encoded
        if not 1 <= depth <= 30 or not start < len(tokens) <= 8192:
            raise ValueError('Invalid depth or context size')
        h = self.w['model.embed_tokens.weight'][tokens]
        angles = torch.outer(torch.arange(len(tokens)).float(), 100000. ** (-torch.arange(0,64,2)/64))
        for layer in range(depth):
            prefix = f'model.layers.{layer}.'
            def linear(x, key):
                return F.linear(x, self.w[prefix+key+'.weight'])
            def norm(x, key):
                return F.rms_norm(x,(576,),self.w[prefix+key+'.weight'],1e-5)
            x = norm(h, 'input_layernorm')
            def heads(x, name):
                return linear(x, 'self_attn.'+name+'_proj').view(len(x),-1,64).transpose(0,1)
            final = layer == depth-1
            offset = max(start, len(tokens)-32) if final else 0
            q = rotary(heads(x[offset:], 'q'), angles[offset:])
            k = rotary(heads(x, 'k'), angles).repeat_interleave(3,0)
            if final:
                logits = q @ k.transpose(-2,-1) / math.sqrt(64)
                mask = torch.arange(len(tokens))[None,:] > torch.arange(offset,len(tokens))[:,None]
                weights = logits.masked_fill(mask, -torch.inf).softmax(-1).mean((0,1))
                return pool(weights, spans)
            v = heads(x, 'v').repeat_interleave(3,0)
            out = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)
            h = h + linear(out[0].transpose(0,1).reshape(len(tokens),576), 'self_attn.o_proj')
            x = norm(h,'post_attention_layernorm')
            h = h + linear(F.silu(linear(x,'mlp.gate_proj'))*linear(x,'mlp.up_proj'), 'mlp.down_proj')
