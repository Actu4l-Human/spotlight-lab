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
        digest = sha256(file.read_bytes()).hexdigest()
        if digest == 'aff8914ec707fcaf9e2d4dc97197cded50b1c63e1d3a7a82e56f54d83ea47f80':
            self.bos, self.width, self.repeat, self.theta, self.eps, self.depth = 151643, 896, 7, 1000000., 1e-6, 24
        elif digest == '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1':
            self.bos, self.width, self.repeat, self.theta, self.eps, self.depth = 0, 576, 3, 100000., 1e-5, 30
        else:
            raise ValueError('Unknown checkpoint')
        self.w = {k: v.float() for k,v in load_file(file).items()}
        self.tokenizer = Tokenizer.from_file(str(path/'tokenizer.json'))

    def encode(self, req):
        tokens, spans = [self.bos], []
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
    def score(self, encoded, depth, *, per_head=False, control=None):
        tokens, spans, start = encoded
        if not 1 <= depth <= self.depth or not start < len(tokens) <= 8192:
            raise ValueError('Invalid depth or context size')
        h = self.w['model.embed_tokens.weight'][tokens]
        angles = torch.outer(torch.arange(len(tokens)).float(), self.theta ** (-torch.arange(0,64,2)/64))
        if control is not None:
            if not per_head or len(control) != len(tokens) or control[:start] != tokens[:start]:
                raise ValueError('Expected identical causal prefix and aligned queries')
            h = torch.cat([h, self.w['model.embed_tokens.weight'][control[start:]]])
            angles = torch.cat([angles, angles[start:]])
        for layer in range(depth):
            prefix = f'model.layers.{layer}.'
            def linear(x, key):
                return F.linear(x, self.w[prefix+key+'.weight'], self.w.get(prefix+key+'.bias'))
            def norm(x, key):
                return F.rms_norm(x,(self.width,),self.w[prefix+key+'.weight'],self.eps)
            x = norm(h, 'input_layernorm')
            def heads(x, name):
                return linear(x, 'self_attn.'+name+'_proj').view(len(x),-1,64).transpose(0,1)
            final = layer == depth-1
            offset = max(start, len(tokens)-32) if final else 0
            q = rotary(heads(x[offset:], 'q'), angles[offset:])
            k = rotary(heads(x, 'k'), angles).repeat_interleave(self.repeat,0)
            if final:
                if control is not None:
                    length = len(tokens) - offset
                    q = torch.stack([q[:,:length], q[:,-length:]])
                    k = torch.stack([k[:,:len(tokens)], torch.cat([k[:,:start], k[:,len(tokens):]], 1)])
                logits = q @ k.transpose(-2,-1) / math.sqrt(64)
                mask = torch.arange(len(tokens))[None,:] > torch.arange(offset,len(tokens))[:,None]
                weights = logits.masked_fill(mask, -torch.inf).softmax(-1)
                if control is not None:
                    return torch.stack([torch.stack([pool(head, spans)[0] for head in branch.mean(1)], dim=1)
                                        for branch in weights])
                if per_head:
                    return torch.stack([pool(head, spans)[0] for head in weights.mean(1)], dim=1)
                return pool(weights.mean((0,1)), spans)
            v = heads(x, 'v').repeat_interleave(self.repeat,0)
            n = len(tokens)
            out = F.scaled_dot_product_attention(q[None,:,:n], k[None,:,:n], v[None,:,:n], is_causal=True)
            if control is not None:
                # Reuse the causal prefix, excluding the other branch's query keys and values.
                keys = torch.cat([k[:,:start], k[:,n:]], 1)
                values = torch.cat([v[:,:start], v[:,n:]], 1)
                allowed = torch.arange(n)[None,:] <= torch.arange(start,n)[:,None]
                second = F.scaled_dot_product_attention(q[None,:,n:], keys[None], values[None], attn_mask=allowed)
                out = torch.cat([out, second], dim=2)
            h = h + linear(out[0].transpose(0,1).reshape(len(h),self.width), 'self_attn.o_proj')
            x = norm(h,'post_attention_layernorm')
            h = h + linear(F.silu(linear(x,'mlp.gate_proj'))*linear(x,'mlp.up_proj'), 'mlp.down_proj')
