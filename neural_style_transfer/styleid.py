"""StyleID: training-free style transfer with Stable Diffusion (Chung et al., CVPR 2024).

Both images are inverted to noise with DDIM. While the content image is
regenerated from its (AdaIN-recoloured) noise, the self-attention layers of
the UNet decoder use the content's queries but the *style* image's keys and
values, so content structure is kept while textures and colours come from the
painting. Two knobs: query preservation (gamma) and attention temperature (tau).

Adapted from the authors' diffusers implementation
(https://github.com/jiwoogit/StyleID, MIT licence, Copyright (c) 2023 Jiwoo Chung).
Changes: a reusable class instead of a script, Apple-silicon (MPS) support,
Stable Diffusion 1.4 (the version used in the paper; 2.1 is no longer
published), non-square content images, and no per-step image decoding.
"""
import numpy as np
import torch
from PIL import Image

MODEL = 'CompVis/stable-diffusion-v1-4'


def attention_op(attn, hidden_states, query=None, key=None, value=None, temperature=1.0):
    """Self-attention as in diffusers' Attention, returning q, k, v and the output."""
    residual = hidden_states
    input_ndim = hidden_states.ndim
    if input_ndim == 4:
        b, c, h, w = hidden_states.shape
        hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
    if attn.group_norm is not None:
        hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
    if query is None:
        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
    if key is None:
        key = attn.head_to_batch_dim(attn.to_k(hidden_states))
    if value is None:
        value = attn.head_to_batch_dim(attn.to_v(hidden_states))
    probs = attn.get_attention_scores(query * temperature, key, None)
    out = attn.batch_to_head_dim(torch.bmm(probs, value))
    out = attn.to_out[1](attn.to_out[0](out))
    if input_ndim == 4:
        out = out.transpose(-1, -2).reshape(b, c, h, w)
    if attn.residual_connection:
        out = out + residual
    return query, key, value, out / attn.rescale_output_factor


class StyleID:
    def __init__(self, steps=50, gamma=0.75, tau=1.5, layers=(7, 8, 9, 10, 11), side=512, device=None):
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        self.device = device or ('mps' if torch.backends.mps.is_available() else
                                 'cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device != 'cpu' else torch.float32
        kw = dict(torch_dtype=self.dtype, variant='fp16' if self.dtype == torch.float16 else None)
        self.vae = AutoencoderKL.from_pretrained(MODEL, subfolder='vae', **kw).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(MODEL, subfolder='unet', **kw).to(self.device)
        tokenizer = CLIPTokenizer.from_pretrained(MODEL, subfolder='tokenizer')
        text_encoder = CLIPTextModel.from_pretrained(MODEL, subfolder='text_encoder', **kw).to(self.device)
        with torch.no_grad():  # unconditional (empty prompt) embedding: no text guidance
            ids = tokenizer([''], padding='max_length', max_length=tokenizer.model_max_length,
                            return_tensors='pt').input_ids.to(self.device)
            self.empty = text_encoder(ids)[0]
        self.scheduler = DDIMScheduler.from_pretrained(MODEL, subfolder='scheduler')
        self.scheduler.set_timesteps(steps)
        self.gamma, self.tau, self.side = gamma, tau, side

        # Self-attention of decoder layers 7-11 (12 layers: 3 per up block, the first block has none)
        self.mode, self.t = None, None
        self.store, self.inject = {}, {}
        for i in layers:
            attn = self.unet.up_blocks[i // 3].attentions[i % 3].transformer_blocks[0].attn1
            attn.register_forward_hook(self._hook(i))

    def _hook(self, name):
        def hook(module, inputs, output):
            if self.mode == 'record':
                q, k, v, _ = attention_op(module, inputs[0])
                self.store.setdefault(name, {})[self.t] = (q, k, v)
            elif self.mode == 'inject':
                q_c, k_s, v_s = self.inject[name][self.t]
                _, q_cs, _, _ = attention_op(module, inputs[0])
                q = q_c * self.gamma + q_cs * (1 - self.gamma)  # query preservation
                return attention_op(module, inputs[0], query=q, key=k_s, value=v_s, temperature=self.tau)[3]
        return hook

    def _encode(self, img):
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].to(self.device, self.dtype) / 127.5 - 1
        with torch.no_grad():
            return self.vae.encode(x).latent_dist.mode() * 0.18215

    def _decode(self, latent):
        with torch.no_grad():
            x = self.vae.decode(latent / 0.18215).sample
        x = ((x / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255).round()
        return Image.fromarray(x.astype(np.uint8))

    @torch.no_grad()
    def _invert(self, latent):
        """DDIM inversion, recording self-attention q/k/v at every timestep."""
        self.mode, self.store = 'record', {}
        timesteps = list(reversed(self.scheduler.timesteps))
        n = len(timesteps)
        for t in timesteps:
            self.t = int(t)
            eps = self.unet(latent, t, encoder_hidden_states=self.empty).sample
            a_t = self.scheduler.alphas_cumprod[max(0, int(t) - 1000 // n)].to(self.device, self.dtype)
            a_next = self.scheduler.alphas_cumprod[int(t)].to(self.device, self.dtype)
            latent = (latent - (1 - a_t).sqrt() * eps) * (a_next.sqrt() / a_t.sqrt()) + (1 - a_next).sqrt() * eps
        self.mode = None
        return latent, self.store

    def _prepare(self, img, square=False):
        img = img.convert('RGB')
        if square:  # centre crop
            s = min(img.size)
            img = img.crop(((img.width - s) // 2, (img.height - s) // 2, (img.width + s) // 2, (img.height + s) // 2))
            return img.resize((self.side, self.side), Image.LANCZOS)
        s = self.side / max(img.size)
        w, h = (round(img.width * s / 64) * 64, round(img.height * s / 64) * 64)
        return img.resize((w, h), Image.LANCZOS)

    @torch.no_grad()
    def __call__(self, content, style):
        """content, style: PIL images. Returns a PIL image with the content's aspect ratio (long side 512)."""
        zs, style_feats = self._invert(self._encode(self._prepare(style, square=True)))
        zc, content_feats = self._invert(self._encode(self._prepare(content)))
        # Content queries, style keys and values
        self.inject = {n: {t: (content_feats[n][t][0], style_feats[n][t][1], style_feats[n][t][2])
                           for t in content_feats[n]} for n in content_feats}
        # Initial latent: content noise with the style noise's channel statistics (AdaIN)
        z = (zc - zc.mean((2, 3), keepdim=True)) / (zc.std((2, 3), keepdim=True) + 1e-4) \
            * zs.std((2, 3), keepdim=True) + zs.mean((2, 3), keepdim=True)
        self.mode = 'inject'
        for t in self.scheduler.timesteps:
            self.t = int(t)
            eps = self.unet(z, t, encoder_hidden_states=self.empty).sample
            z = self.scheduler.step(eps, t, z).prev_sample
        self.mode, self.inject = None, {}
        return self._decode(z)

    def stylize_files(self, content_path, style_path):
        return self(Image.open(content_path), Image.open(style_path))
