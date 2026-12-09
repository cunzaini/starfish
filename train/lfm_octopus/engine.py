from dataclasses import dataclass, replace
from functools import wraps
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Lfm2VlForConditionalGeneration

MODEL = "LiquidAI/LFM2.5-VL-450M"
METHODS = ("No action", "AvisC", "VCD", "M3ID", "ICD", "MFCD")
ICD_PREFIX = "You are a confused observer who tends to make mistakes. "
MAX_TOKENS = 64


class Eye(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 128),
                                  nn.GELU(), nn.Linear(128, len(METHODS)))

    def forward(self, hidden):
        return self.head(hidden.float())


@dataclass
class Prompt:
    embeds: torch.Tensor
    mask: torch.Tensor
    image_mask: torch.Tensor


@dataclass
class State:
    cache: object = None
    suffix_length: int = -1


def allow_cached_chunks(convolution):
    """Extend Lfm2ShortConv's one-token cache path to a contiguous suffix."""
    original = convolution.forward

    @wraps(original)
    def forward(hidden_states, past_key_values=None, cache_position=None, attention_mask=None):
        has_prefix = (attention_mask is not None
                      and attention_mask.shape[-1] > hidden_states.shape[1])
        if past_key_values is None or hidden_states.shape[1] == 1 or not has_prefix:
            return original(hidden_states, past_key_values, cache_position, attention_mask)
        b, c, x = convolution.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        state = past_key_values.conv_cache[convolution.layer_idx]
        window = torch.cat((state[..., 1:], b * x), dim=-1)
        state.copy_(window[..., -convolution.L_cache:])
        out = F.conv1d(window, convolution.conv.weight, convolution.conv.bias,
                       groups=convolution.conv.groups)
        return convolution.out_proj((c * out).transpose(-1, -2).contiguous())

    convolution.forward = forward


class Decoder:
    model_id = MODEL
    model_class = Lfm2VlForConditionalGeneration
    language_attribute = "language_model"
    chat_options = {}
    attention_backend = "eager"

    def __init__(self, device="cuda", model_path=None):
        self.device = torch.device(device)
        self.dtype = torch.float32
        if self.device.type == "cuda":
            supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            self.dtype = torch.bfloat16 if supports_bf16 else torch.float16
        model_path = model_path or self.model_id
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"
        self.model = self.model_class.from_pretrained(
            model_path, dtype=self.dtype, attn_implementation="sdpa"
        ).to(self.device).eval().requires_grad_(False)
        self.language = getattr(self.model.model, self.language_attribute)
        self.embedding = self.model.get_input_embeddings()
        eos = self.model.generation_config.eos_token_id
        self.eos = tuple(eos) if isinstance(eos, list) else (eos,)
        if any(token is None for token in self.eos):
            self.eos = (self.processor.tokenizer.eos_token_id,)
        self.hidden_size = self.model.config.text_config.hidden_size
        betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (.005 - .00001) + .00001
        self.vcd_signal = float((1 - betas).cumprod(0)[500])
        self.configure_model()

    def configure_model(self):
        for layer in self.language.layers:
            if not layer.is_attention_layer:
                allow_cached_chunks(layer.conv)

    def batch(self, images, questions, seeds):
        return ImageBatch(self, images, questions, seeds)

    def tokenize_prompt(self, images, questions):
        chats = []
        for image, question in zip(images, questions, strict=True):
            content = [{"type": "text", "text": question}]
            if image is not None:
                content.insert(0, {"type": "image", "image": image})
            chats.append([{"role": "user", "content": content}])
        return self.processor.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", padding=True, **self.chat_options,
        ).to(self.device)

    def image_features(self, inputs, pixels=None):
        if pixels is None:
            pixels = inputs.pixel_values.to(self.dtype)
        return torch.cat(self.model.get_image_features(
            pixel_values=pixels, spatial_shapes=inputs.spatial_shapes,
            pixel_attention_mask=inputs.pixel_attention_mask
        ).pooler_output)

    def prompt(self, inputs, features=None):
        embeds = self.embedding(inputs.input_ids)
        image_mask = inputs.input_ids.eq(self.model.config.image_token_id)
        if features is not None:
            expanded = self.model.model.get_placeholder_mask(inputs.input_ids, embeds, features)
            embeds = embeds.masked_scatter(expanded, features.to(embeds.dtype))
        return Prompt(embeds, inputs.attention_mask, image_mask)

    def vcd_pixels(self, inputs, seeds):
        pixels = inputs.pixel_values.float()
        noise = torch.zeros_like(pixels)
        offset = 0
        counts = inputs.input_ids.eq(self.model.config.image_token_id).sum(dim=1).tolist()
        shapes = inputs.spatial_shapes.tolist()
        merge = self.model.config.downsample_factor
        for image_tokens, seed in zip(counts, seeds, strict=True):
            if image_tokens == 0:
                raise ValueError("VCD requires an image in each chat")
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            end = offset
            tokens = 0
            for height, width in shapes[offset:]:
                end += 1
                tokens += (height // merge) * (width // merge)
                if tokens >= image_tokens:
                    break
            if tokens != image_tokens:
                raise ValueError(f"Image tokens and processor tiles differ: {tokens}, {image_tokens}")
            for tile in range(offset, end):
                length = int(inputs.pixel_attention_mask[tile].sum())
                noise[tile, :length] = torch.randn(
                    (length, pixels.shape[-1]), device=self.device, generator=generator,
                )
            offset = end
        return self.diffuse(pixels, noise)

    def diffuse(self, pixels, noise):
        return (math.sqrt(self.vcd_signal) * pixels + math.sqrt(1 - self.vcd_signal) * noise).to(self.dtype)

    def position_ids(self, prompt, mask, width):
        return (mask.cumsum(-1) - 1).clamp_min(0)[:, -width:]

    def forward(self, prompt, suffix, state=None, attention=False):
        start = 0 if state is None else state.suffix_length
        cache = None if state is None else state.cache
        if cache is None or suffix.shape[1] <= start:
            start = 0
            cache = None
        embeds = self.embedding(suffix[:, start:])
        if cache is None:
            embeds = torch.cat((prompt.embeds, embeds), dim=1)
        mask = torch.cat((prompt.mask, torch.ones_like(suffix)), dim=1)
        positions = self.position_ids(prompt, mask, embeds.shape[1])
        config = self.language.config
        previous_backend = config._attn_implementation
        if attention:
            config._attn_implementation = self.attention_backend
        try:
            result = self.language(
                inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                past_key_values=cache, use_cache=state is not None,
                output_attentions=attention,
            )
        finally:
            if attention:
                config._attn_implementation = previous_backend
        if state is not None:
            state.cache = result.past_key_values
            state.suffix_length = suffix.shape[1]
        return result

    @torch.no_grad()
    def features(self, batch, token_lists):
        lengths = [len(tokens) for tokens in token_lists]
        tokens = torch.full((len(lengths), max(lengths) - 1), self.eos[0], device=self.device)
        for row, sequence in enumerate(token_lists):
            if len(sequence) > 1:
                tokens[row, :len(sequence)-1] = torch.as_tensor(sequence[:-1], device=self.device)
        prompt = batch.get("original")
        hidden = self.forward(prompt, tokens).last_hidden_state
        return hidden[:, prompt.embeds.shape[1]-1:].half().cpu()


def frequency_images(image, device):
    rgb = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).to(device)
    ny, nx = rgb.shape[-2:]
    ys = torch.fft.fftfreq(ny, device=device) * ny
    xs = torch.fft.rfftfreq(nx, device=device) * nx
    radial_sq = ys[:, None].square() + xs[None, :].square()
    radius = math.hypot(ny / 2, nx / 2)
    low_mask = torch.exp(-radial_sq / (2 * (.9 * radius) ** 2))
    high_mask = -torch.expm1(-radial_sq / (2 * (.1 * radius) ** 2))
    spectrum = torch.fft.rfft2(rgb.contiguous())
    filtered_images = []
    for mask in (low_mask, high_mask):
        filtered = torch.fft.irfft2(spectrum * mask, s=(ny, nx)).abs()
        filtered -= filtered.amin(dim=(-2, -1), keepdim=True)
        extent = filtered.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        filtered = (255 * filtered / extent).clamp_(0, 255).to(torch.uint8)
        filtered_images.append(Image.fromarray(filtered.permute(1, 2, 0).contiguous().cpu().numpy()))
    return filtered_images


class ImageBatch:
    def __init__(self, decoder, images, questions, seeds):
        self.decoder = decoder
        self.images = images
        self.questions = questions
        self.seeds = seeds
        self.source = None
        self.visual = None
        self.prompts = {}

    @torch.no_grad()
    def get(self, branch):
        if branch in self.prompts:
            return self.prompts[branch]
        model = self.decoder
        if branch == "m3id":
            inputs = model.tokenize_prompt([None] * len(self.images), self.questions)
            self.prompts[branch] = model.prompt(inputs)
            return self.prompts[branch]
        if self.source is None:
            self.source = model.tokenize_prompt(self.images, self.questions)
        if branch == "vcd":
            pixels = model.vcd_pixels(self.source, self.seeds)
            self.prompts[branch] = model.prompt(self.source, model.image_features(self.source, pixels))
        elif branch in ("low", "high"):
            pairs = [frequency_images(image, model.device) for image in self.images]
            for name, images in zip(("low", "high"), zip(*pairs, strict=True), strict=True):
                inputs = model.tokenize_prompt(images, self.questions)
                self.prompts[name] = model.prompt(inputs, model.image_features(inputs))
        else:
            if self.visual is None:
                self.visual = model.image_features(self.source)
            inputs = self.source
            if branch == "icd":
                inputs = model.tokenize_prompt(self.images, [ICD_PREFIX + q for q in self.questions])
            if branch not in ("original", "icd"):
                raise ValueError(f"Unexpected branch {branch}")
            self.prompts[branch] = model.prompt(inputs, self.visual)
        return self.prompts[branch]


def blind_prompt(prompt, attention):
    if not attention:
        raise RuntimeError("LFM eager attention returned no attention matrices for AvisC")
    scores = torch.stack([layer[:, :, -1].float().mean(dim=1) for layer in attention if layer is not None], dim=1)
    image_mask = F.pad(prompt.image_mask, (0, scores.shape[-1] - prompt.image_mask.shape[-1]))
    importance = (scores * image_mask[:, None]).sum(-1)
    values, order = importance.sort(descending=True, dim=1)
    count = (values.cumsum(1) < .5 * values.sum(1, keepdim=True)).sum(1) + 1
    rank = order.argsort(dim=1)
    layers = rank < count[:, None]
    image_scores = (scores * layers[:, :, None]).sum(1)[:, :prompt.image_mask.shape[1]] / count[:, None]
    num_image = prompt.image_mask.sum(1, keepdim=True).clamp_min(1)
    mean = (image_scores * prompt.image_mask).sum(1, keepdim=True) / num_image
    variance = (((image_scores - mean).square() * prompt.image_mask).sum(1, keepdim=True)
                / (num_image - 1).clamp_min(1))
    remove = prompt.image_mask & (image_scores < mean + .99 * variance.sqrt())
    return replace(prompt, embeds=prompt.embeds.masked_fill(remove[..., None], 0))


def jsd_weight(original_logp, other):
    other_logp = other.log_softmax(dim=-1)
    mix = torch.logaddexp(original_logp, other_logp) - math.log(2)
    jsd = .5 * (original_logp.exp() * (original_logp - mix)
                + other_logp.exp() * (other_logp - mix)).sum(-1, keepdim=True)
    return (-jsd).exp()


@torch.no_grad()
def generate(batch, action, *, eye=None, seed=0, sample=False, max_tokens=MAX_TOKENS):
    decoder = batch.decoder
    original = batch.get("original")
    device = decoder.device
    batch_size = original.mask.shape[0]
    suffix = torch.empty((batch_size, 0), dtype=torch.long, device=device)
    states = {name: State() for name in ("original", "avisc", "vcd", "m3id", "icd", "low", "high")}
    blind = None
    ends = [None] * batch_size
    actions = []
    generator = torch.Generator(device=device).manual_seed(seed)
    if action == "mixed":
        schedule = torch.randint(len(METHODS), (max_tokens,), generator=generator, device=device).tolist()
    forced = isinstance(action, int) or action == "mixed"
    for step in range(max_tokens):
        selected = schedule[step] if action == "mixed" else action
        active = {selected} if forced else None
        need_attention = blind is None and (active is None or 1 in active)
        result = decoder.forward(original, suffix, states["original"], attention=need_attention)
        hidden = result.last_hidden_state[:, -1]
        raw = decoder.model.lm_head(hidden).float()
        if forced:
            action_ids = torch.full((batch_size,), selected, device=device, dtype=torch.long)
        else:
            action_ids = eye(hidden).argmax(-1)
            active = {choice for choice, end in zip(action_ids.tolist(), ends, strict=True) if end is None}
        if 1 in active and blind is None:
            blind = blind_prompt(original, result.attentions)

        scores = raw.clone()
        plausible = raw >= raw.amax(-1, keepdim=True) + math.log(.1)
        for method in sorted(active - {0}):
            if method == 5:
                negatives = {}
                for name in ("high", "low"):
                    branch = decoder.forward(batch.get(name), suffix, states[name])
                    negatives[name] = decoder.model.lm_head(branch.last_hidden_state[:, -1]).float()
                logp = raw.log_softmax(-1)
                high, low = negatives["high"], negatives["low"]
                method_scores = raw + jsd_weight(logp, high) * (raw - high) + jsd_weight(logp, low) * (raw - low)
                entropy = -(logp.exp() * logp).sum(-1, keepdim=True)
                threshold = (-torch.expm1(-entropy)).clamp_min(1e-8)
                method_mask = raw >= raw.amax(-1, keepdim=True) + threshold.log()
            else:
                name = METHODS[method].lower()
                negative = blind if method == 1 else batch.get(name)
                branch = decoder.forward(negative, suffix, states[name])
                logits = decoder.model.lm_head(branch.last_hidden_state[:, -1]).float()
                alpha = math.expm1(.02 * (step + 1)) if method == 3 else 1.
                method_scores = raw + alpha * (raw - logits)
                method_mask = plausible
            scores = torch.where(action_ids[:, None] == method, method_scores.masked_fill(~method_mask, -torch.inf), scores)

        if sample:
            sorted_logits, indices = (scores / .8).sort(dim=-1, descending=True)
            probability = sorted_logits.softmax(-1)
            keep = probability.cumsum(-1) - probability <= .9
            sampled = torch.multinomial(probability * keep, 1, generator=generator)
            token = indices.gather(1, sampled).squeeze(1)
        else:
            token = scores.argmax(-1)
        suffix = torch.cat((suffix, token[:, None]), dim=1)
        actions.append(action_ids)
        for row, token_id in enumerate(token.tolist()):
            if ends[row] is None and (token_id in decoder.eos or step + 1 == max_tokens):
                ends[row] = step + 1
        if all(end is not None for end in ends):
            break

    tokens = suffix.tolist()
    action_rows = torch.stack(actions, dim=1).tolist()
    token_lists = [row[:end] for row, end in zip(tokens, ends, strict=True)]
    captions = decoder.processor.tokenizer.batch_decode(token_lists, skip_special_tokens=True)
    return [{"tokens": ids, "actions": route[:end], "caption": caption.strip()}
            for ids, route, end, caption in zip(token_lists, action_rows, ends, captions, strict=True)]
