"""Native frozen VLM backbones and aligned dual-view hidden-state extraction."""
from contextlib import ExitStack
from pathlib import Path
import torch
from data import digest, load_json

class QwenEncoder:
    def __init__(self, path, side, device):
        import torch
        from transformers import AutoProcessor, AutoConfig
        config = AutoConfig.from_pretrained(str(path), local_files_only=True)
        if config.model_type == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration as Model
        else:
            raise ValueError(f"Unsupported Qwen family: {config.model_type}")
        from PIL import Image

        self.torch, self.image = torch, Image
        self.side, self.device = side, device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use a CUDA-enabled environment.")
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        self.processor.tokenizer.padding_side = "right"
        # Load the original local backbone once, then call its multimodal body directly.
        kwargs = {"local_files_only": True, "attn_implementation": "sdpa",
                  "dtype": torch.bfloat16 if device == "cuda" else torch.float32}
        checkpoint = Model.from_pretrained(str(path), **kwargs)
        config = checkpoint.config
        self.model = checkpoint.model.eval()
        language = getattr(config, "text_config", config)
        if not hasattr(self.model, "language_model") or not hasattr(self.model.language_model, "layers"):
            raise RuntimeError("Expected Transformers 4.57.x native Qwen multimodal decoder at model.language_model.layers")
        num_layers = language.num_hidden_layers
        self.mid_layer = num_layers // 2
        self.image_id = config.image_token_id
        self.hidden_size = language.hidden_size
        del checkpoint
        self.model.to(device)
        self.system_markers = {
            name: self.processor.tokenizer.convert_tokens_to_ids(name)
            for name in ("<|im_start|>", "<|im_end|>", "<|vision_end|>")
        }

    def render(self, caption, has_image):
        content = [{"type": "image"}] if has_image else []
        content.append({"type": "text", "text": "\n" + caption})
        return self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=False)

    def activate_tensors(self, captions, images=None, include_spread=False):
        kwargs = {"images": images} if images is not None else {}
        inputs = self.processor(text=[self.render(item, images is not None) for item in captions],
                                padding=True, return_tensors="pt", **kwargs).to(self.device)
        mid_states = []

        def read_mid(_module, _inputs, output):
            mid_states.append(output[0] if isinstance(output, tuple) else output)

        # The 4.57 multimodal wrapper can drop the decoder's hidden_states field.
        decoder = self.model.language_model.layers[self.mid_layer - 1]
        hook = decoder.register_forward_hook(read_mid)
        try:
            output = self.model(**inputs, use_cache=False, return_dict=True)
        finally:
            hook.remove()
        if len(mid_states) != 1:
            raise RuntimeError("Expected exactly one forward pass through the selected decoder layer.")
        states = (mid_states[0], output.last_hidden_state)
        results = []
        for i in range(len(captions)):
            ids = inputs["input_ids"][i].tolist()
            start = max(index for index, token in enumerate(ids) if token == self.system_markers["<|im_start|>"])
            end = next(index for index in range(start + 1, len(ids))
                       if ids[index] == self.system_markers["<|im_end|>"])
            left = start + 1
            if images is not None:
                left = max(index for index in range(left, end)
                           if ids[index] == self.system_markers["<|vision_end|>"]) + 1
            visual = inputs["input_ids"][i] == self.image_id if images is not None else None
            if images is not None and not visual.any().item():
                raise RuntimeError("The processor did not install visual tokens.")
            layers = [layer[i] for layer in states]
            words = [block[left:end].float() for block in layers]
            pooled_visual = None
            if visual is not None:
                patches = [block[visual].float() for block in layers]
                pooled_visual = [patch.mean(0) for patch in patches]
                if include_spread:
                    pooled_visual.extend((patch.var(0, unbiased=False) + 1e-6).sqrt()
                                         for patch in patches)
            results.append((ids[left:end], words, pooled_visual))
        return results

    def images_for(self, rows):
        with ExitStack() as stack:
            images = []
            for row in rows:
                source = stack.enter_context(self.image.open(row["image"]))
                image = source.convert("RGB")
                image.thumbnail((self.side, self.side), self.image.Resampling.LANCZOS)
                images.append(image)
        return images


def aligned_caption_length(caption, pair_ids, plain_ids):
    suffix = 0
    for image_id, text_id in zip(reversed(pair_ids), reversed(plain_ids)):
        if image_id != text_id:
            break
        suffix += 1
    if suffix == 0:
        raise RuntimeError(f"No aligned caption tokens for {caption[:120]!r}")
    return suffix

class GlmEncoder:
    images_for = QwenEncoder.images_for

    def __init__(self, path, side, device):
        import torch
        from PIL import Image
        from transformers import Glm4vForConditionalGeneration, Glm4vProcessor

        self.torch, self.image = torch, Image
        self.side, self.device = side, device
        self.processor = Glm4vProcessor.from_pretrained(
            str(path), local_files_only=True, fix_mistral_regex=False,
        )
        self.tokenizer = self.processor.tokenizer
        if not self.tokenizer.is_fast:
            raise RuntimeError("GLM caption alignment requires the native fast tokenizer.")
        self.tokenizer.padding_side = "right"
        self.templates = {has_image: self._template(has_image) for has_image in (False, True)}

        checkpoint, info = Glm4vForConditionalGeneration.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
            dtype=torch.bfloat16 if device == "cuda" else torch.float32, output_loading_info=True,
        )
        missing = [name for name in info.get("missing_keys", ()) if name.startswith("model.")]
        if missing or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete GLM backbone checkpoint: {missing[:8]}")
        self.model = checkpoint.model.requires_grad_(False).eval().to(device)
        self.hidden_size = checkpoint.config.text_config.hidden_size
        self.mid_layer = checkpoint.config.text_config.num_hidden_layers // 2
        self.image_id = checkpoint.config.image_token_id
        if self.processor.image_token_id != self.image_id:
            raise ValueError("The GLM processor and model expect different image tokens.")

    def _template(self, has_image):
        marker = "DELTAREAD_ALIGNMENT_CAPTION_SLOT"
        content = [{"type": "image"}] if has_image else []
        content.append({"type": "text", "text": "\n" + marker})
        rendered = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False,
        )
        if rendered.count(marker) != 1:
            raise ValueError("GLM chat template lost the caption boundary.")
        return tuple(rendered.split(marker, 1))

class JanusEncoder:
    images_for = QwenEncoder.images_for

    def __init__(self, path, side, device):
        from PIL import Image
        import torch
        from transformers import JanusForConditionalGeneration, JanusProcessor

        self.torch, self.image = torch, Image
        self.side, self.device = side, device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = JanusProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        if not self.tokenizer.is_fast:
            raise RuntimeError("Janus needs its fast tokenizer to locate the description tokens.")
        self.tokenizer.padding_side = "right"
        self.prefixes = [self._template(with_image) for with_image in (False, True)]

        checkpoint, info = JanusForConditionalGeneration.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=self.dtype, output_loading_info=True,
        )
        fitted_prefixes = ("model.language_model.", "model.vision_model.", "model.aligner.")
        missing = [key for key in info.get("missing_keys", []) if key.startswith(fitted_prefixes)]
        if missing or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete Janus understanding checkpoint: {missing[:8]}")
        self.model = checkpoint.model.requires_grad_(False).eval()
        self.decoder = self.model.language_model.to(device)
        self.model.vision_model.to(device)
        self.model.aligner.to(device)
        self.hidden_size = self.decoder.config.hidden_size
        self.mid_layer = len(self.decoder.layers) // 2
        self.image_id = checkpoint.config.image_token_id
        self.image_count = self.model.vision_model.config.num_image_tokens
        if self.tokenizer.convert_tokens_to_ids(self.processor.image_token) != self.image_id:
            raise ValueError("Janus processor and checkpoint disagree on the image token ID.")

    def _template(self, with_image):
        slot = "DELTAREAD_JANUS_CAPTION_SLOT"
        content = [{"type": "image"}] if with_image else []
        content.append({"type": "text", "text": slot})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False,
        )
        if not prompt.endswith(slot) or prompt.count(slot) != 1:
            raise ValueError("Expected the native Janus template to finish with the user description.")
        # Match the caption boundary in the two views, regardless of preceding image tokens.
        return prompt.removesuffix(slot).rstrip() + "\n"

    def _prompts(self, captions, with_image):
        prefix = self.prefixes[with_image]
        texts = []
        for caption in captions:
            caption = caption.strip()
            if not caption or self.processor.image_token in caption:
                raise ValueError(f"Invalid Janus description: {caption[:80]!r}")
            texts.append(prefix + caption)
        raw = self.tokenizer(texts, add_special_tokens=True, return_offsets_mapping=True)
        positions = [[i for i, (left, right) in enumerate(offsets)
                      if right > left and right > len(prefix)] for offsets in raw["offset_mapping"]]
        if not all(positions):
            raise ValueError("A Janus description has no text tokens.")
        return texts, raw["input_ids"], positions

class AllLayerViews:
    def pool(self, inputs, positions, layers, visual=False):
        inputs = inputs.to(self.device)
        masks = inputs["input_ids"] == self.image_id if visual else None
        if visual and not masks.any(dim=1).all().item():
            raise ValueError("An image view has no visual tokens.")
        spans = [torch.as_tensor(indices, device=self.device) for indices in positions]
        decoder = self.model.language_model.layers
        hidden = {}

        def record(layer, states):
            text = torch.stack([state[indices].float().mean(0) for state, indices in zip(states, spans)])
            images = (torch.stack([state[mask].float().mean(0) for state, mask in zip(states, masks)])
                      if visual else None)
            hidden[layer] = text, images

        def hook(layer):
            def capture(_module, _inputs, states):
                record(layer, states[0] if isinstance(states, tuple) else states)
            return capture

        with ExitStack() as hooks:
            for layer in layers:
                if layer < len(decoder):
                    handle = decoder[layer - 1].register_forward_hook(hook(layer))
                    hooks.callback(handle.remove)
            final = self.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            if len(decoder) in layers:
                record(len(decoder), final)
        text = torch.stack([hidden[layer][0] for layer in layers], dim=1)
        images = torch.stack([hidden[layer][1] for layer in layers], dim=1) if visual else None
        return text, images

    def study_features(self, captions, images, layers, include_gray=True):
        joint, joint_positions, joint_ids = self.prepare_view(captions, images)
        pure, pure_positions, pure_ids = self.prepare_view(captions, None)
        lengths = [aligned_caption_length(caption, paired, plain)
                   for caption, paired, plain in zip(captions, joint_ids, pure_ids)]
        jpos = [pos[-n:] for pos, n in zip(joint_positions, lengths)]
        ppos = [pos[-n:] for pos, n in zip(pure_positions, lengths)]
        text, visual = self.pool(joint, jpos, layers, visual=True)
        pure_text, _ = self.pool(pure, ppos, layers)
        result = dict(joint=text, visual=visual, pure=pure_text, raw=text - pure_text)
        return result



class JanusAllLayers(AllLayerViews, JanusEncoder):
    def prepare_view(self, captions, images):
        with_image = images is not None
        texts, raw_ids, positions = self._prompts(captions, with_image)
        encoded = self.processor(text=texts, images=images, padding=True, return_tensors="pt",
                                 add_special_tokens=True)
        image_tokens = (encoded["input_ids"] == self.image_id).sum(dim=1)
        if not (image_tokens == (self.image_count if with_image else 0)).all().item():
            raise ValueError("Janus image token count differs from its vision config.")
        if with_image:
            encoded["pixel_values"] = encoded["pixel_values"].to(self.dtype)
        starts, tokens = align_processor_positions(encoded, raw_ids, positions)
        return encoded, starts, tokens


class GlmAllLayers(AllLayerViews, GlmEncoder):
    def prepare_view(self, captions, images):
        with_image = images is not None
        prefix, suffix = self.templates[with_image]
        texts = [prefix + caption + suffix for caption in captions]
        raw = self.tokenizer(texts, return_offsets_mapping=True, add_special_tokens=False)
        kwargs = {"images": images} if with_image else {}
        encoded = self.processor(text=texts, padding=True, add_special_tokens=False,
                                 return_tensors="pt", **kwargs)
        positions = [[j for j, (left, right) in enumerate(offsets)
                      if right > max(left, len(prefix)) and left < len(prefix) + len(caption)]
                     for caption, offsets in zip(captions, raw["offset_mapping"])]
        actual = (encoded["input_ids"] == self.image_id).sum(dim=1)
        expected = (encoded["image_grid_thw"].prod(dim=1) //
                    self.processor.image_processor.merge_size**2 if with_image else torch.zeros_like(actual))
        if not (actual == expected).all().item() or (with_image and not (expected > 0).all().item()):
            raise ValueError("GLM image token count differs from its image grid.")
        starts, tokens = align_processor_positions(encoded, raw["input_ids"], positions)
        return encoded, starts, tokens


def align_processor_positions(encoded, raw_ids, positions):
    output_positions, token_ids = [], []
    for i, raw_pos in enumerate(positions):
        active = encoded["input_ids"][i][encoded["attention_mask"][i].bool()].tolist()
        shift = len(active) - len(raw_ids[i])
        adjusted = [j + shift for j in raw_pos]
        tokens = [raw_ids[i][j] for j in raw_pos]
        if (not adjusted or adjusted[0] < 0 or adjusted[-1] >= len(active)
                or [active[j] for j in adjusted] != tokens):
            raise ValueError("The caption tokens cannot be aligned after image expansion.")
        output_positions.append(adjusted)
        token_ids.append(tokens)
    return output_positions, token_ids

TYPES = dict(qwen=("qwen3_vl",), janus=("janus",), glm=("glm4v",))
ASSETS = {".json", ".safetensors", ".jinja", ".txt", ".bin", ".model", ".py"}

def detect_family(path):
    kind = load_json(Path(path) / "config.json").get("model_type")
    for family, types in TYPES.items():
        if kind in types or (family == "janus" and kind == "multi_modality"):
            return family
    raise ValueError(f"Unsupported model_type: {kind}; supported: Qwen3-VL, native Janus, GLM4V.")


def model_info(path, family):
    path = Path(path).resolve()
    original = load_json(path / "config.json")
    native = path
    if family == "janus" and original.get("model_type") == "multi_modality":
        native = path / ".deltaread_safetensors"
        # Reuse the user's previously converted native checkpoint without moving it.
        if not (native / "config.json").is_file():
            converted = [child for child in path.iterdir()
                         if child.is_dir() and (child / "config.json").is_file()
                         and load_json(child / "config.json").get("model_type") == "janus"]
            if len(converted) == 1:
                native = converted[0]
            elif len(converted) > 1:
                raise ValueError("Several native Janus checkpoints found; select --model explicitly.")
        if not (native / "config.json").is_file():
            raise FileNotFoundError(
                f"{path} uses the original Janus model format. Provide your existing native "
                "Transformers SafeTensors directory via --model, or place that checkpoint "
                f"at {native}."
            )
    config = load_json(native / "config.json")
    if config.get("model_type") not in TYPES[family]:
        raise ValueError(f"{native}: expected model_type={TYPES[family]}, got {config.get('model_type')}.")
    if config.get("quantization_config"):
        raise ValueError("Use original non-quantized SafeTensors weights; Q/V adapter requires Linear layers.")
    language = config.get("text_config") or config
    depth, width = int(language["num_hidden_layers"]), int(language["hidden_size"])
    if depth < 3 or width < 2:
        raise ValueError(f"{native}: invalid language decoder dimensions {depth}x{width}.")
    if native != path and int(original["language_config"]["num_hidden_layers"]) != depth:
        raise ValueError("Native Janus depth differs from the named original Janus checkpoint.")
    index = native / "model.safetensors.index.json"
    weights = set(load_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not weights or any(not (native / name).is_file() for name in weights):
        raise FileNotFoundError(f"Missing SafeTensors shards in {native}.")
    files = sorted(p for p in native.iterdir() if p.is_file() and p.suffix in ASSETS)
    stamp = digest([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    vision = config.get("vision_config") or config.get("img_processor") or {}
    result = dict(family=family, requested=str(path), checkpoint=str(native), stamp=stamp,
                model_type=config["model_type"], depth=depth, width=width,
                text_model_type=language.get("model_type"),
                vision_model_type=vision.get("model_type") or vision.get("name"),
                vision_depth=vision.get("num_hidden_layers", vision.get("depth")),
                decoder_path="model.language_model.layers",
                vision_metadata={key: vision[key] for key in
                                 ("image_size", "patch_size", "spatial_merge_size", "num_image_tokens")
                                 if key in vision})
    return result


def load_encoder(info, device, side=336, cfg=None):
    family = info["family"]
    model_class = dict(qwen=QwenEncoder, janus=JanusAllLayers, glm=GlmAllLayers)[family]
    obj = model_class(info["checkpoint"], side, device)
    decoder = obj.model.language_model
    if (len(decoder.layers), obj.hidden_size) != (info["depth"], info["width"]):
        raise ValueError("Local language-decoder module dimensions do not match config.json.")
    obj.model.eval().requires_grad_(False)
    if family in ("janus","glm"):
        decoder.config._attn_implementation="sdpa"
        for layer in decoder.layers:
            if hasattr(layer.self_attn,"config"):
                layer.self_attn.config._attn_implementation="sdpa"
    vision_modules = {name: type(module).__name__ for name, module in obj.model.named_children()
                      if name in ("visual", "vision_model", "aligner", "vision_tower",
                                  "multi_modal_projector", "vision_embed_tokens")}
    analysis = dict(info, observed_decoder_class=type(decoder).__name__,
                    observed_layer_class=type(decoder.layers[0]).__name__,
                    observed_layers=len(decoder.layers),
                    observed_vision_modules=vision_modules,
                    observed_image_token_id=int(obj.image_id))
    print(f"{family}: {analysis['observed_decoder_class']} "
          f"{analysis['observed_layers']} x {info['width']} | "
          f"vision={info['vision_model_type']} | image_token={obj.image_id}", flush=True)
    return obj, analysis
