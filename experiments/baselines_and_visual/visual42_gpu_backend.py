"""Offline Qwen3-VL GPU generation without evaluation references."""

import hashlib
from pathlib import Path
import time


def load_backend(model_path, image_root):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 support is required")
    if transformers.__version__ != "4.57.3" or str(torch.__version__) != "2.5.1+cu124":
        raise RuntimeError("Use the already accepted torch 2.5.1+cu124 / transformers 4.57.3 environment")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa").eval()
    torch.cuda.synchronize()
    profile = dict(load_s=time.perf_counter() - started, torch=str(torch.__version__),
        transformers=transformers.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        gpu_total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
        load_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        load_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)

    def generate(request):
        path = (Path(image_root) / request["image_ref"]).resolve()
        if not path.is_relative_to(Path(image_root).resolve()):
            raise ValueError("Image path escapes prepared inputs")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != request["image_sha256"]:
                raise ValueError("Image hash mismatch")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with Image.open(path) as image:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image.convert("RGB")},
                {"type": "text", "text": request["question"] + "\nAnswer with a short phrase only."}]}]
            batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to("cuda:0")
        if not batch["pixel_values"].numel() or not batch["image_grid_thw"].numel():
            raise ValueError("Missing actual image tensors")
        torch.cuda.synchronize()
        prepared = time.perf_counter()
        input_tokens = batch["input_ids"].shape[1]
        with torch.inference_mode():
            tokens = model.generate(**batch, max_new_tokens=32, do_sample=False,
                temperature=None, top_p=None, top_k=None)[0, input_tokens:]
        response = processor.decode(tokens, skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return dict(response=response, prepare_s=prepared - started,
            generation_s=time.perf_counter() - prepared, input_tokens=int(input_tokens),
            output_tokens=int(tokens.numel()), hit_token_limit=int(tokens.numel()) == 32,
            pixel_values_shape=list(batch["pixel_values"].shape), image_grid_thw=batch["image_grid_thw"].tolist(),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)

    return generate, profile
