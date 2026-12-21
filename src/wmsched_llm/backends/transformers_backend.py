"""Transformers inference backend loaded only on an execution host."""

import time
import math
from typing import Dict, Sequence


def summarize_token_scores(scores: Sequence, vocab_size: int) -> Dict[str, float]:
    """Summarize generated-token uncertainty without retaining full logits."""
    if vocab_size <= 1:
        raise ValueError("vocab_size must exceed one")
    if not scores:
        return {"mean_normalized_entropy": 0.0, "mean_confidence": 0.0}
    entropies = []
    confidences = []
    normalizer = math.log(vocab_size)
    for score in scores:
        log_probabilities = score.float().log_softmax(dim=-1)
        probabilities = log_probabilities.exp()
        entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
        confidence = probabilities.max(dim=-1).values.mean()
        entropies.append(float((entropy / normalizer).item()))
        confidences.append(float(confidence.item()))
    return {
        "mean_normalized_entropy": sum(entropies) / len(entropies),
        "mean_confidence": sum(confidences) / len(confidences),
    }


class TransformersBackend:
    """Simple transformers inference."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        model_id: str | None = None,
        revision: str = "unknown",
        quantization: str = "unknown",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.model_id = model_id or model_path
        self.revision = revision
        self.quantization = quantization
        self.device = device
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        if device == "cpu":
            self.model = self.model.to(device)

    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> Dict:
        """Generate response."""
        if getattr(self.tokenizer, "chat_template", None):
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        if self.device == "cuda":
            self._torch.cuda.synchronize()
        started = time.perf_counter()
        sampling = temperature > 0
        with self._torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=sampling,
                temperature=temperature if sampling else None,
                top_p=1.0 if sampling else None,
                top_k=0 if sampling else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000

        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        return {
            "response": response,
            "input_tokens": inputs.input_ids.shape[1],
            "output_tokens": outputs.shape[1] - inputs.input_ids.shape[1],
            "inference_latency_ms": latency_ms,
        }

    def probe(self, prompt: str, max_new_tokens: int = 20) -> Dict:
        """Generate a short greedy prefix with token-level uncertainty summaries."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if getattr(self.tokenizer, "chat_template", None):
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        started = time.perf_counter()
        with self._torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000
        generated = outputs.sequences[0][inputs.input_ids.shape[1] :]
        statistics = summarize_token_scores(
            outputs.scores, int(getattr(self.tokenizer, "vocab_size", 0))
        )
        return {
            "response": self.tokenizer.decode(generated, skip_special_tokens=True),
            "input_tokens": int(inputs.input_ids.shape[1]),
            "output_tokens": int(generated.shape[0]),
            "inference_latency_ms": latency_ms,
            **statistics,
        }
