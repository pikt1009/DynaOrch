from wmsched_llm.backends.transformers_backend import TransformersBackend


class _Shape:
    def __init__(self, *dimensions):
        self._dimensions = dimensions

    def __getitem__(self, index):
        return self._dimensions[index]


class _Tokens:
    def __init__(self, values):
        self.values = values
        self.shape = _Shape(1, len(values))

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _Tokens(self.values[item])
        return self.values[item]


class _Outputs:
    def __init__(self, values):
        self.row = _Tokens(values)
        self.shape = _Shape(1, len(values))

    def __getitem__(self, index):
        assert index == 0
        return self.row


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class _Torch:
    @staticmethod
    def no_grad():
        return _NoGrad()


class _Batch(dict):
    def __init__(self):
        super().__init__(input_ids=_Tokens([10, 11]))

    @property
    def input_ids(self):
        return self["input_ids"]

    def to(self, device):
        return self


class _ChatTokenizer:
    eos_token_id = 0
    chat_template = "fixture"

    def __init__(self):
        self.template_call = None

    def __call__(self, prompt, return_tensors):
        raise AssertionError("raw tokenization must not bypass the chat template")

    def apply_chat_template(self, messages, **kwargs):
        self.template_call = (messages, kwargs)
        return _Batch()

    def decode(self, tokens, skip_special_tokens):
        return "4"


class _Model:
    def __init__(self):
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return _Outputs([10, 11, 4])


def test_generate_applies_non_thinking_chat_template_and_deterministic_decoding():
    backend = object.__new__(TransformersBackend)
    backend.device = "cpu"
    backend._torch = _Torch()
    backend.tokenizer = _ChatTokenizer()
    backend.model = _Model()

    result = backend.generate("What is 2 plus 2?", max_new_tokens=8, temperature=0.0)

    messages, template_kwargs = backend.tokenizer.template_call
    assert messages == [{"role": "user", "content": "What is 2 plus 2?"}]
    assert template_kwargs["enable_thinking"] is False
    assert template_kwargs["add_generation_prompt"] is True
    assert template_kwargs["tokenize"] is True
    assert template_kwargs["return_dict"] is True
    assert backend.model.generate_kwargs["do_sample"] is False
    assert backend.model.generate_kwargs["temperature"] is None
    assert backend.model.generate_kwargs["top_p"] is None
    assert backend.model.generate_kwargs["top_k"] is None
    assert result["response"] == "4"
