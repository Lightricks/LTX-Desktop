"""The local enhancer's repeat block covers the reply only, never the prompt."""

from __future__ import annotations

import torch

from services.prompt_enhancer_pipeline.ltx_prompt_enhancer_pipeline import _reply_only_ngram_block


def _block(kwargs: dict[str, object], prompt: list[int], reply: list[int]) -> torch.Tensor:
    processor = _reply_only_ngram_block(dict(kwargs), len(prompt))["logits_processor"][0]  # type: ignore[index]
    return processor(torch.tensor([prompt + reply]), torch.zeros(1, 10))


def test_the_reply_may_copy_its_prompt_but_not_loop() -> None:
    # Seen on Gemma 4: an image's description in the prompt could not be copied, so "with
    # yellow ribbons" came back as "withyellow ribbons".
    prompt = [1, 2, 3, 4, 5]
    assert torch.isfinite(_block({"no_repeat_ngram_size": 3}, prompt, [1, 2, 3, 4])).all()
    # Inside the reply, 7 8 9 then 7 8 again: 9 would repeat a 3-gram.
    scores = _block({"no_repeat_ngram_size": 3}, prompt, [7, 8, 9, 7, 8])
    assert scores[0, 9] == -float("inf")
    assert torch.isfinite(scores[0, :9]).all()


def test_settings_without_a_block_pass_through() -> None:
    kwargs = {"do_sample": True, "temperature": 0.7}
    assert _reply_only_ngram_block(dict(kwargs), 5) == kwargs


class _Inputs(dict[str, torch.Tensor]):
    @property
    def input_ids(self) -> torch.Tensor:
        return self["input_ids"]

    def to(self, _device: object) -> "_Inputs":
        return self


class _WordTokenizer:
    """One token per word; id 0 is the alternative the fake model falls back to."""

    def __init__(self) -> None:
        self.words = ["<alt>"]

    def ids(self, text: str) -> list[int]:
        for word in text.split():
            if word not in self.words:
                self.words.append(word)
        return [self.words.index(word) for word in text.split()]

    def apply_chat_template(self, messages: list[dict[str, object]], **_: object) -> str:
        return " ".join(str(message["content"]) for message in messages)

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        return " ".join(self.words[int(i)] for i in ids)


class _Processor:
    def __init__(self) -> None:
        self.tokenizer = _WordTokenizer()

    def __call__(self, text: str, images: object, return_tensors: str) -> _Inputs:
        return _Inputs(input_ids=torch.tensor([self.tokenizer.ids(text)]))


class _GreedyModel:
    """Greedy decoding toward a planned reply, through the logits processors it is given."""

    device = torch.device("cpu")

    def __init__(self, processor: _Processor, plan: str) -> None:
        self._processor = processor
        self._plan = plan
        self.kwargs: dict[str, object] = {}

    def generate(self, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        self.kwargs = kwargs
        plan = self._processor.tokenizer.ids(self._plan)
        ids = input_ids
        processors = kwargs.get("logits_processor") or []
        for token in plan:
            scores = torch.zeros(1, len(self._processor.tokenizer.words))
            scores[0, token] = 10.0
            scores[0, 0] = 5.0
            for processor in processors:  # type: ignore[union-attr]
                scores = processor(ids, scores)
            ids = torch.cat([ids, scores.argmax(dim=-1, keepdim=True)], dim=1)
        return ids


class _Encoder:
    def __init__(self, plan: str) -> None:
        self.processor = _Processor()
        self.model = _GreedyModel(self.processor, plan)

    def _default_generation_kwargs(self) -> dict[str, object]:
        # Gemma 4 instruct: greedy with a 3-gram block.
        return {"do_sample": False, "no_repeat_ngram_size": 3, "max_new_tokens": 64}


def test_a_plain_enhance_keeps_a_quoted_line_from_the_prompt_but_breaks_a_loop() -> None:
    # Not an MSR script: an ordinary text-to-video Enhance whose prompt carries a spoken line.
    # The rewrite must copy the line word for word (transformers' own block, which counts the
    # prompt, cut it), and a loop inside the rewrite is still stopped.
    from services.prompt_enhancer_pipeline.ltx_prompt_enhancer_pipeline import _generate

    line = "the old sailor says we sail at dawn tomorrow"
    encoder = _Encoder(plan=f"{line} and waves , waves , waves , waves")
    reply = _generate(
        encoder,  # type: ignore[arg-type]
        [{"role": "user", "content": f"A harbour at night . {line}"}],
        None,
        seed=1,
    )

    assert reply.startswith(line)
    assert "no_repeat_ngram_size" not in encoder.model.kwargs
    assert reply.count("waves ,") < 3
    assert "<alt>" in reply
