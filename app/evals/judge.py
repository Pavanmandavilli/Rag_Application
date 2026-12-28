"""Adapt the configured application providers to RAGAS single-turn metrics."""

import asyncio
import os
from math import isfinite

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from langchain_core.embeddings import Embeddings
from langchain_core.outputs import Generation, LLMResult
from ragas import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import BaseRagasLLM
from ragas.metrics import AnswerCorrectness, AnswerRelevancy, Faithfulness
from ragas.run_config import RunConfig

from app.llm.base import LLMProvider


class JudgeLLM(BaseRagasLLM):
    def __init__(self, provider: LLMProvider, config: RunConfig):
        super().__init__(run_config=config)
        self.provider = provider

    def is_finished(self, response: LLMResult) -> bool:
        return all(item.text.strip() for item in response.generations[0])

    def generate_text(self, *args, **kwargs):
        return asyncio.run(self.agenerate_text(*args, **kwargs))

    async def agenerate_text(
        self, prompt, n=1, temperature=None, stop=None, callbacks=None
    ) -> LLMResult:
        messages = [{"role": "user", "content": prompt.to_string()}]
        generations = []
        for _ in range(n):
            response = await self.provider.generate(
                messages,
                temperature=self.get_temperature(n) if temperature is None else temperature,
            )
            generations.append(Generation(text=response))
        return LLMResult(generations=[generations])


class RagasJudge:
    def __init__(self, provider: LLMProvider, embeddings: Embeddings, timeout: float):
        config = RunConfig(timeout=timeout, max_retries=1)
        llm = JudgeLLM(provider, config)
        vectors = LangchainEmbeddingsWrapper(embeddings)
        self.metrics = [
            Faithfulness(llm=llm),
            AnswerRelevancy(llm=llm, embeddings=vectors),
            AnswerCorrectness(llm=llm, embeddings=vectors),
        ]
        for metric in self.metrics:
            metric.init(config)
        self.timeout = timeout

    async def score(self, question: str, answer: str, reference: str, context: str):
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            reference=reference,
            retrieved_contexts=[context],
        )
        scores, errors = {}, {}
        for metric in self.metrics:
            try:
                value = float(await metric.single_turn_ascore(sample, timeout=self.timeout))
                if not isfinite(value):
                    raise ValueError("undefined score")
                scores[metric.name] = value
            except Exception as exc:
                # Provider exceptions may contain prompts, raw responses or API keys.
                errors[metric.name] = type(exc).__name__
        return scores, errors
