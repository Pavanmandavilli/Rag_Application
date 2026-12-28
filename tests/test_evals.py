"""Offline tests for the evaluation runner and RAGAS provider integration."""

import json
from importlib.util import find_spec
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from langchain_core.embeddings import Embeddings

from app.agents.agents import AnswerAgent, CheckerAgent, RouterAgent
from app.agents.orchestrator import Orchestrator
from app.core.config import Settings
from app.evals.metrics import retrieval_metrics
from app.evals.runner import EvalCase, RecordingRetriever, evaluate, load_cases
from app.schemas.models import Citation, RetrievedChunk
from app.utils.progress import ProgressBus


def chunk(page, document="a.pdf"):
    return RetrievedChunk(
        document_id=uuid4(), document=document, page=page, chunk_index=0,
        content="The sky is blue.", score=1.0, vector_score=1.0,
    )


class MetricsTests(TestCase):
    def test_ranks_and_duplicate_pages(self):
        expected = [Citation(document="a.pdf", page=i) for i in (1, 2)]
        ranked = [chunk(1, "b.pdf"), chunk(1), chunk(1), chunk(2)]
        scores = retrieval_metrics(ranked, expected, 3)
        self.assertAlmostEqual(scores["precision@3"], 1 / 3)
        self.assertEqual(scores["recall@3"], 0.5)
        self.assertEqual(scores["reciprocal_rank@3"], 0.5)
        self.assertAlmostEqual(scores["ndcg@3"], 1 / (log2(3) + 1))
        self.assertEqual(scores["hit_rate@3"], 1)
        self.assertFalse(any(retrieval_metrics([], expected, 5).values()))
        self.assertEqual(retrieval_metrics(ranked, [], 5), {})
        with self.assertRaises(ValueError):
            retrieval_metrics(ranked, expected, 0)

    def test_bad_labels_report_line_number(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.jsonl"
            path.write_text('\n{"question":"Missing source"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_cases(path)


class EvaluationTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.case = EvalCase(
            question="What color is the sky?", reference="The sky is blue.",
            relevant_pages=[Citation(document="a.pdf", page=1)],
        )
        self.refusal = EvalCase(question="What is tomorrow's menu?", expect_refusal=True)
        self.settings = Settings(top_k=2, min_score=0.25, enable_checker=True, max_answer_retries=1)
        self.store = AsyncMock()
        self.store.search.return_value = [chunk(1)]
        self.agent = RecordingRetriever(self.store, self.settings)

    async def test_retrieval_only_continues_after_errors(self):
        self.store.search.side_effect = [RuntimeError("failed"), [chunk(1)]]
        report = await evaluate([self.case, self.refusal, self.case], self.agent)
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["summary"]["mrr@2"], {"mean": 1, "count": 1})
        self.assertEqual(report["summary"]["precision@2"]["mean"], 0.5)
        self.assertNotIn("content", report["results"][2]["retrieved"][0])
        json.dumps(report, allow_nan=False)

    async def test_graph_judges_final_answer_and_does_not_repeat_search(self):
        llm = Mock()
        llm.generate = AsyncMock(side_effect=[
            '{"route":"document_qa"}',
            '{"supported":false,"reason":"wrong color"}',
            '{"supported":true,"citations":[{"document":"a.pdf","page":1}]}',
            '{"route":"out_of_scope"}',
        ])
        drafts = iter(["Red.", "Blue. [a.pdf, 1]"])

        async def stream(*args, **kwargs):
            yield next(drafts)

        llm.stream = stream
        graph = Orchestrator(
            RouterAgent(llm, self.settings), self.agent, AnswerAgent(llm, self.settings),
            CheckerAgent(llm, self.settings), ProgressBus(), self.settings,
        )
        judge = AsyncMock()
        judge.score.return_value = ({"faithfulness": 1.0}, {"answer_correctness": "TimeoutError"})
        report = await evaluate([self.case, self.refusal], self.agent, graph, judge)
        self.store.search.assert_awaited_once()
        judge.score.assert_awaited_once()
        self.assertEqual(judge.score.await_args.args[1], "Blue. [a.pdf, 1]")
        self.assertIn("The sky is blue.", judge.score.await_args.args[3])
        self.assertEqual(report["summary"]["citation_recall"]["mean"], 1)
        self.assertEqual(report["summary"]["refusal_accuracy"], {"mean": 1, "count": 2})
        self.assertEqual(report["summary"]["faithfulness"]["count"], 1)
        self.assertEqual(report["results"][1]["retrieved"], [])
        self.assertEqual(report["failed"], 1)

    @skipUnless(find_spec("ragas"), "Install app/evals/requirements.txt for RAGAS tests")
    async def test_real_ragas_metrics_with_scripted_provider(self):
        from app.evals.judge import RagasJudge

        provider = AsyncMock()
        statements = '{"statements":["The sky is blue."]}'
        provider.generate.side_effect = [
            statements,
            '{"statements":[{"statement":"The sky is blue.","reason":"In context","verdict":1}]}',
            *['{"question":"What color is the sky?","noncommittal":0}'] * 3,
            statements, statements,
            '{"TP":[{"statement":"The sky is blue.","reason":"Matches"}],"FP":[],"FN":[]}',
        ]

        class FixedEmbeddings(Embeddings):
            def embed_query(self, text):
                return [1.0, 0.0]

            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

        judge = RagasJudge(provider, FixedEmbeddings(), timeout=30)
        scores, errors = await judge.score(
            self.case.question, self.case.reference, self.case.reference, self.case.reference
        )
        self.assertEqual(errors, {})
        self.assertEqual(scores, {
            "faithfulness": 1.0, "answer_relevancy": 1.0, "answer_correctness": 1.0,
        })
