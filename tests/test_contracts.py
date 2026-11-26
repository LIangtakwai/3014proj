from __future__ import annotations

import json
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "07_界面"))

from destimatch import enhance as enhance_lib
from destimatch import hop, metrics, retrieval
from destimatch.corpus import Corpus
from destimatch.enhance import offline_enhance, parse_enhancement
from destimatch.llm import ChatLLM, LLMConfig, LLMError
from serve_app import UIEngine
from destimatch.query import parse_prefs, tfidf_vector
from destimatch.terms import normalize_term

def tiny_corpus() -> Corpus:
    vocab = ["amenity=cafe", "natural=beach", "tourism=museum"]
    counts = np.array(
        [
            [10.0, 0.0, 2.0],
            [0.0, 8.0, 1.0],
            [1.0, 1.0, 9.0],
        ],
        dtype=np.float32,
    )
    df = (counts > 0).sum(axis=0).astype(np.int64)
    idf = (np.log(4.0 / (df + 1.0)) + 1.0).astype(np.float32)
    tf = np.zeros_like(counts)
    tf[counts > 0] = 1.0 + np.log(counts[counts > 0])
    raw = tf * idf
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    tfidf = raw / norms
    return Corpus(
        city_ids=["1", "2", "3"],
        names=["Alpha", "Beta", "Gamma"],
        countries=["IT", "FR", "IT"],
        populations=[100, 200, 300],
        lats=[0.0, 1.0, 2.0],
        lons=[0.0, 1.0, 2.0],
        pois=[12, 9, 11],
        vocab=vocab,
        df=df,
        idf=idf,
        counts=counts,
        tfidf=tfidf.astype(np.float32),
        tfdf=tfidf.astype(np.float32),
        params={"min_df": 1, "n_cities": 3, "n_terms": 3},
        meta={"matrix_tfidf_sha256": "test"},
    )

class TermTests(unittest.TestCase):
    def test_normalize_multivalue(self):
        self.assertEqual(
            normalize_term("sport=Skiing;Diving"),
            ["sport=skiing", "sport=diving"],
        )

    def test_normalize_parenthetical_and_status(self):
        self.assertEqual(normalize_term("amenity=cinema (secondary)"), ["amenity=cinema"])
        self.assertEqual(normalize_term("aerialway=abandoned"), [])

    def test_offwhitelist_value(self):
        self.assertEqual(normalize_term("amenity=bank"), [])
        self.assertEqual(normalize_term("historic=castle"), ["historic=castle"])

    def test_non_ascii_dropped(self):
        self.assertEqual(normalize_term("tourism=市府广场"), [])

class QueryTests(unittest.TestCase):
    def setUp(self):
        self.corpus = tiny_corpus()

    def test_prefs_shorthand(self):
        prefs = parse_prefs("museum:3, beach:1", self.corpus)
        self.assertEqual(prefs, {"tourism=museum": 3.0, "natural=beach": 1.0})

    def test_unknown_term(self):
        with self.assertRaises(ValueError):
            parse_prefs("tourism=airport:1", self.corpus)

    def test_vector_is_normalized(self):
        vector = tfidf_vector({"tourism=museum": 3.0, "natural=beach": 2.0}, self.corpus)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)

class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.corpus = tiny_corpus()

    def test_exclude_and_reasons(self):
        query = tfidf_vector({"tourism=museum": 5.0}, self.corpus)
        hits, _ = retrieval.search_tfidf(self.corpus, query, k=3, exclude=[2])
        self.assertTrue(hits)
        self.assertNotEqual(hits[0]["index"], 2)
        retrieval.attach_reasons(self.corpus, query, hits)
        self.assertTrue(hits[0]["reasons"])

    def test_tie_break_by_name(self):
        scores = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        hits = retrieval.rank_from_scores(scores, self.corpus, k=2)
        self.assertEqual([h["name"] for h in hits], ["Alpha", "Beta"])

    def test_binary_is_bounded(self):
        query = tfidf_vector({"tourism=museum": 1.0}, self.corpus)
        binary_query = query / np.linalg.norm(query)
        hits, scores = retrieval.search_binary(self.corpus, binary_query, k=3)
        self.assertTrue(all(0.0 <= score <= 1.0001 for score in scores))

class EnhancementTests(unittest.TestCase):
    def setUp(self):
        self.corpus = tiny_corpus()

    def test_parse_drops_hallucination_and_clamps_weight(self):
        raw = '{"terms":[{"term":"tourism=museum","weight":9},{"term":"tourism=spaceship","weight":2}]}'
        parsed = parse_enhancement(raw, self.corpus)
        self.assertEqual(parsed["terms"], {"tourism=museum": 3})
        self.assertTrue(any(item["reason"] == "not_in_vocab" for item in parsed["dropped"]))

    def test_invalid_json_falls_back_to_regex(self):
        parsed = parse_enhancement("I suggest tourism=museum:2 and natural=beach", self.corpus)
        self.assertTrue(parsed["invalid_json"])
        self.assertEqual(parsed["terms"], {"tourism=museum": 2, "natural=beach": 2})

    def test_explicit_key_never_echoed(self):
        fake = {
            "text": '{"terms": [{"term": "tourism=museum", "weight": 2}]}',
            "finish_reason": "stop",
            "usage": {},
            "latency_s": 0.0,
            "model": "test-model",
            "backend": "api",
            "messages": [],
            "parameters": {},
        }
        with mock.patch.object(
            enhance_lib.ChatLLM, "complete", return_value=fake
        ):
            record = enhance_lib.run_enhancement(
                self.corpus,
                query="museums",
                provider="llm",
                use_cache=False,
                api_key_value="secret-key",
                allow_fallback=False,
            )
        self.assertEqual(record["provider"], "api")
        self.assertNotIn("secret-key", json.dumps(record, default=str))

    def test_no_fallback_without_key(self):
        with self.assertRaises(ValueError):
            enhance_lib.run_enhancement(
                self.corpus,
                query="museums",
                provider="llm",
                use_cache=False,
                api_key_value="",
                allow_fallback=False,
            )

    def test_offline_maps_keywords(self):
        result = offline_enhance("a beach with a museum", self.corpus)
        self.assertIn("natural=beach", result["terms"])
        self.assertIn("tourism=museum", result["terms"])
        self.assertTrue(result["synthetic"])

class HopTests(unittest.TestCase):
    def setUp(self):
        self.corpus = tiny_corpus()

    def test_parse_and_match(self):
        conditions = hop.parse_conditions(["country=IT", "natural=beach>=1"], self.corpus)
        self.assertEqual(conditions[0], {"kind": "country", "value": "IT"})
        self.assertTrue(hop.matches(self.corpus, 2, [{"kind": "country", "value": "IT"}]))
        self.assertFalse(hop.matches(self.corpus, 1, [{"kind": "country", "value": "IT"}]))

    def test_invalid_condition(self):
        with self.assertRaises(ValueError):
            hop.parse_conditions(["beach"], self.corpus)

class LLMTests(unittest.TestCase):
    def test_payload_never_contains_key(self):
        config = LLMConfig(base_url="https://api.example.com", model="test-model", temperature=0)
        client = ChatLLM(config, "secret-key")
        body = client.payload([{"role": "user", "content": "hello"}], 128)
        self.assertEqual(body["model"], "test-model")
        self.assertFalse(body["stream"])
        self.assertNotIn("secret-key", json.dumps(body))

    def test_http_base_url_rejected(self):
        with self.assertRaises(ValueError):
            ChatLLM(LLMConfig(base_url="http://api.example.com", model="m"), "k")

class UITests(unittest.TestCase):
    def setUp(self):
        self.engine = UIEngine(tiny_corpus())

    def test_ordinary_city_excludes_self(self):
        result = self.engine.query(
            {"query": "Alpha", "mode": "ordinary", "country": "", "condition": ""},
            "test-key",
        )
        self.assertEqual(result["mode"], "ordinary")
        self.assertTrue(result["sources"])
        self.assertNotEqual(result["sources"][0]["name"], "Alpha")
        self.assertEqual(result["cache"], "MISS")

    def test_key_is_required(self):
        with self.assertRaises(ValueError):
            self.engine.query(
                {"query": "Alpha", "mode": "ordinary", "country": "", "condition": ""},
                "",
            )

    def test_natural_language_uses_key_without_leaking(self):
        fake = {
            "text": '{"terms": [{"term": "tourism=museum", "weight": 2}]}',
            "finish_reason": "stop",
            "usage": {},
            "latency_s": 0.0,
            "model": "test-model",
            "backend": "api",
            "messages": [],
            "parameters": {},
        }
        with mock.patch.object(enhance_lib.ChatLLM, "complete", return_value=fake) as complete:
            result = self.engine.query(
                {"query": "museums", "mode": "ordinary", "country": "", "condition": ""},
                "secret-key",
            )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["provider"], "api")
        self.assertEqual(result["cache"], "BYPASS")
        self.assertNotIn("secret-key", json.dumps(result))
        self.assertTrue(complete.called)

    def test_multistep_requires_condition(self):
        with self.assertRaises(ValueError):
            self.engine.query(
                {"query": "Alpha", "mode": "multistep", "country": "", "condition": ""},
                "test-key",
            )

    def test_multistep_returns_condition_city(self):
        result = self.engine.query(
            {
                "query": "Alpha",
                "mode": "multistep",
                "country": "IT",
                "condition": "natural=beach>=1",
            },
            "test-key",
        )
        self.assertEqual(result["mode"], "multistep")
        self.assertTrue(result["sources"])
        self.assertTrue(all(hit["condition_match"] for hit in result["sources"]))
        self.assertNotIn("test-key", json.dumps(result))

class MetricTests(unittest.TestCase):
    def test_ndcg(self):
        self.assertAlmostEqual(metrics.ndcg_at_k([1.0], 10), 1.0)
        self.assertAlmostEqual(metrics.ndcg_at_k([0.0, 1.0], 10), 0.6309, places=3)

    def test_bootstrap_identical(self):
        stat = metrics.paired_bootstrap([1, 2, 3], [1, 2, 3], samples=100)
        self.assertEqual(stat["mean_diff"], 0.0)
        self.assertEqual(stat["p_value"], 1.0)

    def test_holm(self):
        adjusted = metrics.holm({"a": 0.01, "b": 0.04})
        self.assertTrue(adjusted["a"]["significant_0.05"])

if __name__ == "__main__":
    unittest.main()
