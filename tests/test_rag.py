"""Pruebas del RAG sin red ni GPU (modelos falsos).

    python tests/test_rag.py
"""
import sys
import tempfile
import unittest
from unittest import mock

import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import config, llm  # noqa: E402
from rag.answer import NO_INFO, Claim, Draft, answer, check_claim  # noqa: E402
from rag.chunking import chunk_article, sections  # noqa: E402
from rag.evaluate import rank_of, retrieval_metrics  # noqa: E402
from rag.ingest import ingest  # noqa: E402
from rag.judge import Verdict, Verdicts, agreement, judge_rows, key_of  # noqa: E402
from rag.models import Chunk, Hit  # noqa: E402
from rag.search import Retriever, rrf, tokenize  # noqa: E402
from rag.sources import Page  # noqa: E402
from rag.store import ChromaStore  # noqa: E402

ARTICLE = """The octopus is a soft-bodied mollusc with eight limbs that lives in every ocean of the world.

== Anatomy ==
They have three hearts; a main heart circulates blood around the body and two gill hearts pump it through the gills.
=== Blood ===
Octopus blood contains the copper-rich protein haemocyanin to transport oxygen around the body of the animal.

== References ==
This paragraph is a long list of references that must never be indexed by the system at all, not even once.
=== Sources ===
Nor this subsection of the references, which is also long enough to become a chunk of its own if not skipped.
"""
HEARTS = "They have three hearts; a main heart circulates blood around the body"


class FakeEmbedder:
    """Vector = cuántas veces aparece cada palabra clave. Suficiente para probar el flujo."""
    model = "fake"
    WORDS = ("heart", "blood", "copper", "ocean")

    def _vector(self, text):
        return [text.lower().count(w) + 0.01 for w in self.WORDS]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def page(revid=1, text=ARTICLE):
    return lambda title: Page(title="Octopus", url="https://en.wikipedia.org/wiki/Octopus", text=text,
                              date="2026-01-01", revid=revid)


def hit(text, similarity=0.9):
    return Hit(Chunk("a", text, "Octopus", "http://x", "Anatomy", "2026-01-01"), 1.0, similarity)


def llm_returning(*drafts):
    queue = list(drafts)
    return lambda system, user, schema, temperature=0.0: queue.pop(0)


def approve(sentences, source):
    return []


class Chunking(unittest.TestCase):
    def test_sections_keep_path_and_skip_references(self):
        self.assertEqual([s for s, _ in sections(ARTICLE)], ["Introduction", "Anatomy", "Anatomy > Blood"])

    def test_overlap_and_stable_ids(self):
        text = " ".join(f"Sentence number {i} talks about something." for i in range(100))
        a = chunk_article("T", "u", text, "d", max_chars=300, overlap=100)
        b = chunk_article("T", "u", text, "d", max_chars=300, overlap=100)
        self.assertEqual([c.id for c in a], [c.id for c in b])
        self.assertEqual(len({c.id for c in a}), len(a))
        self.assertTrue(all(len(c.text) <= 300 + 100 for c in a))
        last_sentence = a[0].text.rsplit(". ", 1)[-1]
        self.assertIn(last_sentence, a[1].text)


class Index(unittest.TestCase):
    def setUp(self):
        # Chroma deja el archivo abierto en Windows: que no falle al borrar la carpeta temporal
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = ChromaStore(Path(self.tmp.name), "test")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ingest_twice_does_not_duplicate(self):
        ingest(["Octopus"], self.store, FakeEmbedder(), page())
        total = len(self.store.all())
        again = ingest(["Octopus"], self.store, FakeEmbedder(), page())
        self.assertEqual((again["sin_cambios"], len(self.store.all())), (1, total))

    def test_new_revision_replaces_old_chunks(self):
        ingest(["Octopus"], self.store, FakeEmbedder(), page())
        ingest(["Octopus"], self.store, FakeEmbedder(), page(2, "A completely new text about the ocean. " * 5))
        self.assertEqual({c.revid for c in self.store.all()}, {2})

    def test_three_search_modes(self):
        ingest(["Octopus"], self.store, FakeEmbedder(), page())
        retriever = Retriever(self.store, FakeEmbedder())
        for mode in ("semantica", "bm25", "hibrida"):
            top = retriever.search("copper haemocyanin blood", mode)[0]
            self.assertEqual(top.chunk.section, "Anatomy > Blood", mode)


class Search(unittest.TestCase):
    def test_tokenize_joins_thousands_and_drops_stopwords(self):
        self.assertEqual(tokenize("The 55,000 eggs"), ["55000", "eggs"])

    def test_rrf_rewards_being_in_both_lists(self):
        scores = rrf([["a", "b"], ["b", "c"]])
        self.assertEqual(max(scores, key=scores.get), "b")


class Verification(unittest.TestCase):
    TEXT = "The giant squid can reach a length of 13 m and lives in the deep ocean all around the world."

    def test_good_claim(self):
        claim = Claim(sentence="It can reach 13 m.", source=1, quote=self.TEXT)
        self.assertEqual(check_claim(claim, [hit(self.TEXT)], "How long?"), [])

    def test_changed_number_inside_a_long_quote_is_caught(self):
        # quote_in_source la acepta (casi todo coincide); la comprobación de cifras no
        claim = Claim(sentence="It can reach 18 m.", source=1, quote=self.TEXT.replace("13", "18"))
        self.assertIn("18", " ".join(check_claim(claim, [hit(self.TEXT)], "How long?")))

    def test_malformed_output_is_dropped_without_echoing_it(self):
        junk = Draft(answerable=True, claims=[Claim(sentence='x", "quote": "y"}<tool_call> junk', source=1,
                                                    quote=self.TEXT)])
        a = answer("How long?", [hit(self.TEXT)], llm_returning(junk, junk), approve)
        self.assertFalse(a.answered)
        self.assertNotIn("junk", " ".join(a.rejected))

    def test_single_word_claim_is_dropped(self):
        word = Draft(answerable=True, claims=[Claim(sentence="diameter", source=1, quote=self.TEXT)])
        self.assertFalse(answer("How long?", [hit(self.TEXT)], llm_returning(word, word), approve).answered)

    def test_invented_quote_and_missing_source(self):
        fake = Claim(sentence="It glows.", source=1, quote="The giant squid glows bright blue every single night.")
        self.assertTrue(check_claim(fake, [hit(self.TEXT)], "?"))
        self.assertTrue(check_claim(Claim(sentence="x", source=4, quote=self.TEXT), [hit(self.TEXT)], "?"))


class Answering(unittest.TestCase):
    GOOD = Draft(answerable=True, claims=[Claim(sentence="An octopus has three hearts.", source=1, quote=HEARTS)])
    BAD = Draft(answerable=True, claims=[Claim(sentence="It has 9 hearts.", source=1, quote=HEARTS)])

    def test_answer_cites_source(self):
        a = answer("Hearts?", [hit(ARTICLE)], llm_returning(self.GOOD), approve)
        self.assertIn("[1] Octopus", a.render())
        self.assertEqual((a.drafted, a.passed_first), (1, 1))

    def test_repair_replaces_rejected_claim(self):
        a = answer("Hearts?", [hit(ARTICLE)], llm_returning(self.BAD, self.GOOD), approve)
        self.assertEqual((a.answered, a.passed_first), (True, 0))

    def test_unverifiable_answer_is_not_shown(self):
        a = answer("Hearts?", [hit(ARTICLE)], llm_returning(self.BAD, self.BAD), approve)
        self.assertEqual(a.render(), NO_INFO)

    def test_meaning_reviewer_can_reject_or_fail(self):
        for flag in ('claim 1: "x" is MISLEADING: wrong', "meaning reviewer failed for 1 sentences"):
            a = answer("Hearts?", [hit(ARTICLE)], llm_returning(self.GOOD, self.GOOD), lambda s, t, f=flag: [f])
            self.assertFalse(a.answered, flag)

    def test_model_failure_is_reported_not_raised(self):
        def broken(system, user, schema, temperature=0.0):
            raise RuntimeError("token repeat limit reached")
        a = answer("Hearts?", [hit(ARTICLE)], broken, approve)
        self.assertEqual((a.answered, a.failed), (False, True))

    def test_low_similarity_does_not_call_the_model(self):
        a = answer("Tokyo?", [hit(ARTICLE, similarity=0.2)], llm_returning(), approve)
        self.assertEqual(a.render(), NO_INFO)


class Judge(unittest.TestCase):
    ROW = {"pregunta": "How wide is the eye?", "afirmaciones": [
        {"frase": "It is 27 cm.", "cita": "c", "titulo": "Colossal squid", "seccion": "s", "texto": "t"}]}

    def fake(self, system, prompt):
        self.calls += 1
        return Verdicts(verdicts=[Verdict(id=1, faithful=True, relevance="no_answer", reason="other squid")]), "fake"

    def test_cached_answers_are_not_judged_again(self):
        self.calls = 0
        cache = judge_rows([self.ROW], {}, self.fake)
        judge_rows([self.ROW], cache, self.fake)
        self.assertEqual((self.calls, cache[key_of(self.ROW)]["relevance"]), (1, "no_answer"))

    def test_quota_error_keeps_going_without_raising(self):
        def broken(system, prompt):
            raise RuntimeError("429")
        self.assertEqual(judge_rows([self.ROW], {}, broken), {})

    def test_agreement_with_a_person(self):
        good = {"faithful": True, "relevance": "answers"}
        bad = {"faithful": True, "relevance": "no_answer"}
        result = agreement({"a": good, "b": bad, "c": good}, {"a": True, "b": False, "c": False})
        self.assertAlmostEqual(result["acuerdo"], 2 / 3)
        self.assertEqual((result["malas_detectadas_por_el_juez"], result["malas_para_la_persona"]), (1, 2))


class Metrics(unittest.TestCase):
    def test_hit_rate_and_mrr(self):
        m = retrieval_metrics([1, 2, None, 4])
        self.assertEqual((m["hit@1"], m["hit@3"], m["hit@5"]), (0.25, 0.5, 0.75))
        self.assertAlmostEqual(m["mrr"], (1 + 0.5 + 0.25) / 4)

    def test_rank_requires_article_and_passage(self):
        hits = [hit("other text"), hit("They have three hearts.")]
        self.assertEqual(rank_of(hits, "Octopus", "three hearts"), 2)
        self.assertIsNone(rank_of(hits, "Saturn", "three hearts"))


class Fallback(unittest.TestCase):
    def run_chat(self, outputs):
        """outputs: lo que entrega cada llamada, en orden (texto o excepción)."""
        used, queue = [], list(outputs)

        def stream(payload):
            used.append(payload["model"])
            out = queue.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

        with mock.patch.object(llm, "_stream", stream), mock.patch.object(config, "LLM_MODEL", "principal"), \
                mock.patch.object(config, "LLM_FALLBACK_MODEL", "respaldo"):
            try:
                return llm.chat_json("s", "u", Draft), used
            except RuntimeError:
                return None, used

    OK = '{"answerable": false, "claims": []}'

    def test_no_fallback_when_it_works(self):
        self.assertEqual(self.run_chat([self.OK])[1], ["principal"])

    def test_loop_goes_straight_to_fallback(self):
        result, used = self.run_chat([ValueError("prediction aborted, token repeat limit reached"), self.OK])
        self.assertIsNotNone(result)
        self.assertEqual(used, ["principal", "respaldo"])

    def test_bad_json_retries_before_fallback(self):
        self.assertEqual(self.run_chat(["x", "x", "x", self.OK])[1], ["principal"] * 3 + ["respaldo"])

    def test_gives_up_when_both_fail(self):
        result, used = self.run_chat(["x"] * 6)
        self.assertIsNone(result)
        self.assertEqual(len(used), 6)

    def test_missing_main_model_is_not_hidden(self):
        with self.assertRaises(requests.HTTPError):
            self.run_chat([requests.HTTPError("404")])


if __name__ == "__main__":
    unittest.main()
