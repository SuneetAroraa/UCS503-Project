
import unittest

from code.python.simplifier import (
    split_punctuation_boundaries,
    simplify_words,
    simplify_sentences,
    simplify_context,
    simplify_text,
)


class TestSimplifier(unittest.TestCase):

    def test_word_replacement(self):
        text = "The numerous students utilize additional resources."
        expected = "The many students use extra resources."
        self.assertEqual(simplify_words(text), expected)

    def test_capitalization_and_punctuation(self):
        text = "Approximately, numerous students!"
        expected = "About, many students!"
        self.assertEqual(simplify_words(text), expected)

    def test_unknown_words_remain_unchanged(self):
        text = "The students opened their books."
        self.assertEqual(simplify_words(text), text)

    def test_sentence_splitting(self):
        text = (
            "Although the application requires significant resources, "
            "it provides accessibility features that assist users."
        )
        expected = (
            "The application requires significant resources. "
            "However, it provides accessibility features that assist users."
        )
        self.assertEqual(simplify_sentences(text), expected)

    def test_context_replacement(self):
        text = "The system makes use of numerous computational resources."
        expected = "The system uses a lot of computing power."
        self.assertEqual(simplify_context(text), expected)

    def test_empty_input(self):
        self.assertEqual(simplify_text(""), "")

    
    def test_although_preserves_contrast(self):
        text = "Although the drug is safe, it is not approved for children."
        expected = (
            "The drug is safe. "
            "However, it is not approved for children."
        )
        self.assertEqual(simplify_sentences(text), expected)

    def test_incomplete_although_clause_does_not_crash(self):
        text = "Although it rained,"
        self.assertEqual(simplify_sentences(text), text)

    def test_although_clause_with_relative_clause(self):
        text = "Although the system, which is new, works, it fails often."
        expected = (
            "The system, which is new, works. "
            "However, it fails often."
        )
        self.assertEqual(simplify_sentences(text), expected)

    def test_inflected_words_are_simplified(self):
        text = (
            "She utilizes the tools, utilized the method, "
            "and is obtaining data."
        )
        expected = (
            "She uses the tools, used the method, "
            "and is getting data."
        )
        self.assertEqual(simplify_words(text), expected)

    def test_requirements_are_simplified(self):
        self.assertEqual(
            simplify_words("The requirements are listed."),
            "The needs are listed.",
        )

    def test_domain_phrases_are_preserved(self):
        text = (
            "The result is statistically significant. "
            "A significant other arrived."
        )
        self.assertEqual(simplify_words(text), text)

    def test_context_replacement_ignores_case(self):
        text = "Due to the fact that it rained, we stayed."
        self.assertEqual(
            simplify_context(text),
            "Because it rained, we stayed.",
        )

    def test_semicolon_boundary_splitting(self):
        text = "The system is reliable; it processes requests quickly."
        expected = "The system is reliable. It processes requests quickly."
        self.assertEqual(split_punctuation_boundaries(text), expected)

    def test_dash_boundary_splitting(self):
        text = "The application utilizes caching — it improves latency for readers."
        simplified = simplify_text(text)
        self.assertIn(". It improves", simplified)

    def test_even_though_clause_splitting(self):
        text = (
            "Even though the software is complex, "
            "it operates reliably on mobile devices."
        )
        expected = (
            "The software is complex. "
            "However, it operates reliably on mobile devices."
        )
        self.assertEqual(simplify_sentences(text), expected)

    def test_while_clause_splitting(self):
        text = (
            "While the implementation requires effort, "
            "it provides accessibility features."
        )
        expected = (
            "The implementation requires effort. "
            "However, it provides accessibility features."
        )
        self.assertEqual(simplify_sentences(text), expected)

    def test_relative_clause_splitting(self):
        text = (
            "The platform implements neural attention mechanisms, "
            "which improves translation accuracy for students."
        )
        simplified = simplify_text(text)
        self.assertIn("mechanisms. This improves", simplified)

    def test_compound_sentence_splitting(self):
        text = (
            "The engineering department developed an automated evaluation pipeline for this release, "
            "and it reduced deployment errors across all local servers."
        )
        simplified = simplify_sentences(text)
        self.assertIn(". Also, it reduced", simplified)

    def test_expanded_plain_vocabulary(self):
        text = "We must accelerate the methodology to ameliorate deficiencies and terminate redundant procedures."
        simplified = simplify_words(text)
        self.assertIn("speed up", simplified)
        self.assertIn("method", simplified)
        self.assertIn("improve", simplified)
        self.assertIn("lacks", simplified)
        self.assertIn("end", simplified)
        self.assertIn("extra", simplified)
        self.assertIn("steps", simplified)

    def test_expanded_context_phrases(self):
        text = "In order to reach a decision, we took into consideration the data prior to acting."
        simplified = simplify_context(text)
        self.assertTrue(simplified.startswith("To decide,"))
        self.assertIn("we considered", simplified)
        self.assertIn("before acting.", simplified)

    def test_new_protected_domain_phrases(self):
        text = "The study uses machine learning and natural language processing to monitor blood pressure."
        simplified = simplify_words(text)
        self.assertIn("machine learning", simplified)
        self.assertIn("natural language processing", simplified)
        self.assertIn("blood pressure", simplified)

    def test_lexicon_similar_not_replaced_with_alike(self):
        """Verifies 'similar' is not replaced with 'alike' to prevent awkward 'alike to' phrases."""
        text = "The two approaches are similar to each other."
        simplified = simplify_words(text)
        self.assertNotIn("alike to", simplified)
        self.assertIn("similar to", simplified)

    def test_lexicon_accomplish_not_replaced_with_do(self):
        """Verifies 'accomplish' is not replaced with 'do' to prevent awkward 'do goals' phrases."""
        text = "The team sought to accomplish their primary objectives."
        simplified = simplify_words(text)
        self.assertNotIn("do their", simplified)
        self.assertIn("accomplish their", simplified)




if __name__ == "__main__":
    unittest.main()
