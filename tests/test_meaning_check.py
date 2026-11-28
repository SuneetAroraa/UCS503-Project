import unittest
from meaning_check import check_meaning_preservation, is_meaning_preserved


class TestMeaningCheck(unittest.TestCase):
    def test_numbers_and_percentages_preserved(self):
        orig = "The clinical study enrolled 450 patients and observed a 85% success rate in 2023."
        cand = "The trial had 450 people. It had an 85% win rate in 2023."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])
        self.assertEqual(len(report["issues"]), 0)

    def test_percentage_format_equivalence(self):
        orig = "Sales expanded by 50 percent during the quarter."
        cand = "Sales grew by 50% this quarter."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_word_number_to_digit_equivalence(self):
        orig = "The team investigated two distinct mechanisms."
        cand = "The team studied 2 different ways."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_comma_number_normalization(self):
        orig = "The government allocated $1,500,000 for the project."
        cand = "The state gave 1500000 dollars for the work."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_altered_percentage_detected(self):
        orig = "The model achieved 95% accuracy on the test benchmark."
        cand = "The model achieved 75% accuracy on the test benchmark."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])
        self.assertTrue(any("percentages" in issue.lower() for issue in report["issues"]))

    def test_missing_number_detected(self):
        orig = "The survey collected responses from 1200 participants."
        cand = "The survey collected responses from many people."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])
        self.assertIn("1200", report["missing_numbers"])

    def test_extraneous_percentage_detected(self):
        orig = "The algorithm runs in linear time."
        cand = "The algorithm runs in linear time with 99% certainty."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_negation_preserved_affirmative(self):
        orig = "The software performs the computation reliably."
        cand = "The app does the math well."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_negation_preserved_negative(self):
        orig = "The software does not perform the computation reliably."
        cand = "The app does not do the math well."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_negation_robust_cannot_vs_can_not(self):
        orig = "The application cannot handle the oversized request."
        cand = "The app can not process the big request."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_negation_robust_cant_vs_cannot(self):
        orig = "The client can't connect to the database."
        cand = "The user cannot link to the data store."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_negation_flip_negative_to_affirmative(self):
        orig = "The patient did not experience symptoms."
        cand = "The patient experienced symptoms."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["negation_preserved"])
        self.assertTrue(any("polarity" in issue.lower() for issue in report["issues"]))

    def test_negation_flip_affirmative_to_negative(self):
        orig = "The patient experienced symptoms."
        cand = "The patient did not experience symptoms."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["negation_preserved"])
        self.assertTrue(any("polarity" in issue.lower() for issue in report["issues"]))

    def test_named_entity_exact_match(self):
        orig = "Google launched a new data center in Paris."
        cand = "Google built a new computer house in Paris."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_multiword_subtoken_preservation(self):
        orig = "Dr. Albert Einstein formulated the theory of relativity."
        cand = "Einstein made the theory of relativity."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_missing_named_entity_detected(self):
        orig = "Microsoft and Apple agreed to collaborate on open standards."
        cand = "Apple agreed to collaborate on open standards."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["entities_preserved"])
        self.assertIn("Microsoft", report["missing_entities"])

    def test_empty_original_passes(self):
        report = check_meaning_preservation("", "")
        self.assertTrue(report["passed"])

    def test_empty_candidate_fails(self):
        report = check_meaning_preservation("Some original content.", "")
        self.assertFalse(report["passed"])

    def test_is_meaning_preserved_helper(self):
        self.assertTrue(
            is_meaning_preserved(
                "In 2024, NASA tested two rockets.",
                "NASA tested 2 rockets in 2024.",
            )
        )
        self.assertFalse(
            is_meaning_preserved(
                "In 2024, NASA tested two rockets.",
                "In 2024, an agency tested rockets.",
            )
        )

    def test_hallucinated_number_detected(self):
        orig = "The team evaluated the application."
        cand = "The team evaluated 500 applications."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])
        self.assertTrue(any("numbers" in issue.lower() for issue in report["issues"]))

    def test_word_number_percentage(self):
        orig = "The rate increased by five percent during the study."
        cand = "The rate went up by 5% in the study."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_fraction_without_leading_zero(self):
        orig = "The margin was .5 percent."
        cand = "The margin was 0.5%."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_float_integer_equivalence(self):
        orig = "The score was 5.0 out of 10."
        cand = "The score was 5 out of 10."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_pronoun_one_not_treated_as_required_number(self):
        orig = "One of the key goals was to improve system speed."
        cand = "A main goal was to make the system fast."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_negation_not_only_is_affirmative(self):
        orig = "The new algorithm is not only efficient, but also highly accurate."
        cand = "The new method is fast and very accurate."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_negation_number_abbreviation_not_negation(self):
        orig = "Patient No. 1 showed improvement."
        cand = "Patient number 1 showed improvement."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_preposition_without_not_negation_flip(self):
        orig = "The team worked without delay."
        cand = "The team worked quickly."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    def test_named_entity_short_surname(self):
        orig = "Dr. Sam Lee reported the findings."
        cand = "Lee reported the findings."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_acronym(self):
        orig = "The United States approved the agreement."
        cand = "The US approved the agreement."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_absence_of_and_without_compatibility(self):
        orig = (
            "The contractual stipulation requires both parties to reach an agreement; "
            "in the absence of mutual consensus, the agreement shall be void."
        )
        cand = (
            "The contract needs both parties to agree. "
            "Without mutual consensus, the agreement will be void."
        )
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])

    # --- Phase 3: Currency & Scale Multiplier Tests ---

    def test_currency_dollar_symbol_and_word_equivalence(self):
        orig = "The service costs $50 per month."
        cand = "The service costs 50 dollars every month."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_currency_euro_symbol_and_word_equivalence(self):
        orig = "The ticket costs €100 for admission."
        cand = "The ticket costs 100 euros for admission."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_currency_pound_symbol_and_word_equivalence(self):
        orig = "The book is priced at £100."
        cand = "The book is priced at 100 pounds."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_currency_yen_symbol_and_word_equivalence(self):
        orig = "The fee was ¥500."
        cand = "The fee was 500 yen."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_currency_code_equivalence(self):
        orig = "The fee was USD 50."
        cand = "The fee was $50."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_currency_vs_count_rejection(self):
        orig = "The company raised $50 for the campaign."
        cand = "The company had 50 participants for the campaign."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_currency_vs_percentage_rejection(self):
        orig = "The budget increased by $50."
        cand = "The budget increased by 50%."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_currency_different_units_rejection(self):
        orig = "The product costs $50."
        cand = "The product costs 50 euros."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_scale_multiplier_currency_equivalence(self):
        orig = "The venture invested $50 million in infrastructure."
        cand = "The venture invested $50M in infrastructure."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_scale_multiplier_words_to_numeric(self):
        orig = "The state allocated 5 million dollars."
        cand = "The state gave $5,000,000."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_scale_multiplier_cardinal(self):
        orig = "The platform has 5 million users."
        cand = "The platform has 5M users."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_scale_multiplier_billion(self):
        orig = "The galaxy contains 2.5 billion stars."
        cand = "The galaxy contains 2,500,000,000 stars."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_scale_multiplier_thousand(self):
        orig = "The server handled 10 thousand queries."
        cand = "The server handled 10k queries."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_scale_multiplier_mismatch_detected(self):
        orig = "The project received $5 million."
        cand = "The project received $5 billion."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    # --- Phase 3: Ordinal Tests ---

    def test_ordinal_word_and_digit_equivalence(self):
        orig = "The athlete finished in first place."
        cand = "The athlete finished in 1st place."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_ordinal_mismatch_detected(self):
        orig = "The athlete finished in first place."
        cand = "The athlete finished in second place."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_ordinal_vs_cardinal_rejection(self):
        orig = "She was the 1st person to arrive."
        cand = "She was 1 person to arrive."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    # --- Phase 3: Core Date & Temporal Tests ---

    def test_core_date_month_year_to_year(self):
        orig = "In July 1995, the system was launched."
        cand = "In 1995, the system was launched."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])
        self.assertTrue(report["numbers_preserved"])

    def test_core_date_omission_detected(self):
        orig = "In 1995, the system was launched."
        cand = "The system was launched."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    def test_temporal_descriptive_modifier_condensed(self):
        orig = "On a rainy Tuesday afternoon in 1995, the system was deployed."
        cand = "In 1995, the system was deployed."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])
        self.assertTrue(report["numbers_preserved"])

    # --- Phase 3: Dual-Layer Polarity Tests (Negation + VADER Sentiment) ---

    def test_sentiment_flip_disastrous_failure_to_great_success(self):
        orig = "The clinical trial was a disastrous failure."
        cand = "The clinical trial was a great success."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["sentiment_preserved"])
        self.assertFalse(report["polarity_preserved"])
        self.assertTrue(any("sentiment" in issue.lower() for issue in report["issues"]))

    def test_sentiment_flip_spectacular_success_to_devastating_failure(self):
        orig = "The company achieved spectacular growth and fantastic results."
        cand = "The company suffered devastating losses and horrible failures."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["sentiment_preserved"])
        self.assertFalse(report["polarity_preserved"])

    def test_sentiment_preserved_negative_stance(self):
        orig = "The clinical trial was a disastrous failure."
        cand = "The trial was a terrible failure."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["sentiment_preserved"])

    def test_predicate_negation_contradiction(self):
        orig = "The company did not violate environmental regulations."
        cand = "The company violated environmental regulations."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["negation_preserved"])
        self.assertFalse(report["polarity_preserved"])

    def test_predicate_affirmative_contradiction(self):
        orig = "The company violated environmental regulations."
        cand = "The company did not violate environmental regulations."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["negation_preserved"])
        self.assertFalse(report["polarity_preserved"])

    # --- Phase 3: Corporate Suffix & Honorific Tests ---

    def test_named_entity_corporate_suffix_apple(self):
        orig = "Apple Inc. announced the new phone."
        cand = "Apple announced the new phone."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_corporate_suffix_microsoft(self):
        orig = "Microsoft Corp. released the update."
        cand = "Microsoft released the update."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_corporate_suffix_alphabet(self):
        orig = "Alphabet LLC expanded operations."
        cand = "Alphabet expanded operations."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_honorific_feynman(self):
        orig = "Prof. Richard Feynman gave lectures on physics."
        cand = "Feynman gave lectures on physics."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_honorific_president(self):
        orig = "President Abraham Lincoln delivered the address."
        cand = "Lincoln delivered the address."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    # --- Phase 3: Bidirectional Alias & Acronym Tests ---

    def test_named_entity_alias_who(self):
        orig = "The World Health Organization issued the guidelines."
        cand = "WHO issued the guidelines."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_alias_eu(self):
        orig = "The European Union adopted the directive."
        cand = "The EU adopted the directive."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_alias_ai(self):
        orig = "Artificial Intelligence transforms software design."
        cand = "AI transforms software design."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_named_entity_alias_reverse_nasa(self):
        orig = "NASA launched the telescope."
        cand = "The National Aeronautics and Space Administration launched the telescope."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    # --- Phase 3: End-to-End Complex Sentence Integration ---

    def test_complex_factual_sentence_all_checks_pass(self):
        orig = (
            "In July 1995, Microsoft invested $50 million in new facilities, "
            "achieving a 20% increase in productivity; the initiative was not a failure."
        )
        cand = (
            "In 1995, Microsoft invested $50M in new facilities and achieved a 20% increase in productivity. "
            "The initiative was not a failure."
        )
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])
        self.assertTrue(report["entities_preserved"])
        self.assertTrue(report["negation_preserved"])
        self.assertTrue(report["sentiment_preserved"])
        self.assertTrue(report["polarity_preserved"])

    def test_complex_factual_sentence_fails_on_currency_to_percentage_flip(self):
        orig = (
            "In July 1995, Microsoft invested $50 million in new facilities, "
            "achieving a 20% increase in productivity; the initiative was not a failure."
        )
        cand = (
            "In 1995, Microsoft invested 50% in new facilities and achieved a 20% increase in productivity. "
            "The initiative was not a failure."
        )
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["numbers_preserved"])

    # --- Deep Edge Case & Robustness Tests ---

    def test_compound_word_currency(self):
        orig = "The book cost twenty-five dollars."
        cand = "The book cost $25."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_compound_word_percentage(self):
        orig = "The rate increased by twenty-five percent."
        cand = "The rate increased by 25%."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_compound_word_cardinal(self):
        orig = "We need twenty-one volunteers."
        cand = "We need 21 volunteers."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_compound_word_hundred_fifty(self):
        orig = "The prize was one hundred and fifty dollars."
        cand = "The prize was $150."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_compound_word_scaled_thousands(self):
        orig = "The team collected two thousand five hundred samples."
        cand = "The team collected 2500 samples."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_compound_word_ordinal(self):
        orig = "This is the twenty-first century."
        cand = "This is the 21st century."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_dotted_acronym_preservation(self):
        orig = "The Food and Drug Administration approved the therapy."
        cand = "The F.D.A. approved the therapy."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_dotted_us_acronym_preservation(self):
        orig = "The United States announced a new policy."
        cand = "The U.S. announced a new policy."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_acronym_who_ambiguity_rejection(self):
        orig = "The World Health Organization published guidelines."
        cand = "The man who smiled published guidelines."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["entities_preserved"])

    def test_acronym_us_pronoun_ambiguity_rejection(self):
        orig = "The United States published guidelines."
        cand = "They told us to follow guidelines."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["entities_preserved"])

    def test_subtoken_false_positive_prevention_new_york(self):
        orig = "The delegation visited New York."
        cand = "The delegation visited the new park."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["entities_preserved"])

    def test_subtoken_false_positive_prevention_south_africa(self):
        orig = "South Africa signed the international treaty."
        cand = "A south wind blew across the international treaty."
        report = check_meaning_preservation(orig, cand)
        self.assertFalse(report["passed"])
        self.assertFalse(report["entities_preserved"])

    def test_sibling_alias_great_britain_to_uk(self):
        orig = "Great Britain adopted the standard."
        cand = "The UK adopted the standard."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_sibling_alias_us_to_america(self):
        orig = "The US adopted the standard."
        cand = "America adopted the standard."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["entities_preserved"])

    def test_rare_iso_currency_chf(self):
        orig = "The admission fee is CHF 45.50."
        cand = "The admission fee is 45.5 Swiss Francs."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["numbers_preserved"])

    def test_no_digit_idiom_without_period(self):
        orig = "Patient No 1 showed steady improvement."
        cand = "Patient number 1 showed steady improvement."
        report = check_meaning_preservation(orig, cand)
        self.assertTrue(report["passed"])
        self.assertTrue(report["negation_preserved"])
        self.assertFalse(report["original_has_negation"])

    def test_empty_candidate_reports_actual_original_sentiment(self):
        orig = "The clinical trial was a disastrous failure."
        report = check_meaning_preservation(orig, "")
        self.assertFalse(report["passed"])
        self.assertLess(report["original_sentiment"], -0.4)


if __name__ == "__main__":
    unittest.main()
