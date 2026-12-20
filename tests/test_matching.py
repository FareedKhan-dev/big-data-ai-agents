"""tests/test_matching.py: the sealed matching rules on hand-written cases for every field type."""

import pytest

from refinery.matching import agree, author_set, name_key, norm_identifier, outcome, same, similarity


def test_titles_ignore_case_punctuation_and_spacing_and_allow_a_small_misreading():
    assert same("title", "Annual Report on Water Quality, 2020", "ANNUAL REPORT ON WATER QUALITY 2020")
    assert same("title", "Annual Report on Water Qualitv", "Annual Report on Water Quality"), "one OCR slip"
    assert not same("title", "Annual Report on Water Quality", "Annual Report on Air Quality")
    assert similarity("", "") == 1.0 and similarity("abc", "") == 0.0


def test_text_in_other_scripts_keeps_its_words_and_apostrophes_of_any_shape_agree():
    """Folding once dropped every character with no ASCII form, so any two Japanese titles compared as equal (D22)."""
    assert same("title", "株式会社文善の報告", "株式会社文善の報告")
    assert not same("title", "株式会社文善の報告", "日本製薬工業協会")
    assert same("title", "Women’s Health Week", "Women's Health Week")
    assert same("issuer", "Søren Kierkegaard Society", "SØREN KIERKEGAARD SOCIETY")


def test_author_names_reduce_to_surname_and_initial_and_need_the_whole_set():
    assert name_key("Smith, John A.") == name_key("John A. Smith") == name_key("J. Smith") == ("smith", "j")
    assert name_key("Ludwig van Beethoven") == name_key("van Beethoven, Ludwig")
    assert same("authors", ["John A. Smith", "Mary Doe"], "Smith, J.; Doe, M.")
    assert same("authors", ["José García"], ["Jose Garcia"]), "accents are formatting"
    assert not same("authors", ["John Smith"], ["John Smith", "Mary Doe"]), "a missing author fails the document"
    assert author_set("Smith, J. and Doe, A.") == {("smith", "j"), ("doe", "a")}
    # A judge's title is not a first name, and a surname printed alone matches any initial (D20)
    assert same("authors", ["MATEY, Circuit Judge"], ["Matey"]) and same("authors", ["Matey"], ["Paul B. Matey"])
    assert same("authors", ["Senior Circuit Judge SENTELLE"], ["Sentelle, D."])
    assert not same("authors", ["Matey"], ["Matey", "Smith"]) and not same("authors", ["J. Smith"], ["K. Smith"])
    assert not same("authors", ["Smith", "Smith, K."], ["J. Smith", "A. Doe"])


def test_dates_are_compared_at_the_answers_precision():
    assert same("date", "March 3rd, 2021", "2021-03-03")
    assert same("date", "2021-03-03", "2021"), "the answer gives a year only"
    assert not same("date", "2021", "2021-03-03"), "ours is less precise than the answer"
    assert same("date", "2021-03-04", "2021-12-01", date_precision="year"), "registries are compared on the year"
    assert not same("date", "no date here", "2021")
    assert not same("date", "2021-09", "2021-08") and same("date", "2021-08-04", "2021-08"), "months are compared"
    assert not same("date", "2021", "2021-08") and same("date", "2021-08", "2021")


def test_issuers_use_the_alias_list_and_a_two_word_containment():
    assert same("issuer", "The U.S. Environmental Protection Agency", "Environmental Protection Agency")
    assert same("issuer", "Dept. of Energy", "Department of Energy")
    assert not same("issuer", "Department of Energy", "Department of Defense")
    assert not same("issuer", "Energy", "Department of Energy"), "one word is not enough to contain"
    assert not same("issuer", "EPA", "Environmental Protection Agency"), "acronyms are not in the sealed list"


def test_identifiers_are_typed_then_exact():
    assert norm_identifier("https://doi.org/10.1000/XYZ123") == norm_identifier("doi:10.1000/xyz123")
    assert same("identifier", "arXiv:2301.12345v2", "2301.12345")
    assert same("identifier", "ISBN 978-3-16-148410-0", "9783161484100")
    assert same("identifier", "1234-5678", "12345678")
    assert same("identifier", "GAO-21-123", "gao-21-123")
    assert not same("identifier", "GAO-21-123", "GAO-21-124")


def test_places_expand_state_codes_and_accept_the_answer_inside_ours():
    assert same("place", "Washington, D.C.", "Washington DC")
    assert same("place", "Portland, OR", "Portland, Oregon")
    assert same("place", "Portland, Oregon, USA", "Portland, Oregon")
    assert not same("place", "Portland", "Portland, Oregon")
    # a postal code is formatting, even inside the place (D22)
    assert same("place", "Palayamkottai- 627 002 Tirunelveli – Tamil Nadu - India",
                "Palayamkottai, Tirunelveli, Tamil Nadu, India")
    assert same("place", "Minneapolis, MN 55416", "MINNEAPOLIS, MN")


def test_kind_field_types():
    assert same("x", "1,234", "1234.0", kind_type="number")
    assert same("x", "100", "100.4", kind_type="number") and not same("x", "100", "101", kind_type="number")
    assert same("x", "$1,234.50", "USD 1234.5", kind_type="money")
    assert not same("x", "$1,234.50", "€1,234.50", kind_type="money")
    assert not same("x", "1,234.50", "$1,234.50", kind_type="money"), "the currency is part of the value"
    assert same("x", "Final", "final ", kind_type="enum")
    assert same("x", "quarterly water sampling", "Quarterly water-sampling", kind_type="text")
    with pytest.raises(ValueError):
        same("x", "a", "b", kind_type="colour")


def test_outcomes_count_skipping_as_missing_and_a_value_for_an_absent_field_as_invented():
    assert outcome("title", None, None) == "absent"
    assert outcome("title", "A Title", None) == "invented"
    assert outcome("title", None, "A Title") == "missed"
    assert outcome("title", "A title", "A Title") == "right"
    assert outcome("title", "Another", "A Title") == "wrong"


def test_two_readers_agree_only_when_each_value_matches_the_other():
    assert agree("title", "A Title", "a title") and agree("date", None, None)
    assert not agree("date", "2021", "2021-03-03"), "a precision gap goes to review"
    assert not agree("place", "Portland, Oregon, USA", "Portland, Oregon"), "one-way containment is not agreement"
    assert not agree("title", "A Title", None)


def test_an_identifier_label_is_formatting():
    """'MPRA Paper No. 120022' and '120022' are one identifier; so are 'Episode #103' and '#103' (D20)."""
    from refinery.matching import norm_identifier, same
    assert same("identifier", "MPRA Paper No. 120022", "120022")
    assert same("identifier", "Notification No 03", "03") and same("identifier", "#103", "Episode #103")
    assert same("identifier", "Report No. DOE-EA-2041", "DOE-EA-2041")
    assert norm_identifier("NO2-123") == "no2-123"  # a word that starts with 'no' is not a label
    assert not same("identifier", "Notification No 03", "04")


def test_a_short_word_and_colon_before_an_identifier_is_a_label():
    from refinery.matching import same
    assert same("identifier", "FILE: 85-1196 PG", "85-1196 PG") and same("identifier", "Ref: ABC-1", "ABC-1")
    assert same("identifier", "Bid Number: GEM/2020/B/814164", "GEM/2020/B/814164")
    assert same("identifier", "doi:10.1000/XYZ", "https://doi.org/10.1000/xyz")


def test_case_captions_drop_party_roles():
    caption = "AERA ENERGY LLC, ET AL PETITIONERS v. FEDERAL ENERGY REGULATORY COMMISSION, RESPONDENT"
    assert same("title", caption, "Aera Energy LLC, et al. v. Federal Energy Regulatory Commission")
    assert same("title", "UNITED STATES OF AMERICA v. ARTHUR GREAVES, Appellant",
                "United States of America v. Arthur Greaves")
    assert not same("title", "USA v. Arthur Greaves", "United States of America v. Arthur Greaves")
    assert not same("title", "Plaintiff Handbook", "Handbook"), "outside a caption the words count"
