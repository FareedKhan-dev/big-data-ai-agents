"""tools/review_aids/schema_findings.py: a review of the Schema Architect's fields, added to code's findings (D27).

A Claude model read all 175 fields of the 18 schemas (artifact schemas v1). Code's contract (refinery.schemas.contract_findings)
caught most breaches; each entry below names a rule of refinery.schemas.CONTRACT that a field breaks and that code's
patterns missed, with the reason. scripts/kind_schemas.py repair merges these with code's findings, so the Architect
repairs them in the same single request. After the repair only code's contract is checked again.
"""

REVIEW = {
    ("meeting minutes", "action_items"):
        (["own_words"], "an assignee and a task joined from statements in different places"),
    ("newsletter", "event_calendar"):
        (["one_value"], "a list of many dated events: rows of the document, not one value"),
    ("newsletter", "article_titles"):
        (["own_words"], "headings gathered from different places of the issue"),
    ("press release", "key_metric_value"):
        (["one_value"], "one of many figures, chosen by judgement"),
    ("press release", "executives_quoted"):
        (["own_words"], "names and titles gathered from quotations in different places"),
    ("registration form", "english_proficiency_score"):
        (["private"], "a test score of the person who fills in the form"),
    ("registration form", "application_status"):
        (["private"], "the outcome of one person's application"),
    ("financial report", "key_performance_indicator"):
        (["own_words"], "a metric's name and value joined, and which metric is a judgement"),
    ("financial report", "budget_variance"):
        (["own_words"], "a description written by the reader, not the document's words"),
    ("legislation", "legislative_history"):
        (["own_words"], "actions and dates joined into a record that can run past 300 characters"),
    ("legal filing", "disposition"):
        (["own_words"], "the operative language of an order can run past 300 characters"),
    ("product catalog", "dietary_or_spec_tag"):
        (["one_value"], "tags of one listed product"),
    ("product catalog", "warranty"):
        (["one_value"], "the warranty of one listed product"),
    ("product catalog", "compliance_certification"):
        (["one_value"], "certifications of one listed product"),
    ("educational worksheet", "assessment_scheme"):
        (["own_words"], "weights, components and basis joined from different places"),
    ("news article", "article_type"):
        (["not_stated"], "not_stated 'Standard news report' reads as a value to fill in"),
    ("news article", "section"):
        (["not_stated"], "not_stated 'General news or unspecified section' reads as a value to fill in"),
}


# Fields the repair kept that still break the contract in substance, though code's patterns now pass them (the review
# of schemas v2). scripts/kind_schemas.py refill drops them with these reasons; nothing is sent back to the model.
AFTER_REPAIR = {
    ("press release", "boilerplate_summary"):
        "own_words: a passage cut at 300 characters is still a passage; the About section is kept as a section",
    ("press release", "executives_quoted"):
        "own_words: unchanged, names and titles still gathered from quotations in different places",
    ("financial report", "key_performance_indicator"):
        "own_words: which metric is still a judgement, and its name and value are joined",
    ("product catalog", "warranty"):
        "one_value: unchanged, still the warranty of one listed product in a catalog of many",
    ("product catalog", "compliance_certification"):
        "one_value: unchanged, still the certifications of one listed product",
}


def extra_findings(kind: str) -> dict[str, list[str]]:
    """The review's findings for one kind: field name -> contract rules."""
    return {name: rules for (k, name), (rules, _why) in REVIEW.items() if k == kind}
