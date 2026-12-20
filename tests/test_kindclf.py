"""tests/test_kindclf.py: what the kind classifier reads, its training file, its top two and its scores (fastText
itself runs only on the VM, so a stand-in with fastText's predict shape plays the model here)."""

from refinery import kindclf


class FakeModel:
    """fastText's predict: a list of label tuples and a list of probability arrays, k per text."""

    def __init__(self, answers):
        self.answers = answers

    def predict(self, texts, k=2):
        out = [self.answers[t] for t in texts]
        return [tuple(a[0][:k]) for a in out], [list(a[1][:k]) for a in out]


def test_prep_folds_digits_case_and_space_and_reads_the_head_only():
    t = "Minutes of the\n\nBoard  Meeting, March 3, 2021" + "x" * 5_000
    p = kindclf.prep(t)
    assert p.startswith("minutes of the board meeting, march 0, 0000") and len(p) <= kindclf.HEAD


def test_the_training_file_has_one_labelled_line_per_document(tmp_path):
    counts = kindclf.write_train_file(tmp_path / "train.txt", [
        ("meeting minutes", "Minutes of the Board"), ("court decision", "IN THE SUPREME COURT"),
        (None, "no kind"), ("menu", "   ")])
    lines = (tmp_path / "train.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ["__label__meeting_minutes minutes of the board", "__label__court_decision in the supreme court"]
    assert counts == {"meeting minutes": 1, "court decision": 1}
    assert kindclf.kind_of(kindclf.label_of("seo scrape")) == "seo scrape"


def test_predict_gives_two_kinds_and_the_scores_count_the_second_when_unsure():
    texts = ["minutes text", "court text", "menu text"]
    model = FakeModel({
        kindclf.prep("minutes text"): (("__label__meeting_minutes", "__label__meeting_agenda"), (0.95, 0.03)),
        kindclf.prep("court text"): (("__label__legal_filing", "__label__court_decision"), (0.55, 0.40)),
        kindclf.prep("menu text"): (("__label__recipe", "__label__menu"), (0.90, 0.05))})
    preds = kindclf.predict(model, texts)
    assert preds[1] == ("legal filing", 0.55, "court decision", 0.40)
    s = kindclf.score(["meeting minutes", "court decision", "menu"], preds)
    assert s["accuracy"] == round(1 / 3, 4) and s["second_kind_runs"] == 1
    assert s["right_kind_run"] == round(2 / 3, 4), "the unsure court document runs its second kind's programs too"
    assert kindclf.macro_f1(["a", "b"], ["a", "b"]) == 1.0 and kindclf.macro_f1(["a"], ["b"]) == 0.0
