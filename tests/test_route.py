"""tests/test_route.py: the readers' routing: states, measured gains with their fallback, and both rankings."""

from refinery import route


def _fields(**kw):
    base = {f: ("accepted", 0.99) for f in ("title", "authors", "date", "issuer", "identifier", "place")}
    base.update(kw)
    return base


def test_states_bin_unresolved_chances():
    assert route.state("accepted", 0.97) == "accepted"
    assert route.state("not_found", None) == "not_found"
    assert route.state("unresolved", 0.3) == "unresolved:0.25"
    assert route.state("unresolved", 0.95) == "unresolved:0.90"


def test_gains_use_a_bin_with_enough_values_and_fall_back_to_the_status():
    rows = [{"field": "date", "state": "not_found", "right_without": 0, "right_with": i % 2} for i in range(40)]
    rows += [{"field": "date", "state": "unresolved:0.50", "right_without": 0, "right_with": 1} for _ in range(25)]
    rows += [{"field": "date", "state": "unresolved:0.90", "right_without": 1, "right_with": 1} for _ in range(3)]
    g = route.gains(rows)
    assert g["date"]["not_found"] == 0.5 and g["date"]["unresolved:0.50"] == 1.0
    assert g["date"]["unresolved:0.90"] is None, "3 values: too few for the bin"
    assert route.field_gain(g, "date", "unresolved:0.90") == g["date"]["unresolved"] > 0


def test_the_rankings_spend_the_budget_differently():
    table = {"date": {"not_found": 0.6}, "title": {"unresolved": 0.1, "unresolved:0.75": 0.1}}
    docs = [{"key": "a", "chars": 2_000, "fields": _fields(date=("not_found", None))},
            {"key": "b", "chars": 2_000, "fields": _fields(title=("unresolved", 0.8))},
            {"key": "c", "chars": 8_000, "fields": _fields(title=("unresolved", 0.05))},
            {"key": "d", "chars": 2_000, "fields": _fields()}]
    assert route.select(docs, budget=3.0, table=table) == ["a"], "the biggest gain for its cost first"
    assert route.select(docs, budget=20.0, table=table) == ["a", "b", "c"]
    assert route.select(docs, budget=3.0, rule="lowest") == ["a"], "a field not found counts as zero"
    assert route.select(docs, budget=20.0, rule="lowest") == ["a", "c", "b"]
    assert "d" not in route.select(docs, budget=100.0, rule="lowest"), "a document with every field accepted"


def test_a_trusted_absence_is_settled_for_routing():
    from refinery import route

    assert route.state("not_stated", None) == "not_stated" and route.state("not_found", None) == "not_found"
    settled = {"key": "a", "chars": 100, "fields": {"title": ("accepted", 0.95), "identifier": ("not_stated", None)}}
    open_ = {"key": "b", "chars": 100, "fields": {"title": ("accepted", 0.95), "identifier": ("not_found", None)}}
    assert route.select([settled, open_], 100, rule="lowest") == ["b"]
    assert route.lowest(settled["fields"]) == 1.0 and route.lowest(open_["fields"]) == 0.0


def test_a_field_no_release_accepts_is_routed_by_its_best_value_d45():
    rows = [{"field": "title", "state": "unresolved:0.50", "right_without": 0, "right_with": 0,
             "best_without": 0, "best_with": i % 4 != 0} for i in range(40)]
    rows += [{"field": "date", "state": "unresolved:0.50", "right_without": 0, "right_with": 1,
              "best_without": 1, "best_with": 1} for _ in range(30)]
    g = route.gains(rows)
    assert g["title"]["measure"] == "best" and g["title"]["unresolved:0.50"] == 0.75
    assert g["date"]["measure"] == "accepted" and g["date"]["unresolved:0.50"] == 1.0, "accepted values first"
    docs = [{"key": "t", "chars": 1_000, "fields": _fields(title=("unresolved", 0.6))}]
    assert route.select(docs, budget=5.0, table=g) == ["t"], "read although no title can be accepted"
    none = route.gains([{**r, "best_with": 0} for r in rows if r["field"] == "title"])
    assert route.select(docs, budget=5.0, table=none) == [], "no gain of either kind: not read"
