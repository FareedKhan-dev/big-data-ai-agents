"""tests/test_embed.py: the Surveyor's grouping on synthetic embeddings (the model itself runs only on the VM)."""

import importlib.util

import numpy as np
import pytest

from refinery import config


@pytest.fixture(scope="module")
def embed():
    spec = importlib.util.spec_from_file_location("embed_vm", config.ROOT / "vm" / "embed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_layout_classes(embed):
    assert [embed.layout_class(e, p, 4) for e, p in
            [("docling", 2), ("docling", 9), ("rolmOCR", 4), ("rolmOCR", 5)]] == [0, 1, 2, 3]


def test_groups_cross_topic_and_layout_and_draw_twelve_each(embed):
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(16, 32))
    topic_true = np.repeat(np.arange(16), 100)
    emb = centres[topic_true] + 0.01 * rng.normal(size=(1600, 32))
    keys = [f"s/{i // 1000:04d}:{i % 1000:03d}" for i in range(1600)]
    layout = [i % 4 for i in range(1600)]
    found = embed.topics(emb)
    assert len(set(zip(topic_true.tolist(), found.tolist()))) == 16, "well separated topics are recovered"
    out = embed.survey(keys, found, layout)
    assert len(out["sizes"]) == 64 and len(out["survey"]) == 64 * 12 and not out["shortfall"]
    assert all(out["group_of"][k] == g for g, k in out["survey"])
    assert out == embed.survey(keys, found, layout), "the survey list repeats exactly"


def test_a_small_group_is_taken_whole_and_counted(embed):
    keys = [f"k{i}" for i in range(20)]
    out = embed.survey(keys, np.zeros(20, dtype=int), [0] * 15 + [3] * 5)
    assert out["shortfall"] == {3: 7} and len(out["survey"]) == 12 + 5 and len(out["empty_groups"]) == 62
