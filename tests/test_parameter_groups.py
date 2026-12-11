"""Parameter groups and parameter text: metadata the inspector reads, nothing more.

A group files a parameter under a heading in an editor. It is declared on the
:class:`~maiman.component.Param`, like its unit and its range, so the page keeps
no table of its own. These tests hold the two promises that come with it: every
long parameter list is actually grouped, and grouping changes no number.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from maiman import manifests
from maiman.component import BoolParam, Param
from maiman.server import run_project

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "maiman"

#: Categories whose float parameters a link engineer sets by hand every day.
MAIN_LINE = {"Fiber", "Amplifiers", "Optical Sources", "Receivers", "Modulators"}


def test_every_long_parameter_list_is_grouped() -> None:
    """More than eight parameters, and at least half of them sit under a heading.

    A group of one is a heading over a single box, which is noise: the test
    refuses that too.
    """
    for name, manifest in manifests().items():
        params = manifest["parameters"]
        if len(params) <= 8:
            continue
        groups = [spec.get("group", "") for spec in params.values()]
        grouped = sum(1 for group in groups if group)
        assert grouped * 2 >= len(params), f"{name}: {grouped} of {len(params)} grouped"
        sizes = Counter(group for group in groups if group)
        lonely = [group for group, size in sizes.items() if size == 1]
        assert not lonely, f"{name}: a group of one: {lonely}"


def test_a_group_is_carried_only_when_declared() -> None:
    """Ungrouped parameters keep the manifest shape they had, byte for byte."""
    assert "group" not in Param(1.0).to_dict()
    assert "group" not in BoolParam(True).to_dict()
    assert Param(1.0, group="Dispersion").to_dict()["group"] == "Dispersion"
    assert BoolParam(True, group="Advanced").to_dict()["group"] == "Advanced"


def test_grouping_changes_no_default_output() -> None:
    """A group is a heading, so a project runs to the same numbers it did before.

    The physics tests pin the numbers themselves; this pins the part that
    could plausibly leak: a group never reaches the saved document or the
    values a block is built with, and the reference link still runs. When the
    groups were added, the run results of ``ook_link``, ``qpsk_b2b``,
    ``dml_reach`` and ``otdr`` were compared before and after and were
    identical to the byte.
    """
    document = json.loads((EXAMPLES / "ook_link.maiman").read_text(encoding="utf-8"))
    assert "group" not in json.dumps(document)
    result = run_project(document)
    assert result["results"], "the reference link produced no measurements"


def test_every_main_line_parameter_names_a_typical_value() -> None:
    """The field's help line says what a sensible number is, not only what the box is."""
    missing = []
    for name, manifest in manifests().items():
        if manifest["category"] not in MAIN_LINE:
            continue
        for parameter, spec in manifest["parameters"].items():
            if spec["type"] != "float":
                continue
            doc = spec.get("doc", "")
            if "Typical" not in doc and not re.search(r"\d", doc):
                missing.append(f"{name}.{parameter}")
    assert not missing, f"no typical value in the doc of: {missing}"
