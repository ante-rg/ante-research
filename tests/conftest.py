"""Shared pytest fixtures."""

from evaluation_fixture import CONFIG, FIRST, make_rows
import pytest

from ante.evaluation import build_eval_data


@pytest.fixture
def rows():
    """The hand-built rows of `evaluation_fixture`, one per eligible account-week."""
    return make_rows()


@pytest.fixture
def data(rows):
    """`EvalData` for the hand-built rows."""
    return build_eval_data(rows, FIRST, config=CONFIG)
