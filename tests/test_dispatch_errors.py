"""A model bug must surface as a server error, not be relabelled as an unavailable model."""
import pytest
from conftest import H, build_client

from finarena.dispatch import run_sentiment
from finarena.main import Registry


class BuggySentiment:
    """A model whose internals hit an ordinary programming error (KeyError / IndexError)."""

    def __init__(self, exc):
        self.exc = exc

    def predict(self, texts, strategy):
        raise self.exc


# KeyError and IndexError are LookupError subclasses: only StrategyUnavailable means "not available".
@pytest.mark.parametrize("exc", [KeyError("label"), IndexError("list index out of range")])
def test_internal_lookup_errors_are_not_reported_as_model_unavailable(exc):
    with pytest.raises(type(exc)):
        run_sentiment(Registry(sentiment=BuggySentiment(exc)), ["x"], "auto")


def test_model_bug_is_a_500_not_a_503():
    client = build_client()
    client.app.state.registry.sentiment = BuggySentiment(KeyError("label"))
    r = client.post("/v1/sentiment", json={"texts": ["hi"]}, headers=H)
    assert r.status_code == 500, (r.status_code, r.text)
