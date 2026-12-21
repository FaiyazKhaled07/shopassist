"""The eval grader itself must be correct, or the eval scores mean nothing."""

from evals.run_evals import grade, normalize


def test_normalize_handles_typographic_characters():
    assert normalize("I couldn\u2019t find it \u2013 double\u2011check") == \
        "i couldn't find it - double-check"


def test_grader_catches_invented_services_emoji_and_phone_numbers():
    case = {"must_not_include": ["store credit"], "must_include": []}
    run = {"reply": "\u2705 We can offer store credit. Call 1800-123-456.",
           "paused": False, "tools_called": []}
    failures = grade(case, run)
    assert any("store credit" in f for f in failures)
    assert any("emoji" in f for f in failures)
    assert any("phone" in f for f in failures)


def test_grader_passes_a_good_reply():
    case = {"expected_tools": ["lookup_order"], "must_include": [["3 to 5"]]}
    run = {"reply": "It arrives in 3 to 5 days.", "paused": False,
           "tools_called": ["lookup_order"]}
    assert grade(case, run) == []