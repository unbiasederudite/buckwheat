from agent.exceptions import describe_error


def test_an_error_is_described_by_its_class_name_and_message() -> None:
    assert describe_error(ValueError("bad value")) == "ValueError: bad value"


def test_an_error_without_a_message_is_described_by_its_class_name() -> None:
    assert describe_error(KeyError()) == "KeyError"
