from agent.messages import Message, TextPart


def test_message_survives_json_round_trip() -> None:
    message = Message(
        role="assistant",
        parts=[TextPart(text="Hello!")],
    )

    restored = Message.model_validate_json(message.model_dump_json())

    assert restored == message


def test_message_text_joins_its_parts() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Hello"), TextPart(text=" there")])

    assert message.text == "Hello there"
