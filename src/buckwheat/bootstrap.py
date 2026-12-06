"""The builder of a Harness."""

import logging

from buckwheat.config import Config
from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.harness import Harness

logger = logging.getLogger(__name__)


def build_harness(config: Config) -> Harness:
    """Build a Harness from a Config.

    Args:
        config: The validated Config.

    Returns:
        The new Harness.

    Raises:
        ConfigError: If a plugin fails its setup check.
    """
    for location, plugin in config.plugins().items():
        try:
            plugin.check_setup()
        except ConfigError as error:
            msg = f"Cannot set up {location} (Caused by {describe_error(error, show_message=True)})"
            raise ConfigError(msg) from error
    logger.info(
        "startup",
        extra={
            "agent_names": list(config.agents),
            "model_names": list(config.models),
            "tool_names": list(config.tools),
            "compaction": None if config.compaction is None else type(config.compaction).__name__,
            "memory": type(config.memory).__name__,
        },
    )
    return Harness(
        config.agents,
        config.models,
        config.tools,
        config.memory,
        config.compaction,
    )
