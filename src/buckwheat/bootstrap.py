"""The builder of a Harness."""

import logging

from buckwheat.config import Config
from buckwheat.harness import Harness
from buckwheat.plugin import check_plugins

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
    harness = Harness(list(config.agents.values()), config.session_store)
    # A Tool that no Agent holds is offered one Turn at a time: it needs a check too.
    check_plugins({f"tools.{name}": tool for name, tool in config.tools.items()})
    logger.info(
        "startup",
        extra={
            "agent_names": list(config.agents),
            "model_names": list(config.models),
            "tool_names": list(config.tools),
            "session_store": type(config.session_store).__name__,
        },
    )
    return harness
