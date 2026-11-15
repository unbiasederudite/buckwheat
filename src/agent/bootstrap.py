"""Building the application from a validated configuration."""

from agent.config import Config
from agent.exceptions import ConfigError
from agent.libraries import apply_library_settings
from agent.manager import SessionManager


def build_session_manager(config: Config) -> SessionManager:
    """Build a SessionManager from a validated Config.

    Args:
        config: The Config to build from.

    Returns:
        The SessionManager built from the Config.

    Raises:
        ConfigError: If a library setting is invalid or a plugin fails its startup check.
    """
    apply_library_settings(config.library_settings)
    for location, plugin in config.plugins().items():
        try:
            plugin.check_setup()
        except ConfigError as error:
            msg = f"Cannot set up {location}: {error}"
            raise ConfigError(msg) from error
    return SessionManager(
        config.agents,
        config.models,
        config.tools,
        config.memory,
        config.compaction,
        max_user_message_chars=config.max_user_message_chars,
    )
