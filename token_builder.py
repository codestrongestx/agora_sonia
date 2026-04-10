"""Agora RTC token generation utility."""

from agora_realtime_ai_api.token_builder.realtimekit_token_builder import RealtimekitTokenBuilder


def build_agora_token(
    app_id: str,
    app_cert: str,
    channel_name: str,
    uid: int = 0,
    expiration: int = 3600,
) -> str:
    """Generate an Agora RTC token for a channel.

    Args:
        app_id: Agora App ID.
        app_cert: Agora App Certificate.
        channel_name: Channel to join.
        uid: User ID (0 = no auth on uid).
        expiration: Token lifetime in seconds (default 1 hour).

    Returns:
        The RTC token string.
    """
    return RealtimekitTokenBuilder.build_token(
        app_id, app_cert, channel_name, uid, expiration
    )
