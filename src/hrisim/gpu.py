"""A small helper for work in Warp, used on both sides."""

import warp as wp


def recorded(function, device):
    """Record a function's work once, so that repeating it costs a single call. On the CPU too, where Python would take longer than the work."""
    with wp.ScopedCapture(device=device) as capture:
        function()
    replay = lambda: wp.capture_launch(capture.graph)
    replay.keeps = function  # and with it every array it uses. A freed array would be overwritten by later replays
    return replay
