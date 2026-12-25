"""A small helper for GPU work, used on both sides."""

import warp as wp


def recorded(function, device):
    """Record a function's GPU work once, so that repeating it costs a single call. On the CPU it just runs."""
    if not wp.get_device(device).is_cuda:
        return function
    with wp.ScopedCapture(device=device) as capture:
        function()
    replay = lambda: wp.capture_launch(capture.graph)
    replay.keeps = function  # and with it every array it uses. A freed array would be overwritten by later replays
    return replay
