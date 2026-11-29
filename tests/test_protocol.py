"""Tests for distributed.protocol (use socket.socketpair, no real network).

TODO:
- send_message/recv_message round-trip for header-only and header+payload
- large payload (a full image) arrives intact across partial recv() calls
- recv_message on a closed socket raises the disconnect error
"""
