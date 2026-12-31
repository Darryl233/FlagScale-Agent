"""Replay previously released records only for reviewed, equivalent parser versions."""

# Pin both sides. A future parser edit needs a new review or a fresh measurement.
_ORIGINAL = "10d40aadcd35c72d014f7e6c46eba4455438593304c06936cfdb7a7bbcfd9591"
_HINT_REPLAY = "20d219548c87a57b89db07d6633b8c7b01e2b15d62dd347f881314232fd17c3a"
_BEFORE_JOIN = "e6a204175d2bf46ce598c534d753a5b6a97bdbd4234a868cd88d544360e8bc7b"
_CURRENT = "be0073540342011a7b002748b3e68545005840bb53bd846c9c6c833139bc3976"
_FIRST_SCOPE = "ETP/EGTP traffic only, fixed EP, balanced routing. Verify implementation."


def replay_format(measured, stored):
    """Rebuild the expected original record before the caller's full equality check."""
    versions = stored.get("parser")
    previous = versions.get("measurements") if isinstance(versions, dict) else None
    if measured["parser"]["measurements"] != _CURRENT or previous not in (
        _ORIGINAL,
        _HINT_REPLAY,
        _BEFORE_JOIN,
    ):
        return measured
    projected = dict(measured, parser=dict(measured["parser"], measurements=previous))
    # These releases ignored lines beginning with RSI_IMPLEMENTATION. A stored
    # measurement never acquires a missing endpoint via verification alone.
    if joined := measured["evidence"].get("joined_implementation_lines"):
        evidence = dict(measured["evidence"])
        del evidence["joined_implementation_lines"]
        evidence["implementations"] = {
            k: v for k, v in evidence["implementations"].items() if k not in joined
        }
        projected["evidence"] = evidence
    # The first parser ran with both revisions of the automatic GTP hint.
    evidence = stored.get("evidence")
    old_hint = evidence.get("gtp_bounds") if isinstance(evidence, dict) else None
    if (
        previous != _ORIGINAL
        or not isinstance(old_hint, dict)
        or old_hint.get("scope") != _FIRST_SCOPE
    ):
        return projected
    current = projected["evidence"].get("gtp_bounds")
    if not isinstance(current, dict) or "row_bounds" not in current:
        return measured
    hint = dict(current, scope=_FIRST_SCOPE)
    del hint["row_bounds"]
    return dict(projected, evidence=dict(projected["evidence"], gtp_bounds=hint))
