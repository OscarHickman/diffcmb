"""Refuse chains made with the phi rescale move before its 2026-11-28 prior fix.

`coverage_ensemble_chain.py` records `phi_rescale_move_version` (2 = the move's
acceptance ratio carries Block 4's proper C_L^phiphi prior). Chains that used the
move without the key targeted the flat-prior posterior and are invalid
(achievements.md, 2026-11-28). Every reader of chains calls this on load.
"""

PHI_RESCALE_MOVE_VERSION = 2  # must match coverage_ensemble_chain.py's metadata


def require_valid_phi_rescale(d, path) -> None:
    """Raise ValueError if chain `d` (an NpzFile) used the pre-fix rescale move."""
    if "phi_rescale_move" not in d.files or not bool(d["phi_rescale_move"]):
        return
    ver = int(d["phi_rescale_move_version"]) if "phi_rescale_move_version" in d.files else 1
    if ver < PHI_RESCALE_MOVE_VERSION:
        raise ValueError(
            f"{path}: made with the phi rescale move before the 2026-11-28 prior fix "
            f"(version {ver} < {PHI_RESCALE_MOVE_VERSION}); its target ignored the "
            "C_L^phiphi prior, so the chain is invalid (achievements.md, 2026-11-28)")
