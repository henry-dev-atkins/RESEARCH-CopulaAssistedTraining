"""Domain errors for experiment input and evidence failures."""

from __future__ import annotations

from .config import ConfigError


class DataError(ConfigError):
    """A required external input or bound artefact is missing."""


class EvidenceIntegrityError(DataError):
    """A supplied artefact exists but fails its recorded identity checks."""
