"""Unveränderliche Referenzartefakte und Cache-Schlüssel (DEC-046). Der Schlüssel bindet die
Konfiguration und Eingaben. G4-Referenzkennzahlen gehören zur Bewertung mit Labels.
"""

from collections.abc import Iterable
from typing import Self

from pydantic import model_validator

from vigiscoutx.domain.hashing import canonical_sha256
from vigiscoutx.domain.types import FrozenModel, Sha256Hex, SignalGroup


def reference_sample_ids_sha256(sample_ids: Iterable[str]) -> str:
    """Hash der sortierten Reference-Sample-IDs (reihenfolgeunabhängig, Duplikate unzulässig)."""
    ids = sorted(sample_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Reference-Sample-IDs müssen nicht leer und eindeutig sein")
    return canonical_sha256(ids)


class ReferenceCacheKey(FrozenModel):
    group: SignalGroup
    dataset_snapshot_sha256: Sha256Hex
    split_manifest_sha256: Sha256Hex
    reference_sample_ids_sha256: Sha256Hex
    preprocessing_sha256: Sha256Hex
    model_weights_sha256: Sha256Hex | None
    signal_config_sha256: Sha256Hex

    @model_validator(mode="after")
    def _model_relevance(self) -> Self:
        needs_model = self.group is not SignalGroup.G2_DATA_QUALITY
        if needs_model != (self.model_weights_sha256 is not None):
            raise ValueError("Model-Weight-Hash: für G1/G3/G4 erforderlich, für G2 unzulässig")
        return self

    def key_sha256(self) -> str:
        return canonical_sha256(self)
