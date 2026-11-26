"""Complementary dual-model face comparison: buffalo_l (validated) + antelopev2 (stronger OSS pack).

``buffalo_l`` stays the FR-DOPAMS-parity primary. ``antelopev2`` is a second opinion that can
confirm or challenge the primary cosine. Combined verdicts are for review / higher confidence —
they do not replace score-final weights or the calibrated 0.90 mapped threshold until labelled
recalibration of complement-model anchors is done.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from ..scoring.config import ScoringConfig
from ..scoring.face import face_field_score
from .errors import FrPairRejected
from .local_comparer import LocalFacePairComparer
from .local_config import LocalFaceConfig
from .pair_evidence import ComparisonOutcome


@dataclass(frozen=True)
class DualComparisonResult:
    primary_model: str
    complement_model: str
    primary_cosine: Optional[float]
    complement_cosine: Optional[float]
    primary_mapped: Optional[float]
    complement_mapped: Optional[float]
    primary_criterion: Optional[str]  # pass|fail|None
    complement_criterion: Optional[str]
    primary_status: str
    complement_status: str
    agreement: Optional[str]  # agree|disagree|None
    combined_verdict: str
    """high_confidence_match | high_confidence_nonmatch | needs_review | primary_only | error"""
    face_pass_threshold: float
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _one_side(
    comparer: LocalFacePairComparer, image_a: bytes, image_b: bytes, config: ScoringConfig, threshold: float,
) -> dict[str, Any]:
    try:
        outcome = comparer.compare(image_a, image_b)
        cosine = float(outcome.similarity)
        mapped = round(face_field_score(cosine, config), 4)
        return {
            "status": "compared",
            "cosine": cosine,
            "mapped": mapped,
            "criterion": "pass" if mapped > threshold else "fail",
            "decision": outcome.decision,
            "model": outcome.model,
            "error": None,
        }
    except FrPairRejected as exc:
        return {"status": "pair_rejected", "cosine": None, "mapped": None, "criterion": None,
                "decision": None, "model": comparer.config.model_name, "error": str(exc)[:240]}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "cosine": None, "mapped": None, "criterion": None,
                "decision": None, "model": comparer.config.model_name,
                "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


class DualFacePairComparer:
    """Primary buffalo_l + complementary antelopev2."""

    def __init__(
        self,
        primary: Optional[LocalFaceConfig] = None,
        complement: Optional[LocalFaceConfig] = None,
        scoring: Optional[ScoringConfig] = None,
    ):
        self.primary_config = primary or LocalFaceConfig(model_name="buffalo_l", provider="cpu")
        self.complement_config = complement or LocalFaceConfig(
            model_name="antelopev2", provider="cpu", accept_unvalidated_model=True,
        )
        self.scoring = scoring or ScoringConfig(rule_version="score-final")
        self.threshold = float(self.scoring.face_pass_threshold)
        self._primary = LocalFacePairComparer(self.primary_config)
        self._complement = LocalFacePairComparer(self.complement_config)

    def preflight(self) -> None:
        self._primary.preflight()
        self._complement.preflight()

    def verify(self) -> None:
        self._primary.verify()
        self._complement.verify()

    def compare(self, image_a: bytes, image_b: bytes) -> DualComparisonResult:
        primary = _one_side(self._primary, image_a, image_b, self.scoring, self.threshold)
        complement = _one_side(self._complement, image_a, image_b, self.scoring, self.threshold)

        agreement = None
        if primary["criterion"] is not None and complement["criterion"] is not None:
            agreement = "agree" if primary["criterion"] == complement["criterion"] else "disagree"

        if primary["status"] != "compared" and complement["status"] != "compared":
            combined = "error"
        elif primary["status"] != "compared":
            combined = "error"
        elif complement["status"] != "compared":
            combined = "primary_only"
        elif agreement == "agree" and primary["criterion"] == "pass":
            combined = "high_confidence_match"
        elif agreement == "agree" and primary["criterion"] == "fail":
            combined = "high_confidence_nonmatch"
        else:
            combined = "needs_review"

        return DualComparisonResult(
            primary_model=self.primary_config.model_name,
            complement_model=self.complement_config.model_name,
            primary_cosine=primary["cosine"],
            complement_cosine=complement["cosine"],
            primary_mapped=primary["mapped"],
            complement_mapped=complement["mapped"],
            primary_criterion=primary["criterion"],
            complement_criterion=complement["criterion"],
            primary_status=primary["status"],
            complement_status=complement["status"],
            agreement=agreement,
            combined_verdict=combined,
            face_pass_threshold=self.threshold,
            detail={"primary": primary, "complement": complement},
        )

    def as_primary_outcome(self, image_a: bytes, image_b: bytes) -> ComparisonOutcome:
        """Compatibility shim: return the primary (buffalo_l) ComparisonOutcome only."""
        return self._primary.compare(image_a, image_b)
