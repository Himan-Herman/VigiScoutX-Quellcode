"""Prüft die RunConfig-Vorlage für die reale Kalibrierung (DEC-079). Der kanonische SHA-256
bindet die Vorlage zusätzlich zur Freigabe. W und R in der Vorlage sind Platzhalter; die
Endkonfiguration übernimmt die kalibrierten Werte aus dem Freeze.
"""

from typing import Final

from calibration_runner.freeze_assembly import TemplateMethods, template_methods
from vigiscoutx.config.scientific_config import require_frozen_policy_refs
from vigiscoutx.domain.hashing import canonical_sha256
from vigiscoutx.domain.refs import SeedBundle
from vigiscoutx.domain.types import PerformanceMetric
from vigiscoutx.errors import IntegrityError
from vigiscoutx.experiment.run_config import RunConfig
from vigiscoutx.experiment.types import EvaluationMetric

REAL_TEMPLATE_EVALUATION_METRICS: Final = (
    EvaluationMetric.SENSITIVITY,
    EvaluationMetric.SPECIFICITY,
    EvaluationMetric.FALSE_ALARM_RATE,
    EvaluationMetric.PRECISION,
    EvaluationMetric.F1,
    EvaluationMetric.DETECTION_DELAY,
)
REAL_TEMPLATE_SEEDS: Final = SeedBundle(
    split_seed=0,
    model_development_seed=0,
    sampling_seed=0,
    shift_seed=0,
    statistical_seed=0,
    repeat_id=0,
)
TEMPLATE_WINDOW_SIZE: Final = 128
"""Platzhalter; W wird in der Calibration aus {128, 256} bestimmt (DEC-051)."""
TEMPLATE_REPETITIONS: Final = 100
"""Platzhalter; R wird in der Calibration aus {100, 200, 400} bestimmt (DEC-058)."""
REAL_TEMPLATE_SHA256: Final = "9fada8875e58c3bf0c495682c7a3136927d0d171ef2e3e1338e7ef85a53aff35"
"""Kanonischer Hash der freigegebenen Vorlage (DEC-079, DEC-081)."""
REAL_RELEVANCE_METRIC: Final = PerformanceMetric.BALANCED_ACCURACY
REAL_CLEAN_QUANTILE: Final = 0.95


def validate_real_template(template: RunConfig) -> TemplateMethods:
    """Harte Prüfung der realen Vorlage vor jedem realen Datenzugriff; Abweichung = FAIL."""
    methods = template_methods(template)
    scientific = template.scientific
    require_frozen_policy_refs(scientific.risk_policy, scientific.recommendation_policy)
    checks: dict[str, tuple[object, object]] = {
        "evaluation_metrics": (template.evaluation_metrics, REAL_TEMPLATE_EVALUATION_METRICS),
        "seeds": (template.seeds, REAL_TEMPLATE_SEEDS),
        "monitoring.window_size": (scientific.monitoring.window_size, TEMPLATE_WINDOW_SIZE),
        "repetitions": (template.repetitions, TEMPLATE_REPETITIONS),
        "relevance.performance_metric": (
            scientific.relevance.performance_metric,
            REAL_RELEVANCE_METRIC,
        ),
        "relevance.clean_quantile": (scientific.relevance.clean_quantile, REAL_CLEAN_QUANTILE),
    }
    mismatches = sorted(name for name, (have, want) in checks.items() if have != want)
    if mismatches:
        raise IntegrityError(f"Reale Calibration-Vorlage weicht von der Freigabe ab: {mismatches}")
    actual = canonical_sha256(template)
    if actual != REAL_TEMPLATE_SHA256:
        raise IntegrityError(
            f"Reale Calibration-Vorlage ist nicht die freigegebene Vorlage: {actual} "
            f"≠ {REAL_TEMPLATE_SHA256}"
        )
    return methods
