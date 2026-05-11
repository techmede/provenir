"""Export verification results for CI pipelines (JSON and SARIF 2.1.0)."""
from __future__ import annotations

import json
from typing import Iterable

from .verify import VerificationResult

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/"
    "Schemata/sarif-schema-2.1.0.json"
)


def to_json(result: VerificationResult, indent: int = 2) -> str:
    return json.dumps(result.to_dict(), indent=indent, sort_keys=True)


def to_sarif(
    results: Iterable[VerificationResult], tool_version: str = "0.1.0"
) -> str:
    """Render verification outcomes as a SARIF 2.1.0 log."""
    sarif_results = []
    for i, r in enumerate(results):
        if r.ok:
            continue
        sarif_results.append(
            {
                "ruleId": "provenir/tampered-output",
                "level": "error",
                "message": {
                    "text": "; ".join(r.notes)
                    or "provenance verification failed"
                },
                "properties": {
                    "semanticDrift": r.semantic_drift,
                    "driftThreshold": r.drift_threshold,
                    "merkleOk": r.merkle_ok,
                    "outputDigestOk": r.output_digest_ok,
                    "checkedSteps": r.n_checked,
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f"output-{i}"}
                        }
                    }
                ],
            }
        )
    sarif = {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "provenir",
                        "version": tool_version,
                        "informationUri": "https://github.com/sushaan-k/provenir",
                        "rules": [
                            {
                                "id": "provenir/tampered-output",
                                "name": "TamperedOutput",
                                "shortDescription": {
                                    "text": "LLM output deviates from its provenance receipt"
                                },
                                "fullDescription": {
                                    "text": "The candidate output failed Merkle, "
                                    "digest, or semantic-drift checks against the "
                                    "issued provenance receipt."
                                },
                                "defaultConfiguration": {"level": "error"},
                            }
                        ],
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, sort_keys=True)
