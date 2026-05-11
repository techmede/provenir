"""provenir: cryptographic provenance for LLM outputs."""
from .core import (
    LSHParams,
    MerkleProof,
    MerkleTree,
    ProvenanceReceipt,
    ProvenanceRecorder,
    SimHashLSH,
    StepCommitment,
    digest_text,
    digest_topk_logits,
)
from .export import to_json, to_sarif
from .verify import VerificationResult, verify_merkle_inclusion, verify_output

__version__ = "0.1.0"

__all__ = [
    "LSHParams",
    "MerkleProof",
    "MerkleTree",
    "ProvenanceReceipt",
    "ProvenanceRecorder",
    "SimHashLSH",
    "StepCommitment",
    "VerificationResult",
    "digest_text",
    "digest_topk_logits",
    "to_json",
    "to_sarif",
    "verify_merkle_inclusion",
    "verify_output",
]
