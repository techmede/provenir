"""Core provenance primitives: LSH fingerprints + Merkle commitments."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Locality-Sensitive Hashing for embedding trajectories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LSHParams:
    """Random hyperplane LSH parameters."""

    n_bits: int = 128
    seed: int = 0xC0FFEE
    dim: Optional[int] = None  # set on first fit


class SimHashLSH:
    """Random-hyperplane (SimHash) LSH for cosine-similar embeddings.

    Produces a compact binary fingerprint per vector; Hamming distance on the
    fingerprint approximates cosine distance on the underlying vector.
    """

    def __init__(self, params: LSHParams = LSHParams()):
        self.params = params
        self._planes: Optional[np.ndarray] = None

    def fit(self, dim: int) -> "SimHashLSH":
        rng = np.random.default_rng(self.params.seed)
        self._planes = rng.standard_normal((self.params.n_bits, dim)).astype(
            np.float32
        )
        return self

    def fingerprint(self, vectors: np.ndarray) -> np.ndarray:
        """Return an (n, n_bits//8) uint8 array of packed fingerprints."""
        if self._planes is None:
            self.fit(vectors.shape[-1])
        assert self._planes is not None
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        signs = (vectors @ self._planes.T) >= 0  # (n, n_bits)
        packed = np.packbits(signs, axis=1)  # (n, n_bits//8)
        return packed

    @staticmethod
    def hamming(a: np.ndarray, b: np.ndarray) -> int:
        """Bitwise Hamming distance between two packed fingerprints."""
        return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


# ---------------------------------------------------------------------------
# Merkle tree over per-step commitments
# ---------------------------------------------------------------------------


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


@dataclass
class MerkleProof:
    leaf_index: int
    leaf: bytes
    siblings: List[bytes]
    root: bytes

    def to_hex(self) -> dict:
        return {
            "leaf_index": self.leaf_index,
            "leaf": self.leaf.hex(),
            "siblings": [s.hex() for s in self.siblings],
            "root": self.root.hex(),
        }


class MerkleTree:
    """Binary Merkle tree (SHA-256) over an ordered list of leaves."""

    def __init__(self, leaves: Sequence[bytes]):
        if not leaves:
            raise ValueError("Merkle tree requires >=1 leaf")
        self.leaves: List[bytes] = [_h(x) for x in leaves]
        self._levels: List[List[bytes]] = [self.leaves]
        cur = self.leaves
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                left = cur[i]
                right = cur[i + 1] if i + 1 < len(cur) else cur[i]
                nxt.append(_h(left + right))
            self._levels.append(nxt)
            cur = nxt

    @property
    def root(self) -> bytes:
        return self._levels[-1][0]

    def proof(self, index: int) -> MerkleProof:
        if not 0 <= index < len(self.leaves):
            raise IndexError(index)
        siblings: List[bytes] = []
        idx = index
        for level in self._levels[:-1]:
            sibling_idx = idx ^ 1
            if sibling_idx >= len(level):
                sibling_idx = idx  # duplicated odd tail
            siblings.append(level[sibling_idx])
            idx //= 2
        return MerkleProof(
            leaf_index=index, leaf=self.leaves[index], siblings=siblings, root=self.root
        )

    @staticmethod
    def verify(proof: MerkleProof) -> bool:
        h = proof.leaf
        idx = proof.leaf_index
        for sib in proof.siblings:
            if idx % 2 == 0:
                h = _h(h + sib)
            else:
                h = _h(sib + h)
            idx //= 2
        return h == proof.root


# ---------------------------------------------------------------------------
# Provenance receipts
# ---------------------------------------------------------------------------


@dataclass
class StepCommitment:
    """A single generation-step commitment."""

    step: int
    token_id: Optional[int]
    fingerprint_hex: str  # LSH fingerprint of the hidden state / embedding
    logits_digest_hex: str  # SHA-256 of top-k logits (rounded, deterministic)
    timestamp_ns: int = field(default_factory=lambda: time.time_ns())

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode("utf-8")


@dataclass
class ProvenanceReceipt:
    """Tamper-evident audit trail for one generation."""

    model_id: str
    prompt_digest_hex: str
    output_digest_hex: str
    merkle_root_hex: str
    n_steps: int
    lsh_params: dict
    created_ns: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, blob: str) -> "ProvenanceReceipt":
        return cls(**json.loads(blob))


def digest_text(text: str) -> str:
    return _h(text.encode("utf-8")).hex()


def digest_topk_logits(
    logits: np.ndarray, k: int = 16, decimals: int = 4
) -> str:
    """Deterministic digest of top-k logits (indices + rounded values)."""
    if logits.ndim != 1:
        raise ValueError("expected 1-D logits")
    k = min(k, logits.shape[0])
    top_idx = np.argpartition(-logits, k - 1)[:k]
    top_idx = top_idx[np.argsort(-logits[top_idx])]
    top_vals = np.round(logits[top_idx], decimals=decimals)
    payload = json.dumps(
        {"i": top_idx.tolist(), "v": top_vals.tolist()}, sort_keys=True
    ).encode("utf-8")
    return _h(payload).hex()


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


class ProvenanceRecorder:
    """Streaming recorder for per-step commitments during generation."""

    def __init__(
        self,
        model_id: str,
        prompt: str,
        lsh: Optional[SimHashLSH] = None,
    ):
        self.model_id = model_id
        self.prompt = prompt
        self.lsh = lsh or SimHashLSH()
        self._commits: List[StepCommitment] = []
        self._output_tokens: List[str] = []

    def record(
        self,
        step: int,
        hidden: np.ndarray,
        logits: np.ndarray,
        token_id: Optional[int] = None,
        token_text: Optional[str] = None,
    ) -> StepCommitment:
        fp = self.lsh.fingerprint(hidden)[0]
        commit = StepCommitment(
            step=step,
            token_id=token_id,
            fingerprint_hex=fp.tobytes().hex(),
            logits_digest_hex=digest_topk_logits(logits),
        )
        self._commits.append(commit)
        if token_text is not None:
            self._output_tokens.append(token_text)
        return commit

    def finalize(self) -> tuple[ProvenanceReceipt, MerkleTree]:
        if not self._commits:
            raise RuntimeError("no steps recorded")
        leaves = [c.to_bytes() for c in self._commits]
        tree = MerkleTree(leaves)
        output_text = "".join(self._output_tokens)
        receipt = ProvenanceReceipt(
            model_id=self.model_id,
            prompt_digest_hex=digest_text(self.prompt),
            output_digest_hex=digest_text(output_text),
            merkle_root_hex=tree.root.hex(),
            n_steps=len(self._commits),
            lsh_params={
                "n_bits": self.lsh.params.n_bits,
                "seed": self.lsh.params.seed,
            },
            created_ns=time.time_ns(),
        )
        return receipt, tree

    @property
    def commitments(self) -> List[StepCommitment]:
        return list(self._commits)
