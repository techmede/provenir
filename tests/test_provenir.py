"""Tests for provenir."""
import json

import numpy as np
import pytest

from provenir import (
    MerkleTree,
    ProvenanceRecorder,
    SimHashLSH,
    to_json,
    to_sarif,
    verify_output,
)
from provenir.core import digest_text


# ---------- LSH ----------


def test_lsh_fingerprint_shape():
    lsh = SimHashLSH().fit(64)
    fps = lsh.fingerprint(np.random.randn(5, 64).astype(np.float32))
    assert fps.shape == (5, 16)  # 128 bits / 8
    assert fps.dtype == np.uint8


def test_lsh_similar_vectors_have_low_hamming():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(128).astype(np.float32)
    v_near = v + 0.01 * rng.standard_normal(128).astype(np.float32)
    v_far = rng.standard_normal(128).astype(np.float32)
    lsh = SimHashLSH().fit(128)
    a, b, c = lsh.fingerprint(np.stack([v, v_near, v_far]))
    assert SimHashLSH.hamming(a, b) < SimHashLSH.hamming(a, c)


# ---------- Merkle ----------


def test_merkle_root_deterministic():
    leaves = [b"a", b"b", b"c", b"d"]
    t1 = MerkleTree(leaves)
    t2 = MerkleTree(leaves)
    assert t1.root == t2.root


def test_merkle_proof_verifies():
    leaves = [f"step-{i}".encode() for i in range(7)]  # odd count
    tree = MerkleTree(leaves)
    for i in range(len(leaves)):
        assert MerkleTree.verify(tree.proof(i))


def test_merkle_proof_rejects_tampered_leaf():
    leaves = [b"x", b"y", b"z", b"w"]
    tree = MerkleTree(leaves)
    proof = tree.proof(1)
    bad = type(proof)(
        leaf_index=proof.leaf_index,
        leaf=b"\x00" * 32,
        siblings=proof.siblings,
        root=proof.root,
    )
    assert not MerkleTree.verify(bad)


# ---------- Recorder ----------


def test_recorder_finalize_produces_receipt():
    rec = ProvenanceRecorder(model_id="test-model", prompt="hello")
    rng = np.random.default_rng(1)
    for s in range(8):
        rec.record(
            step=s,
            hidden=rng.standard_normal(64).astype(np.float32),
            logits=rng.standard_normal(1000).astype(np.float32),
            token_id=s,
            token_text=f"t{s} ",
        )
    receipt, tree = rec.finalize()
    assert receipt.n_steps == 8
    assert receipt.merkle_root_hex == tree.root.hex()
    assert receipt.prompt_digest_hex == digest_text("hello")


def test_verify_detects_text_tampering():
    rec = ProvenanceRecorder(model_id="m", prompt="p")
    rng = np.random.default_rng(2)
    for s in range(5):
        rec.record(
            s,
            rng.standard_normal(32).astype(np.float32),
            rng.standard_normal(100).astype(np.float32),
            token_text="x",
        )
    receipt, _ = rec.finalize()
    good = verify_output(receipt, "xxxxx")
    bad = verify_output(receipt, "xxxxy")
    assert good.output_digest_ok and good.ok
    assert not bad.output_digest_ok and not bad.ok


def test_verify_detects_paraphrase_via_semantic_drift():
    rng = np.random.default_rng(3)
    hiddens = rng.standard_normal((6, 32)).astype(np.float32)
    rec = ProvenanceRecorder(model_id="m", prompt="p")
    for s, h in enumerate(hiddens):
        rec.record(s, h, rng.standard_normal(50).astype(np.float32), token_text="t")
    receipt, _ = rec.finalize()
    original = rec.commitments

    # Same hiddens -> drift ~ 0
    same = verify_output(
        receipt, "tttttt", candidate_hiddens=hiddens, original_commitments=original
    )
    assert same.semantic_drift < 0.05

    # Random hiddens -> drift ~ 0.5
    fake = rng.standard_normal((6, 32)).astype(np.float32)
    drifted = verify_output(
        receipt,
        "tttttt",
        candidate_hiddens=fake,
        original_commitments=original,
        drift_threshold=0.18,
    )
    assert drifted.semantic_drift > 0.18
    assert not drifted.ok


# ---------- Export ----------


def test_export_json_roundtrip():
    rec = ProvenanceRecorder(model_id="m", prompt="p")
    rng = np.random.default_rng(4)
    rec.record(
        0,
        rng.standard_normal(16).astype(np.float32),
        rng.standard_normal(20).astype(np.float32),
        token_text="a",
    )
    receipt, _ = rec.finalize()
    result = verify_output(receipt, "a")
    parsed = json.loads(to_json(result))
    assert parsed["ok"] is True


def test_export_sarif_emits_failures_only():
    rec = ProvenanceRecorder(model_id="m", prompt="p")
    rng = np.random.default_rng(5)
    rec.record(
        0,
        rng.standard_normal(16).astype(np.float32),
        rng.standard_normal(20).astype(np.float32),
        token_text="a",
    )
    receipt, _ = rec.finalize()
    good = verify_output(receipt, "a")
    bad = verify_output(receipt, "b")
    sarif = json.loads(to_sarif([good, bad]))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == 1
    assert sarif["runs"][0]["results"][0]["level"] == "error"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
