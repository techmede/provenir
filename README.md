# provenir

**Cryptographic provenance for LLM outputs.**

`provenir` produces tamper-evident audit trails for language-model generations by combining **random-hyperplane LSH fingerprints of per-step hidden states** with **Merkle-tree commitments over generation steps**. The result is a compact, portable *provenance receipt* that detects both surface-level edits and semantic paraphrase attacks on attributed content.

Designed for regulated settings (financial, medical, legal, content-authenticity) where you need to prove *this output came from this model at this time with this prompt*.

- NIST AI RMF / EU AI Act Article 50 aligned audit artifacts
- CI-ready JSON and SARIF 2.1.0 export
- Pure NumPy core, ~700 LOC, zero ML-framework dependency
- Est. <2% per-step generation overhead

---

## Install

```bash
pip install provenir
```

## Quickstart

```python
import numpy as np
from provenir import ProvenanceRecorder, verify_output

rec = ProvenanceRecorder(model_id="my-llm-v1", prompt="Summarize the 10-K filing.")

for step in range(n_tokens):
    hidden = model.hidden_state(step)        # (d,) np.ndarray
    logits = model.logits(step)              # (V,) np.ndarray
    token  = model.sample(step)
    rec.record(step=step, hidden=hidden, logits=logits,
               token_id=token.id, token_text=token.text)

receipt, tree = rec.finalize()
open("output.txt").write(generated_text)
open("output.receipt.json").write(receipt.to_json())
```

Later, anyone can verify:

```python
from provenir import verify_output, ProvenanceReceipt

receipt = ProvenanceReceipt.from_json(open("output.receipt.json").read())
result  = verify_output(receipt, candidate_output=open("output.txt").read())

assert result.ok, result.notes
```

## Detecting paraphrase attacks

Surface-text digests alone catch only exact edits. Pass the recomputed hidden states to detect semantic tampering:

```python
result = verify_output(
    receipt,
    candidate_output=paraphrased_text,
    candidate_hiddens=recomputed_hiddens,        # (n_steps, d)
    original_commitments=original_commitments,   # from the recorder
    drift_threshold=0.18,
)
print(result.semantic_drift)   # normalized Hamming distance over LSH fingerprints
```

Normalized Hamming distance on SimHash fingerprints approximates cosine distance on the underlying hidden vectors, so paraphrases that preserve meaning still drift far enough from the committed trajectory to be flagged.

## CI integration

```python
from provenir import to_sarif
open("provenir.sarif", "w").write(to_sarif(results))
```

SARIF output drops into GitHub Code Scanning, GitLab, and any SARIF-aware CI surface.

## Design

| Layer | Mechanism | Detects |
|-------|-----------|---------|
| Output digest | SHA-256 over decoded text | Any byte-level edit |
| Merkle commitments | Binary tree over per-step state digests | Forged or reordered steps |
| LSH fingerprints | SimHash over hidden-state trajectory | Paraphrase / semantic drift |
| Logits digest | SHA-256 over rounded top-k logits | Resampled or substituted continuations |

Receipts are model-agnostic: any generator that exposes per-step hidden states and logits can emit one.

## Threat model

Out of scope: a fully untrusted model operator that can simulate plausible hidden states. In scope: post-hoc tampering, paraphrase laundering, selective edits, swapped continuations, and forged claims of authorship by a *different* model.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
