# Final code package verification

**Validated 18 December 2026.** Based on the supplied `ScriptGen_Final_Code(1).zip`. The original raw corpus, encoded samples, tokenizer, checkpoints, original notebook, experiment histories, summary and prediction artifacts were retained; the original model and application Python files were not modified. New code is limited to the submission preflight and integration tests. Requirements, README, documentation, a Windows launcher and four executed notebooks (plus HTML views) were added or expanded.

## Executed checks

| Check | Result |
|---|---|
| All raw corpus hashes | PASS |
| Frozen data and tokenizer SHA-256 | PASS |
| Full raw corpus reconstruction | PASS — all 218,997 unencoded windows matched the frozen JSONL |
| Full production preprocessing incl. training-only 10,000-token BPE refit | PASS — manifest statistics, movie groups, and both regenerated file hashes exactly match the original frozen dataset |
| Checkpoint SHA-256 and loaded tensor dimensions | PASS — both evaluated model checkpoints unchanged and successfully loaded |
| Architecture forward passes and causal checks | PASS |
| Original training histories and best-epoch selection | PASS — all 12 epochs for each, best epoch 12 |
| Isolated small-model gradient update | PASS — demonstration only; no original weights modified |
| Full saved test aggregation and paired movie bootstrap | PASS |
| Text metrics from 1,000 paired saved examples | PASS — recomputed metrics match the recorded figures |
| Fresh CPU generation | PASS — two presets, both checkpoints, four generated lines per scene |
| New executed notebooks | PASS — all code cells executed with saved outputs and no error outputs |
| HTML exports | PASS — four matching notebook exports |
| Original unit tests | 14 passed |
| Added package / Streamlit tests | 5 passed, including comparison with both models, empty opening, duplicate names, and classroom comedy preset |
| Total tests | 19 passed (2 non-fatal package/API warnings) |

The full preprocessing reconstruction ran in a temporary directory. Its two SHA-256 digests were:

- `samples.jsonl`: `cfd75b238b7641f7d77c8523b429802e7c18946e61be6b39104eb379fdefbec7`
- `tokenizer.json`: `04b01783b6867989d49364b2001bfa5105c5b5935dcd328206300d0c189eb936`

Notebook cells were executed in separate in-process IPython sessions and their real stream/display outputs saved as Jupyter notebook cells. The validation environment prevented local socket binding, so an ordinary networked Jupyter kernel/server and interactive browser were not started here. Streamlit's official AppTest harness executed the app's real widget workflow and actual model inference. Run the normal Streamlit server and preview the UI on the presentation laptop before class.

## Scope and limitations

- The original CUDA training was not repeated; recorded histories and frozen weights are reused and checked. The reference training/evaluation used PyTorch 2.9.1+cu128; the packaging verification ran with CPU PyTorch 2.9.1+cpu.
- The entire GPU test was not rerun, but its full saved token-loss aggregates and paired prediction metrics were recomputed, both model weights were independently loaded and fresh inference was executed.
- No human judgments were supplied. Lower perplexity is not a guarantee of coherent, safe, or relevant dialogue; novel samples may contain offensive or inconsistent lines. The classroom backup is selected and labeled as recorded output.
- Optimizer `last.pt` files were not in the provided ZIP; the original runs cannot be resumed from `best.pt` alone. New independent training runs can be resumed using the checkpoints they produce.
- The academic report PDF, Overleaf source, presentation, and official course guidelines were not in the uploaded code archive. This package repairs and validates the submitted code/notebooks and demo only; it does not claim to verify or replace those academic deliverables.

## Re-run verification

```bash
python verify_submission.py
python -m pytest -q tests
python -m streamlit run app.py
```

Validation environment: Python 3.12.16, Linux CPU, PyTorch 2.9.1+cpu, tokenizers 0.23.3, Streamlit 1.68.0, pandas 2.2.3, matplotlib 3.10.8, nbformat 5.11.1. The originally trained weights, data and evaluation artifacts are unchanged. Matching HTML views are useful for offline review (some equation formatting may require MathJax availability).
