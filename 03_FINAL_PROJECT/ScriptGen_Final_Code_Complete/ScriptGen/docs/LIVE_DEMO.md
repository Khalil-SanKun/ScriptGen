# Live classroom demonstration — ScriptGen

## Before the presentation

1. Extract `ScriptGen_Final_Code_Complete.zip` in full. Never run from inside the compressed archive.
2. Install dependencies in your Python environment using the README instructions. Confirm `python verify_submission.py` and `python -m pytest -q tests` pass.
3. Start Streamlit with `python -m streamlit run app.py` from `ScriptGen`, or double-click `RUN_DEMO.bat` on Windows. Use the local address printed in the terminal and leave the app open. Launch and preview outputs before connecting the projector.
4. Keep the four executed notebooks or their HTML views open in separate tabs. Bring your existing presentation and report PDF separately.

## Suggested 3-minute demo

| Time | Action |
|---|---|
| 0:00–0:40 | Show input form; explain genre, two characters, gender/cast role, and opening line. Choose **Comedy: roommates**. |
| 0:40–1:15 | Enable **Compare both models side by side**. Set generated lines to **2**, seed **7**, temperature **0.70**, top-k **30**, nucleus probability **1.0**, repetition penalty **1.30**, and candidates per line **8**. Click Generate scene. |
| 1:15–2:00 | Read both continuations. Explain that they come from the actual saved baseline and hierarchical Transformer checkpoints; the app is not calling a pretrained model or API. Discuss strengths and any incoherence honestly. |
| 2:00–2:30 | Expand **What the model sees for the first generated line** under each model. Explain flattened input vs separate header and turns. The plot influences reranking, while the setting is presentation-only. |
| 2:30–3:00 | Return to the evaluation notebook, show the PPL and ablation comparison, and explain why PPL does not prove superior dialogue quality. |

The recommendation is a deliberately selected classroom preset, not an unbiased evaluation. The model has no content-safety layer and sometimes produces offensive, generic or inconsistent text. Preview live results before projecting them; changing dependency versions or hardware may alter seeded generation. The included `DEMO_BACKUP.md` is a genuine recorded output from a CPU trial with the settings above, not a claim of live inference. Use it only if the live app fails, and explicitly identify it as recorded output.

## Technical walkthrough map

- Dataset parsing and split: `scriptgen/prepare.py`; encoding and masks: `scriptgen/data.py`; Notebook 01.
- Architectures and attention: `scriptgen/model.py`; Notebook 02.
- Learning loop and checkpoint selection: `scriptgen/train.py`; Notebook 03, original CSV histories.
- Test protocol, metrics and ablations: `scriptgen/evaluate.py`, `scriptgen/metrics.py`; Notebook 04, `results/v2/test/summary.json`.
- Autoregressive decoding, reranking and interface: `scriptgen/generate.py`, `app.py`.

If Streamlit cannot load artifacts, run `python verify_submission.py` and check that `data`, `runs` and `results` are present in the same extracted project. If PowerShell script activation is restricted, use `.\.venv\Scripts\python.exe` explicitly as shown in the README. If the first inference is slow, use two generation lines and fewer candidates (preview first). Do not retrain the models during the demonstration.
