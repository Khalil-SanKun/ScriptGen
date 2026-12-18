# ScriptGen — CS495 Deep Learning, Group 3

**AI-powered movie scene and dialogue generation using hierarchical Transformers** · Fall 2026

ScriptGen generates alternating movie dialogue from an opening line, genres and two named character profiles. Both the flat baseline and proposed Hierarchical Transformer were trained from scratch; no external AI service is used. The included checkpoints are the original corrected 12-epoch experiment, not replacement models.

## 1. Start the live demonstration (Windows)

Extract the **entire** ZIP into an ordinary folder. Open PowerShell in the extracted `ScriptGen` directory. Python 3.11+ is required; Python 3.12/3.13 is recommended. CPU inference works; for the original GPU configuration, install a PyTorch 2.9.1 CUDA 12.8 build compatible with your machine.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_submission.py
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If dependencies are already installed, double-click `RUN_DEMO.bat` (or run `python -m streamlit run app.py`). Open the URL shown by Streamlit, usually `http://localhost:8501`. See `docs/LIVE_DEMO.md` for the classroom walkthrough, preset settings, and backup instructions. Internet access is not needed for inference after dependencies are installed.

## 2. Executed notebooks

Open `notebooks/` in VS Code (with the Python and Jupyter extensions) or launch JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Use the project environment as the Python kernel. The four notebooks may be read with their saved outputs without any execution. Each notebook can also run independently from the project root or its `notebooks/` subdirectory. All paths are relative to the project. Matching offline HTML views are in `notebooks/html/` (open them in a browser; no kernel required).

| Notebook | Contents |
|---|---|
| `01_Data_Preprocessing.ipynb` | Parse and clean raw Cornell tables, rebuild windows and split by movie, prevent the known profile leakage, audit all 218,997 samples, train BPE, compare frozen encodings and visualize corpus statistics. |
| `02_Model_Architecture.ipynb` | Actual production classes, flat and hierarchical memory, attention and padding masks, parameter counts, forward passes using the trained checkpoints. |
| `03_Model_Training.ipynb` | Production training loop, genuine saved 12-epoch histories and curves, configuration and checkpoint selection, isolated mini-model gradient update. |
| `04_Evaluation_and_Generation.ipynb` | Full held-out test results, movie bootstrap, input ablations, all 1,000 paired prediction metrics, real CPU inference and limitations. |

`ScriptGen.ipynb` is the original short experiment replay notebook, preserved for provenance (run it from the project root). The new four-notebook sequence is the recommended academic walkthrough. None of the new notebooks overwrite the frozen experiment. The full BPE reconstruction uses a temporary directory; set `RUN_FULL_REBUILD=False` in Notebook 01 for a quick classroom rerun. The training notebook does not retrain the frozen models. Test metrics are verified from saved predictions and per-film losses rather than rerunning the expensive full test. Fresh generation uses the actual weights.

## 3. Package contents and experiment evidence

```text
ScriptGen/
  app.py                   Streamlit interface
  scriptgen/               shared preprocessing, model, training, generation, evaluation and metrics
  notebooks/               executed notebooks and offline HTML views
  ScriptGen.ipynb          original frozen experiment replay
  data/                    raw source tables + clean_v2 dataset, tokenizer, manifest
  runs/                    baseline and hierarchical best.pt, config.json and history.csv
  results/v2/test/         summary, paired generations, per-film token losses
  tests/                   unit and integration tests
  docs/                    live demo guide, selected real backup output, verification
  verify_submission.py     frozen-artifact and executed-notebook preflight
  RUN_DEMO.bat              Windows demo launcher
  requirements.txt         dependencies for code and notebooks
```

Dataset: [Cornell Movie-Dialogs Corpus](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html), Cornell University, 2011. Four raw source tables are included. `data/clean_v2` contains 176,673 train, 21,630 validation and 20,694 test windows, assigned to disjoint movie groups, with metadata-only character profiles and training-only BPE.

The baseline reads a flat token stream. The hierarchy pools tokens per turn, contextualizes the turns and combines header, turn and token memories. Both use a causal decoder. The plot influences candidate ranking; the setting is a display heading. Gender and cast role are the only profile metadata used in training.

| Metric | Baseline | Hierarchical |
|---|---:|---:|
| Parameters | 8,100,624 | 8,893,712 |
| Best epoch | 12 | 12 |
| Validation PPL | 60.5144 | 58.2122 |
| Test PPL | 63.7843 | 61.4504 |

The hierarchy lowers the recorded test perplexity by 3.66%. Both models reached the epoch budget while validation improved. One seed, unequal capacities, generic dialogue, occasional offensive or inconsistent generations, and no human ratings limit quality claims. The numerical evidence is in the original immutable artifacts; new notebook outputs explain and verify it.

## 4. Independent reproduction (optional, not needed to demonstrate)

Keep the frozen release intact. In a **new empty working directory**, copy `scriptgen` and the `data/cornell movie-dialogs corpus` folder under `data`. Use the installed environment. To train using precisely the original encoded samples, copy the entire `data` folder and skip prepare.

```bash
python -m scriptgen.prepare
python -m scriptgen.train baseline --epochs 12 --patience 3
python -m scriptgen.train hierarchical --epochs 12 --patience 3
python -m scriptgen.evaluate --split val
python -m scriptgen.evaluate --split test --locked --samples 1000 --batch 16 --seed 42
```

After interruption, append `--resume` to the same training command in that reproduction directory. It needs `last.pt` with optimizer state. The original inference package intentionally does not contain `last.pt`, so resuming the original GPU run is not possible; new runs save their own optimizer checkpoints. Test evaluation refuses to overwrite an existing summary. Copy `app.py` into the reproduction directory after evaluation to demonstrate the new pair. GPU kernels, library versions and tokenizer tie-breaking can affect exact reproduction.

## 5. Submission

Submit the complete code ZIP (do not remove `data/`, `runs/`, `results/`, or notebooks). The professor's report PDF and presentation are separate academic deliverables; they were not included in the source code ZIP and have not been reconstructed or modified here. Bring both those files and the extracted code folder on presentation day.
