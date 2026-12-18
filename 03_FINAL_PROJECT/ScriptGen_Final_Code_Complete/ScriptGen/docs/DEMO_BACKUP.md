# Recorded backup — actual trained model outputs

Recorded during package validation on CPU (PyTorch 2.9.1+cpu, tokenizers 0.23.3). These are selected examples for a classroom backup, not the unbiased benchmark and not live inference. The results remain imperfect. Both checkpoints were from the original frozen experiment.

**Preset:** Comedy: roommates · Genre comedy · Setting INT. SMALL APARTMENT - KITCHEN - MORNING · Two roommates argue about who ate the last piece of birthday cake.

Kate: female, main. Max: male, main. Seed 7; 2 generated lines; temperature 0.7; top-k 30; top-p 1.0; repetition penalty 1.3; 8 candidates per line; same `generate_scene` code as the app.

| Baseline Transformer | Hierarchical Transformer |
|---|---|
| **Kate (user opening):** Max, did you eat my birthday cake? | **Kate (user opening):** Max, did you eat my birthday cake? |
| **Max:** no. i was on the phone... i saw you in a few days ago. | **Max:** no, i did... |
| **Kate:** he was in love with you, but he didn't tell me that. | **Kate:** what did you know about it? |

The hierarchy's first reply is related to the yes/no question, but both continuations have limitations. Show them as saved, imperfect outputs. Full unselected paired test examples and metric results are located in `results/v2/test/` and Notebook 04.
