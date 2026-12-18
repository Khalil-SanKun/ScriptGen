"""ScriptGen: genre- and character-conditioned movie dialogue generation.

Modules
-------
data     : special tokens, text formatting, encoding, PyTorch datasets and collate functions
model    : BaselineTransformer (flat) and HierarchicalTransformer (proposed model)
generate : batched decoding (greedy / top-k sampling) and multi-turn scene generation
metrics  : perplexity helpers, BLEU, ROUGE-L, Distinct-n, speaker consistency
"""

__version__ = "1.0.0"
