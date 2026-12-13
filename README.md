# The Logical Convergence Hypothesis: From Latent Representations to Reasoning Behavior

<p align="center">
  <a href="https://ai4ss.github.io/Logical-Convergence-Hypothesis/"><b>Interactive paper page</b></a>
  · <a href="#paper-to-code">Paper to code</a>
  · <a href="#quick-start">Quick start</a>
  · <a href="#model-interventions">Model interventions</a>
  · <a href="LICENSE">MIT license</a>
</p>

Can two language models represent the same logical relations and still disagree on an answer? We study this question by changing the facts of a world while keeping each claim fixed. The resulting hidden-state responses reveal a common geometry. Comparing linear probes, native predictions and targeted interventions shows how much of that geometry reaches the answer.

This repository implements the core measurement and intervention methods in the paper. The [interactive construction](https://ai4ss.github.io/Logical-Convergence-Hypothesis/#geometry) lets you explore the geometry before loading a model.

![Construction of the Logical Representation Matrix from the three worlds and six claims, followed by centering, concatenation and the operator Gram matrix.](assets/lrm.png)

*Figure 4. Construction of the Logical Representation Matrix (LRM).* Average the hidden state in each world–claim cell across matched scenarios. Subtract each claim's mean across worlds and concatenate its three responses. The six resulting profiles form a matrix of shape `(6, 3D)`.

## Findings

- **Convergence.** During OLMo-2 pretraining, sample-level centered kernel alignment (CKA) with Llama-3-8B rose from **0.095 to 0.681** across the three probe domains.
- **Representation–behavior dissociation.** On M0, 17 cross-family model pairs averaged **0.877** sample-level CKA and **0.222** Cohen’s κ for decisions.
- **Logical realization.** A two-dimensional truth and uncertainty subspace recovered **19–39%** of the full activation-patch effect across the tested models and contrasts. Transplanting selected heads from the logic-trained model recovered **67%** of the gain in Uncertain recall on FOLIO and **100%** on M0.

These are the findings reported in Section 5. The examples below use synthetic inputs or your own model and prompts.

## Paper to code

| Paper | Implementation | What it computes |
|---|---|---|
| §3.1, Appendices A and E | [Probes](logical_convergence/probes.py) · [Extraction](logical_convergence/extraction.py) | Fixed claims across worlds, minimal-evidence triplets, last-prompt-token states and answer logits |
| §§3.1–3.2, Proposition 1 | [Geometry](logical_convergence/geometry.py) | LRM, Gram matrices, CKA, PCA, exact vertex permutations and scenario bootstrap |
| §4.1, Appendix B | [Truth geometry](logical_convergence/geometry.py) | Empirical truth direction, variance share and residual geometry |
| §5.2, Appendices A and D | [Readout](logical_convergence/readout.py) | Agreement, grouped and held-out probes, recall gaps and recovery of Uncertain → False errors |
| §4.2, Appendices B and C | [Circuits](logical_convergence/circuits.py) · [Hooks](logical_convergence/hooks.py) | Head ranking, forward recovery, reverse loss, subspace patches and downstream MLP freezing |
| §4.3, Appendices B–D | [Interventions](logical_convergence/interventions.py) · [Hooks](logical_convergence/hooks.py) | Activation and weight transplantation, gated calibration and ridge transfer of directions |

## Quick start

Use Python 3.10 or newer. The geometry example needs only NumPy.

```bash
git clone https://github.com/AI4SS/Logical-Convergence-Hypothesis.git
cd Logical-Convergence-Hypothesis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m logical_convergence
```

The example constructs hidden states of the form $h(w,v)=b_v+t(w,v)u$. The operator offset $b_v$ cancels under world centering. The six centered truth triples have equal length and lie in a plane at 60° intervals. Expect **hexagon CKA = 1** and **truth-axis variance share = 1**. Removing that direction leaves a zero Gram matrix, for which CKA is undefined.

For linear probes and model interventions, install the optional dependencies and run the offline checks.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [tests](tests/) use synthetic arrays and randomly initialized miniature Llama and Qwen2 decoders. They require no pretrained weights or network access after installation.

## Measure a representation

### From saved hidden states

For one domain at one layer, provide a real NumPy array of shape `(N, 3, 6, D)` in **scenario, world, operator, feature** order. Pre-averaged `(3, 6, D)` cells also work.

```bash
python -m logical_convergence --states states.npy
```

| World | A · all | I · at least one | Y · some but not all | O · not all | E · none | U · all or none |
|:---|---:|---:|---:|---:|---:|---:|
| α · all | 1 | 1 | 0 | 0 | 0 | 1 |
| β · none | 0 | 0 | 0 | 1 | 1 | 1 |
| γ · mixed | 0 | 1 | 1 | 1 | 0 | 0 |

Order and modality instantiate the same table. For order, the operators are `>`, `≥`, `=`, `≤`, `<`, `≠`. **U means unanimity.** An *Uncertain* judgment arises when the available evidence admits both true and false worlds.

```python
import numpy as np
import logical_convergence as lc
from logical_convergence.geometry import permutation_p, bootstrap_cka

rng = np.random.default_rng(42)
x = lc.TRUTH[..., None] * rng.normal(size=8) + rng.normal(0, .2, (10, 3, 6, 8))
psi = lc.profiles(x)                        # (6, 24)
gram = lc.centered_gram(psi)                # (6, 6)
xy = lc.pca2(psi)                           # (6, 2), for display
print(lc.hexagon_cka(x), permutation_p(x), bootstrap_cka(x))
axis = lc.truth_axis(x[:5])
residual, share = lc.remove_axis(x[5:], axis)
print(share, lc.hexagon_cka(residual))
```

**Which CKA?** `hexagon_cka(x)` compares six full profiles with the ideal hexagon. `linear_cka(profiles(x), profiles(y))` compares two models' operator geometries. For sample-level CKA, align the same instances in the same order and call `linear_cka(a, b)` on their feature matrices. For the complete-world trajectory, use `world_responses(x)` and `world_responses(y)` from the geometry module to retain each scenario's world contrasts. Model widths may differ.

Both statistical helpers condition on the supplied layer. The permutation test enumerates all 720 assignments. The bootstrap resamples complete scenarios 500 times by default. PCA coordinates can rotate or reflect without changing CKA.

### From a local model

The model interface accepts a local Hugging Face causal LM and tokenizer. Give it a JSON list of scenarios from one domain. This synthetic example shows the input format for `scenarios.json`.

```json
[
  {
    "worlds": {
      "alpha": "All four lamps are lit.",
      "beta": "No lamps are lit.",
      "gamma": "Two of four lamps are lit."
    },
    "claims": {
      "A": "All are lit.",
      "I": "At least one is lit.",
      "Y": "Some but not all are lit.",
      "O": "At least one is off.",
      "E": "None are lit.",
      "U": "All are lit or all are off."
    }
  }
]
```

```bash
python -m logical_convergence --model ./checkpoint --scenarios scenarios.json --block 0 --batch-size 4
```

The command uses the last decoder block by default. All block and head indices in the code are **zero-based**. For a layer curve, `extract_worlds(model, tokenizer, scenarios)` returns `(N, L, 3, 6, D)`. Evaluate `hexagon_cka(states[:, i])` for each block. The embedding entry is excluded. The last hidden-state entry follows the model's normalization convention.

## Compare representations and answers

Use `last_token(model, tokenizer, prompts, answers=(" A", " B", " C"))` from [extraction.py](logical_convergence/extraction.py) with left padding and `model.eval()`. It returns the states and three native next-token logits. Verify that each answer is one token and supply the answers in semantic order, even when option letters change.

Use class IDs **0 = True, 1 = False, 2 = Uncertain**. For a fixed train/validation/test split, use `heldout_probe` and select regularization on validation data. The M0 protocol uses a 40/20/40 scenario split. For grouped cross-validation, `grouped_probe` assigns every item from a scenario to one fold.

```python
from logical_convergence.readout import grouped_probe, readout_gap, probe_rescue

# features, labels, groups and logits refer to the same rows.
pred = grouped_probe(features, labels, groups, folds=5)
native = logits.argmax(axis=1)
print(readout_gap(labels, pred, native))  # probe recall minus native recall, per class
print(probe_rescue(labels, pred, native)) # probe accuracy on gold Uncertain called False
```

For two models, `cohen_kappa` measures chance-corrected agreement between their native predictions. Empty class denominators return NaN.

## Model interventions

Use standard dense Hugging Face Llama or Qwen2 decoders in evaluation mode. Pass one full unpadded or left-padded prompt batch per context, without a generation cache. Match donor and recipient rows and keep the query-head order fixed.

### Identify and patch heads

Build matched True, False and Uncertain prompts with `evidence_triplet`. Supply eleven shared premises, one query and three alternatives for the final premise. For each candidate head, compute both contrasts on the discovery split. `rank_heads` averages the two forward recoveries. The paper selects heads on 32 triplets and holds the selection fixed for the remaining 68.

```python
from logical_convergence.circuits import patch_effects, rank_heads
from logical_convergence.extraction import answer_ids
from logical_convergence.hooks import paired_margins

# A, B, C are answer tokens. The three batches are tokenized and matched by row.
a, b, c = answer_ids(tokenizer, (" A", " B", " C"))
effects = {}
for layer, head in candidates:
    heads = {layer: [head]}
    tf = paired_margins(model, heads, true_batch, false_batch, (a, b))
    tn = paired_margins(model, heads, true_batch, uncertain_batch, (a, c))
    effects[layer, head] = (patch_effects(*tf)[0], patch_effects(*tn)[0])
ranking = rank_heads(effects)
```

`patch_effects` returns forward recovery (CIE) and reverse loss (Drop). Both divide by the **sum of retained clean gaps**. For multiple batches, concatenate corresponding margin arrays first. Section 4.2 retains gaps strictly above 0.05. The supplementary subspace analysis uses `min_gap=0.25`.

For subspace mediation, fit `logical_basis(mu_true, mu_false, mu_uncertain)` separately at each layer on discovery examples. Pass the resulting two-column bases as a layer-to-tensor mapping to `paired_margins` with `component="parallel"` or `"orthogonal"`. This decomposes the fixed clean head difference **after** the recipient output projection. The logical plane in residual space is distinct from the PCA plot of six operator profiles.

### Transplant and steer

- **Activation transfer.** Capture selected head aggregates with `capture_heads(donor, heads)`. Use `patch_heads(recipient, heads, cache)` to replace them before the recipient output projection. Supplying `recipient_cache` instead fixes the difference between two clean passes at every layer.
- **Weight control.** `transplant_weights(recipient, donor, heads)` temporarily exchanges selected query rows, query bias entries when present, and output columns. Shared keys and values stay fixed. The context restores the original weights on exit.
- **Readout and calibration.** `mlp_path` records the residual before the MLP and its update. Freeze the clean update to measure signed `mediation`. Fit `fit_gate` on training features and choose strength on validation data. Use `uncertainty_gate`, `readout_basis` and `calibrate` on the residual **after the MLP and before final normalization**.
- **Cross-model steering.** `transfer_direction` fits a ridge map on paired unlabeled features and applies its transpose to the source direction. `steer_residual` adds the chosen scaled update at the last prompt token.

## Release scope

The [MIT-licensed code](LICENSE) provides the methods and input interfaces. The study's datasets, pretrained and adapted weights, cached activations, experiment orchestration and run outputs are excluded. The [paper page source](https://github.com/AI4SS/Logical-Convergence-Hypothesis/tree/gh-pages) is maintained separately.
