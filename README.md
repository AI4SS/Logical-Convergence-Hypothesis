# The Logical Convergence Hypothesis

*From Latent Representations to Reasoning Behavior*

[Interactive paper page](https://ai4ss.github.io/Logical-Convergence-Hypothesis/) · [NumPy implementation](logical_convergence.py) · [MIT license](LICENSE)

Language models can represent logical relationships in similar ways and still give different answers. This repository implements the paper’s world-grounded measurement of those relationships. Given hidden states for six claims in three complete worlds, it builds the **Logical Representation Matrix (LRM)**, measures alignment with Blanché’s hexagon, and quantifies the contribution of a shared truth direction.

## Try the construction

Use Python 3 with NumPy. Run the example from the repository root.

```sh
git clone https://github.com/AI4SS/Logical-Convergence-Hypothesis.git
cd Logical-Convergence-Hypothesis
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy
```

In the paper’s truth-only construction, each claim has its own offset. A true claim adds the same vector in every world. The following example creates these states in memory.

```python
import numpy as np
import logical_convergence as lc

rng = np.random.default_rng(42)
offsets = rng.normal(size=(6, 8))
u = rng.normal(size=8)
states = offsets[None, :, :] + lc.TRUTH[:, :, None] * u

psi = lc.profiles(states)
xy = lc.pca2(psi)
print(psi.shape, xy.shape)                     # (6, 24) (6, 2)
print(round(lc.hexagon_cka(states), 6))        # 1.0

axis = lc.truth_axis(states)
residual, share = lc.remove_axis(states, axis)
print(round(share, 6))                         # 1.0
```

Each claim’s fixed offset cancels when we subtract its mean over worlds. The remaining truth triples sum to zero and have equal length. They lie in a plane at 60° intervals, so a single truth direction suffices for a regular hexagon. Its presence alone does not establish a model’s reasoning accuracy.

## Use your own hidden states

Choose one layer, one domain and one token position consistently. Match each scenario across all 18 combinations. Keep the wording of each claim fixed as you change the facts. Supply a real array of shape `(N, 3, 6, D)` for **scenarios × worlds × operators × hidden dimensions**, or `(3, 6, D)` for pre-averaged cells. Use the following order.

| World | A · all | I · at least one | Y · some but not all | O · at least one fails | E · none | U · all or none |
|:---|---:|---:|---:|---:|---:|---:|
| α · all | 1 | 1 | 0 | 0 | 0 | 1 |
| β · none | 0 | 0 | 0 | 1 | 1 | 1 |
| γ · mixed | 0 | 1 | 1 | 1 | 0 | 0 |

`U` denotes unanimity. *Uncertain* is a separate judgment about incomplete evidence. The three pairs of contradictory claims are A/O, I/E and Y/U.

1. **Center across worlds.** `world_center(states)` gives equal weight to scenarios, then subtracts the mean over the three worlds separately for each operator.
2. **Join world responses.** `profiles(states)` concatenates the three centered vectors per operator into six rows of length `3D`. This forms $\Psi$. The uncentered operator Gram matrix is $\Psi\Psi^\top$.
3. **Compare geometries.** `centered_gram(psi)` centers the six rows around their common mean before taking inner products. `hexagon_cka(states)` computes linear centered kernel alignment (CKA) with the ideal truth profiles. For two centered Gram matrices the score is $\langle K_1,K_2\rangle_F/(\|K_1\|_F\|K_2\|_F)$.
4. **Visualize.** `pca2(psi)` gives two principal-component scores per operator. Orientation can vary. Compute CKA on the full profiles before projection.

To compare models with different hidden dimensions, use `linear_cka(profiles(a), profiles(b))` with the same operator order. For **sample-level CKA**, pass two feature matrices with one row per matched instance in the same order. These comparisons answer different questions.

To test a fitted direction on held-out scenarios, pass `truth_axis(train_states)` to `remove_axis(test_states, axis)`. The latter returns centered residual cells and the fraction of squared variation along the axis. Use `hexagon_cka(residual)` only when a nonzero centered Gram remains. Undefined CKA, truth directions and variance fractions raise `ValueError`.

## From representations to interventions

Two array operations implement the logical subspace and patch-effect definitions in Section 4 and Appendix C. They take user-supplied activations and decision margins.

- `logical_basis(mu_true, mu_false, mu_uncertain)` takes three class centroids from one layer. Its columns span the true–false contrast and the displacement of the uncertain centroid from their midpoint. For an update `delta` already mapped into the residual stream, use `parallel = (delta @ Q) @ Q.T` with this basis `Q`. The orthogonal update is `delta - parallel`. This plane lives in the model’s hidden space. The two PCA coordinates above visualize relationships between operators.
- `patch_effects(clean_true, clean_other, forward, reverse, min_gap=0.05)` takes matched one-dimensional arrays of True-minus-alternative logit margins. Forward patches transfer from the True prompt into the alternative prompt. Reverse patches swap the direction. The function returns forward recovery and reverse loss, each normalized by the sum of clean gaps strictly above the threshold. Choose the threshold for the protocol being evaluated.

## Scope

The geometry functions follow Section 3, Proposition 1 and Appendices A–B. It runs on user-supplied arrays without a model runtime. The example is synthetic. Datasets, model weights, saved activations, experiment runners and run outputs are outside this release.

The [interactive page source](https://github.com/AI4SS/Logical-Convergence-Hypothesis/tree/gh-pages) lives on a separate branch.
