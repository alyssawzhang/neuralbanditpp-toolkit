# Step 3: Our method (NB CNN)

Code is in `models.py`, and the data loader is `fashion_mnist_data.py`. To check it:
`python -m pytest 03_nb_cnn_extension` (each model has to learn an easy 4-class synthetic image
problem, ~1 min).

## The method: shared CNN + bootstrapped heads

| part | what it does | gap |
|---|---|---|
| one CNN for all actions | trained on every round, whatever action was played | 1 |
| 10 heads on top of the CNN | each head scores every action | 3 |
| bootstrap masks (Osband et al. 2016) | each stored round gets a random 0/1 per head, and a head only learns from rounds where its mask is 1. The heads see different halves of the data, so they disagree where data is thin | 3 |
| random prior (Osband et al. 2018) | each head adds the output of a fixed random network that is never trained (scale β = 1), which keeps the heads different from each other | 3 |
| picking an action | pick one head at random and play its best action (Thompson sampling) | 3 |
| ε = 1% | 1% of the time play a random action, so exploring never fully stops | drift |
| training | no 1/P. One Adam step per round on 32 rounds sampled from the last 10k | 2 |

If the heads agree, the method plays greedily. If they disagree, it tries different actions.

One round:

```
score image x with every head
with prob 1%: random action; otherwise pick a random head and play its top action
get reward r (1 if right, else 0)
store (x, action, r, mask, prior scores) in the buffer
sample 32 stored rounds -> binary cross-entropy on the played action's score,
  each head only on its masked rounds -> one Adam step
```

## The other models (also in `models.py`)

Every CNN model uses the same CNN (conv32-pool-conv64-pool-fc128), Adam with lr 1e-3 and one
update per round.

| name | what it is | role |
|---|---|---|
| NeuralBandit1/2 | the step 1 code on raw pixels, no 1/P | the original method |
| `Supervised` | same CNN and 10k buffer, trained on the true label every round | upper bound, not a bandit |
| `BootstrapCNN(n_heads=1 or 5)` | fewer heads | ablation: number of heads |
| `PerArmCNN` | one CNN per action, each trained only on its own rounds with its own 1k-round buffer, ε-greedy with ε = 0.01 | ablation: no shared CNN (and no heads) |

## Details

- The 10k test images are only used (without labels) to get the mean and std for standardizing.
  The bandit only plays the 60k training images.
- NeuralBandit on pixels starts its first layer at ±√(3/784) instead of ±0.5. Otherwise the 784
  pixel inputs would saturate every sigmoid from the start.
