# our method (NB CNN), the one-CNN-per-action ablation and the standard CNN for fashion-MNIST
#
# every method has the same two functions as in step 1:
#   select(x)                         -> (action, probability that action was chosen)
#   update(x, action, reward, prob)   -> learn from the reward of the action we played
#
# all three use the same small CNN, the same optimizer (adam, lr 1e-3) and the same
# replay buffer (last 10k rounds). after every round they take one gradient step on a
# minibatch of 32 rounds from the buffer. so the only difference is how they learn and explore.
# (the one-CNN-per-action version splits the buffer: 1k rounds for each action's CNN)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    # conv(32) -> pool -> conv(64) -> pool -> fully connected(128), with ReLU
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 7 * 7, 128)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 28x28 -> 14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 14x14 -> 7x7
        return F.relu(self.fc(x.flatten(1)))        # 128 features


class ReplayBuffer:
    # keeps the most recent `size` rounds (older ones get overwritten)
    def __init__(self, size, n_heads, n_actions, device):
        self.x = torch.zeros((size, 1, 28, 28), device=device)
        self.a = torch.zeros(size, dtype=torch.long, device=device)
        self.r = torch.zeros(size, device=device)
        self.mask = torch.ones((size, n_heads), device=device)
        self.prior = torch.zeros((size, n_heads, n_actions), device=device)
        self.size = size
        self.count = 0
        self.pos = 0

    def add(self, x, a, r, mask=None, prior=None):
        self.x[self.pos] = x
        self.a[self.pos] = a
        self.r[self.pos] = r
        if mask is not None:
            self.mask[self.pos] = mask
        if prior is not None:
            self.prior[self.pos] = prior
        self.pos = (self.pos + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size, gen):
        idx = torch.randint(0, self.count, (batch_size,), generator=gen).to(self.x.device)
        return self.x[idx], self.a[idx], self.r[idx], self.mask[idx], self.prior[idx]


class BootstrapCNN:
    # our method: one CNN encoder shared by all actions + a committee of H bootstrapped heads
    #
    # - the encoder is trained on every round, whatever action was played
    # - head h outputs one score (logit of P(reward = 1)) per action
    # - each stored round gets a random 0/1 mask per head (bootstrap): head h only learns
    #   from rounds where its mask is 1, so heads see different data and disagree where data is thin
    # - randomized prior functions (Osband et al. 2018): each head also adds the output of a
    #   fixed random network (never trained), times prior_scale. this keeps heads different
    #   even on inputs they have all seen, so exploration doesn't die out too early
    # - to act: pick one head at random and play its best action (thompson sampling),
    #   except with probability epsilon play a random action (keeps exploring after a drift)
    def __init__(self, n_actions, rng, seed, device, n_heads=10, mask_p=0.5, prior_scale=1.0,
                 epsilon=0.01, lr=1e-3, batch_size=32, buffer_size=10_000):
        torch.manual_seed(seed)
        self.n_actions = n_actions
        self.rng = rng
        self.gen = torch.Generator().manual_seed(seed)
        self.device = device
        self.H = n_heads
        self.mask_p = mask_p
        self.prior_scale = prior_scale
        self.epsilon = epsilon
        self.batch_size = batch_size

        self.encoder = SmallCNN().to(device)
        self.heads = nn.Linear(128, n_heads * n_actions).to(device)
        # the prior network: a random CNN + random heads that are never trained
        self.prior_encoder = SmallCNN().to(device)
        self.prior_heads = nn.Linear(128, n_heads * n_actions).to(device)
        for p in list(self.prior_encoder.parameters()) + list(self.prior_heads.parameters()):
            p.requires_grad = False

        params = list(self.encoder.parameters()) + list(self.heads.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)
        self.buffer = ReplayBuffer(buffer_size, n_heads, n_actions, device)

    def head_scores(self, x):
        # trainable part of every head's scores: (batch, H, K)
        return self.heads(self.encoder(x)).view(-1, self.H, self.n_actions)

    @torch.no_grad()
    def prior_scores(self, x):
        return self.prior_scale * self.prior_heads(self.prior_encoder(x)).view(-1, self.H, self.n_actions)

    @torch.no_grad()
    def select(self, x):
        x = x.unsqueeze(0)
        self.last_prior = self.prior_scores(x)[0] if self.prior_scale > 0 else None
        scores = self.head_scores(x)[0]
        if self.last_prior is not None:
            scores = scores + self.last_prior
        best_per_head = scores.argmax(dim=1).cpu().numpy()

        # probability of each action = epsilon / K + (1 - epsilon) * (share of heads that pick it)
        share = np.bincount(best_per_head, minlength=self.n_actions) / self.H
        P = (1 - self.epsilon) * share + self.epsilon / self.n_actions
        if self.rng.random() < self.epsilon:
            a = int(self.rng.integers(self.n_actions))
        else:
            a = int(best_per_head[self.rng.integers(self.H)])
        return a, float(P[a])

    def update(self, x, action, reward, prob):
        mask = (torch.rand(self.H, generator=self.gen) < self.mask_p).float()
        self.buffer.add(x, action, reward, mask.to(self.device), self.last_prior)
        if self.buffer.count < self.batch_size:
            return

        # one gradient step: binary cross-entropy on the played action only, each head on its own masked rounds
        xb, ab, rb, maskb, priorb = self.buffer.sample(self.batch_size, self.gen)
        scores = self.head_scores(xb) + priorb                      # (B, H, K)
        played = scores[torch.arange(len(ab)), :, ab]              # (B, H): score of the played action
        loss = F.binary_cross_entropy_with_logits(played, rb[:, None].expand_as(played), reduction="none")
        loss = (loss * maskb).sum() / maskb.sum().clamp(min=1)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class PerArmCNN:
    # ablation: NeuralBandit's design with CNNs. each action has its own CNN, trained only on
    # rounds where that action was played (nothing is shared between actions), epsilon-greedy.
    def __init__(self, n_actions, rng, seed, device, epsilon=0.01, lr=1e-3, batch_size=32, buffer_size=10_000):
        torch.manual_seed(seed)
        self.n_actions = n_actions
        self.rng = rng
        self.gen = torch.Generator().manual_seed(seed)
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.encoders = [SmallCNN().to(device) for _ in range(n_actions)]
        self.outputs = [nn.Linear(128, 1).to(device) for _ in range(n_actions)]
        self.optimizers = [torch.optim.Adam(list(e.parameters()) + list(o.parameters()), lr=lr)
                           for e, o in zip(self.encoders, self.outputs)]
        # each action gets its share of the buffer
        self.buffers = [ReplayBuffer(buffer_size // n_actions, 1, n_actions, device) for _ in range(n_actions)]

    @torch.no_grad()
    def select(self, x):
        x = x.unsqueeze(0)
        scores = torch.cat([o(e(x)) for e, o in zip(self.encoders, self.outputs)]).flatten().cpu().numpy()
        P = np.full(self.n_actions, self.epsilon / self.n_actions)
        P[int(np.argmax(scores))] += 1 - self.epsilon
        a = int(self.rng.choice(self.n_actions, p=P))
        return a, float(P[a])

    def update(self, x, action, reward, prob):
        buffer = self.buffers[action]
        buffer.add(x, action, reward)
        if buffer.count < 8:
            return
        xb, _, rb, _, _ = buffer.sample(self.batch_size, self.gen)
        score = self.outputs[action](self.encoders[action](xb)).flatten()
        loss = F.binary_cross_entropy_with_logits(score, rb)
        self.optimizers[action].zero_grad()
        loss.backward()
        self.optimizers[action].step()


class Supervised:
    # upper bound: the same CNN trained with the TRUE label every round (softmax + cross-entropy).
    # no bandit method gets this information, so it shows the best we could hope for.
    full_information = True

    def __init__(self, n_actions, rng, seed, device, lr=1e-3, batch_size=32, buffer_size=10_000):
        torch.manual_seed(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.batch_size = batch_size
        self.encoder = SmallCNN().to(device)
        self.head = nn.Linear(128, n_actions).to(device)
        self.optimizer = torch.optim.Adam(list(self.encoder.parameters()) + list(self.head.parameters()), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, 1, n_actions, device)

    @torch.no_grad()
    def select(self, x):
        return int(self.head(self.encoder(x.unsqueeze(0))).argmax()), 1.0

    def update(self, x, action, reward, prob, correct):
        self.buffer.add(x, correct, 1.0)  # we store the true label in place of the action
        if self.buffer.count < self.batch_size:
            return
        xb, yb, _, _, _ = self.buffer.sample(self.batch_size, self.gen)
        loss = F.cross_entropy(self.head(self.encoder(xb)), yb)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
