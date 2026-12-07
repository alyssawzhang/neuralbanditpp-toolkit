# NeuralBandit1: what the 1/P division does (forest cover, stationary)

Class shares in the data: class 1 36.5%, class 2 48.8%, class 3 6.2%, class 4 0.5%, class 5 1.6%, class 6 3.0%, class 7 3.5%

| seed | with 1/P: class played | share of plays | accuracy | no 1/P: accuracy | no 1/P: most played class share |
| ---- | ---------------------- | -------------- | -------- | ---------------- | ------------------------------- |
| 0    | class 2                | 99.5%          | 48.5%    | 82.3%            | 52.4%                           |
| 1    | class 1                | 99.5%          | 36.2%    | 82.2%            | 52.0%                           |
| 2    | class 3                | 99.6%          | 6.2%     | 82.6%            | 52.0%                           |
| 3    | class 2                | 99.1%          | 48.5%    | 82.2%            | 51.9%                           |
| 4    | class 1                | 99.6%          | 36.5%    | 82.8%            | 52.4%                           |
| 5    | class 2                | 99.6%          | 48.5%    | 81.2%            | 54.0%                           |
| 6    | class 1                | 99.5%          | 36.2%    | 82.4%            | 51.9%                           |
| 7    | class 1                | 99.6%          | 36.4%    | 82.5%            | 51.8%                           |
| 8    | class 4                | 99.5%          | 0.5%     | 81.8%            | 53.6%                           |
| 9    | class 1                | 99.6%          | 36.3%    | 82.4%            | 52.6%                           |

Seed 0 after 30k rounds, neuralbandit1: mean output of each action's network on 2,000 fixed rows = 0.000, 1.000, 1.000, 0.000, 0.000, 0.001, 0.000

Seed 0 after 30k rounds, neuralbandit1_noiw: mean output of each action's network on 2,000 fixed rows = 0.362, 0.496, 0.020, 0.010, 0.006, 0.004, 0.028

With 1/P, the networks of actions 2 and 3 output 1.000 for every row (a 1400x step after a lucky exploration pushed them there, and the sigmoid gradient o(1-o) is 0 at 1), so the method believes both always pay. np.argmax breaks the exact tie toward the lower index, so it plays class 2. Which networks get stuck at 1 depends on the seed, which is why the class played differs between seeds.
