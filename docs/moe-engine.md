# How the expert engine works

## The problem

Mistral 5 Nano has 28 expert layers with 512 experts each. All the experts together are 45.7 GB, and the GPU can use 15 GB on this console. Each token uses 10 experts per layer, so 280 in total.

## What happens for each token

1. The trunk stays in GPU memory. It is used for every token.
2. Each expert layer keeps 113 of its 512 experts in memory slots (105 at 128K context).
3. The router picks 10 experts. Those in memory run straight away.
4. A missing expert with a **high** weight is read from the SSD, at roughly 0.7 ms each.
5. A missing expert with a **low** weight is replaced by one that is already loaded.
6. The engine also guesses which experts the next layer needs and starts reading them early.

A setting called the miss budget controls how much of a layer's weight may be replaced. Quality mode uses 0.35 and speed mode uses 0.45. In quality mode, 66 to 78 of the 280 picks per token end up replaced. They carry 14 to 17% of the routing weight.

## The trunk

I tested each part of the trunk at lower precision and kept the cheap changes:

| Precision | Share |
|---|---|
| Q4_K | 49.0% |
| Q6_K | 24.3% |
| Q5_K | 16.0% |
| Q8_0 | 10.7% |

A smaller trunk is quicker to read and leaves room for more experts.

## Fewer, bigger GPU jobs

One token used to need 1,466 separate GPU jobs. Each has a fixed start cost of about 4 to 5 microseconds. Merging chains of small jobs cut that to 928, and a token with every expert in memory went from 17.8 to 13.8 ms (H887).

## Where the time goes now

| Part | Speed mode | Quality mode |
|---|---|---|
| Planning and sending work to the GPU | 8.6 ms | 8.2 ms |
| Waiting for the SSD | 5.0 | 6.1 |
| Waiting for the GPU | 4.7 | 3.7 |
| Callbacks | 1.5 | 3.0 |

The first row is the biggest target.

## Quality

Compared with the full 4-bit model on three fixed texts:

| Mode | Steady speed | KL divergence, texts 1 / 2 / 3 |
|---|---|---|
| Speed | 49.4 tok/s | 0.047 / 0.065 / 0.048 |
| Quality | 46.6 tok/s | 0.031 / 0.054 / 0.036 |

Quality mode got 12 of 12 short maths questions right. With about 127,000 tokens in the context, a separate 128K setup answered 30 of 30 questions about the text and wrote at 36.4 tok/s. These are small tests, not a benchmark.

## SSD speed matters

A freshly written copy of the model reads at 4 to 4.6 GB/s. Within hours it can drop to about 2. I do not know why. Rewriting the file brings the speed back.

## Qwen4-35B-A3B

This one fits in memory at 3-bit, so nothing streams. It uses the same idea of merged jobs, replays recorded command buffers, and can add a DFlash2 draft model. The draft model slows down plain chat, so I leave it off there. Numbers are in [results.md](results.md).
