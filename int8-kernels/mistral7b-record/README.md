# The 6,676 tok/s run

This reads a 4,096-token prompt with Mistral 7B, all 32 layers, in one GPU submit.

```
int8-kernels/driver/build_driver.sh
int8-kernels/mistral7b-record/run.sh Mistral-7B-Instruct-v0.3.Q4_0.gguf
```

You need the public Q4_0 GGUF of Mistral-7B-Instruct-v0.3, `numpy` and about 8 GB of disk.

The first run converts the weights and checks each file against the MD5 of mine. If they all match, it prints `ALL 128 WEIGHT FILES MATCH`.

**What it measures:** GPU time from the token ids to the scores for the next token. It does not include loading, tokenizing or writing a reply.

**Prompt text:** my accuracy test used 4,096 tokens of my own notes, which are not in this repo. `run.sh` uses random ids unless you give it a token file. The work is the same either way.

**Not tested yet:** `run.sh` is new. The weight converter gives the same bytes as my original one on random test weights.
