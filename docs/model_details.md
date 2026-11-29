# Model details

This file gives the size of each layer in the model.

## Symbols

| Symbol | Meaning | Value |
|--------|---------|-------|
| B | Batch size (text chunks in one training step) | 64 |
| T | Context length (characters the model reads at one time) | 256 |
| d | Embedding size (numbers for each character) | 384 |
| h | Number of attention heads | 6 |
| d_k | Size of each head (d / h) | 64 |
| L | Number of blocks | 5 |
| V | Vocabulary size (characters the model knows) | 75 |
| 4d | Hidden size of the MLP | 1536 |

## Path of the data through the model

The shapes use B = 64 and T = 256. When you write text, B is 1 and T is at most 256.

| Step | Operation | Output shape |
|------|-----------|--------------|
| 1 | Input character ids | (B, T) |
| 2 | Token embedding | (B, T, 384) |
| 3 | Add position embedding | (B, T, 384) |

The model now does steps 4 to 18 in each of the 5 blocks.

| Step | Operation | Output shape |
|------|-----------|--------------|
| 4 | LayerNorm | (B, T, 384) |
| 5 | Linear layer for Q, K, V (384 to 1152) | (B, T, 1152) |
| 6 | Split into Q, K and V | 3 times (B, T, 384) |
| 7 | Split each of Q, K, V into 6 heads | 3 times (B, 6, T, 64) |
| 8 | Scores: Q times K transposed, divided by 8 | (B, 6, T, T) |
| 9 | Causal mask, then softmax | (B, 6, T, T) |
| 10 | Weights times V | (B, 6, T, 64) |
| 11 | Merge the 6 heads | (B, T, 384) |
| 12 | Output projection (384 to 384) | (B, T, 384) |
| 13 | Add the block input (residual connection) | (B, T, 384) |
| 14 | LayerNorm | (B, T, 384) |
| 15 | MLP first layer (384 to 1536) | (B, T, 1536) |
| 16 | GELU | (B, T, 1536) |
| 17 | MLP second layer (1536 to 384) | (B, T, 384) |
| 18 | Add the result of step 13 (residual connection) | (B, T, 384) |

After the 5 blocks, the model does the last two steps.

| Step | Operation | Output shape |
|------|-----------|--------------|
| 19 | Final LayerNorm | (B, T, 384) |
| 20 | Output head (384 to 75) | (B, T, 75) |

The number 8 in step 8 is the square root of 64. It keeps the scores small. The softmax then works well.

## Attention

- Each character makes one query (Q), one key (K) and one value (V).
- The score of two characters is the dot product of the query and the key.
- The causal mask sets the scores of later characters to minus infinity. A character can see only itself and earlier characters.
- The softmax changes each row of scores to weights. The weights in one row add up to 1.
- The output of a character is the sum of the value vectors, multiplied by the weights.

## Parameters

| Part | Calculation | Parameters |
|------|-------------|-----------:|
| Token embedding | 75 x 384 | 28,800 |
| Position embedding | 256 x 384 | 98,304 |
| **One block** | | **1,774,464** |
| - LayerNorm 1 | 2 x 384 | 768 |
| - Q, K, V layer | 384 x 1152 + 1152 | 443,520 |
| - Output projection | 384 x 384 + 384 | 147,840 |
| - LayerNorm 2 | 2 x 384 | 768 |
| - MLP first layer | 384 x 1536 + 1536 | 591,360 |
| - MLP second layer | 1536 x 384 + 384 | 590,208 |
| 5 blocks | 5 x 1,774,464 | 8,872,320 |
| Final LayerNorm | 2 x 384 | 768 |
| Output head | 384 x 75 + 75 | 28,875 |
| **Total** | | **9,029,067** |

The causal mask is not a parameter. The model does not learn it.

## Training of the saved weights

| Item | Value |
|------|-------|
| Training text | Books from Project Gutenberg, cleaned to 75 characters |
| Train and validation split | 90% and 10% |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Steps | 30,000 |
| Number format | bfloat16 on a GPU |
| Best validation loss | 1.093 (step 24,500) |
| Loss of random guessing | 4.32 (the natural logarithm of 75) |

The training text is not in this repository. The file is too large.

A validation loss of 1.093 is the same as a perplexity of about 3. The model is as unsure as a choice between 3 characters.

## Notebook model

The notebooks use the same model. They train it on one book (War and Peace) with about 99 characters. The vocabulary is different, so the weights in `weights/best.pt` do not fit the notebook model.
