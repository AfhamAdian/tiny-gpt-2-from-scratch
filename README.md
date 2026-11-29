# Character-Level GPT

This project is a small GPT language model. It reads text one character at a time. It learns to predict the next character. The code uses PyTorch. The model has 9 million parameters.

## Architecture

```mermaid
flowchart TD
    IDS["Character ids<br/>(B, T)"] --> EMB["Token embedding + position embedding<br/>(B, T, 384)"]
    EMB --> H0
    subgraph BLOCK["Block (repeat 5 times)"]
        direction TB
        H0["Input h"] --> LN1["LayerNorm"]
        LN1 --> ATT["Masked self-attention<br/>6 heads, 64 numbers each"]
        ATT --> ADD1(("+"))
        H0 --> ADD1
        ADD1 --> LN2["LayerNorm"]
        LN2 --> MLP["MLP<br/>384 → 1536 → 384"]
        MLP --> ADD2(("+"))
        ADD1 --> ADD2
    end
    ADD2 --> LNF["Final LayerNorm"]
    LNF --> HEAD["Linear head<br/>384 → 75"]
    HEAD --> OUT["Scores for the next character<br/>(B, T, 75)"]
```

B is the batch size. T is the number of characters, at most 256.

How the model works:

1. The model changes each character to a number (an id).
2. An embedding changes each id to a vector of 384 numbers. A second embedding adds the position of the character.
3. Five blocks process the vectors. Each block has masked self-attention and an MLP.
4. Each block adds its result to its input. The "+" in the diagram shows this.
5. The mask lets a character see only itself and earlier characters.
6. The last layer gives one score for each possible next character.

## Quick start

1. Install PyTorch:

   ```
   pip install torch
   ```

2. Write text with the trained model:

   ```
   python infer.py
   ```

3. Use your own start text and temperature:

   ```
   python infer.py "The old prince" 0.8
   ```

The first value is the start text. The second value is the temperature. A low temperature (0.5) gives safe text. A high temperature (1.0) gives random text.

Example output (start text "The old prince", temperature 0.8):

> The old prince and simple men in the bonds of Story in the princess of the South Portion of Craig made itself in his mind as a regular interest in a heretic.

The model is small. It makes words that look real, but the meaning is often wrong.

## Learn step by step

The notebooks are in the `notebooks` folder. Run them in order.

| Notebook | Content |
|----------|---------|
| `01_practice_blocks.ipynb` | Blocks 1 to 19. Build one attention layer step by step. |
| `02_train_and_plot.ipynb` | Blocks 20 to 23. Make the full model, train it and plot the loss. |

Install the extra packages for the notebooks:

```
pip install torch matplotlib jupyter
```

The notebooks read the text in `data/raw/War_and_peace.txt`.

## Weights

| File | Content | Size |
|------|---------|------|
| `weights/best.pt` | Weights with the lowest validation loss | 37 MB |
| `weights/vocab.json` | The 75 characters that the model knows | 1 KB |

The file `infer.py` needs both files.

The weights come from a model trained on a large set of cleaned books. This text is not in the repository. The file is too large.

## Training result

![Train loss and validation loss](docs/loss_plot.png)

The best validation loss is 1.093 at step 24,500. The train loss and the validation loss stay close together. The model does not overfit.

## More information

[docs/model_details.md](docs/model_details.md) gives the size of each layer and the number of parameters.
