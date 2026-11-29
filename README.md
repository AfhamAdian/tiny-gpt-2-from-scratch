# Your-Own-Tolstoy : A simpler GPT-2 from scratch


This is my take on training GPT-2 like architecture from scratch. A next character predictor trained on tolstoy's work. End goal was to make something that can mimic tolstoy's writing style. (Turns out it can! But in a very very dumb way, you'll see)


---

## Example output

Start text -> **The old prince**, temperature 0.8:

> **The old prince** and simple men in the bonds of Story in the princess of the South Portion of Craig made itself in his mind as a regular interest in a heretic.
When I was a child, my mother cigarette, my experience, a potent, a dreadful activity in the bottom of the failure, which suffered me to get out yesterday, after I could offer the appearance of the fleet, and so a fruit-class in Stubbong, when in 1719 found that I onward he was told ter, but in Although meft this had been hung by the upper store of glasses in the air thatch of Vprehendous and mutual, that I hardly remember be.

> [!NOTE]
> The model is small. It makes words that look real, but the meaning is often wrong.


---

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

    classDef io fill:#dbeafe,stroke:#2563eb,color:#111,stroke-width:2px
    classDef norm fill:#f3f4f6,stroke:#6b7280,color:#111
    classDef core fill:#fef3c7,stroke:#d97706,color:#111,stroke-width:2px
    classDef add fill:#dcfce7,stroke:#16a34a,color:#111
    class IDS,OUT io
    class EMB,HEAD core
    class H0,LN1,LN2,LNF norm
    class ATT,MLP core
    class ADD1,ADD2 add
    style BLOCK fill:none,stroke:#9ca3af,stroke-dasharray:6 4
```

B is the batch size. T is the number of characters, at most 256.

### How the model works

1. The model changes each character to a number (an id).
2. An embedding changes each id to a vector of 384 numbers. A second embedding adds the position of the character.
3. Five blocks process the vectors. Each block has masked self-attention and an MLP.
4. Each block adds its result to its input. The "+" in the diagram shows this.
5. The mask lets a character see only itself and earlier characters.
6. The last layer gives one score for each possible next character.


---

## Training result

![Train loss and validation loss](docs/loss_plot.png)

The best validation loss is **1.093** at step **24,500**. The train loss and the validation loss stay close together. The model does not overfit.

---

## 📚 More information

[docs/model_details.md](docs/model_details.md) gives the size of each layer and the number of parameters.
