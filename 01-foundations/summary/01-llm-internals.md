# LLM Internals

## Sequential modeling vs Transformer
- RNN (Recurrent Neural Network): 逐字讀句，每讀一個字就更新目前的理解 (hidden state，一組長度固定的數字)。記憶空間固定，文字一長前面的內容就被沖淡，模型很難學到遠距離的關係 (梯度消失 vanighing gradient)。

- LSTM (Long Short-Term Memory): 比 RNN 多一個專門保存長期資訊的通道 (cell state)，用三個 gate 管理 (forget gate, input gate, output gate)。
- The Transformer Architecture: 模型在理解 token 十，可以從其他 token 獲得資訊，來更新自己對這個 token 的理解。 (self-attention)
    - Q (Query)、K (Key)、V (Value)

## Transformer 變體
變體代表不同的**架構**，不同架構決定 token 能看到什麼範圍 (Attention Type)，影響適合怎麼訓練以及擅長做什麼。

- decoder-only 擅長文字接龍
    - token 只能看到自己和前面 (Causal, left-to-rignt)
- encoder-only 擅長理解任務
    - token 前後都能看 (Bidirectional)
- encoder-decoder
    - T5 是 Google 在 2019 年發表的 encoder-decoder 模型 Text-to-Text Transfer Transformer。
    - DeepSeek v4.1-Flash (causal encoder-decoder) 則是用在模型內的一部份，好處是縮小 KV cache，節省長文記憶體。

## 模型需要多少 GPU ?
模型的參數量 x 每個參數的 bytes (FP16、FP8) 可以粗估需要幾張 GPU 才跑得起來。
比如 8B 模型 (80億個參數)、FP16，載入空間約佔 16 GB，一張 RTX 4090 (24 GB) 裝得下。