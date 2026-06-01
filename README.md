# 💎 Gemma on JAX 
Run Google DeepMind's **Gemma** open models on a **Google Colab TPU** using the official [`gemma`](https://github.com/google-deepmind/gemma) JAX/Flax library.

Zero to a chatting model in about **2 minutes**, then scale up to larger Gemma variants that still fit comfortably within free-tier limits.

|  |  |
|---|---|
| **Hardware** | Colab TPU (currently TPU v5e-1) |
| **Framework** | JAX + Flax via the `gemma` library |
| **Smallest model** | Gemma 3 270M (loads in seconds) |
| **Largest easy model** | Gemma 3 4B / Gemma 3n E4B |
| **Access requirement** | Free Kaggle account + accepted Gemma license |

---

## 🚀 Quick start

1. Open `gemma_on_jax.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set the runtime to TPU: **Runtime → Change runtime type → Hardware accelerator → TPU → Save**.
3. Grab a free Kaggle API token (see [Setup](#-setup) below) and have `kaggle.json` ready.
4. Run the cells top to bottom. Each step is explained inline.

That's it — the first model (Gemma 3 270M) is chatting within a couple of minutes.

---

## 📋 Setup

You need two things. **Both are free.**

### a) A TPU runtime
In Colab: **Runtime → Change runtime type → Hardware accelerator → TPU → Save.** Without this the model falls back to CPU and runs much slower.

### b) A Kaggle API token
Gemma weights are gated behind a license agreement hosted on Kaggle. To download them programmatically:

1. Create / sign in to a free account at [kaggle.com](https://www.kaggle.com).
2. Visit the [Gemma model page](https://www.kaggle.com/models/google/gemma-3) and accept the license (instant, free).
3. Go to **Settings → API → Create New Token** — this downloads `kaggle.json`.
4. Upload `kaggle.json` when the notebook's auth cell prompts you.

> 🔒 **Keep `kaggle.json` private.** It holds your personal API key. Don't commit it to Git or paste its contents into a shared notebook.

---

## 🧠 What is Gemma?

**Gemma** is a family of lightweight, open-weight models from Google DeepMind, built from the same research and technology behind the Gemini models. The weights are open, so you can run, fine-tune, and deploy them yourself.

Why it fits a free TPU well:

- **Tiny sizes available.** Gemma 3 270M has just 270M parameters and loads in seconds — great for learning, prototyping, and fine-tuning experiments.
- **JAX/TPU native.** Gemma was trained with JAX on TPUs, and the official `gemma` library is JAX/Flax-first, so TPU is a first-class target.
- **One API across versions.** The same `ChatSampler` interface works across Gemma 2, 3, 3n, and 4.

### Pretrained (PT) vs Instruction-Tuned (IT)
Every checkpoint comes in two flavours:

- **`_IT` (Instruction-Tuned)** — follows instructions and holds a conversation. **Use this for chat.** The notebook uses IT checkpoints by default.
- **`_PT` (Pretrained)** — the raw base model. Better as a fine-tuning starting point; doesn't chat naturally out of the box.

---

## 🤖 Supported models (easy tier)

These all load comfortably on a free Colab TPU. Set one variable in the notebook to switch between them.

| Model class | Checkpoint (IT) | Params | Notes |
|---|---|---|---|
| `Gemma3_270M` | `GEMMA3_270M_IT` | 0.27B | Fastest; great for fine-tuning experiments |
| `Gemma3_1B`   | `GEMMA3_1B_IT`   | 1B    | Solid small chat model |
| `Gemma2_2B`   | `GEMMA2_2B_IT`   | 2B    | Reliable Gemma 2 baseline |
| `Gemma3n_E2B` | `GEMMA3N_E2B_IT` | ~2B eff. | On-device-optimised |
| `Gemma4_E2B`  | `GEMMA4_E2B_IT`  | ~2B eff. | Newer generation |
| `Gemma3_4B`   | `GEMMA3_4B_IT`   | 4B    | **Most capable easy pick** |
| `Gemma3n_E4B` | `GEMMA3N_E4B_IT` | ~4B eff. | On-device-optimised |
| `Gemma4_E4B`  | `GEMMA4_E4B_IT`  | ~4B eff. | Newer generation |

> ⚠️ **Restart the runtime before switching models.** Loading a new model while the old one is still in memory can trigger an out-of-memory error. Use **Runtime → Restart runtime**, re-run the install + auth cells, then load the new model.

The available class and checkpoint names can change between library versions. The notebook includes a cell that lists exactly what your installed version exposes:

```python
from gemma import gm
print([x for x in dir(gm.nn) if x.startswith('Gemma')])
print([x for x in dir(gm.ckpts.CheckpointPath) if x.startswith('GEMMA')])
```

---

## 💬 Minimal usage

```python
from gemma import gm

# Architecture + instruction-tuned weights
model  = gm.nn.Gemma3_270M()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_270M_IT)

# multi_turn=True keeps conversation history
sampler = gm.text.ChatSampler(model=model, params=params, multi_turn=True)

print(sampler.chat('Explain JAX in one sentence.'))
print(sampler.chat('Now explain it to a five-year-old.'))  # remembers context
```

To try a different model, change the class and checkpoint names from the table above.

---

## 🔧 Troubleshooting

| Symptom | Fix |
|---|---|
| `jax.devices()` shows `CpuDevice`, not `TpuDevice` | Runtime isn't on TPU. **Runtime → Change runtime type → TPU**, then re-run. |
| `403 Forbidden` / access denied loading weights | You haven't accepted the Gemma license on Kaggle, or the token is for an account that hasn't. Accept it on the [model page](https://www.kaggle.com/models/google/gemma-3) and re-download the token. |
| `kaggle.json not found` in the auth cell | Upload picker was dismissed or wrong file chosen. Re-run the auth cell and select your `kaggle.json`. |
| Out-of-memory / `RESOURCE_EXHAUSTED` | A previous model is still in memory. **Restart the runtime**, re-run install + auth, then load. For big models, also shrink the cache: `ChatSampler(..., cache_length=1024)` (default 4096). |
| Tokenizer error on Gemma 3n / Gemma 4 | Pass an explicit tokenizer: `ChatSampler(model=model, params=params, tokenizer=gm.text.Gemma3Tokenizer(), multi_turn=True)`. |
| `jax` / `jaxlib` version mismatch | Re-run the install cell, then **restart the runtime** so fresh versions load. |

> A harmless *"Transparent hugepages are not enabled"* warning often appears on TPU startup. It only affects startup/shutdown speed — ignore it.

---

## 🧭 Where to go next

- **Lower-level control:** swap `ChatSampler` for `gm.text.Sampler`, which exposes `max_new_tokens` and manual conversation state.
- **Fine-tuning:** the `gemma` library supports LoRA, sharding, and quantization. See the [docs](https://gemma-llm.readthedocs.io/) and the `examples/` folder in the repo.
- **Multimodal:** Gemma 3 (4B+) and Gemma 4 accept images as well as text.

### Useful links
- 📦 Library: https://github.com/google-deepmind/gemma
- 📖 Docs: https://gemma-llm.readthedocs.io/
- 🤗 Model cards: https://huggingface.co/google
- 🟦 Kaggle: https://www.kaggle.com/models/google/gemma-3
- 🧠 Developer guide: https://ai.google.dev/gemma/docs

---

## 📄 License & attribution

- **Gemma models** are released under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Review them before redistributing weights or deploying in production.
- The **`gemma` library** is licensed under Apache 2.0.
- **This notebook & README** are provided as-is for educational use — feel free to copy, adapt, and share. Gemma is a trademark of Google DeepMind.

*Not an official Google product. Built by [Jay Thakkar (akajammythakkar)](https://www.linkedin.com/in/akajammythakkar/), for the community.* 🤝
