# Torchless Neural Nets

Convolutional Neural Nets, Vision Transformers, and GPT's all implemented from scratch in Cuda Numpy (CuPy).
Without torch's tensor or autograd engine, this library hand derives all gradient calculations with reverse accumulation.
For this branch I used coding agents to see how far I can optimize this library.
Improvements include fused GPU kernels, Mixed Precision Training / Inference, and a working Gemma 4 checkpoint Loader.

## Modules

* **activations.py** - ReLU, exact GeLU, GeLUTanh approximation, SiLU (Swish), and Softmax activations.
* **layers.py** - Convolution, BatchNorm, MaxPool, AveragePool, Flatten, Dense, Dropout, and Transformer (LayerNorm, RMSNorm, Attention, Rotary Embeddings, Gated Feed Forward, Logit Softcap) layers.
* **gemma.py** - Gemma 4 style model assembly: grouped query attention, QK norm, sandwich norms, interleaved sliding window and global attention, and p-RoPE.
* **network.py** - Network framework class with Cross Entropy loss criterion and AdamW optimization.
* **kernel_ops.py** - Shared FP32/BF16 CUDA operations grouped by layer type: separate BatchNorm, LayerNorm, and RMSNorm implementations, activations, softmax, dropout, RoPE, and embeddings.
* **optimizer.py** - Fused CUDA AdamW updates and the NumPy reference implementation.
* **transformer_adapters.py** - ViT image to tokens embedding, ViT MLP classification head, GPT embedding and GPT prediction layers.
* **backend.py** - Array backend selection (CuPy or NumPy), model precision selection, tensor initializers, and the `inference_mode` and `empty_weights` construction contexts.
* **utils.py** - Layer interface, Residual Layer wrapper, the incremental decoding Cache, and basic image augmentation functions.

## Running Gemma 4 12B

Text-only FP32 and BF16 inference is implemented for the dense Gemma 4 Unified architecture.
It loads the original BF16/F16/F32 safetensors checkpoint, including tied embeddings,
normalization scales, and per-layer scalars. Quantized checkpoints, multimodal inputs,
MoE, and cross-layer KV sharing are rejected or unsupported.

On a Linux NVIDIA VM with an appropriate CUDA 12 driver, create an environment and
install `requirements.txt`. PyTorch is not required for loading or generation.
OpenCV is only needed for the image augmentation examples.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download google/gemma-4-12B-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --local-dir /models/gemma-4-12B-it
python generate.py --checkpoint /models/gemma-4-12B-it --inspect
python generate.py --checkpoint /models/gemma-4-12B-it \
  --prompt "Explain grouped-query attention." \
  --max-new-tokens 128 --context-length 8192 --report run.json
```
