# Looped networks for 8 × 8 digits

The design adapts the stage loops and middle-four-block ViT from
[Yang, Moon and Bhattad, arXiv:2612.37755v1, §3 and Appendix D](https://arxiv.org/html/2612.37755v1).
Figure 18 and Table 12 motivate the paired grid shift. The paper's ImageNet
transformation comparison uses four ConvNeXt passes and six ViT passes. This
exploratory Digits adaptation trains both families separately at one and two
passes. The smaller images, channel counts, masks and training regime preclude
a direct replication. Here one pixel equals half a patch along each shifted axis.

## Forward paths

Both classifiers accept a batch of single-channel 8 × 8 images and return ten
logits per image. They use GELU, fourfold expansion in each channel MLP, and
zero dropout. Each group registers its blocks once. A second traversal uses
the same modules, including their normalization and bias parameters.

* **ViT.** A 2 × 2 stride-two convolution embeds 16 non-overlapping patches
  of width 32. Add one learned position per token once, initialized with
  PyTorch's truncated normal initializer at standard deviation 0.02.
  Each block uses pre-normalized four-head self-attention and a pre-normalized
  MLP with separate residuals. Block 1 runs once, blocks 2–5 run together
  once or twice, and block 6 runs once. Apply LayerNorm, average tokens and
  classify with a linear layer. There is no class token.
* **ConvNeXt.** A padded 3 × 3 stem and channel LayerNorm preserve 8 × 8
  resolution with 24 channels. Each stage repeats its three blocks together.
  Between stages, one channel LayerNorm and a single 2 × 2 stride-two
  convolution create 48 channels at 4 × 4. Each residual branch applies a
  padded depthwise 3 × 3 convolution, per-site channel LayerNorm, a channel
  MLP and learned per-channel LayerScale initialized to 0.1. This initial
  scale keeps the residual contribution appreciable over a short schedule.
  Average spatially, apply LayerNorm and classify with a linear layer.

All other initializers use PyTorch defaults. The caller seeds construction.
For a fixed family and seed, the two pass counts begin with identical weights.

## Per-image forward cost

| Family | Passes | Unique trainable scalars | Residual block calls | MACs |
|---|---:|---:|---:|---:|
| ViT | 1 | 77,290 | 6 | 1,280,320 |
| ViT | 2 | 77,290 | 10 | 2,132,288 |
| ConvNeXt | 1 | 78,586 | 6 | 1,919,712 |
| ConvNeXt | 2 | 78,586 | 12 | 3,751,392 |

One multiply–accumulate (MAC) counts as one operation. Count dense convolution
kernels including padded sites, all linear maps including both heads, and both
attention products. Exclude bias, positional and residual additions,
normalization, LayerScale, attention scaling, softmax, activation, pooling and
data movement. These estimates cover one forward pass through the complete
network at its configured recurrence depth. They exclude backward computation.

* For ViT width `d = 32` and token count `n = 16`, each block costs
  `12 n d² + 2 n² d`. The first term covers four attention projections and
  two MLP projections. The second covers QKᵀ and the attention-weighted values.
  Embedding and classification add `4 n d + 10 d` once.
* For ConvNeXt, a block costs `s (9 c + 8 c²)` at `s` spatial sites of width
  `c`. The stem, reduction and classifier add
  `64 × 9 × 24 + 16 × 4 × 24 × 48 + 48 × 10` once.

ConvNeXt has 1.68% more parameters and uses 1.50× and 1.76× the ViT MACs at
one and two passes, respectively. A second pass changes effective depth and
compute together with parameter reuse. These comparisons cannot isolate the
causal effect of tying weights.

The CPU tests in [test_networks.py](../tests/test_networks.py) trace actual
module calls and their parameter identities, check gradients at every
invocation and independently count MACs from observed tensor and kernel shapes.
