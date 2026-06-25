# Vision Transformers and ViTs

## Scope

We use this file for ViT, DeiT, Swin, DINOv2, CLIP/OpenCLIP, SigLIP, SAM/SAM2, MAE, BEiT, PVT/PVTv2, MaxViT, MobileViT, ViTDet, VideoMAE, InternViT, and VLM vision towers.

## Profiled Components

| Component key | Component | What to time |
|---|---|---|
| `vision.preprocess` | Image preprocessing | Resize, crop, normalize, and image-to-tensor path if included. |
| `vit.patch_embed` | Patch embedding | Conv or linear projection from image to patch tokens. |
| `vit.add_tokens_pos` | Tokens and positions | Add class/register tokens and positional embeddings. |
| `vit.norm1` | Pre-attention norm | LayerNorm before vision attention. |
| `vit.attn.qkv` | Vision QKV projection | Q/K/V projection for image tokens, often fused. |
| `vit.attn.matmul_qk` | Vision QK^T matmul | Attention scores over image tokens. |
| `vit.attn.relative_bias` | Relative position bias | Bias lookup/addition for relative-position attention. |
| `vit.attn.softmax` | Vision attention softmax | Softmax over image-token scores. |
| `vit.attn.weighted_sum` | Vision weighted sum | Attention probabilities times V. |
| `vit.attn.out_projection` | Vision attention output projection | Project attention output back to hidden size. |
| `vit.norm2` | Pre-MLP norm | LayerNorm before the MLP block. |
| `vit.mlp.fc1` | MLP up projection | First MLP projection in a ViT block. |
| `vit.mlp.activation` | MLP activation | GELU/SwiGLU activation in the MLP. |
| `vit.mlp.fc2` | MLP down projection | Second MLP projection back to hidden size. |
| `vit.pool_or_head` | Pooling/head | CLS pooling, average pooling, projection head, or classifier. |
| `vit.window_partition` | Window partition / shift | Partition tokens into windows and optionally shift feature maps. |
| `vit.window_reverse` | Window reverse / unshift | Merge windowed tokens back into spatial layout. |
| `vit.patch_merge` | Patch merge/downsample | Hierarchical downsampling between stages. |
| `vit.sr_attention` | Spatial-reduction attention | Spatial reduction before attention in pyramid models. |
| `sam.prompt_encoder` | SAM prompt encoder | Encode points, boxes, masks, or text prompts. |
| `sam.mask_decoder` | SAM mask decoder | Mask decoder and upsampling path. |
| `clip.text_tower` | Text tower | Text encoder latency for CLIP/SigLIP-style models. |

## Useful Metadata

| Field | Notes |
|---|---|
| `image_size` | Main scaling variable for ViTs. |
| `patch_size` | Determines token count. |
| `num_image_tokens` | Best direct analog to text sequence length. |
| `window_size` | Required for Swin, MaxViT, and windowed ViTDet paths. |
| `num_register_tokens` | Relevant for DINOv2/register variants. |
| `task_head` | Classification, embedding, segmentation, detection, or VLM tower. |
| `include_preprocess` | Distinguishes model latency from data pipeline latency. |
