# Inference model interfaces and provenance

The Android demo and `wp3d from-plates` need no weights. `wp3d generate` accepts a directory with the seven exact files in [model-pack.tsv](../src/wp3d/model-pack.tsv). `wp3d verify-models` checks lengths and SHA-256 before running inference. This repository publishes the runtime interface and hash manifest. A public download of the exact converted model pack is pending separate artifact provenance and redistribution review.

| Role | Upstream | Upstream terms and artifact notes |
| --- | --- | --- |
| Semantic routing | [Google SigLIP Base](https://huggingface.co/google/siglip-base-patch16-224), [Xenova ONNX revision](https://huggingface.co/Xenova/siglip-base-patch16-224/tree/4649052661e53c7000355844105f8a1792088239) | Google card lists Apache-2.0. `text.npy` contains precomputed 11-class embeddings for the prompts in `policy.json`. |
| Portrait matting | [BiRefNet Lite Matting](https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting/tree/99c33412e3f58e1f33187abdc8c435c645243690) | [BiRefNet source license](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE) is MIT. Compatible ONNX export has fixed 1024×1024 input. |
| General segmentation | [BiRefNet Lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite/tree/aa62cd87eafb9cc43056d08ef3615a14628b831d) | BiRefNet source is MIT. Compatible ONNX export has fixed 1024×1024 input. |
| Subject depth | [MoGe-2](https://github.com/microsoft/MoGe) | Source is MIT with third-party notices. Runtime uses the ViT-S export with `points` and `mask` outputs. |
| Scene depth | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small), [ONNX source revision](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d) | The Small checkpoint is Apache-2.0. Base, Large and Giant have different terms. |
| Background completion | [LaMa](https://github.com/advimman/lama), [Carve ONNX export](https://huggingface.co/Carve/LaMa-ONNX) | Apache-2.0 upstream and exporter. The compatible file has fixed 512×512 inputs and stores weights in FP16. |
| Face points | [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/index) | MediaPipe code is Apache-2.0. Review the specific task bundle and its terms before redistributing. |

Upstream URLs describe source checkpoints or initial exports. The packaged exports may differ in precision, graph names or signatures, so renaming an upstream file will generally fail verification. If adapting other models, wire their tensor I/O through the calls in `wp3d.author` and `wp3d.layered`. Keep the same polarity for depth and mask outputs and recheck motion after changing models. Desktop `generate` uses ONNX Runtime CPU and MediaPipe. The Android demo uses the Android renderer and already-authored textures.
