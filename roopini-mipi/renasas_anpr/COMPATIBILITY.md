# RZ/V2N model compatibility audit

Audit date: 2026-08-04.

## Findings

Both YOLO files are valid static ONNX opset-19 graphs and execute successfully with ONNX Runtime. They contain the YOLO26 self-attention sequence `Split -> Transpose -> MatMul -> Softmax -> MatMul`, in addition to convolutions and standard element-wise operations. Their exact application-visible outputs are `[1,13,8400]` and `[1,5,1029]`; they are not end-to-end-NMS `[1,300,6]` models.

Renesas DRP-AI Translator i8 v1.12 explicitly added support for YOLO11/YOLO26 self-attention and extended `Reshape`, `Softmax`, `Transpose`, and related operator conditions. Therefore:

- Translator v1.12 or newer is required for these detector graphs.
- The Translator v1.04 bundled by RZ/V2N AI SDK v6.30 must not be used for detector compilation.
- A valid ONNX Runtime result does not by itself prove that a quantized DRP-AI object will fit. Preserve and review each conversion log and `addr_map.txt`.

`cct.onnx` is a valid opset-15 transformer graph with 409 nodes, including 58 `MatMul`, 48 `Transpose`, 45 `Reshape`, 10 `Softmax`, `Expand`, and `Tile`. Its supplied dynamic batch was fixed to batch 1 without changing its computation. The output already ends in Softmax, so applying softmax again is incorrect.

Full CCT placement on DRP-AI is **not claimed as compatible**: unlike YOLO26 attention, this particular CCT transformer has no model-specific support statement in the Translator v1.12 notes, and the required compiler is unavailable in this workspace. The implemented safe deployment is the official DRP-AI TVM CPU-only ONNX flow. If CPU-only TVM compilation rejects a node, keep the exact frontend error and node name; do not silently change OCR preprocessing or architecture.

## Sources

- [DRP-AI Translator i8 v1.12 release notes](https://www.renesas.com/en/document/rln/drp-ai-translator-i8-v112-release-notes)
- [DRP-AI Translator i8 product page](https://www.renesas.com/en/software-tool/drp-ai-translator-i8)
- [RZ/V2N AI SDK v6.30 release note](https://www.renesas.com/en/document/rln/rzv2n-ai-sdk-v630-release-note)
- [Official DRP-AI TVM tutorials, including CPU-only compilation](https://github.com/renesas-rz/rzv_drp-ai_tvm/tree/main/tutorials)

## Validated locally

- Full ONNX schema checker: all four ONNX files pass.
- ONNX Runtime: all models execute with finite outputs.
- Real cascade: a frame from `anpr-main/anpr.mp4` produces a vehicle, a plate within that vehicle crop, and CCT text.
- CCT probability rows sum to one.
- C++ sources pass host syntax checking with the RZ/V2N wrapper interfaces stubbed.

Not validated locally: Translator v1.12 conversion, quantized accuracy, target cross-link, physical DRP-AI memory placement, USB/RTSP capture, and board latency.
