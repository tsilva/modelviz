import { createModelViewFromOnnx } from "./modelView.js";

// Production supplies digest-addressed URLs after sealing the Vite bundle.
export function publicAsset(name, fallback) {
  return globalThis.document?.querySelector('meta[name="modelviz-' + name + '"]')?.content || fallback;
}

// Pinned public export: https://huggingface.co/Xenova/distilgpt2
export const DEFAULT_MODEL = {
  name: "DistilGPT2",
  modelId: "Xenova/distilgpt2",
  fileName: "distilgpt2_fp16.onnx",
  artifactPath: "onnx/decoder_model_fp16.onnx",
  downloadUrl: "https://huggingface.co/Xenova/distilgpt2/resolve/a41c10485c18a64b6606729b6a082330cbd8f49e/onnx/decoder_model_fp16.onnx",
  sizeBytes: 165198655,
  graphUrl: publicAsset("graph", "/models/distilgpt2-graph.json"),
  graphSizeBytes: 560554
};

export function createDefaultModelView(graph) {
  return createModelViewFromOnnx(DEFAULT_MODEL.fileName, graph, DEFAULT_MODEL.downloadUrl);
}
