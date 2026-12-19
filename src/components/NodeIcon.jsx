import React from "react";
import {
  Activity, ArrowLeftRight, Box, BrainCircuit, Columns3, Divide, GitFork,
  Grid3X3, Layers, Minus, Plus, ToggleLeft, Waves, X
} from "lucide-react";

const symbols = {
  Add: Plus, Sub: Minus, Mul: X, Div: Divide, Split: GitFork, Where: ToggleLeft,
  Transpose: ArrowLeftRight, MatMul: Grid3X3, Gemm: Grid3X3, Gather: Layers,
  Softmax: Activity, LayerNormalization: Layers, Concat: Columns3,
  attention: Activity, embedding: Layers, normalization: Layers, mlp: BrainCircuit,
  activation: Waves, dense: Grid3X3
};

export default function NodeIcon({ label, kind, size = 20 }) {
  const Icon = symbols[label] ?? symbols[kind] ?? Box;
  return <Icon size={size} strokeWidth={1.7} aria-hidden="true" />;
}
