import React, { useEffect, useRef, useState } from "react";
import { ChevronRight, X } from "lucide-react";

const recognitionLabels = {
  exact: "Exact operator",
  pattern: "Inferred pattern",
  scope: "Exporter scope",
  fused: "Fused operator"
};

function Section({ title, count, children, expanded = false }) {
  if (!count) return null;
  return <details className="inspector-section" open={expanded}>
    <summary><ChevronRight size={15} />{title}<span>{count}</span></summary>
    {children}
  </details>;
}

function TensorName({ name }) {
  return <code>{name.split("/").map((part, i) => <React.Fragment key={i}>{i > 0 && <>/<wbr /></>}{part}</React.Fragment>)}</code>;
}

function Tensors({ title, names, index, expanded }) {
  return <Section title={title} count={names.length} expanded={expanded}>
    {names.map((name, position) => {
      const info = index.tensorInfo.get(name);
      const shape = info?.shape && info.shape !== "not recorded" ? `[${info.shape}]` : "Shape not recorded";
      return <div key={position} className="boundary-tensor">
        <TensorName name={name} />
        <span>{info?.type && `${info.type} · `}{shape}</span>
      </div>;
    })}
  </Section>;
}

function Operators({ trace, onSelect }) {
  const [page, setPage] = useState(0);
  const start = page * 30;
  return <Section title="Operators" count={trace.length}>
    {trace.slice(start, start + 30).map(node =>
      <button key={node.id} className="trace-row" onClick={() => onSelect(node.id)}>
        <strong>{node.opType}</strong><TensorName name={node.name} /><ChevronRight size={15} />
      </button>)}
    {trace.length > 30 && <div className="list-pagination">
      <button disabled={!page} onClick={() => setPage(page - 1)}>Previous</button>
      <span>{start + 1}–{Math.min(start + 30, trace.length)} of {trace.length}</span>
      <button disabled={start + 30 >= trace.length} onClick={() => setPage(page + 1)}>Next</button>
    </div>}
  </Section>;
}

function attributeValue(value) {
  if (typeof value !== "object") return String(value);
  return JSON.stringify(value, (key, item) => key === "nodes" ? `${item.length} operators (nested graph)` : item).slice(0, 200);
}

export default function Inspector({ group, parents, node, role, trace, index, onSelectGroup, onSelectNode, onClose }) {
  const header = useRef(null);
  useEffect(() => {
    // On small screens the inspector sits below the graph.
    header.current.scrollIntoView({ block: "nearest" });
  }, []);
  const path = node ? [...parents, group] : parents;
  const inputs = node ? node.inputs.filter(name => name && !index.parameters.has(name)) : group.inputs;
  const parameters = node ? node.inputs.filter(name => index.parameters.has(name)) : group.parameters;
  const outputs = node ? node.outputs.filter(Boolean) : group.outputs;
  const attention = group.kind === "attention" && group.recognition === "pattern";
  return <aside className="mapping-inspector" aria-label="Mapping inspector">
    <header ref={header}>
      {path.length > 0 && <nav aria-label="Parent groups">
        {path.map(parent => <React.Fragment key={parent.id}>
          <button onClick={() => onSelectGroup(parent.id)}>{parent.label}</button><ChevronRight size={14} />
        </React.Fragment>)}
      </nav>}
      <button className="close-inspector" aria-label="Close inspector" title="Close inspector" onClick={onClose}><X size={17} /></button>
      <h2>{node ? node.opType : group.label}</h2>
      {node ? <>
        <span>{role && `${role} · `}{node.domain || "ai.onnx"}</span>
        <TensorName name={node.name} />
      </> : <span>{recognitionLabels[group.recognition]}</span>}
    </header>
    {!node && <div className="recognition">
      {attention ? <>
        <p>Softmax links the score and value matrix multiplications.</p>
        <details><summary>How it was identified</summary>{group.evidence.map(item => <p key={item}>{item}</p>)}</details>
      </> : group.evidence.filter(Boolean).map(item => <p key={item}>{item}</p>)}
    </div>}
    {!node && <Operators trace={trace} onSelect={onSelectNode} />}
    <Tensors title="Inputs" names={inputs} index={index} expanded={Boolean(node)} />
    <Tensors title="Outputs" names={outputs} index={index} expanded={Boolean(node)} />
    <Tensors title="Parameters" names={parameters} index={index} />
    {node && <Section title="Attributes" count={node.attributes?.length} expanded>
      {node.attributes.map(attr => <div key={attr.name} className="attribute"><span>{attr.name}</span><code>{attributeValue(attr.value)}</code></div>)}
    </Section>}
  </aside>;
}
