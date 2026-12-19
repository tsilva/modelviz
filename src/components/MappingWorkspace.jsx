import React, { useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Layers3, Search, ShieldCheck, X } from "lucide-react";
import { createArchitectureGroups, summarizeCoverage, classifyRawNode } from "../lib/abstraction.js";
import { createGraphIndex, deriveGroupEdges, flattenGroups, ownersByNode, visibleGroups } from "../lib/graph.js";
import { DEFAULT_MODEL } from "../lib/defaultModel.js";
import { exampleHierarchy, overviewGraph } from "../lib/overview.js";
import Inspector from "./Inspector.jsx";
import GraphCanvas from "./GraphCanvas.jsx";
export default function MappingWorkspace({
  modelView,
  query, setQuery, fileActions
}) {
  const index = useMemo(() => createGraphIndex(modelView.rawNodes, modelView.tensors, modelView.initializers), [modelView]);
  const example = modelView.sourcePath === DEFAULT_MODEL.downloadUrl;
  const roots = useMemo(() => {
    const groups = createArchitectureGroups(modelView.rawNodes, modelView.model, index);
    return example ? exampleHierarchy(groups, index) : groups;
  }, [index, modelView, example]);
  const blocks = roots.filter(group => group.kind === "block");
  const initialAttention = example && blocks[0]?.children.find(group => group.kind === "attention");
  const [compact, setCompact] = useState(Boolean(initialAttention));
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const all = useMemo(() => flattenGroups(roots), [roots]);
  const searchLabels = useMemo(() => {
    const labels = new Map();
    for (const group of all) for (const id of group.rawNodeIds) {
      labels.set(id, `${labels.get(id) ?? ""} ${group.label} ${group.roles?.[id] ?? ""}`);
    }
    return labels;
  }, [all]);
  const [selectedId, setSelectedId] = useState(() => initialAttention?.id ?? roots.find(g => g.kind !== "input")?.id ?? roots[0]?.id);
  const [activeRaw, setActiveRaw] = useState(null);
  const [expanded, setExpanded] = useState(() => new Set(initialAttention ? [blocks[0].id] : []));
  const [mode, setMode] = useState("Architecture");
  const showRaw = mode !== "Architecture";
  const [navigatorOpen, setNavigatorOpen] = useState(false);
  const [focusKey, setFocusKey] = useState(0);
  const [selectionOnly, setSelectionOnly] = useState(Boolean(initialAttention));
  const stage = useRef(null);
  const [rawAnchor, setRawAnchor] = useState(null);
  const [cleanAnchor, setCleanAnchor] = useState(null);
  const displayed = useMemo(() => visibleGroups(roots, expanded), [roots, expanded]);
  const edges = useMemo(() => deriveGroupEdges(displayed, index), [displayed, index]);
  const architecture = useMemo(() => compact ? overviewGraph(displayed, edges) : { nodes: displayed, edges }, [compact, displayed, edges]);
  const sections = useMemo(() => compact ? roots.filter(group => expanded.has(group.id)) : [], [compact, roots, expanded]);
  const owners = useMemo(() => ownersByNode(displayed), [displayed]);
  const selected = all.find(group => group.id === selectedId) ?? roots[0];
  const selectedRawIds = useMemo(() => new Set(selected?.rawNodeIds ?? []), [selected]);
  const selectedVisible = useMemo(() => new Set(displayed.filter(group => group.rawNodeIds.some(id => selectedRawIds.has(id))).map(group => group.id)), [displayed, selectedRawIds]);
  const stats = useMemo(() => summarizeCoverage(roots, modelView.rawNodes), [roots, modelView]);
  const rawNodes = useMemo(() => !showRaw ? [] : modelView.rawNodes.filter(node => (!selectionOnly || query.trim() || selectedRawIds.has(node.id)) && (!query.trim() || `${node.name} ${node.opType} ${node.inputs.join(" ")} ${node.outputs.join(" ")} ${searchLabels.get(node.id) ?? ""}`.toLowerCase().includes(query.toLowerCase().trim()))).map(node => ({
    ...node,
    label: node.opType,
    kind: classifyRawNode(node)
  })), [showRaw, modelView, query, selectionOnly, selectedRawIds, searchLabels]);
  const rawEdges = useMemo(() => {
    if (!rawNodes.length) return [];
    const ids = new Set(rawNodes.map(node => node.id));
    return index.edges.filter(edge => ids.has(edge.from) && ids.has(edge.to));
  }, [rawNodes, index]);
  const trace = useMemo(() => inspectorOpen ? modelView.rawNodes.filter(node => selectedRawIds.has(node.id)) : [], [inspectorOpen, modelView, selectedRawIds]);
  const selectedNode = index.byId.get(activeRaw);
  const selectedParents = useMemo(() => {
    const parents = [];
    let current = selected;
    while (current) {
      current = all.find(group => group.children?.includes(current));
      if (current) parents.unshift(current);
    }
    return parents;
  }, [selected, all]);
  const selectedRole = activeRaw ? all.find(group => group.roles?.[activeRaw])?.roles[activeRaw] : null;
  const chooseGroup = id => {
    if (!all.find(group => group.id === id)?.landmark) setCompact(false);
    setSelectedId(id);
    setActiveRaw(null);
    setFocusKey(value => value + 1);
  };
  const inspectGroup = id => {
    chooseGroup(id);
    setInspectorOpen(true);
  };
  const chooseRaw = (id, reveal = true) => {
    setInspectorOpen(true);
    if (!showRaw) setMode("Split");
    setActiveRaw(id);
    const owner = owners.get(id)?.[0];
    if (owner) {
      if (!architecture.nodes.some(group => group.id === owner)) setCompact(false);
      setSelectedId(owner);
    }
    if (reveal || owner !== selectedId) setFocusKey(value => value + 1);
  };
  const toggle = id => {
    const next = new Set(expanded);
    if (id === null) next.clear();else if (next.has(id)) {
      next.delete(id);
      const parent = all.find(group => group.id === id);
      if (parent && selectedParents.includes(parent)) chooseGroup(id);
    } else {
      if (!blocks.some(block => block.id === id)) setCompact(false);
      next.add(id);
    }
    setExpanded(next);
    if (id === null) {
      const parent = roots.find(group => selected?.rawNodeIds.every(rawId => group.rawNodeIds.includes(rawId)));
      if (parent) chooseGroup(parent.id);
    }
    setFocusKey(value => value + 1);
  };
  const stageRect = stage.current?.getBoundingClientRect();
  const link = stageRect && rawAnchor && cleanAnchor && mode === "Split" ? {
    x1: rawAnchor.x - stageRect.left,
    y1: rawAnchor.y - stageRect.top,
    x2: cleanAnchor.x - stageRect.left,
    y2: cleanAnchor.y - stageRect.top
  } : null;
  const file = modelView.model.fileName;
  const switchOverview = () => {
    if (!compact) {
      const parent = selectedParents.find(group => group.kind === "block");
      setExpanded(new Set(parent ? [parent.id] : []));
      if (!selected?.landmark) chooseGroup(parent?.id ?? blocks[0].id);
    }
    setCompact(!compact);
  };
  const closeSearch = () => { setSearchOpen(false); setQuery(""); };
  return <>
    <header className="topbar">
      {fileActions}
      <button className="document-title" title={file} aria-label="Architecture navigator" aria-expanded={navigatorOpen} onClick={() => setNavigatorOpen(value => !value)}>
        <strong>{example ? DEFAULT_MODEL.name : file.replace(/\.onnx$/i, "")} <ChevronDown size={16} /></strong>
      </button>
      <div className="workspace-tools">
        <div className="segments" role="group" aria-label="Graph view mode">
          {["Architecture", "Split", "Raw"].map(item => <button key={item} onClick={() => {
            if (item === "Architecture" && searchOpen) closeSearch();
            setMode(item);
          }} aria-pressed={mode === item}>{item}</button>)}
        </div>
        <button aria-label="Search operators" title="Search operators" aria-expanded={searchOpen} onClick={() => {
          if (searchOpen) closeSearch();
          else { setSearchOpen(true); if (!showRaw) setMode("Split"); }
        }}><Search size={20} /></button>
      </div>
    </header>
    {searchOpen && <div className="search-box">
      <Search size={18} />
      <input autoFocus aria-label="Search model" value={query} onChange={event => setQuery(event.target.value)} onKeyDown={event => { if (event.key === "Escape") closeSearch(); }} placeholder="Search operators, tensors or groups" />
      <span>{rawNodes.length.toLocaleString("en-US")} results</span>
      <button aria-label="Clear search" onClick={closeSearch}><X size={18} /></button>
    </div>}
    <section className="mapping-workspace">
      {navigatorOpen && <aside className="architecture-navigator" aria-label="Architecture navigator"><header><strong>Architecture groups</strong><button className="canvas-icon" aria-label="Close architecture navigator" onClick={() => setNavigatorOpen(false)}><X size={16} /></button></header>
        <p>{file} · {stats.rawNodes.toLocaleString("en-US")} operators · {blocks.length ? blocks.length + " blocks" : roots.length + " groups"}</p>
        <p>{stats.recognizedNodes.toLocaleString("en-US")} operators in recognized patterns</p>
        <GroupTree groups={roots} expanded={expanded} selectedId={selectedId} onSelect={id => { inspectGroup(id); setNavigatorOpen(false); }} onToggle={toggle} />
        <footer><ShieldCheck size={14} /> {stats.coverage}% of top-level graph items mapped</footer>
      </aside>}
      <div className={`mapping-stage mode-${mode.toLowerCase()}`} ref={stage}>
        {showRaw && <GraphCanvas title="Raw ONNX graph" nodes={rawNodes} edges={rawEdges} selectedIds={selectedRawIds} activeId={activeRaw} onSelect={id => chooseRaw(id, false)} focusKey={focusKey} onAnchor={setRawAnchor} raw
          searching={Boolean(query.trim())} isolated={selectionOnly && !query.trim()} onIsolate={() => { setQuery(""); setSelectionOnly(!selectionOnly || Boolean(query.trim())); }} />}
        {mode !== "Raw" && <GraphCanvas title="Architecture" nodes={architecture.nodes} edges={architecture.edges} selectedIds={selectedVisible} activeId={selectedId} onSelect={inspectGroup} onToggle={toggle} expanded={expanded} focusKey={focusKey} onAnchor={setCleanAnchor}
          compact={compact} sections={sections} onOverview={initialAttention ? switchOverview : null} />}
        {link && <svg className="cross-mapping" width="100%" height="100%" aria-hidden="true"><path d={`M ${link.x1} ${link.y1} C ${(link.x1 + link.x2) / 2} ${link.y1}, ${(link.x1 + link.x2) / 2} ${link.y2}, ${link.x2} ${link.y2}`} /><circle cx={link.x1} cy={link.y1} r="3" /><circle cx={link.x2} cy={link.y2} r="3" /></svg>}
      </div>
    {inspectorOpen && selected && <Inspector
      key={selectedNode?.id ?? selected.id}
      group={selected} parents={selectedParents} node={selectedNode} role={selectedRole}
      trace={trace} index={index} onSelectGroup={chooseGroup} onSelectNode={chooseRaw}
      onClose={() => setInspectorOpen(false)}
    />}
  </section></>;
}
function GroupTree({
  groups,
  expanded,
  selectedId,
  onSelect,
  onToggle
}) {
  return <ul className="group-tree">{groups.map(group => <li key={group.id}><div className={selectedId === group.id ? "selected" : ""}>
    {!!group.children?.length ? <button className="tree-expand" aria-label={`${expanded.has(group.id) ? "Collapse" : "Expand"} ${group.label} in navigator`} aria-expanded={expanded.has(group.id)} onClick={() => onToggle(group.id)}>{expanded.has(group.id) ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</button> : <span className="tree-indent" />}
    <button className="tree-select" onClick={() => onSelect(group.id)} aria-pressed={selectedId === group.id}><Layers3 size={14} /><span>{group.label}</span><small>{group.rawNodeCount}</small></button>
    </div>{expanded.has(group.id) && group.children?.length > 0 && <GroupTree groups={group.children} expanded={expanded} selectedId={selectedId} onSelect={onSelect} onToggle={onToggle} />}</li>)}</ul>;
}
