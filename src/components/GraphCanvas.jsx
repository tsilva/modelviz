import React, { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Focus, Maximize, Minus, Plus, Box, ChevronsDownUp } from "lucide-react";
import NodeIcon from "./NodeIcon.jsx";
import { graphEdgePath, layoutGraph } from "../lib/graph.js";
export default function GraphCanvas({
  title,
  compact, sections, onOverview, isolated, onIsolate, searching,
  nodes,
  edges,
  selectedIds,
  activeId,
  onSelect,
  onToggle,
  expanded,
  focusKey,
  onAnchor,
  raw = false
}) {
  const viewport = useRef(null);
  const drag = useRef(null);
  const controls = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [view, setView] = useState({
    width: 640,
    height: 450,
    left: 0,
    top: 0
  });
  const layout = useMemo(() => layoutGraph(nodes, edges, {
    raw, compact, sections, viewportWidth: view.width, viewportHeight: view.height
  }), [nodes, edges, raw, compact, sections, view.width, view.height]);

  const horizontalInset = Math.max(0, (view.width - layout.width * zoom) / 2);
  useEffect(() => {
    const element = viewport.current;
    const update = () => {
      const width = element.clientWidth;
      // A horizontal scrollbar changes clientHeight during manual zoom.
      // Only a change to the pane itself should trigger automatic framing.
      const height = element.offsetHeight;
      setView(current => current.width === width && current.height === height ? current : {
        width, height, left: element.scrollLeft, top: element.scrollTop
      });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const frame = (ids, fitAll = false) => {
    const points = nodes.filter(node => ids?.has(node.id)).map(node => layout.points[node.id]);
    if (!viewport.current) return;
    if (!points.length) {
      viewport.current.scrollTo(0, 0);
      setZoom(1);
      return;
    }
    const left = Math.min(...points.map(p => p.x - p.width / 2)) - 16;
    const top = Math.min(...points.map(p => p.y)) - 44;
    const width = Math.max(...points.map(p => p.x + p.width / 2)) + 16 - left;
    const height = Math.max(...points.map(p => p.y)) + 46 - top;
    const viewportWidth = viewport.current.clientWidth;
    const viewportHeight = viewport.current.offsetHeight;
    const minimumZoom = fitAll ? .18 : Math.min(.78, viewportWidth / 440);
    const fitWidth = (viewportWidth - 8) / (compact || isolated ? layout.width : width);
    const nextZoom = Math.max(minimumZoom, Math.min(1, fitWidth, viewportHeight / height));
    // Keep the input in view when the initial selection also fits on screen.
    const showStart = compact && focusKey === 0 && (top + height) * nextZoom <= viewportHeight;
    setZoom(nextZoom);
    requestAnimationFrame(() => viewport.current?.scrollTo({
      left: Math.max(0, (left + width / 2) * nextZoom + Math.max(0, (viewportWidth - layout.width * nextZoom) / 2) - viewportWidth / 2),
      top: showStart ? 0 : Math.max(0, (top + height / 2) * nextZoom - viewportHeight / 2)
    }));
  };
  useEffect(() => {
    const ids = activeId && nodes.some(node => node.id === activeId) ? new Set([activeId]) : selectedIds;
    frame(ids);
  }, [focusKey, layout, view.width, view.height]);
  const selectedPoints = nodes.filter(node => selectedIds.has(node.id)).map(node => layout.points[node.id]);
  const enclosed = raw && isolated && !activeId && selectedPoints.length > 1;
  const selectionBounds = selectedPoints.length ? {
    left: Math.min(...selectedPoints.map(p => p.x - p.width / 2)) - (raw ? 14 : 0),
    top: Math.min(...selectedPoints.map(p => p.y - p.height / 2)) - 14,
    right: Math.max(...selectedPoints.map(p => p.x + p.width / 2)) + (raw ? 14 : 0),
    bottom: Math.max(...selectedPoints.map(p => p.y + p.height / 2)) + 14
  } : null;
  useEffect(() => {
    if (!onAnchor || !viewport.current) return;
    const rect = viewport.current.getBoundingClientRect();
    let bounds = selectionBounds;
    if (raw && !enclosed) {
      const p = layout.points[activeId] ?? selectedPoints.filter(point =>
        point.y * zoom >= view.top && point.y * zoom <= view.top + view.height
        && point.x * zoom + horizontalInset >= view.left && point.x * zoom + horizontalInset <= view.left + view.width
      ).sort((a, b) => b.x - a.x)[0];
      // For parallel branches, leave from the group boundary so the link
      // does not pass through the other operators on the same row.
      bounds = p && {
        left: p.x - p.width / 2,
        right: isolated && p.rowSize > 1 ? selectionBounds.right : p.x + p.width / 2,
        top: p.y - p.height / 2,
        bottom: p.y + p.height / 2
      };
    }
    const visibleTop = bounds ? Math.max(0, bounds.top * zoom - view.top) : 0;
    const visibleBottom = bounds ? Math.min(view.height, bounds.bottom * zoom - view.top) : 0;
    const point = bounds && visibleBottom > visibleTop && bounds.right * zoom + horizontalInset > view.left && bounds.left * zoom + horizontalInset < view.left + view.width ? {
      x: rect.left + Math.max(10, Math.min(view.width - 10, (raw ? bounds.right : bounds.left) * zoom + horizontalInset - view.left)),
      y: rect.top + visibleTop + (visibleBottom - visibleTop) * (enclosed && selectedPoints.length > 3 ? .55 : .5)
    } : null;
    onAnchor(previous => previous?.x === point?.x && previous?.y === point?.y ? previous : point);
  }, [layout, zoom, view, selectedIds, onAnchor, activeId, enclosed, isolated]);
  const visible = point => point.x * zoom + horizontalInset + 125 > view.left && point.x * zoom + horizontalInset - 125 < view.left + view.width && point.y * zoom + 100 > view.top && point.y * zoom - 100 < view.top + view.height;
  const renderNodes = nodes.filter(node => visible(layout.points[node.id]));
  const startPan = event => {
    if (event.target.closest("button") || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      x: event.clientX,
      y: event.clientY,
      left: viewport.current.scrollLeft,
      top: viewport.current.scrollTop
    };
  };
  const movePan = event => {
    if (!drag.current) return;
    viewport.current.scrollTo(drag.current.left + drag.current.x - event.clientX, drag.current.top + drag.current.y - event.clientY);
  };
  const endPan = () => {
    drag.current = null;
  };
  const closeControls = () => {
    controls.current.open = false;
    controls.current.querySelector("summary").focus();
  };
  return <section className={`mapping-canvas ${raw ? "primitive-canvas" : "architecture-canvas"}`} aria-label={title}>
      <header className="graph-heading">
        <strong>{title}</strong>
        {raw && <button className="scope-toggle" aria-pressed={isolated} onClick={onIsolate}
          title={isolated ? "Show all operators" : "Show selected group only"}>
          {searching ? "Show selection" : isolated ? "Selected only" : "All operators"}
        </button>}
        {onOverview && <button className="scope-toggle" aria-pressed={compact} onClick={onOverview}
          title={compact ? "Show full architecture" : "Show compact architecture"}>
          {compact ? "Compact" : "Full"}
        </button>}
        <details ref={controls} className="zoom-controls"
          onKeyDown={event => { if (event.key === "Escape") closeControls(); }}
          onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false; }}>
          <summary aria-label={`View options for ${title}`} title="View options">{Math.round(zoom * 100)}%<ChevronDown size={14} /></summary>
          <div className="zoom-options">
            <div>
              <button aria-label={`Zoom out ${title}`} onClick={() => setZoom(value => Math.max(.18, value - .1))}><Minus size={16} /></button>
              <button title="Actual size" onClick={() => setZoom(1)}>100%</button>
              <button aria-label={`Zoom in ${title}`} onClick={() => setZoom(value => Math.min(1.6, value + .1))}><Plus size={16} /></button>
            </div>
            <button onClick={() => { frame(activeId ? new Set([activeId]) : selectedIds); closeControls(); }}><Focus size={16} />Frame selection</button>
            <button onClick={() => { frame(new Set(nodes.map(node => node.id)), true); closeControls(); }}><Maximize size={16} />Fit graph</button>
            {expanded?.size > 0 && <button onClick={() => { onToggle(null); closeControls(); }}><ChevronsDownUp size={16} />Collapse all</button>}
          </div>
        </details>
      </header>
      <div className="mapping-viewport" ref={viewport} tabIndex={0} aria-label={`Pan and scroll ${title}`} onScroll={() => setView(current => ({
      ...current,
      left: viewport.current.scrollLeft,
      top: viewport.current.scrollTop
    }))} onPointerDown={startPan} onPointerMove={movePan} onPointerUp={endPan} onPointerCancel={endPan}>
        <div style={{
        position: "relative", overflow: "clip", minWidth: "100%", width: layout.width * zoom,
        height: layout.height * zoom
      }}>
          <div className="mapping-surface" style={{
          width: layout.width,
          height: layout.height,
          left: horizontalInset,
          transform: `scale(${zoom})`
        }}>
            {layout.frames.map(({ section, top, bottom }) => <div key={section.id} className="block-frame" style={{ top, height: bottom - top }}>
              <div className="block-heading">
                <button onClick={() => onSelect(section.id)} aria-label={`Block: ${section.label}`} aria-pressed={activeId === section.id}><Box size={22} />{section.label}</button>
                <button onClick={() => onToggle(section.id)} aria-label={`Collapse ${section.label}`} aria-expanded="true"><ChevronDown size={18} /></button>
              </div>
            </div>)}
            {raw && isolated && selectionBounds && selectedPoints.length > 1 && <div className="selection-enclosure" style={{
            left: selectionBounds.left,
            top: selectionBounds.top,
            width: selectionBounds.right - selectionBounds.left,
            height: selectionBounds.bottom - selectionBounds.top
          }} />}
            <svg className="mapping-edges" width={layout.width} height={layout.height} aria-hidden="true">
              <defs><marker id={raw ? "raw-link-arrow" : "architecture-link-arrow"} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" /></marker></defs>
              {edges.map(edge => {
              const a = layout.points[edge.from];
              const b = layout.points[edge.to];
              if (!a || !b || !visible(a) && !visible(b) && (Math.max(a.y, b.y) * zoom < view.top || Math.min(a.y, b.y) * zoom > view.top + view.height)) return null;
              const selected = selectedIds.has(edge.from) && selectedIds.has(edge.to);
              const related = activeId === edge.from || activeId === edge.to;
              const distant = !compact && nodes.length > 40 && Math.abs(a.y - b.y) > 160;
              const frame = layout.frames.find(item => item.firstId === edge.to);
              const target = frame ? { ...b, y: frame.top, height: 0 } : b;
              return <path key={edge.id} className={related && !compact ? "related" : distant && !selected ? "distant" : ""} d={graphEdgePath(a, target, a.height / 2, target.height / 2)} markerEnd={`url(#${raw ? "raw-link-arrow" : "architecture-link-arrow"})`}><title>{edge.tensor ?? edge.tensors?.join(", ")}</title></path>;
            })}
            </svg>
            {renderNodes.map(node => {
            const point = layout.points[node.id];
            return <div key={node.id} className={`graph-object kind-${node.kind ?? "compute"} ${selectedIds.has(node.id) ? "mapped" : ""} ${activeId === node.id ? "active" : ""}`} style={{
              left: point.x, top: point.y, width: point.width, height: point.height
            }}>
                <button className="graph-object-select" onClick={() => onSelect(node.id)} aria-label={`${raw ? "Operator" : "Block"}: ${node.label}`} aria-pressed={raw ? node.id === activeId : selectedIds.has(node.id)} title={node.name ?? node.label}>
                  {!raw && <NodeIcon label={node.label} kind={node.kind} size={20} />}
                  <span><strong>{node.inputDescription ? "Input" : node.label === "LayerNormalization" ? "Layer norm" : node.label}</strong>
                    {!raw && node.kind === "attention" && <small>{node.rawNodeCount} operators</small>}
                    {!raw && node.kind === "input" && node.inputDescription && <small>{node.inputDescription}</small>}
                  </span>
                </button>
                {!!node.children?.length && <button className="graph-expand" onClick={() => onToggle(node.id)} title={`Expand ${node.label}`} aria-label={`Expand ${node.label}`} aria-expanded={expanded.has(node.id)}><ChevronRight size={18} /></button>}
              </div>;
          })}
          </div>
        </div>
      </div>
      {!nodes.length && <div className="graph-no-results">No operators match this search.</div>}
    </section>;
}
