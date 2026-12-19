// Tensor names define dataflow. Node names are display metadata, never identity.
export function createGraphIndex(nodes, tensors = [], initializers = []) {
  const byId = new Map(nodes.map(node => [node.id, node]));
  const producer = new Map();
  const consumers = new Map();
  const tensorInfo = new Map(tensors.map(([name, type, shape, role]) => [name, {
    name,
    type,
    shape,
    role
  }]));
  const parameters = new Map(initializers.map(tensor => [tensor.name, tensor]));
  for (const node of nodes) {
    for (const name of node.outputs ?? []) {
      if (name) producer.set(name, node.id);
    }
    for (const name of node.inputs ?? []) {
      if (!name) continue;
      if (!consumers.has(name)) consumers.set(name, []);
      consumers.get(name).push(node.id);
    }
  }
  const edges = nodes.flatMap(target => (target.inputs ?? []).flatMap((tensor, inputIndex) => {
    const from = producer.get(tensor);
    return from && from !== target.id ? [{
      id: `${from}:${target.id}:${inputIndex}`,
      from,
      to: target.id,
      tensor
    }] : [];
  }));
  const constantValues = new Set(parameters.keys());
  for (const node of nodes) if ((!node.domain || node.domain === "ai.onnx") && node.opType === "Constant") {
    node.outputs.filter(Boolean).forEach(name => constantValues.add(name));
  }
  const constantTransforms = new Set(["Reshape", "Transpose", "Flatten", "Cast", "Squeeze", "Unsqueeze", "Concat", "Slice", "Gather", "Shape", "Add", "Sub", "Mul", "Div"]);
  const queue = [...constantValues];
  for (let offset = 0; offset < queue.length; offset += 1) {
    for (const id of consumers.get(queue[offset]) ?? []) {
      const node = byId.get(id);
      if (node.domain && node.domain !== "ai.onnx") continue;
      if (!constantTransforms.has(node.opType) || !node.inputs.filter(Boolean).every(name => constantValues.has(name))) continue;
      for (const name of node.outputs.filter(Boolean)) if (!constantValues.has(name)) {
        constantValues.add(name);
        queue.push(name);
      }
    }
  }
  return {
    nodes,
    byId,
    producer,
    consumers,
    edges,
    tensorInfo,
    parameters,
    constantValues
  };
}
export function groupBoundary(ids, index) {
  const members = new Set(ids);
  const inputs = new Set();
  const outputs = new Set();
  const parameters = new Set();
  for (const id of ids) {
    const node = index.byId.get(id);
    for (const name of node?.inputs ?? []) {
      if (!name || members.has(index.producer.get(name))) continue;
      if (index.constantValues.has(name)) parameters.add(name);else inputs.add(name);
    }
    for (const name of node?.outputs ?? []) {
      if (name && (index.consumers.get(name) ?? []).some(consumer => !members.has(consumer))) outputs.add(name);
    }
  }
  return {
    inputs: [...inputs],
    outputs: [...outputs],
    parameters: [...parameters]
  };
}
export function flattenGroups(groups) {
  return groups.flatMap(group => [group, ...flattenGroups(group.children ?? [])]);
}
export function visibleGroups(groups, expanded) {
  return groups.flatMap(group => group.children?.length && expanded.has(group.id) ? visibleGroups(group.children, expanded) : [group]);
}
export function ownersByNode(groups) {
  const owners = new Map();
  for (const group of groups) for (const id of group.rawNodeIds) {
    if (!owners.has(id)) owners.set(id, []);
    owners.get(id).push(group.id);
  }
  return owners;
}

// Derive the quotient graph from real tensors crossing the visible groups.
export function deriveGroupEdges(groups, index) {
  const owners = ownersByNode(groups);
  const edges = new Map();
  for (const edge of index.edges) {
    for (const from of owners.get(edge.from) ?? []) for (const to of owners.get(edge.to) ?? []) {
      if (from === to) continue;
      const key = `${from}:${to}`;
      if (!edges.has(key)) edges.set(key, {
        id: key,
        from,
        to,
        tensors: []
      });
      const tensors = edges.get(key).tensors;
      if (!tensors.includes(edge.tensor)) tensors.push(edge.tensor);
    }
  }
  return [...edges.values()];
}

// Layered DAG layout with a bounded number of columns; long graphs scroll vertically.
export function layoutGraph(nodes, edges, { raw = false, compact = false, sections = [], viewportWidth = 640, viewportHeight = 900 } = {}) {
  const ids = new Set(nodes.map(node => node.id));
  const next = new Map(nodes.map(node => [node.id, []]));
  const incoming = new Map(nodes.map(node => [node.id, 0]));
  const rank = new Map(nodes.map(node => [node.id, 0]));
  const pairs = new Set();
  for (const edge of edges) {
    const key = `${edge.from}:${edge.to}`;
    if (!ids.has(edge.from) || !ids.has(edge.to) || pairs.has(key)) continue;
    pairs.add(key);
    next.get(edge.from).push(edge.to);
    incoming.set(edge.to, incoming.get(edge.to) + 1);
  }
  const queue = nodes.filter(node => incoming.get(node.id) === 0).map(node => node.id);
  // Group boundaries can introduce cycles even in an acyclic ONNX graph.
  // Break ties in export order for layout only, retaining the return edges.
  const scheduled = new Set(queue);
  let fallback = 0;
  for (let i = 0; i < ids.size; i++) {
    if (i === queue.length) {
      while (scheduled.has(nodes[fallback].id)) fallback++;
      scheduled.add(nodes[fallback].id);
      queue.push(nodes[fallback].id);
    }
    const id = queue[i];
    for (const to of next.get(id)) {
      if (scheduled.has(to)) continue;
      rank.set(to, Math.max(rank.get(to), rank.get(id) + 1));
      incoming.set(to, incoming.get(to) - 1);
      if (incoming.get(to) === 0) {
        queue.push(to);
        scheduled.add(to);
      }
    }
  }
  // Sink auxiliary branches toward their first consumer. Reverse topological
  // order keeps every dependency above its uses, including shared constants.
  const byId = new Map(nodes.map(node => [node.id, node]));
  for (let i = queue.length - 1; i >= 0; i--) {
    const id = queue[i];
    const node = byId.get(id);
    const targets = next.get(id);
    if (!targets.length || !(node.kind === "support" || ["Constant", "Shape"].includes(node.opType))) continue;
    const latest = targets.reduce((min, to) => Math.min(min, rank.get(to)), Infinity) - 1;
    if (latest > rank.get(id)) rank.set(id, latest);
  }
  const rows = new Map();
  for (const node of nodes) {
    const row = rank.get(node.id);
    if (!rows.has(row)) rows.set(row, []);
    rows.get(row).push(node);
  }
  const narrow = raw && viewportWidth < 490;
  const short = raw && viewportHeight < 740;
  const gap = raw ? (narrow ? 138 : 176) : 250;
  const maxColumns = Math.max(3, Math.min(5, Math.floor(viewportWidth / gap)));
  const columns = [...rows.values()].reduce((max, row) => Math.max(max, Math.min(maxColumns, row.length)), 1);
  const width = Math.max(380, columns * gap + (narrow ? 24 : 56));
  let y = 44;
  const points = {};
  const frames = [];
  const starts = new Map();
  const ends = new Set();
  for (const section of sections) {
    const list = section.children.filter(child => child.landmark);
    if (!list.length) continue;
    starts.set(list[0].id, section);
    ends.add(list.at(-1).id);
  }
  const parents = new Map(nodes.map(node => [node.id, []]));
  for (const [from, targets] of next) for (const id of targets) parents.get(id).push(from);
  const center = node => {
    const xs = parents.get(node.id).map(id => points[id]?.x).filter(x => x !== undefined);
    return xs.length ? xs.reduce((sum, x) => sum + x, 0) / xs.length : width / 2;
  };
  for (const [, row] of [...rows].sort(([a], [b]) => a - b)) {
    row.sort((a, b) => center(a) - center(b));
    for (let offset = 0; offset < row.length; offset += maxColumns) {
      const chunk = row.slice(offset, offset + maxColumns);
      const section = starts.get(chunk[0].id);
      if (section) {
        frames.push({ section, firstId: chunk[0].id, top: y - 25 });
        y += 61;
      }
      chunk.forEach((node, column) => {
        const height = raw ? (short ? 32 : 36) : node.kind === "attention" || node.kind === "input" ? 62 : 46;
        points[node.id] = {
          x: width / 2 + (column - (chunk.length - 1) / 2) * gap,
          y, height, raw, rowSize: chunk.length, width: raw ? gap - 18 : compact && (node.kind === "block" || node.kind === "embedding") ? 252 : 208
        };
      });
      if (ends.has(chunk[0].id) && frames.length) {
        frames.at(-1).bottom = y + 44;
        y += 23;
      }
      y += raw ? (short ? 46 : 58) : compact && chunk[0].kind === "block" ? 58 : 78;
    }
  }
  return { points, width, height: y + (raw ? 0 : 55), frames };
}

export function graphEdgePath(source, target, sourceHalfHeight = 40, targetHalfHeight = 40) {
  // Route skip connections beside the column, so they remain visible around nodes.
  const delta = target.y - source.y;
  if (source.width && (delta <= 0 || delta > (source.raw ? 80 : 150))) {
    const direction = source.x >= target.x ? 1 : -1;
    const start = source.x + direction * source.width / 2;
    const route = start + direction * (source.raw ? 9 : 22);
    const end = target.x + direction * target.width / 2;
    // In a dense row, enter above the target to avoid running a horizontal
    // line through the labels of its neighbours.
    if (delta <= 0 || (target.rowSize > 1 && Math.abs(source.x - target.x) > source.width)) {
      const port = target.y - targetHalfHeight;
      return `M ${start} ${source.y} H ${route} V ${port - 8} H ${target.x} V ${port}`;
    }
    return `M ${start} ${source.y} H ${route - direction * 7} q ${direction * 7} 0 ${direction * 7} 7 V ${target.y - 7} q 0 7 ${-direction * 7} 7 H ${end}`;
  }
  if (!source.width && Math.abs(target.x - source.x) < 60 && delta > 175) {
    const route = source.x + 122 + Math.min(48, (target.y - source.y) / 116 * 6);
    return `M ${source.x + 90} ${source.y} H ${route - 8} Q ${route} ${source.y} ${route} ${source.y + 8} V ${target.y - 8} Q ${route} ${target.y} ${route - 8} ${target.y} H ${target.x + 90}`;
  }
  const start = source.y + sourceHalfHeight;
  const end = target.y - targetHalfHeight;
  const mid = (start + end) / 2;
  return `M ${source.x} ${start} C ${source.x} ${mid}, ${target.x} ${mid}, ${target.x} ${end}`;
}
