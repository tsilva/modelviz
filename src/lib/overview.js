import { groupBoundary } from "./graph.js";

// The bundled export has a known namespace. Keep its exact groups in the
// navigator, with a shorter list of landmarks for the initial architecture view.
export function exampleHierarchy(roots, index) {
  function section(label, kind, children, scope) {
    if (!children.length) return null;
    const rawNodeIds = children.flatMap(child => child.rawNodeIds);
    return {
      id: "section:" + children[0].id, label, kind, children, rawNodeIds,
      rawNodeCount: rawNodeIds.length, ...groupBoundary(rawNodeIds, index),
      recognition: "scope", evidence: [scope], landmark: true
    };
  }
  const embeddings = roots.filter(group => group.kind === "embedding" && group.recognition === "pattern");
  const result = [];
  for (const group of roots) {
    if (embeddings.includes(group)) {
      if (group === embeddings[0]) result.push(section("Embeddings", "embedding", embeddings, "Token and position embedding lookups"));
    } else if (group.kind === "block") {
      const prefix = group.metadata.scope;
      const name = child => index.byId.get(child.rawNodeIds[0]).name;
      const children = [];
      const sections = new Map();
      for (const child of group.children) {
        const path = name(child);
        const part = ["ln_1", "mlp"].find(key => path.startsWith(prefix + "/" + key + "/"));
        if (part) {
          const scope = prefix + "/" + part + "/";
          if (!sections.has(scope)) {
            const members = group.children.filter(item => name(item).startsWith(scope));
            sections.set(scope, part === "mlp"
              ? section("MLP", "mlp", members, scope)
              : section("Layer norm", "normalization", members, scope));
            children.push(sections.get(scope));
          }
        } else if (path === prefix + "/Add") {
          children.push({ ...child, landmark: true, label: "Add" });
        } else {
          children.push({ ...child, landmark: child.kind === "attention" });
        }
      }
      result.push({ ...group, landmark: true, children });
    } else {
      const input = group.label === "input_ids" && group.kind === "input";
      const metadata = index.byId.get(group.rawNodeIds[0]).metadata;
      result.push({
        ...group, landmark: input || group.label === "logits",
        inputDescription: input ? `${metadata.dataType} [${metadata.shape.replace("batch_size x sequence_length", "batch, seq")}]` : undefined
      });
    }
  }
  return result;
}

// Summarize actual tensor paths through omitted helper nodes. Only show the
// main sequence and residuals within each block. Full view keeps every edge.
export function overviewGraph(groups, edges) {
  const nodes = groups.filter(group => group.landmark);
  const links = new Map(groups.map(group => [group.id, []]));
  for (const edge of edges) links.get(edge.from).push(edge.to);
  const visible = new Set(nodes.map(group => group.id));
  const paths = [];
  for (let i = 0; i < nodes.length - 1; i++) {
    const from = nodes[i].id;
    const to = nodes[i + 1].id;
    const visited = new Set([from]);
    for (const id of visited) {
      if (id !== from && visible.has(id)) continue;
      for (const next of links.get(id)) visited.add(next);
    }
    if (visited.has(to)) paths.push({ id: from + ":" + to, from, to });
    const skip = nodes.slice(i + 2).find(group => group.label === "Add" && visited.has(group.id));
    if (skip) {
      paths.push({ id: from + ":" + skip.id, from, to: skip.id });
    }
  }
  return { nodes, edges: paths };
}
