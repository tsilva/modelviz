// Some crawlers treat a quoted root-relative string in HTML as a link,
// even inside JSON. Escape the initial slash without changing node names.
export function graphSnapshot(json) {
  return json.replaceAll("<", "\\u003c").replaceAll('"/', '"\\u002f');
}
