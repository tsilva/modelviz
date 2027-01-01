import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { DEFAULT_MODEL } from "../src/lib/defaultModel.js";
import { graphSnapshot } from "./graph-snapshot.mjs";

test("the embedded graph preserves every identifier without advertising false links", async () => {
  const json = await readFile(new URL("../public" + DEFAULT_MODEL.graphUrl, import.meta.url), "utf8");
  const snapshot = graphSnapshot(json);
  assert.deepEqual(JSON.parse(snapshot), JSON.parse(json));
  assert.doesNotMatch(snapshot, /"\//u);
  const tricky = ['</script>', '"/foo', '\\/', '/item/code'];
  const encoded = graphSnapshot(JSON.stringify(tricky));
  assert.ok(!encoded.includes("<"));
  assert.deepEqual(JSON.parse(encoded), tricky);
});

test("crawler exclusions cover only the graph namespaces and preserve public pages", async () => {
  const robots = await readFile(new URL("../public/robots.txt", import.meta.url), "utf8");
  const rules = robots.split("\n").filter(line => line.startsWith("Disallow:"));
  assert.deepEqual(rules, ["Disallow: /transformer/", "Disallow: /lm_head/"]);
  assert.match(robots, /^User-agent: \*\nAllow: \/$/mu);
  assert.match(robots, /^Sitemap: https:\/\/modelviz\.tsilva\.eu\/sitemap\.xml$/mu);
});
