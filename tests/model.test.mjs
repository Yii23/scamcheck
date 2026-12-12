import test from "node:test";
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { classify, redFlags } from "../model.js";

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const model = read("../model.json");

test("browser scores match scikit-learn", () => {
  for (const [text, expected] of read("./parity.json")) {
    assert.ok(Math.abs(classify(model, text).probability - expected) < 0.001, text);
  }
});

test("red flags", () => {
  assert.ok(redFlags("I sent money by mistake, please return it").length);
  assert.ok(redFlags("Share your PIN immediately").length >= 2);
  assert.deepStrictEqual(redFlags("See you at lunch"), []);
});
