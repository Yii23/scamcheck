import { classify, redFlags } from "./model.js";

const $ = id => document.getElementById(id);
let model;

function check() {
  const text = $("message").value.trim();
  $("result").hidden = !text;
  if (!text) return;
  const { probability, known, reasons } = classify(model, text);
  const flags = redFlags(text);
  let verdict = probability >= 0.65 ? "Likely spam or scam" : probability >= 0.35 ? "Suspicious" : "No strong spam signals";
  if (probability < 0.35 && flags.length) verdict = "Be careful";
  if (!known) verdict = "Not enough to judge";
  $("verdict").textContent = verdict;
  $("meter").value = known ? probability : 0;
  $("score").textContent = known ? `Model spam score: ${Math.round(probability * 100)}%` : "The model knows none of these words.";
  $("reasons").textContent = reasons.length && probability >= 0.35
    ? "Words that raised the score: " + reasons.map(r => r.term.replace(/num(\d+)/g, "$1-digit number")).join(", ") : "";
  $("flags").replaceChildren(...flags.map(f => Object.assign(document.createElement("li"), { textContent: f })));
}

$("check").onclick = check;
for (const button of document.querySelectorAll("[data-example]")) {
  button.onclick = () => { $("message").value = button.dataset.example; if (model) check(); };
}

try {
  const response = await fetch("model.json");
  if (!response.ok) throw new Error();
  model = await response.json();
  const m = model.metrics;
  $("metrics").textContent = `On ${m.test_size} messages the model never saw: it caught ${m.tp} of ${m.tp + m.fn} spam messages and wrongly flagged ${m.fp} of ${m.tn + m.fp} normal ones.`;
  $("check").disabled = false;
} catch {
  $("metrics").textContent = "Could not load the model. Please reload the page.";
}
