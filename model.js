// The same maths as train.py, so messages never leave the browser.
export function tokenize(text) {
  const found = text.toLowerCase().match(/[a-z]{2,}|[0-9]+|[£$€!]/g) || [];
  return found.map(t => (/^[0-9]/.test(t) ? "num" + Math.min(t.length, 12) : t));
}

export function classify(model, text) {
  const words = tokenize(text);
  const grams = words.concat(words.slice(1).map((w, i) => words[i] + " " + w));
  const counts = new Map();
  for (const g of grams) if (Object.hasOwn(model.terms, g)) counts.set(g, (counts.get(g) || 0) + 1);
  const parts = [...counts].map(([term, n]) => {
    const [idf, weight] = model.terms[term];
    return { term, value: (1 + Math.log(n)) * idf, weight };
  });
  const norm = Math.hypot(...parts.map(p => p.value)) || 1;
  let score = model.intercept;
  for (const p of parts) score += (p.contribution = (p.value / norm) * p.weight);
  return {
    probability: 1 / (1 + Math.exp(-score)),
    known: parts.length,
    reasons: parts.filter(p => p.contribution > 0).sort((a, b) => b.contribution - a.contribution).slice(0, 5),
  };
}

// Simple rules that warn about tactics the old training data may not cover.
export function redFlags(text) {
  const rules = [
    [/https?:\/\/|www\.|\b[a-z0-9-]+\.(com|net|org|info|xyz|top|link|ly)\b/i, "Contains a link. Don't tap it; open the official website or app yourself."],
    [/\b(pin|otp|password|passcode|verification code)\b/i, "Mentions a PIN, password or code. Never share these."],
    [/\b(send|sent|refund|reverse|return)\b.{0,50}\b(money|cash|funds|mistake|wrong number)\b|\bby mistake\b/i, "Talks about sending money back. Check your real balance before doing anything."],
    [/\b(urgent|immediately|within \d+|suspended|blocked|expires?)\b/i, "Pressures you to act fast."],
    [/\b(won|winner|prize|claim|lottery|reward)\b/i, "Promises a prize or reward."],
  ];
  return rules.filter(([pattern]) => pattern.test(text)).map(([, advice]) => advice);
}
