// Grounded answer composition. Two modes:
//  - Extractive (default, no API key needed): selects the sentences from retrieved
//    chunks that best cover the question and stitches them with [n] citations.
//  - Generative (if ANTHROPIC_API_KEY or OPENAI_API_KEY set): asks an LLM to answer
//    ONLY from the provided passages, with inline [n] citations enforced by prompt.
const { tokenize } = require('./retrieve');

function extractiveAnswer(question, hits) {
  const qTokens = new Set(tokenize(question));
  const candidates = [];
  for (const [idx, hit] of hits.entries()) {
    const sents = hit.chunk.text.split(/(?<=[.!?])\s+/);
    let best = null;
    for (const s of sents) {
      const overlap = tokenize(s).filter((t) => qTokens.has(t)).length;
      if (!best || overlap > best.overlap) best = { s, overlap };
    }
    if (best && best.overlap > 0) candidates.push({ text: best.s.trim(), cite: idx + 1, overlap: best.overlap });
  }
  if (!candidates.length) return null;
  // dedupe identical sentences pulled from overlapping windows; keep the earliest citation
  const seen = new Set();
  const deduped = candidates.filter((c) => { if (seen.has(c.text)) return false; seen.add(c.text); return true; });
  // drop weak tails: keep only picks reasonably close to the strongest match, max 3
  const top = Math.max(...deduped.map((c) => c.overlap));
  const picked = deduped.filter((c) => c.overlap >= Math.max(2, Math.ceil(top / 2))).slice(0, 3);
  if (!picked.length) return null;
  return picked.map((p) => `${p.text} [${p.cite}]`).join(' ');
}

async function generativeAnswer(question, hits) {
  const passages = hits.map((h, i) => `[${i + 1}] (${h.chunk.doc}) ${h.chunk.text}`).join('\n\n');
  const prompt = `Answer the question using ONLY the passages below. Cite every claim with its passage number like [1]. If the passages do not contain the answer, say exactly: "The documents do not cover this." Be concise.\n\nPassages:\n${passages}\n\nQuestion: ${question}`;

  if (process.env.ANTHROPIC_API_KEY) {
    const res = await fetch('https://api.anthropic.com/v1/messages', {
      method: 'POST',
      headers: { 'x-api-key': process.env.ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'claude-haiku-4-5-20251001', max_tokens: 400, messages: [{ role: 'user', content: prompt }] }),
    });
    const data = await res.json();
    return data.content?.[0]?.text || null;
  }
  if (process.env.OPENAI_API_KEY) {
    const res = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: { Authorization: `Bearer ${process.env.OPENAI_API_KEY}`, 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'gpt-4o-mini', max_tokens: 400, messages: [{ role: 'user', content: prompt }] }),
    });
    const data = await res.json();
    return data.choices?.[0]?.message?.content || null;
  }
  return null;
}

async function answer(question, hits) {
  if (!hits.length) {
    return { text: 'The documents do not cover this. Try rephrasing, or ask about refunds, onboarding, security, or support hours.', mode: 'refusal' };
  }
  const gen = await generativeAnswer(question, hits).catch(() => null);
  if (gen) return { text: gen, mode: 'llm' };
  const ext = extractiveAnswer(question, hits);
  if (ext) return { text: ext, mode: 'extractive' };
  return { text: 'The documents do not cover this clearly enough to answer with confidence.', mode: 'refusal' };
}

module.exports = { answer };
