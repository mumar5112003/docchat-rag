const express = require('express');
const path = require('path');
const { loadCorpus } = require('./lib/ingest');
const { HybridIndex } = require('./lib/retrieve');
const { answer } = require('./lib/answer');

const PORT = process.env.PORT || 3210;
const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

let index = null;
let ready = false;

async function boot() {
  const { pipeline } = await import('@xenova/transformers');
  const extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
  const embedder = async (text) => {
    const out = await extractor(text, { pooling: 'mean', normalize: true });
    return Array.from(out.data);
  };
  const chunks = loadCorpus(path.join(__dirname, 'docs'));
  index = new HybridIndex(chunks, embedder);
  await index.build();
  ready = true;
  console.log(`DocChat ready: ${chunks.length} chunks indexed from docs/`);
}

app.get('/api/status', (req, res) => res.json({ ready }));

app.post('/api/ask', async (req, res) => {
  if (!ready) return res.status(503).json({ error: 'index still building' });
  const question = String(req.body.question || '').slice(0, 500);
  if (!question.trim()) return res.status(400).json({ error: 'empty question' });
  const t0 = Date.now();
  const hits = await index.search(question, 4);
  const result = await answer(question, hits);
  res.json({
    answer: result.text,
    mode: result.mode,
    latencyMs: Date.now() - t0,
    sources: hits.map((h, i) => ({
      n: i + 1,
      doc: h.chunk.doc,
      text: h.chunk.text,
      semantic: +h.sem.toFixed(3),
      lexical: +h.lex.toFixed(2),
    })),
  });
});

app.listen(PORT, () => console.log(`DocChat on http://localhost:${PORT}`));
boot().catch((e) => { console.error('boot failed:', e); process.exit(1); });
