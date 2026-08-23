// Hybrid retrieval: BM25 over tokens + cosine similarity over MiniLM embeddings,
// fused with Reciprocal Rank Fusion. Lexical catches exact terms (names, codes),
// semantic catches paraphrase; RRF means neither can sink a clearly good hit.

const STOP = new Set('a an the is are was were be been of in on at to for with and or not this that it its as by from'.split(' '));

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((t) => t && !STOP.has(t));
}

class BM25 {
  constructor(chunks, k1 = 1.4, b = 0.75) {
    this.k1 = k1;
    this.b = b;
    this.docs = chunks.map((c) => tokenize(c.text));
    this.avgLen = this.docs.reduce((s, d) => s + d.length, 0) / this.docs.length;
    this.df = new Map();
    for (const doc of this.docs) {
      for (const term of new Set(doc)) this.df.set(term, (this.df.get(term) || 0) + 1);
    }
    this.N = this.docs.length;
  }

  score(query) {
    const qTerms = tokenize(query);
    const scores = new Array(this.N).fill(0);
    for (const term of qTerms) {
      const df = this.df.get(term);
      if (!df) continue;
      const idf = Math.log(1 + (this.N - df + 0.5) / (df + 0.5));
      for (let i = 0; i < this.N; i++) {
        const tf = this.docs[i].filter((t) => t === term).length;
        if (!tf) continue;
        scores[i] += (idf * tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + (this.b * this.docs[i].length) / this.avgLen));
      }
    }
    return scores;
  }
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function rankOf(scores) {
  return scores
    .map((s, i) => ({ s, i }))
    .sort((x, y) => y.s - x.s)
    .map((e, rank) => ({ i: e.i, rank }));
}

class HybridIndex {
  constructor(chunks, embedder) {
    this.chunks = chunks;
    this.embedder = embedder;
    this.bm25 = new BM25(chunks);
    this.embeddings = null;
  }

  async build() {
    this.embeddings = [];
    for (const c of this.chunks) this.embeddings.push(await this.embedder(c.text));
  }

  async search(query, topK = 4) {
    const lexScores = this.bm25.score(query);
    const qEmb = await this.embedder(query);
    const semScores = this.embeddings.map((e) => cosine(qEmb, e));
    const K = 60; // standard RRF constant
    const fused = new Array(this.chunks.length).fill(0);
    for (const { i, rank } of rankOf(lexScores)) fused[i] += 1 / (K + rank);
    for (const { i, rank } of rankOf(semScores)) fused[i] += 1 / (K + rank);
    return fused
      .map((s, i) => ({ score: s, sem: semScores[i], lex: lexScores[i], chunk: this.chunks[i] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK)
      .filter((r) => r.sem > 0.15 || r.lex > 0.5); // confidence floor: refuse rather than guess
  }
}

module.exports = { HybridIndex, tokenize, cosine };
