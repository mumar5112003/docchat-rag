const fs = require('fs');
const path = require('path');

// Sentence-window chunking: split into sentences, group into windows with overlap,
// so retrieval hits carry enough surrounding context to be quotable.
function sentences(text) {
  return text
    .replace(/\r\n/g, '\n')
    .split(/(?<=[.!?])\s+(?=[A-Z0-9])|\n{2,}/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function chunkDocument(name, text, windowSize = 4, overlap = 1) {
  const sents = sentences(text);
  const chunks = [];
  for (let i = 0; i < sents.length; i += windowSize - overlap) {
    const window = sents.slice(i, i + windowSize);
    if (!window.length) break;
    chunks.push({
      id: `${name}#${chunks.length}`,
      doc: name,
      text: window.join(' '),
    });
    if (i + windowSize >= sents.length) break;
  }
  return chunks;
}

function loadCorpus(dir) {
  const chunks = [];
  for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.md') || f.endsWith('.txt'))) {
    const text = fs.readFileSync(path.join(dir, file), 'utf8');
    const title = file.replace(/\.(md|txt)$/, '').replace(/[-_]/g, ' ');
    chunks.push(...chunkDocument(title, text));
  }
  return chunks;
}

module.exports = { loadCorpus, chunkDocument };
