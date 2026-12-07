// PureLands in the browser: chat format, KV-cache generation and sampling on top of onnxruntime-web.
// Mirrors chat_format.py exactly (same token layout, same sampling rules), so replies match the Python version.
export const EOT = 50256;
export const BLOCK = 1024;
const LAYERS = 16, HEADS = 14, HEAD_DIM = 64;

export class PureLands {
  /** ort: the onnxruntime-web module; session: an InferenceSession; enc: a js-tiktoken encoder */
  constructor(ort, session, enc, { kvType = "float32", kvOnGpu = false } = {}) {
    Object.assign(this, { ort, session, enc, kvType, kvOnGpu });
  }

  tok(text) { return this.enc.encode(text, [], []); }   // special tokens in user text stay plain text

  encodeConversation(messages) {
    const ids = [EOT];
    for (const m of messages) {
      const t = m.content.trim();
      if (m.role === "system") ids.push(...this.tok(`System: ${t}\n\n`));
      else if (m.role === "user") ids.push(...this.tok(`User: ${t}\n\nAssistant:`));
      else if (m.role === "assistant") ids.push(...this.tok(` ${t}`), EOT);
    }
    return ids;
  }

  /** Prompt for the next reply, dropping the oldest turns until there is room for maxNew tokens. */
  promptIds(history, userMsg, maxNew) {
    let h = history.slice();
    for (;;) {
      const ids = this.encodeConversation([...h, { role: "user", content: userMsg }]);
      if (ids.length + maxNew <= BLOCK || h.length === 0) return ids.slice(-(BLOCK - maxNew));
      h = h.slice(2);
    }
  }

  emptyKV() {
    const data = this.kvType === "float16" ? new Uint16Array(0) : new Float32Array(0);
    return new this.ort.Tensor(this.kvType, data, [LAYERS, 1, HEADS, 0, HEAD_DIM]);
  }

  /** Yields token ids until <|endoftext|>. */
  async *tokens(ids, { maxNewTokens = 300, temperature = 0.7, topK = 50, topP = 0.9, repPenalty = 1.1,
                       shouldStop = () => false, random = Math.random } = {}) {
    const ort = this.ort;
    let pk = this.emptyKV(), pv = this.emptyKV();
    let feed = ids;
    const out = [];
    const steps = Math.min(maxNewTokens, BLOCK - ids.length);
    try {
      for (let s = 0; s < steps; s++) {
        if (shouldStop()) return;
        const input = new ort.Tensor("int64", BigInt64Array.from(feed.map(BigInt)), [1, feed.length]);
        const r = await this.session.run({ input_ids: input, past_key: pk, past_value: pv });
        if (s > 0) { pk.dispose?.(); pv.dispose?.(); }
        pk = r.present_key; pv = r.present_value;
        const logits = r.logits.data instanceof Float32Array ? r.logits.data : Float32Array.from(r.logits.data);
        const next = sample(logits, out, { temperature, topK, topP, repPenalty, random });
        r.logits.dispose?.();
        if (next === EOT) return;
        out.push(next);
        yield next;
        feed = [next];
        await new Promise((r) => setTimeout(r, 0));   // let the page repaint between tokens
      }
    } finally {
      pk.dispose?.(); pv.dispose?.();
    }
  }

  /** Yields the reply as text pieces (never splits a multi-byte character). */
  async *text(ids, opts) {
    const toks = [];
    let sent = "";
    for await (const t of this.tokens(ids, opts)) {
      toks.push(t);
      const text = this.enc.decode(toks).trimStart();
      if (!text || text.endsWith("�")) continue;
      const piece = text.slice(sent.length);
      sent = text;
      if (piece) yield piece;
    }
  }
}

/** Same rules as chat_format.stream_tokens: repetition penalty, temperature, top-k, top-p. */
export function sample(logits, prev, { temperature, topK, topP, repPenalty, random }) {
  const l = Float32Array.from(logits);
  if (repPenalty !== 1 && prev.length) {
    for (const t of new Set(prev)) l[t] = l[t] > 0 ? l[t] / repPenalty : l[t] * repPenalty;
  }
  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < l.length; i++) if (l[i] > l[best]) best = i;
    return best;
  }
  // top-k candidates (indices sorted by logit, descending)
  const k = Math.min(topK || l.length, l.length);
  const idx = topKIndices(l, k);
  const probs = new Float64Array(idx.length);
  const m = l[idx[0]] / temperature;
  let sum = 0;
  for (let i = 0; i < idx.length; i++) { probs[i] = Math.exp(l[idx[i]] / temperature - m); sum += probs[i]; }
  // top-p: keep the smallest prefix whose mass reaches p (always keep the first)
  let keep = idx.length;
  if (topP && topP < 1) {
    let c = 0;
    for (let i = 0; i < idx.length; i++) {
      if (c > topP * sum) { keep = i; break; }
      c += probs[i];
    }
  }
  let total = 0;
  for (let i = 0; i < keep; i++) total += probs[i];
  let r = random() * total;
  for (let i = 0; i < keep; i++) { r -= probs[i]; if (r <= 0) return idx[i]; }
  return idx[keep - 1];
}

function topKIndices(l, k) {
  // simple and fast enough for k = 50: keep a small sorted buffer
  const bi = new Int32Array(k).fill(-1), bv = new Float32Array(k).fill(-Infinity);
  for (let i = 0; i < l.length; i++) {
    const v = l[i];
    if (v <= bv[k - 1]) continue;
    let j = k - 1;
    while (j > 0 && bv[j - 1] < v) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; j--; }
    bv[j] = v; bi[j] = i;
  }
  return Array.from(bi).filter((i) => i >= 0);
}
