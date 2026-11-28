// png-squeeze v3a — "Zopfli-lite DP": squeeze screenshots into the smallest PNG.
// Single-file Node entry (stdlib only, deterministic, no clock, no random).
// Decode -> pick the smallest colour form (palette / grey / RGB / RGBA / tRNS
// key) -> per-row filters chosen by a fast entropy screen -> a custom
// DEFLATE encoder (hash-chain lazy LZ77 + one forward-DP optimal parse with
// exact bit costs + iterated dynamic Huffman, 64 KiB blocks), falling back
// to the best zlib stream per image. Two runs write identical bytes.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { constants as zc, deflateSync, inflateSync } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const IDS = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008'];
const BLOCK = 65536;          // DEFLATE block size for per-block Huffman tables
const LAZY_CHAIN = 512;       // lazy-match chain cap
const DP_CHAIN = 32;          // DP fresh-walk chain cap
const WALK_BELOW = 12;        // walk fresh chains only while inherited best < this

// ---------------------------------------------------------------- PNG bits
const SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CH = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TAB = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

function crc32(b, s = 0, e = b.length) {
  let c = -1;
  for (let i = s; i < e; i++) c = CRC_TAB[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(b) {
  let a = 1, c = 0;
  for (let i = 0; i < b.length;) {
    const end = Math.min(b.length, i + 5552);
    for (; i < end; i++) { a += b[i]; c += a; }
    a %= 65521; c %= 65521;
  }
  return ((c << 16) | a) >>> 0;
}

const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks) {
  let size = SIG.length;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size), v = new DataView(out.buffer);
  out.set(SIG, 0);
  let at = SIG.length;
  for (const [type, d] of chunks) {
    v.setUint32(at, d.length);
    out.set(ascii(type), at + 4);
    out.set(d, at + 8);
    v.setUint32(at + 8 + d.length, crc32(out, at + 4, at + 8 + d.length));
    at += 12 + d.length;
  }
  return out;
}

function ihdrOf(w, h, ct) {
  const d = new Uint8Array(13), v = new DataView(d.buffer);
  v.setUint32(0, w); v.setUint32(4, h);
  d[8] = 8; d[9] = ct;
  return d;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p, pb = p > b ? p - b : b - p, pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// Fill out[t] (t = 0..4) with the five filtered versions of one row, in a
// single pass over the row. out is an array of 5 Uint8Arrays of stride+1
// (byte 0 holds the filter type).
function filterRow5(cur, prev, bpp, out) {
  const n = cur.length;
  for (let t = 0; t < 5; t++) out[t][0] = t;
  for (let i = 0; i < n; i++) {
    const x = cur[i];
    const a = i >= bpp ? cur[i - bpp] : 0;
    const up = prev === null ? 0 : prev[i];
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[0][i + 1] = x;
    out[1][i + 1] = x - a;
    out[2][i + 1] = x - up;
    out[3][i + 1] = x - ((a + up) >> 1);
    out[4][i + 1] = x - paeth(a, up, c);
  }
}

// Filter one row by a single filter type (fast path for fixed choices).
function filterRowOne(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row, s = 1, e = row.length) {
  let t = 0;
  for (let i = s; i < e; i++) { const v = row[i]; t += v < 128 ? v : 256 - v; }
  return t;
}

// Shannon entropy (bits) of a filtered row, via a 256-bin histogram.
// bits = n*log2(n) - sum_c count*log2(count); LG holds i*log2(i).
const LG = (() => {
  const t = new Float64Array(8192);
  for (let i = 1; i < 8192; i++) t[i] = i * Math.log2(i);
  return t;
})();

function entropyBits(row, s = 1, e = row.length, hist = new Int32Array(256)) {
  hist.fill(0);
  const n = e - s;
  for (let i = s; i < e; i++) hist[row[i]]++;
  let sum = 0;
  for (let i = 0; i < 256; i++) if (hist[i]) sum += LG[hist[i]];
  return n * Math.log2(n) - sum;
}

// Decode a PNG (IHDR/PLTE/tRNS/IDAT/IEND, depth 8, non-interlaced) to RGBA.
function decodePng(bytes) {
  const fail = (why) => ({ ok: false, why });
  if (bytes.length < 8 || SIG.some((b, i) => bytes[i] !== b)) return fail('no signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, header = null, palette = null, trns = null, ended = false, idatDone = false;
  const idat = [];
  while (at < bytes.length) {
    if (ended) return fail('bytes after IEND');
    if (at + 12 > bytes.length) return fail('chunk cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('chunk overruns file');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('bad chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(type + ' CRC');
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'].includes(type)) return fail('chunk ' + type);
    if (header === null && type !== 'IHDR') return fail('first chunk not IHDR');
    if (type !== 'IDAT' && idat.length > 0) idatDone = true;
    if (type === 'IHDR') {
      if (header !== null || len !== 13) return fail('bad IHDR');
      header = { width: view.getUint32(at - len - 4), height: view.getUint32(at - len), depth: data[8], colourType: data[9], compression: data[10], filter: data[11], interlace: data[12] };
      if (header.width === 0 || header.height === 0) return fail('zero size');
      if (header.depth !== 8 || !Object.hasOwn(CH, header.colourType)) return fail('bad IHDR fields');
      if (header.compression !== 0 || header.filter !== 0 || header.interlace !== 0) return fail('bad IHDR flags');
    } else if (type === 'PLTE') {
      if (palette !== null || header.colourType !== 3 || idat.length > 0) return fail('bad PLTE');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('bad PLTE length');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null || idat.length > 0) return fail('bad tRNS');
      const ct = header.colourType;
      if (ct === 3) { if (palette === null || len > palette.length / 3) return fail('bad tRNS palette'); }
      else if (ct === 0 || ct === 2) { if (len !== (ct === 0 ? 2 : 6)) return fail('bad tRNS length'); }
      else return fail('tRNS with colour type ' + ct);
      trns = data;
    } else if (type === 'IDAT') {
      if (idatDone) return fail('IDAT not in a row');
      if (header.colourType === 3 && palette === null) return fail('IDAT before PLTE');
      idat.push(data);
    } else {
      if (len !== 0) return fail('IEND not empty');
      ended = true;
    }
  }
  if (!ended || idat.length === 0) return fail('no IEND/IDAT');
  const { width, height, colourType } = header;
  const bpp = CH[colourType], stride = width * bpp, expected = height * (stride + 1);
  let raw;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (e) { return fail('IDAT inflate: ' + String(e && e.message).split('\n')[0]); }
  if (raw.length !== expected) return fail('IDAT inflates to wrong length');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail('row filter ' + ft);
    const src = y * (stride + 1) + 1, o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height, rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3, lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail('palette index out of range');
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, colourType, rgba };
}

// ------------------------------------------------------------------ forms
function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

// Opaque? grey? colours when at most 256 distinct (else null)?
function analyse(rgba) {
  const n = rgba.length >>> 2, u32 = wordsOf(rgba);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i], k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}

// The one fully-transparent value the image may key by tRNS (every
// non-opaque pixel is exactly that value at alpha 0, and no opaque pixel
// shares the value). Null when there is none.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

const lumOf = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];

// Palette order: transparent entries first (by alpha), then by `order`:
// 'count' (most frequent first), 'luminance', or 'nearest' — a greedy
// nearest-neighbour walk through RGB space from the most frequent colour,
// which keeps consecutive palette indices close and shrinks Sub-filter
// deltas on flat images.
function paletteOrder(colours, order) {
  const trans = colours.filter((c) => c.rgba[3] !== 255).sort((x, y) => x.rgba[3] - y.rgba[3] || x.word - y.word);
  const op = colours.filter((c) => c.rgba[3] === 255);
  if (order === 'count') op.sort((x, y) => y.count - x.count || x.word - y.word);
  else if (order === 'luminance') op.sort((x, y) => lumOf(x) - lumOf(y) || x.word - y.word);
  else {
    op.sort((x, y) => y.count - x.count || x.word - y.word);
    const used = new Uint8Array(op.length), walk = [];
    let cur = 0;
    used[0] = 1; walk.push(op[0]);
    for (let k = 1; k < op.length; k++) {
      const c = op[cur].rgba;
      let best = -1, bestD = Infinity;
      for (let j = 0; j < op.length; j++) {
        if (used[j]) continue;
        const o = op[j].rgba;
        const dr = c[0] - o[0], dg = c[1] - o[1], db = c[2] - o[2];
        const dd = dr * dr + dg * dg + db * db - op[j].count * 0.001;
        if (dd < bestD) { bestD = dd; best = j; }
      }
      used[best] = 1; walk.push(op[best]); cur = best;
    }
    return [...trans, ...walk];
  }
  return [...trans, ...op];
}

function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2, u32 = wordsOf(rgba), indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

const F_PAL_COUNT = [0];
const F_PAL_TRIAL = [0, 'minsum', 'brute'];
const F_CHAN = [0, 1, 2, 3, 4, 'minsum', 'brute'];

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const [order, filters] of [['count', F_PAL_COUNT], ['luminance', F_PAL_TRIAL], ['nearest', F_PAL_TRIAL]]) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 255, 0, key & 255);
  }
  forms.push({ colourType: ct, bpp: { 0: 1, 2: 3, 4: 2, 6: 4 }[ct], samples: samplesOf(rgba, ct), plte: null, trns, filters: F_CHAN });
  return forms;
}

const chunkBytes = (f) => (f.plte === null ? 0 : 12 + f.plte.length) + (f.trns === null ? 0 : 12 + f.trns.length);

// Filtered rows (each row behind its filter byte) for `samples` by `choice`:
// a fixed filter 0-4 for every row, 'minsum' (smallest signed-abs sum) or
// 'brute' (smallest per-row Shannon entropy — a fast stand-in for a real
// per-row deflate screen). Lower filter type wins a tie.
function filtered(samples, width, height, bpp, choice, raw) {
  const stride = width * bpp;
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  const hist = new Int32Array(256);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRowOne(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    filterRow5(cur, prev, bpp, trial);
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      const cost = choice === 'minsum' ? signedSum(trial[t]) : entropyBits(trial[t], 1, stride + 1, hist);
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// Screen winner for one image: form, filter choice, filtered data, the
// zlib level-6 stream of it, and its weight (stream + PLTE/tRNS bytes).
function screen(rgba, width, height) {
  let best = null, spare = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1), chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice,
        spare !== null && spare.length === size ? spare : new Uint8Array(size));
      spare = null;
      const z = deflateSync(data, { level: 6, memLevel: 8 });
      const bytes = z.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, choice, data, bytes };
      } else spare = data;
    }
  }
  return best;
}

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// --------------------------------------------------------------- DEFLATE
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function lenSymbol(len) {
  if (len <= 10) return 257 + (len - 3);
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return 257 + lo;
}
function distSymbol(dist) {
  if (dist <= 4) return dist - 1;
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return lo;
}

// Huffman code lengths from frequencies, capped at maxBits: optimal
// unlimited tree via a binary heap, then exact integer Kraft repair
// (K = sum 2^(maxBits-len), target 2^maxBits) by lengthening the cheapest
// codes until Kraft is exact.
function huffmanLengths(freq, maxBits) {
  const n = freq.length, lengths = new Uint8Array(n);
  const active = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) active.push(i);
  if (active.length === 0) { lengths[0] = 1; return lengths; }
  if (active.length === 1) { lengths[active[0]] = 1; return lengths; }
  const hf = [], hs = [];
  const push = (f, s) => {
    hf.push(f); hs.push(s);
    let i = hf.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hf[p] <= hf[i]) break;
      const tf = hf[p]; hf[p] = hf[i]; hf[i] = tf;
      const ts = hs[p]; hs[p] = hs[i]; hs[i] = ts;
      i = p;
    }
  };
  const pop = () => {
    const f = hf[0], s = hs[0], lf = hf.pop(), ls = hs.pop();
    if (hf.length > 0) {
      hf[0] = lf; hs[0] = ls;
      let i = 0;
      for (;;) {
        let c = i * 2 + 1;
        if (c >= hf.length) break;
        if (c + 1 < hf.length && hf[c + 1] < hf[c]) c++;
        if (hf[i] <= hf[c]) break;
        const tf = hf[i]; hf[i] = hf[c]; hf[c] = tf;
        const ts = hs[i]; hs[i] = hs[c]; hs[c] = ts;
        i = c;
      }
    }
    return [f, s];
  };
  const childL = [], childR = [];
  for (const s of active) push(freq[s], s);
  while (hf.length > 1) {
    const [f1, s1] = pop(), [f2, s2] = pop();
    childL.push(s1); childR.push(s2);
    push(f1 + f2, -childL.length);
  }
  const stack = [[hs[0], 0]];
  while (stack.length) {
    const [node, d] = stack.pop();
    if (node >= 0) { lengths[node] = d; continue; }
    const idx = -node - 1;
    stack.push([childL[idx], d + 1]);
    stack.push([childR[idx], d + 1]);
  }
  let over = false;
  for (const s of active) if (lengths[s] > maxBits) { lengths[s] = maxBits; over = true; }
  if (over) {
    const target = 1 << maxBits;
    let K = 0;
    for (const s of active) K += 1 << (maxBits - lengths[s]);
    let guard = 0;
    while (K > target && guard++ < 10000) {
      const E = K - target;
      let best = -1, bestCost = Infinity;
      for (const s of active) {
        const l = lengths[s];
        if (l >= maxBits) continue;
        const R = 1 << (maxBits - l - 1);
        if (R > E) continue;
        const c = freq[s] * (1 << (l + 1));
        if (c < bestCost) { bestCost = c; best = s; }
      }
      if (best < 0) break;
      const l = lengths[best];
      K -= 1 << (maxBits - l - 1);
      lengths[best] = l + 1;
    }
  }
  return lengths;
}

function validLengths(lengths, freq, maxBits) {
  let K = 0;
  for (let i = 0; i < lengths.length; i++) {
    if (freq[i] > 0) {
      if (lengths[i] === 0 || lengths[i] > maxBits) return false;
      K += 1 << (maxBits - lengths[i]);
    } else if (lengths[i] !== 0) return false;
  }
  return K === (1 << maxBits);
}

function canonicalCodes(lengths) {
  const n = lengths.length, codes = new Uint32Array(n), bl = new Int32Array(16);
  for (let i = 0; i < n; i++) bl[lengths[i]]++;
  bl[0] = 0;
  const next = new Int32Array(16);
  let code = 0;
  for (let b = 1; b <= 15; b++) { code = (code + bl[b - 1]) << 1; next[b] = code; }
  for (let i = 0; i < n; i++) if (lengths[i] !== 0) codes[i] = next[lengths[i]]++;
  return codes;
}

function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

class BW {
  constructor() { this.buf = new Uint8Array(65536); this.at = 0; this.acc = 0; this.nbits = 0; }
  grow() {
    const nb = new Uint8Array(this.buf.length * 2);
    nb.set(this.buf.subarray(0, this.at));
    this.buf = nb;
  }
  write(v, len) {
    this.acc |= (v << this.nbits);
    this.nbits += len;
    while (this.nbits >= 8) {
      if (this.at >= this.buf.length) this.grow();
      this.buf[this.at++] = this.acc & 255;
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  writeCode(code, len) { this.write(reverseBits(code, len), len); }
  bytes() {
    if (this.nbits > 0) {
      if (this.at >= this.buf.length) this.grow();
      this.buf[this.at++] = this.acc & 255;
      this.acc = 0; this.nbits = 0;
    }
    return this.buf.subarray(0, this.at);
  }
}

// 3-byte hash chains over a 32 KiB window; one matcher spans the whole
// stream so matches may reach into the previous block.
const HASH_SIZE = 32768, HASH_MASK = HASH_SIZE - 1, WINDOW = 32768, MAX_MATCH = 258, MIN_MATCH = 3;

class Matcher {
  constructor(data) {
    this.d = data; this.n = data.length;
    this.head = new Int32Array(HASH_SIZE).fill(-1);
    this.prev = new Int32Array(data.length).fill(-1);
    this.inserted = -1;
  }
  hashAt(i) {
    const d = this.d;
    return ((d[i] << 10) ^ (d[i + 1] << 5) ^ d[i + 2]) & HASH_MASK;
  }
  insertUpTo(pos) {
    const d = this.d, n = this.n;
    let i = this.inserted + 1;
    const end = Math.min(pos, n - 3);
    for (; i <= end; i++) {
      const h = this.hashAt(i);
      this.prev[i] = this.head[h];
      this.head[h] = i;
    }
    if (pos > this.inserted) this.inserted = pos;
  }
  longest(pos, maxChain, endPos = this.n) {
    const d = this.d;
    if (pos + MIN_MATCH > endPos) return [0, 0];
    this.insertUpTo(pos);
    let cur = this.prev[pos];
    if (cur < 0) return [0, 0];
    let bestLen = 0, bestDist = 0;
    const maxLen = Math.min(MAX_MATCH, endPos - pos), limit = pos - WINDOW;
    let chain = 0, mc = maxChain;
    const b0 = d[pos], b1 = d[pos + 1];
    while (cur > limit && chain < mc) {
      chain++;
      if (d[cur] === b0 && d[cur + 1] === b1) {
        let l = 2;
        while (l < maxLen && d[cur + l] === d[pos + l]) l++;
        if (l > bestLen) {
          bestLen = l; bestDist = pos - cur;
          if (l >= maxLen) break;
          if (l >= 32) mc = Math.min(mc, Math.max(16, maxChain >> 2));
        }
      }
      cur = this.prev[cur];
    }
    return [bestLen, bestDist];
  }
  // Longest match per distance-symbol class at pos. outLen/outDist are
  // Int32Array(30); touched collects written classes. Returns count.
  collect(pos, maxChain, endPos, outLen, outDist, touched) {
    const d = this.d;
    if (pos + MIN_MATCH > endPos) return 0;
    this.insertUpTo(pos);
    let cur = this.prev[pos];
    if (cur < 0) return 0;
    const maxLen = Math.min(MAX_MATCH, endPos - pos), limit = pos - WINDOW;
    let chain = 0, nTouched = 0, bestOverall = 0;
    const b0 = d[pos], b1 = d[pos + 1];
    while (cur > limit && chain < maxChain) {
      chain++;
      if (d[cur] === b0 && d[cur + 1] === b1) {
        let l = 2;
        while (l < maxLen && d[cur + l] === d[pos + l]) l++;
        if (l >= MIN_MATCH) {
          const dist = pos - cur, ds = dist <= 4 ? dist - 1 : distSymbol(dist);
          if (l > outLen[ds]) {
            if (outLen[ds] === 0) touched[nTouched++] = ds;
            outLen[ds] = l; outDist[ds] = dist;
          }
          if (l > bestOverall) {
            bestOverall = l;
            if (l >= maxLen) break;
          }
        }
      }
      cur = this.prev[cur];
    }
    return nTouched;
  }
}

// Tokens: three parallel arrays t (0 literal / 1 match), a (byte / length),
// b (0 / distance). Lazy parse: take a match when it is at least as good
// as the match at the next position (lazy evaluation), unless it is long
// enough to take immediately. seedLen/seedDist record every match start
// so the DP can always reproduce (and improve on) this parse.
function parseLazy(data, matcher, start, end, maxChain) {
  const t = [], a = [], b = [];
  const seedLen = new Uint16Array(end - start), seedDist = new Int32Array(end - start);
  let pos = start;
  let [clen, cdist] = matcher.longest(pos, maxChain, end);
  while (pos < end) {
    if (clen >= 32) {
      t.push(1); a.push(clen); b.push(cdist);
      seedLen[pos - start] = clen; seedDist[pos - start] = cdist;
      const npos = pos + clen;
      matcher.insertUpTo(npos - 1);
      pos = npos;
      if (pos < end) [clen, cdist] = matcher.longest(pos, maxChain, end);
      continue;
    }
    let nlen = 0, ndist = 0;
    if (pos + 1 < end) [nlen, ndist] = matcher.longest(pos + 1, maxChain, end);
    if (clen >= MIN_MATCH && nlen <= clen) {
      t.push(1); a.push(clen); b.push(cdist);
      seedLen[pos - start] = clen; seedDist[pos - start] = cdist;
      const npos = pos + clen;
      matcher.insertUpTo(npos - 1);
      pos = npos;
      if (pos < end) [clen, cdist] = matcher.longest(pos, maxChain, end);
    } else {
      t.push(0); a.push(data[pos]); b.push(0);
      pos++;
      clen = nlen; cdist = ndist;
    }
  }
  return { t, a, b, seedLen, seedDist };
}

// Forward DP optimal parse with exact bit costs. Candidates per position:
// a literal, plus the longest match in each distance-symbol class (within a
// class the bit cost is identical, so the longest dominates). Matches are
// inherited across positions (a match at p of length L is still valid at
// p+1 with length L-1); a fresh chain walk runs only while the inherited
// best is short.
function parseDP(data, matcher, start, end, maxChain, litLen, distLen, seedLen, seedDist) {
  const n = end - start;
  const cost = new Float64Array(n + 1), choice = new Int32Array(n + 1), choiceDist = new Int32Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const lenCost = new Float64Array(MAX_MATCH + 1);
  for (let l = MIN_MATCH; l <= MAX_MATCH; l++) {
    const s = lenSymbol(l);
    lenCost[l] = litLen[s] + LEN_EXT[s - 257];
  }
  const distCost = new Float64Array(30);
  for (let ds = 0; ds < 30; ds++) distCost[ds] = distLen[ds] + DIST_EXT[ds];
  const inhLen = new Int32Array(30), inhDist = new Int32Array(30);
  const wLen = new Int32Array(30), wDist = new Int32Array(30), wTouched = new Int32Array(30);
  const active = [], inActive = new Uint8Array(30);
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    if (c === Infinity) continue;
    const pos = start + i;
    let inhBest = 0;
    for (let k = active.length - 1; k >= 0; k--) {
      const ds = active[k];
      inhLen[ds]--;
      if (inhLen[ds] < MIN_MATCH) {
        inhLen[ds] = 0; inActive[ds] = 0;
        active[k] = active[active.length - 1];
        active.pop();
      } else if (inhLen[ds] > inhBest) inhBest = inhLen[ds];
    }
    const cap = inhBest < WALK_BELOW ? maxChain : 8;
    const nt = matcher.collect(pos, cap, end, wLen, wDist, wTouched);
    for (let k = 0; k < nt; k++) {
      const ds = wTouched[k];
      if (wLen[ds] > inhLen[ds]) {
        inhLen[ds] = wLen[ds]; inhDist[ds] = wDist[ds];
        if (!inActive[ds]) { inActive[ds] = 1; active.push(ds); }
      }
      wLen[ds] = 0;
    }
    const sl = seedLen ? seedLen[i] : 0;
    if (sl >= MIN_MATCH) {
      const sd = seedDist[i], ds = sd <= 4 ? sd - 1 : distSymbol(sd);
      if (sl > inhLen[ds]) {
        inhLen[ds] = sl; inhDist[ds] = sd;
        if (!inActive[ds]) { inActive[ds] = 1; active.push(ds); }
      }
    }
    const lc = c + litLen[data[pos]];
    if (lc < cost[i + 1]) { cost[i + 1] = lc; choice[i + 1] = 0; }
    for (let k = 0; k < active.length; k++) {
      const ds = active[k], l = inhLen[ds];
      const mc = c + lenCost[l] + distCost[ds], j = i + l;
      if (mc < cost[j]) { cost[j] = mc; choice[j] = l; choiceDist[j] = inhDist[ds]; }
    }
  }
  const t = [], a = [], b = [];
  let j = n;
  while (j > 0) {
    const l = choice[j];
    if (l === 0) { t.push(0); a.push(data[start + j - 1]); b.push(0); j--; }
    else { t.push(1); a.push(l); b.push(choiceDist[j]); j -= l; }
  }
  t.reverse(); a.reverse(); b.reverse();
  return { t, a, b };
}

function tablesFromTokens(toks) {
  const litFreq = new Int32Array(286), distFreq = new Int32Array(30);
  for (let i = 0; i < toks.t.length; i++) {
    if (toks.t[i]) { litFreq[lenSymbol(toks.a[i])]++; distFreq[distSymbol(toks.b[i])]++; }
    else litFreq[toks.a[i]]++;
  }
  litFreq[256] = 1;
  const litLen = huffmanLengths(litFreq, 15), distLen = huffmanLengths(distFreq, 15);
  return { litLen, distLen, litFreq, distFreq, litCode: canonicalCodes(litLen), distCode: canonicalCodes(distLen) };
}

// RLE of the combined literal+distance code lengths into code-length-code
// symbols (16/17/18), plus the code-length Huffman table and the exact
// header bit cost of a dynamic block with these tables.
function tableCost(litLen, distLen) {
  let hlit = 286, hdist = 30;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(litLen.subarray(0, hlit), 0);
  all.set(distLen.subarray(0, hdist), hlit);
  const clSyms = [], clFreq = new Int32Array(19);
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); clSyms.push(18, take); clFreq[18]++; r -= take; }
      if (r >= 3) { clSyms.push(17, r); clFreq[17]++; r = 0; }
      while (r > 0) { clSyms.push(0, 1); clFreq[0]++; r--; }
    } else {
      clSyms.push(v, 1); clFreq[v]++;
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); clSyms.push(16, take); clFreq[16]++; r -= take; }
      while (r > 0) { clSyms.push(v, 1); clFreq[v]++; r--; }
    }
    i += run;
  }
  const clLen = huffmanLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 5 + 5 + 4 + 3 * hclen;
  for (let k = 0; k < clSyms.length; k += 2) {
    const s = clSyms[k];
    bits += clLen[s];
    if (s === 16) bits += 2;
    else if (s === 17) bits += 3;
    else if (s === 18) bits += 7;
  }
  return { bits, clSyms, clLen, clCode, hlit, hdist, hclen };
}

// Exact bit cost of encoding `toks` as one dynamic block with `tables`
// (3 header bits + table header + tokens + end-of-block), without writing it.
function tokenBits(toks, tables) {
  const { litLen, distLen } = tables;
  const tc = tableCost(litLen, distLen);
  let bits = 3 + tc.bits + litLen[256];
  for (let i = 0; i < toks.t.length; i++) {
    if (toks.t[i]) {
      const s = lenSymbol(toks.a[i]);
      bits += litLen[s] + LEN_EXT[s - 257];
      const ds = distSymbol(toks.b[i]);
      bits += distLen[ds] + DIST_EXT[ds];
    } else bits += litLen[toks.a[i]];
  }
  return bits;
}

const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8;
for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9;
for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7;
for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8;
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

function writeTokens(toks, litLen, distLen, litCode, distCode, w) {
  for (let i = 0; i < toks.t.length; i++) {
    if (!toks.t[i]) w.writeCode(litCode[toks.a[i]], litLen[toks.a[i]]);
    else {
      const s = lenSymbol(toks.a[i]);
      w.writeCode(litCode[s], litLen[s]);
      const e = LEN_EXT[s - 257];
      if (e) w.write(toks.a[i] - LEN_BASE[s - 257], e);
      const ds = distSymbol(toks.b[i]);
      w.writeCode(distCode[ds], distLen[ds]);
      const de = DIST_EXT[ds];
      if (de) w.write(toks.b[i] - DIST_BASE[ds], de);
    }
  }
}

function encodeFixedBlock(toks, bfinal, w) {
  const litCode = canonicalCodes(FIXED_LIT_LEN), distCode = canonicalCodes(FIXED_DIST_LEN);
  w.write(bfinal ? 1 : 0, 1);
  w.write(1, 2);
  writeTokens(toks, FIXED_LIT_LEN, FIXED_DIST_LEN, litCode, distCode, w);
  w.writeCode(litCode[256], FIXED_LIT_LEN[256]);
}

// One dynamic-Huffman block into the shared bit writer (no byte-align
// between blocks). Falls back to a fixed block if the tables fail the
// exact Kraft validation.
function encodeBlock(toks, bfinal, w) {
  const tables = tablesFromTokens(toks);
  const { litLen, distLen, litFreq, distFreq, litCode, distCode } = tables;
  if (!validLengths(litLen, litFreq, 15) || !validLengths(distLen, distFreq, 15)) {
    encodeFixedBlock(toks, bfinal, w);
    return;
  }
  const tc = tableCost(litLen, distLen);
  if (!validLengths(tc.clLen, new Int32Array(19).map((_, i) => {
    let c = 0;
    for (let k = 0; k < tc.clSyms.length; k += 2) if (tc.clSyms[k] === i) c++;
    return c;
  }), 7)) {
    encodeFixedBlock(toks, bfinal, w);
    return;
  }
  w.write(bfinal ? 1 : 0, 1);
  w.write(2, 2);
  w.write(tc.hlit - 257, 5);
  w.write(tc.hdist - 1, 5);
  w.write(tc.hclen - 4, 4);
  for (let k = 0; k < tc.hclen; k++) w.write(tc.clLen[CL_ORDER[k]], 3);
  for (let k = 0; k < tc.clSyms.length; k += 2) {
    const s = tc.clSyms[k], extra = tc.clSyms[k + 1];
    w.writeCode(tc.clCode[s], tc.clLen[s]);
    if (s === 16) w.write(extra - 3, 2);
    else if (s === 17) w.write(extra - 3, 3);
    else if (s === 18) w.write(extra - 11, 7);
  }
  writeTokens(toks, litLen, distLen, litCode, distCode, w);
  w.writeCode(litCode[256], litLen[256]);
}

// One zlib stream: 0x78 0x9C + dynamic blocks + Adler-32. Per block the
// DP parse and the lazy parse are compared by exact bit cost and the
// cheaper wins.
function encodeZlib(data) {
  const w = new BW();
  const matcher = new Matcher(data);
  for (let off = 0; off < data.length; off += BLOCK) {
    const end = Math.min(data.length, off + BLOCK), last = end >= data.length;
    const lazy = parseLazy(data, matcher, off, end, LAZY_CHAIN);
    let best = lazy, bestBits = tokenBits(lazy, tablesFromTokens(lazy));
    const t0 = tablesFromTokens(lazy);
    const dp = parseDP(data, matcher, off, end, DP_CHAIN, t0.litLen, t0.distLen, lazy.seedLen, lazy.seedDist);
    const db = tokenBits(dp, tablesFromTokens(dp));
    if (db < bestBits) { best = dp; bestBits = db; }
    encodeBlock(best, last, w);
  }
  const deflate = w.bytes();
  const out = new Uint8Array(2 + deflate.length + 4);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(deflate, 2);
  const ad = adler32(data), p = 2 + deflate.length;
  out[p] = (ad >>> 24) & 255; out[p + 1] = (ad >>> 16) & 255; out[p + 2] = (ad >>> 8) & 255; out[p + 3] = ad & 255;
  return out;
}

function bestZlib(data) {
  let best = null;
  for (const [level, memLevel, strategy] of [
    [9, 9, zc.Z_DEFAULT_STRATEGY],
    [9, 8, zc.Z_DEFAULT_STRATEGY],
    [9, 9, zc.Z_FILTERED],
    [9, 9, zc.Z_RLE],
    [6, 8, zc.Z_DEFAULT_STRATEGY],
  ]) {
    const s = deflateSync(data, { level, memLevel, strategy });
    if (best === null || s.length < best.length) best = s;
  }
  return best;
}

// ---------------------------------------------------------------- driver
function squeezeOne(id) {
  const bytes = readFileSync(join(INPUT_DIR, id, 'image.png'));
  const dec = decodePng(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  if (!dec.ok) throw new Error(id + ': cannot decode input (' + dec.why + ')');
  const { width, height, rgba } = dec;
  const win = screen(rgba, width, height);
  const mine = encodeZlib(win.data);
  const zb = bestZlib(win.data);
  const idat = mine.length <= zb.length
    ? new Uint8Array(mine.buffer, mine.byteOffset, mine.length)
    : new Uint8Array(zb.buffer, zb.byteOffset, zb.length);
  const png = pngOfForm(width, height, win.form, idat);
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'image.png'), png);
  return png.length;
}

function main() {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  for (const id of IDS) {
    try {
      const n = squeezeOne(id);
      process.stderr.write(id + ': ' + n + ' bytes\n');
    } catch (e) {
      process.stderr.write(id + ': FAILED ' + (e && e.message) + '\n');
    }
  }
}

main();
