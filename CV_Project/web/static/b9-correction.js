(function (factory) {
  'use strict';
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof window !== 'undefined') window.B9Correction = api;
})(function () {
  'use strict';

  const VALID_DECISIONS = new Set(['same', 'different', 'unsure']);
  const FORMULA_RE = /^\s*[=+\-@]|^[\t\r\n]/;
  const cmpStr = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  const sortedPair = (a, b) => (cmpStr(a, b) <= 0 ? [a, b] : [b, a]);

  function countOverlap(a, b) {
    const [small, large] = a.size <= b.size ? [a, b] : [b, a];
    let n = 0;
    for (const f of small) if (large.has(f)) n++;
    return n;
  }

  function csvCell(value) {
    let s = value === null || value === undefined ? '' : String(value);
    if (FORMULA_RE.test(s)) s = "'" + s;
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function validatePair(item, kind, trackMap) {
    if (!item || typeof item !== 'object') throw new Error(`Invalid ${kind} entry`);
    const { a, b } = item;
    if (typeof a !== 'string' || !trackMap.has(a)) throw new Error(`Unknown ${kind} track key: ${a}`);
    if (typeof b !== 'string' || !trackMap.has(b)) throw new Error(`Unknown ${kind} track key: ${b}`);
    if (a === b) throw new Error(`Self-link not allowed in ${kind}: ${a}`);
    if (trackMap.get(a).cam === trackMap.get(b).cam) throw new Error(`Same-camera link in ${kind}: ${a}, ${b}`);
    const pair = sortedPair(a, b);
    return { pair, id: JSON.stringify(pair) };
  }

  function recompute(tracks, predictions = [], reviews = [], fps = 10) {
    if (!Array.isArray(tracks)) throw new Error('tracks must be an array');
    if (!Array.isArray(predictions)) throw new Error('predictions must be an array');
    if (!Array.isArray(reviews)) throw new Error('reviews must be an array');
    if (typeof fps !== 'number' || !Number.isFinite(fps) || fps <= 0) throw new Error('fps must be > 0');

    const trackMap = new Map();
    for (const t of tracks) {
      if (!t || typeof t !== 'object') throw new Error('Invalid track entry');
      if (typeof t.key !== 'string' || !t.key) throw new Error('Track key must be a non-empty string');
      if (trackMap.has(t.key)) throw new Error(`Duplicate track key: ${t.key}`);
      if (t.cam === undefined || t.cam === null || t.cam === '') throw new Error(`Invalid cam: ${t.key}`);
      if (!Array.isArray(t.frames)) throw new Error(`Track frames must be an array: ${t.key}`);
      const frameSet = new Set();
      let minF = Infinity, maxF = -Infinity;
      for (const f of t.frames) {
        if (!Number.isInteger(f) || f < 0) throw new Error(`Invalid frame ${f} in ${t.key}`);
        if (frameSet.has(f)) throw new Error(`Duplicate frame ${f} in ${t.key}`);
        frameSet.add(f);
        if (f < minF) minF = f;
        if (f > maxF) maxF = f;
      }
      const start = t.start !== undefined ? t.start : (frameSet.size ? minF : 0);
      const end = t.end !== undefined ? t.end : (frameSet.size ? maxF : start);
      if (!Number.isInteger(start) || start < 0) throw new Error(`Invalid start in ${t.key}`);
      if (!Number.isInteger(end) || end < start) throw new Error(`Invalid end in ${t.key}`);
      trackMap.set(t.key, { key: t.key, cam: String(t.cam), start, end, frameSet });
    }

    const seenPred = new Set(), acceptedUsed = new Set(), accepted = new Map();
    for (const p of predictions) {
      const { pair, id } = validatePair(p, 'prediction', trackMap);
      if (typeof p.accept !== 'boolean') throw new Error(`Invalid accept flag for ${pair.join(', ')}`);
      if (seenPred.has(id)) throw new Error(`Duplicate prediction pair: ${pair.join(', ')}`);
      seenPred.add(id);
      if (!p.accept) continue;
      if (acceptedUsed.has(pair[0]) || acceptedUsed.has(pair[1])) {
        throw new Error(`Non-disjoint accepted prediction: ${pair.join(', ')}`);
      }
      pair.forEach((k) => acceptedUsed.add(k));
      accepted.set(id, pair);
    }

    const seenRev = new Set(), manualUsed = new Set(), manualLinks = new Map(), rejectedPairs = new Set();
    for (const r of reviews) {
      const { pair, id } = validatePair(r, 'review', trackMap);
      if (!VALID_DECISIONS.has(r.decision)) throw new Error(`Invalid review decision: ${r.decision}`);
      if (seenRev.has(id)) throw new Error(`Duplicate review pair: ${pair.join(', ')}`);
      seenRev.add(id);
      if (r.decision === 'same') {
        if (manualUsed.has(pair[0]) || manualUsed.has(pair[1])) {
          throw new Error(`Inconsistent manual one-to-many link: ${pair.join(', ')}`);
        }
        pair.forEach((k) => manualUsed.add(k));
        manualLinks.set(id, pair);
      } else {
        rejectedPairs.add(id);
      }
    }

    const chosen = [], linked = new Set();
    for (const pair of manualLinks.values()) {
      chosen.push({ keys: pair, source: 'manual' });
      pair.forEach((k) => linked.add(k));
    }

    let automatic = 0, removed = 0;
    for (const [id, pair] of accepted.entries()) {
      if (manualLinks.has(id)) continue;
      if (rejectedPairs.has(id) || manualUsed.has(pair[0]) || manualUsed.has(pair[1])) { removed++; continue; }
      chosen.push({ keys: pair, source: 'prediction' });
      pair.forEach((k) => linked.add(k));
      automatic++;
    }

    let totalOverlapFrames = 0;
    const groups = [];
    for (const { keys, source } of chosen) {
      const tA = trackMap.get(keys[0]), tB = trackMap.get(keys[1]);
      const ov = countOverlap(tA.frameSet, tB.frameSet);
      totalOverlapFrames += ov;
      groups.push({
        id: '', keys: keys.slice(), source,
        first: Math.min(tA.start, tB.start), last: Math.max(tA.end, tB.end),
        visibleSeconds: (tA.frameSet.size + tB.frameSet.size - ov) / fps
      });
    }
    for (const t of trackMap.values()) {
      if (linked.has(t.key)) continue;
      groups.push({ id: '', keys: [t.key], source: 'single', first: t.start, last: t.end, visibleSeconds: t.frameSet.size / fps });
    }

    groups.sort((x, y) => (x.first - y.first) || cmpStr(x.keys[0], y.keys[0]));
    const byTrack = {};
    for (let i = 0; i < groups.length; i++) {
      const id = 'R' + String(i + 1).padStart(3, '0');
      groups[i].id = id;
      for (const k of groups[i].keys) Object.defineProperty(byTrack,k,{value:id,enumerable:true});
    }

    const manual = manualLinks.size;
    return {
      groups, byTrack,
      stats: {
        tracks: trackMap.size, identities: groups.length, links: manual + automatic,
        manual, automatic, removed, overlapSeconds: totalOverlapFrames / fps
      }
    };
  }

  function csv(result) {
    if (!result || !Array.isArray(result.groups)) throw new Error('Invalid result object');
    const lines = ['id,source,first,last,visibleSeconds,keys'];
    for (const g of result.groups) {
      const row = [g.id, g.source, g.first, g.last, g.visibleSeconds, Array.isArray(g.keys) ? g.keys.join(';') : ''];
      lines.push(row.map(csvCell).join(','));
    }
    return lines.join('\n');
  }

  return Object.freeze({ recompute, csv });
});
