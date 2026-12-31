'use strict';

const assert = require('assert');
const B9Correction = require('../web/static/b9-correction.js');
const { recompute, csv } = B9Correction;

const tests = [];
const test = (name, fn) => tests.push({ name, fn });

const baseTracks = [
  { key: 'cam_12:T1', cam: 12, start: 0, end: 40, frames: [0, 1, 2, 3, 4] },
  { key: 'cam_15:T1', cam: 15, start: 2, end: 42, frames: [2, 3, 4, 5, 6] },
  { key: 'cam_12:T2', cam: 12, start: 10, end: 25, frames: [10, 11, 12] },
  { key: 'cam_15:T2', cam: 15, start: 11, end: 26, frames: [11, 12, 13, 14] },
  { key: 'cam_18:T1', cam: 18, start: 5, end: 20, frames: [5, 6, 10, 11] }
];

const basePredictions = [
  { a: 'cam_15:T1', b: 'cam_12:T1', accept: true },
  { a: 'cam_12:T2', b: 'cam_15:T2', accept: true },
  { a: 'cam_12:T1', b: 'cam_18:T1', accept: false }
];

test('baseline accepted predictions, ignored non-accepted, distinct visible & overlap', () => {
  const res = recompute(baseTracks, basePredictions, [], 10);
  assert.deepStrictEqual(res.groups, [
    { id: 'R001', keys: ['cam_12:T1', 'cam_15:T1'], source: 'prediction', first: 0, last: 42, visibleSeconds: 0.7 },
    { id: 'R002', keys: ['cam_18:T1'], source: 'single', first: 5, last: 20, visibleSeconds: 0.4 },
    { id: 'R003', keys: ['cam_12:T2', 'cam_15:T2'], source: 'prediction', first: 10, last: 26, visibleSeconds: 0.5 }
  ]);
  assert.deepStrictEqual(res.byTrack, {
    'cam_12:T1': 'R001',
    'cam_15:T1': 'R001',
    'cam_18:T1': 'R002',
    'cam_12:T2': 'R003',
    'cam_15:T2': 'R003'
  });
  assert.deepStrictEqual(res.stats, {
    tracks: 5, identities: 3, links: 2, manual: 0, automatic: 2, removed: 0, overlapSeconds: 0.5
  });
});

test('different and unsure remove exact accepted pairs only', () => {
  const reviews = [
    { a: 'cam_12:T1', b: 'cam_15:T1', decision: 'different' },
    { a: 'cam_15:T2', b: 'cam_12:T2', decision: 'unsure' },
    { a: 'cam_12:T1', b: 'cam_18:T1', decision: 'different' }
  ];
  const res = recompute(baseTracks, basePredictions, reviews, 10);
  assert.deepStrictEqual(res.groups.map((g) => [g.id, g.keys, g.source]), [
    ['R001', ['cam_12:T1'], 'single'],
    ['R002', ['cam_15:T1'], 'single'],
    ['R003', ['cam_18:T1'], 'single'],
    ['R004', ['cam_12:T2'], 'single'],
    ['R005', ['cam_15:T2'], 'single']
  ]);
  assert.deepStrictEqual(res.stats, {
    tracks: 5, identities: 5, links: 0, manual: 0, automatic: 0, removed: 2, overlapSeconds: 0
  });
});

test('manual same overrides conflicting automatic match and keeps unrelated predictions', () => {
  const res = recompute(baseTracks, basePredictions, [
    { a: 'cam_18:T1', b: 'cam_12:T1', decision: 'same' }
  ], 10);
  assert.deepStrictEqual(res.groups, [
    { id: 'R001', keys: ['cam_12:T1', 'cam_18:T1'], source: 'manual', first: 0, last: 40, visibleSeconds: 0.9 },
    { id: 'R002', keys: ['cam_15:T1'], source: 'single', first: 2, last: 42, visibleSeconds: 0.5 },
    { id: 'R003', keys: ['cam_12:T2', 'cam_15:T2'], source: 'prediction', first: 10, last: 26, visibleSeconds: 0.5 }
  ]);
  assert.deepStrictEqual(res.stats, {
    tracks: 5, identities: 3, links: 2, manual: 1, automatic: 1, removed: 1, overlapSeconds: 0.2
  });
});

test('manual same confirms exact prediction without removal, and counts double conflict cleanly', () => {
  const confirmed = recompute(baseTracks, basePredictions, [
    { a: 'cam_12:T1', b: 'cam_15:T1', decision: 'same' }
  ], 10);
  assert.strictEqual(confirmed.groups[0].source, 'manual');
  assert.strictEqual(confirmed.groups[2].source, 'prediction');
  assert.deepStrictEqual(confirmed.stats, {
    tracks: 5, identities: 3, links: 2, manual: 1, automatic: 1, removed: 0, overlapSeconds: 0.5
  });

  const doubleConflict = recompute(baseTracks, basePredictions, [
    { a: 'cam_12:T1', b: 'cam_15:T2', decision: 'same' }
  ], 10);
  assert.deepStrictEqual(doubleConflict.stats, {
    tracks: 5, identities: 4, links: 1, manual: 1, automatic: 0, removed: 2, overlapSeconds: 0
  });

  const explicitAndReplace = recompute(baseTracks, basePredictions, [
    { a: 'cam_12:T1', b: 'cam_15:T1', decision: 'different' },
    { a: 'cam_12:T1', b: 'cam_18:T1', decision: 'same' }
  ], 10);
  assert.strictEqual(explicitAndReplace.stats.removed, 1);
});

test('deterministic ordering, custom fps, cam 0, empty input, and no side effects', () => {
  const frozenTracks = Object.freeze([
    Object.freeze({ key: 'cam_02:T1', cam: 2, start: 0, end: 5, frames: Object.freeze([0, 1, 2, 3, 4]) }),
    Object.freeze({ key: 'cam_00:T1', cam: 0, start: 0, end: 5, frames: Object.freeze([0, 2, 4]) }),
    Object.freeze({ key: 'cam_01:T1', cam: 1, start: 0, end: 5, frames: Object.freeze([]) })
  ]);
  const r1 = recompute(frozenTracks, [], [], 25);
  const r2 = recompute([...frozenTracks].reverse(), [], [], 25);
  assert.deepStrictEqual(r1, r2);
  assert.deepStrictEqual(r1.groups.map((g) => g.keys[0]), ['cam_00:T1', 'cam_01:T1', 'cam_02:T1']);
  assert.strictEqual(r1.groups[2].visibleSeconds, 0.2);
  assert.strictEqual(r1.groups[1].visibleSeconds, 0);

  const empty = recompute([], [], [], 10);
  assert.deepStrictEqual(empty, {
    groups: [],
    byTrack: {},
    stats: { tracks: 0, identities: 0, links: 0, manual: 0, automatic: 0, removed: 0, overlapSeconds: 0 }
  });
});

test('validation rejects unknown keys, invalid labels, duplicates, same-cam, and one-to-many', () => {
  assert.throws(() => recompute(baseTracks, [{ a: 'missing', b: 'cam_12:T1', accept: true }]), /Unknown/);
  assert.throws(() => recompute(baseTracks, [], [{ a: 'cam_12:T1', b: 'missing', decision: 'same' }]), /Unknown/);
  assert.throws(() => recompute(baseTracks, [], [{ a: 'cam_12:T1', b: 'cam_15:T1', decision: 'maybe' }]), /decision/);
  assert.throws(() => recompute([baseTracks[0], baseTracks[0]], [], []), /Duplicate track/);
  assert.throws(() => recompute([{ key: 'c:T1', cam: 1, start: 0, end: 2, frames: [1, 1] }]), /Duplicate frame/);
  assert.throws(() => recompute(baseTracks, [
    { a: 'cam_12:T1', b: 'cam_15:T1', accept: true },
    { a: 'cam_15:T1', b: 'cam_12:T1', accept: false }
  ]), /Duplicate prediction/);
  assert.throws(() => recompute(baseTracks, [], [
    { a: 'cam_12:T1', b: 'cam_15:T1', decision: 'same' },
    { a: 'cam_15:T1', b: 'cam_12:T1', decision: 'different' }
  ]), /Duplicate review/);
  assert.throws(() => recompute(baseTracks, [
    { a: 'cam_12:T1', b: 'cam_15:T1', accept: true },
    { a: 'cam_12:T1', b: 'cam_18:T1', accept: true }
  ]), /Non-disjoint/);
  assert.throws(() => recompute(baseTracks, [], [
    { a: 'cam_12:T1', b: 'cam_15:T1', decision: 'same' },
    { a: 'cam_12:T1', b: 'cam_18:T1', decision: 'same' }
  ]), /one-to-many/);
  assert.throws(() => recompute(baseTracks, [{ a: 'cam_12:T1', b: 'cam_12:T2', accept: true }]), /Same-camera/);
  assert.throws(() => recompute(baseTracks, [], [{ a: 'cam_12:T1', b: 'cam_12:T1', decision: 'same' }]), /Self-link/);
  assert.throws(() => recompute(baseTracks, [], [], 0), /fps/);
  assert.throws(() => csv(null), /Invalid result/);
});

test('csv exports anonymous group details with safe quoting and formula neutralization', () => {
  const normalCsv = csv(recompute(baseTracks, basePredictions, [], 10));
  assert.strictEqual(normalCsv, [
    'id,source,first,last,visibleSeconds,keys',
    'R001,prediction,0,42,0.7,cam_12:T1;cam_15:T1',
    'R002,single,5,20,0.4,cam_18:T1',
    'R003,prediction,10,26,0.5,cam_12:T2;cam_15:T2'
  ].join('\n'));

  const hostileTracks = [
    { key: "=1+2", cam: 1, start: 0, end: 1, frames: [0, 1] },
    { key: '+SUM(1,2)', cam: 2, start: 1, end: 1, frames: [1] },
    { key: '-1+1', cam: 3, start: 2, end: 2, frames: [2] },
    { key: '@evil,"quote"\nline', cam: 4, start: 3, end: 3, frames: [3] },
    { key: ' =spacedFormula', cam: 5, start: 4, end: 4, frames: [4] },
    { key: '\tTAB', cam: 6, start: 5, end: 5, frames: [5] }
  ];
  const safeCsv = csv(recompute(hostileTracks, [], [], 10));
  assert.strictEqual(safeCsv, [
    'id,source,first,last,visibleSeconds,keys',
    "R001,single,0,1,0.2,'=1+2",
    "R002,single,1,1,0.1,\"'+SUM(1,2)\"",
    "R003,single,2,2,0.1,'-1+1",
    'R004,single,3,3,0.1,"\'@evil,""quote""\nline"',
    "R005,single,4,4,0.1,' =spacedFormula",
    "R006,single,5,5,0.1,'\tTAB"
  ].join('\n'));
});

let passed = 0;
for (const { name, fn } of tests) {
  try {
    fn();
    passed++;
    console.log(`PASS: ${name}`);
  } catch (err) {
    console.error(`FAIL: ${name}\n`, err);
    process.exitCode = 1;
  }
}
console.log(`\n${passed}/${tests.length} synthetic tests passed.`);
