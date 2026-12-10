const test = require('node:test');
const assert = require('node:assert/strict');
const { ChunkPlayer } = require('../../app/static/js/player.js');

function fakeContext() {
  const ctx = {
    currentTime: 10, sources: [],
    destination: {},
    decodeAudioData: async (bytes) => ({ duration: bytes.byteLength / 100 }),   // 100 bytes = 1 second
    createBufferSource() {
      const source = { started: null, stopped: false, connect() {}, start(at) { this.started = at; }, stop() { this.stopped = true; } };
      ctx.sources.push(source);
      return source;
    },
  };
  return ctx;
}
const wav = (seconds) => new Uint8Array(Math.round(seconds * 100));

function make() {
  const ctx = fakeContext();
  const events = { first: [], idle: 0 };
  const player = new ChunkPlayer({
    ctx, nowMs: () => 5000,
    onFirstSound: (e) => events.first.push(e),
    onIdle: () => { events.idle++; },
  });
  return { ctx, player, events };
}

test('sentences are scheduled back to back', async () => {
  const { ctx, player } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(2) });
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(3) });
  assert.equal(ctx.sources[0].started, 10.03);
  assert.equal(ctx.sources[1].started, 12.03);               // right after the first one ends
  assert.equal(player.isActive(), true);
  ctx.currentTime = 20;
  assert.equal(player.isActive(), false);
});

test('the first sound is reported once, with the time it will actually start', async () => {
  const { player, events } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(1) });
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(1) });
  assert.equal(events.first.length, 1);
  assert.equal(events.first[0].turn, 1);
  assert.ok(Math.abs(events.first[0].atMs - (5000 + 30)) < 1e-6);
});

test('sentences that arrive out of order still play in order', async () => {
  const { ctx, player } = make();
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(1) });
  assert.equal(ctx.sources.length, 0);                        // waiting for sentence 0
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(2) });
  assert.deepEqual(ctx.sources.map((s) => s.started), [10.03, 12.03]);
});

test('snapshot says how much of each sentence has been heard', async () => {
  const { ctx, player } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(2) });    // 10.03 .. 12.03
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(2) });    // 12.03 .. 14.03
  ctx.currentTime = 13.03;
  const [first, second] = player.snapshotPlayed();
  assert.equal(first.fraction, 1);
  assert.ok(Math.abs(second.fraction - 0.5) < 1e-9);
  ctx.currentTime = 9;
  assert.deepEqual(player.snapshotPlayed().map((p) => p.fraction), [0, 0]);
});

test('stopAll stops every source at once and returns what was heard', async () => {
  const { ctx, player } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(2) });
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(2) });
  ctx.currentTime = 11.03;
  const played = player.stopAll();
  assert.deepEqual(played.map((p) => Math.round(p.fraction * 100) / 100), [0.5, 0]);
  assert.ok(ctx.sources.every((s) => s.stopped));
  assert.equal(player.isActive(), false);
});

test('chunks of an interrupted turn that arrive later are ignored', async () => {
  const { ctx, player } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(2) });
  player.stopAll();
  await player.enqueue({ turn: 1, seq: 1, wavBytes: wav(2) });
  await player.enqueue({ turn: 0, seq: 0, wavBytes: wav(2) });  // older turn
  assert.equal(ctx.sources.length, 1);
});

test('a chunk still being decoded when the customer interrupts is dropped', async () => {
  const ctx = fakeContext();
  let release;
  ctx.decodeAudioData = () => new Promise((resolve) => { release = () => resolve({ duration: 1 }); });
  const player = new ChunkPlayer({ ctx });
  const pending = player.enqueue({ turn: 1, seq: 0, wavBytes: wav(1) });
  player.stopAll();
  release();
  await pending;
  assert.equal(ctx.sources.length, 0);
});

test('a new turn silences the old one and starts fresh', async () => {
  const { ctx, player, events } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(5) });
  await player.enqueue({ turn: 2, seq: 0, wavBytes: wav(1) });
  assert.ok(ctx.sources[0].stopped);
  assert.equal(ctx.sources[1].started, 10.03);
  assert.equal(events.first.length, 2);
  assert.deepEqual(player.snapshotPlayed().map((p) => p.seq), [0]);
});

test('onIdle fires when the last sentence ends, not when a stopped one is cut', async () => {
  const { ctx, player, events } = make();
  await player.enqueue({ turn: 1, seq: 0, wavBytes: wav(1) });
  ctx.currentTime = 20;
  ctx.sources[0].onended();
  assert.equal(events.idle, 1);
  await player.enqueue({ turn: 2, seq: 0, wavBytes: wav(1) });
  player.stopAll();
  assert.equal(ctx.sources[1].onended, null);
});
