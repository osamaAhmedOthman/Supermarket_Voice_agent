const test = require('node:test');
const assert = require('node:assert/strict');
const { SpeechDetector } = require('../../app/static/js/vad.js');

const FRAME = 320;                       // 20 ms at 16 kHz
const frameAt = (level, tag = 0) => Float32Array.from({ length: FRAME }, (_, i) => (i % 2 ? level : -level) + tag * 1e-6);

/** Drives a detector with synthetic frames and a fake clock. */
function driver(options) {
  const detector = new SpeechDetector(options);
  const state = { now: 0, events: [], playing: false };
  const feed = (ms, level) => {
    for (let t = 0; t < ms; t += 20) {
      state.now += 20;
      for (const e of detector.process(frameAt(level), state.now, state.playing)) state.events.push({ ...e, at: state.now });
    }
  };
  return { detector, state, feed, types: () => state.events.map((e) => e.type) };
}
const QUIET = 0.003, SPEECH = 0.2;

test('silence alone produces nothing', () => {
  const d = driver();
  d.feed(3000, QUIET);
  assert.deepEqual(d.types(), []);
});

test('speech then silence gives start and end, with the audio in between', () => {
  const d = driver();
  d.feed(1000, QUIET);
  d.feed(800, SPEECH);
  d.feed(700, QUIET);
  assert.deepEqual(d.types(), ['speech_start', 'speech_end']);
  const end = d.state.events[1];
  assert.equal(end.speechMs, 800);
  assert.ok(end.samples instanceof Float32Array && end.samples.length > 0);
  // 180 ms of quiet before the speech (the 300 ms pre-roll window also holds the 120 ms that triggered the start),
  // 800 ms of speech, 200 ms of quiet after it, and not the full 500 ms the detector waited.
  assert.equal(end.durationMs, 180 + 800 + 200);
  assert.ok(Math.abs(end.lastSpeechAtMs - 1800) <= 20, `last speech at ${end.lastSpeechAtMs}`);
});

test('a short click is ignored', () => {
  const d = driver();
  d.feed(500, QUIET); d.feed(60, SPEECH); d.feed(1000, QUIET);
  assert.deepEqual(d.types(), []);
});

test('speech shorter than the minimum utterance is discarded, not sent', () => {
  const d = driver({ minUtteranceMs: 300 });
  d.feed(500, QUIET); d.feed(160, SPEECH); d.feed(700, QUIET);
  assert.deepEqual(d.types(), ['speech_start', 'speech_discarded']);
});

test('a short pause inside a sentence does not split it, a long one does', () => {
  const short = driver();
  short.feed(500, QUIET); short.feed(500, SPEECH); short.feed(300, QUIET); short.feed(500, SPEECH); short.feed(700, QUIET);
  assert.deepEqual(short.types(), ['speech_start', 'speech_end']);

  const long = driver();
  long.feed(500, QUIET); long.feed(500, SPEECH); long.feed(700, QUIET); long.feed(500, SPEECH); long.feed(700, QUIET);
  assert.deepEqual(long.types(), ['speech_start', 'speech_end', 'speech_start', 'speech_end']);
});

test('the first syllable survives: audio from before the start is included', () => {
  const d = driver();
  d.feed(1000, QUIET); d.feed(600, SPEECH); d.feed(700, QUIET);
  const end = d.state.events.find((e) => e.type === 'speech_end');
  assert.ok(end.samples.length >= (300 + 600) / 20 * FRAME);
  assert.ok(Math.abs(end.samples[0]) < 0.01);                 // starts in the quiet before the speech
});

test('while the agent talks, 250 ms of speech is one interruption, sent once', () => {
  const d = driver();
  d.feed(1000, QUIET);
  d.state.playing = true;
  d.feed(1000, SPEECH);
  assert.equal(d.types().filter((t) => t === 'barge_in').length, 1);
  const barge = d.state.events.find((e) => e.type === 'barge_in');
  assert.ok(barge.at - 1000 <= 400, `interruption noticed after ${barge.at - 1000} ms`);
  d.state.playing = false;                                    // the page stops the audio on barge_in
  d.feed(700, QUIET);
  assert.deepEqual(d.types(), ['speech_start', 'barge_in', 'speech_end']);
});

test('a cough while the agent talks is not an interruption and not sent', () => {
  const d = driver();
  d.feed(1000, QUIET);
  d.state.playing = true;
  d.feed(160, SPEECH);
  d.feed(700, QUIET);
  assert.ok(!d.types().includes('barge_in') && !d.types().includes('speech_end'));
  assert.ok(d.types().includes('speech_discarded'));
});

test('the agent leaking into the microphone is ignored, but the same level counts as speech when it is quiet', () => {
  const echo = 0.016;                                         // above the normal threshold (0.012), below the boosted one (0.0216)
  const playing = driver();
  playing.feed(1000, QUIET); playing.state.playing = true; playing.feed(1500, echo);
  assert.deepEqual(playing.types(), []);

  const idle = driver();
  idle.feed(1000, QUIET); idle.feed(1500, echo);
  assert.ok(idle.types().includes('speech_start'));
});

test('the noise floor follows a noisy room, so steady background noise is not speech', () => {
  const d = driver();
  d.feed(4000, 0.02);                                         // loud fan, no speech ever
  assert.deepEqual(d.types(), []);
  assert.ok(d.detector.noiseFloor > 0.015);
  d.feed(600, 0.4); d.feed(700, 0.02);                        // someone speaking over it
  assert.deepEqual(d.types(), ['speech_start', 'speech_end']);
});

test('a monologue is cut at the maximum length', () => {
  const d = driver({ maxUtteranceMs: 2000 });
  d.feed(100, QUIET); d.feed(3000, SPEECH);
  assert.ok(d.types().includes('speech_end'));
});

test('state is clean after each chunk', () => {
  const d = driver();
  for (let i = 0; i < 3; i++) { d.feed(500, QUIET); d.feed(500, SPEECH); d.feed(700, QUIET); }
  assert.deepEqual(d.types(), ['speech_start', 'speech_end', 'speech_start', 'speech_end', 'speech_start', 'speech_end']);
});

test('a room that is already noisy when the conversation starts is not mistaken for speech', () => {
  const d = driver();
  d.feed(3000, 0.05);                                         // loud fan from the very first frame
  assert.deepEqual(d.types(), []);
  d.feed(600, 0.5); d.feed(700, 0.05);
  assert.deepEqual(d.types(), ['speech_start', 'speech_end']);
});

test('no events while the detector is still learning the room', () => {
  const d = driver();
  d.feed(480, SPEECH);
  assert.deepEqual(d.types(), []);
});

test('talking right from the first frame is still noticed (the learned noise level is capped)', () => {
  const d = driver();
  d.feed(2500, 0.2);
  assert.ok(d.types().includes('speech_start'));
  assert.ok(d.detector.noiseFloor <= 0.03);
});

test('the last level and threshold are exposed for the on-screen meter', () => {
  const d = driver();
  d.feed(600, 0.003); d.feed(100, 0.2);
  assert.ok(Math.abs(d.detector.lastLevel - 0.2) < 1e-6);
  assert.ok(d.detector.lastThreshold >= 0.012 && d.detector.lastThreshold < 0.2);
  d.state.playing = true; d.feed(20, 0.2);
  assert.ok(d.detector.lastThreshold >= 0.012 * 1.8 - 1e-9);   // boosted while the agent talks
});
