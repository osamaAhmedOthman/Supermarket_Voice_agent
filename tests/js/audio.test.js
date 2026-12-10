const test = require('node:test');
const assert = require('node:assert/strict');
const { rms, Resampler, Framer, encodeWav, bytesToBase64, base64ToBytes } = require('../../app/static/js/audio-utils.js');

const sine = (rate, freq, seconds, amplitude = 0.5) =>
  Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => amplitude * Math.sin((2 * Math.PI * freq * i) / rate));

test('rms of silence, a constant and a sine', () => {
  assert.equal(rms(new Float32Array(100)), 0);
  assert.ok(Math.abs(rms(new Float32Array(100).fill(0.5)) - 0.5) < 1e-9);
  assert.ok(Math.abs(rms(sine(16000, 440, 1, 1)) - Math.SQRT1_2) < 0.01);
  assert.equal(rms(new Float32Array(0)), 0);
});

test('48 kHz down to 16 kHz keeps the right length and a constant level', () => {
  const out = new Resampler(48000, 16000).push(new Float32Array(4800).fill(0.25));
  assert.equal(out.length, 1600);
  assert.ok(out.every((x) => Math.abs(x - 0.25) < 1e-6));
});

test('a 440 Hz tone keeps its loudness when down-sampled', () => {
  const out = new Resampler(48000, 16000).push(sine(48000, 440, 1));
  assert.ok(Math.abs(rms(out) - 0.5 * Math.SQRT1_2) < 0.02);
});

test('non-integer ratios (44.1 kHz) work too', () => {
  const out = new Resampler(44100, 16000).push(new Float32Array(44100).fill(0.1));
  assert.ok(Math.abs(out.length - 16000) <= 1);
  assert.ok(out.every((x) => Math.abs(x - 0.1) < 1e-6));
});

test('chunk size does not change the result', () => {
  const input = sine(48000, 300, 0.5);
  const whole = new Resampler(48000, 16000).push(input);
  const parts = new Resampler(48000, 16000);
  const pieces = [];
  for (let i = 0; i < input.length; i += 128) pieces.push(parts.push(input.slice(i, i + 128)));
  const joined = Float32Array.from(pieces.flatMap((p) => Array.from(p)));
  assert.equal(joined.length, whole.length);
  for (let i = 0; i < whole.length; i++) assert.ok(Math.abs(joined[i] - whole[i]) < 1e-5);
});

test('framer returns exact frames and keeps the remainder', () => {
  const framer = new Framer(320);
  assert.equal(framer.push(new Float32Array(100)).length, 0);
  const frames = framer.push(new Float32Array(600));      // 700 samples in total
  assert.equal(frames.length, 2);
  assert.ok(frames.every((f) => f.length === 320));
  assert.equal(framer.push(new Float32Array(200)).length, 0);   // 60 left over + 200 = 260, not enough yet
  assert.equal(framer.push(new Float32Array(60)).length, 1);    // 320: exactly one more
});

test('wav encoding: header fields and sample values', () => {
  const wav = encodeWav(Float32Array.from([0, 1, -1, 0.5]), 16000);
  const view = new DataView(wav.buffer);
  const text = (o, n) => String.fromCharCode(...wav.slice(o, o + n));
  assert.equal(wav.length, 44 + 8);
  assert.equal(text(0, 4), 'RIFF'); assert.equal(text(8, 4), 'WAVE'); assert.equal(text(36, 4), 'data');
  assert.equal(view.getUint32(4, true), 36 + 8);
  assert.equal(view.getUint16(22, true), 1);                 // mono
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), 8);
  assert.deepEqual([44, 46, 48, 50].map((o) => view.getInt16(o, true)), [0, 32767, -32768, 16383]);
});

test('wav clamps samples that are too loud', () => {
  const view = new DataView(encodeWav(Float32Array.from([3, -3]), 16000).buffer);
  assert.equal(view.getInt16(44, true), 32767);
  assert.equal(view.getInt16(46, true), -32768);
});

test('base64 round trip, including data bigger than one chunk', () => {
  const bytes = Uint8Array.from({ length: 100000 }, (_, i) => i % 251);
  assert.deepEqual(base64ToBytes(bytesToBase64(bytes)), bytes);
});
