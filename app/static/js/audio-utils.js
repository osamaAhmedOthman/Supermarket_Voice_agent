/* Small audio helpers, pure functions so they can be tested without a microphone. */
(function (root) {
  'use strict';

  /** Root-mean-square level of a frame (0..1). */
  function rms(frame) {
    let sum = 0;
    for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
    return frame.length ? Math.sqrt(sum / frame.length) : 0;
  }

  /**
   * Streaming down-sampler (48 kHz -> 16 kHz and so on). Each output sample is the average of the input
   * window it covers, which doubles as a cheap low-pass filter. Input can arrive in any chunk size.
   */
  class Resampler {
    constructor(inRate, outRate) {
      this.ratio = inRate / outRate;
      this.buffer = new Float32Array(0);
      this.start = 0; // where the next output window starts, in samples from the start of `buffer`
    }

    push(input) {
      const merged = new Float32Array(this.buffer.length + input.length);
      merged.set(this.buffer);
      merged.set(input, this.buffer.length);
      const out = [];
      let start = this.start;
      while (start + this.ratio <= merged.length) {
        const end = start + this.ratio;
        let sum = 0;
        for (let i = Math.floor(start); i < Math.ceil(end); i++) {
          const overlap = Math.min(end, i + 1) - Math.max(start, i);
          sum += merged[i] * overlap;
        }
        out.push(sum / this.ratio);
        start = end;
      }
      const consumed = Math.floor(start);
      this.buffer = merged.slice(consumed);
      this.start = start - consumed;
      return Float32Array.from(out);
    }
  }

  /** Collects samples and hands them back in frames of exactly `size` samples. */
  class Framer {
    constructor(size) {
      this.size = size;
      this.buffer = new Float32Array(0);
    }

    push(samples) {
      const merged = new Float32Array(this.buffer.length + samples.length);
      merged.set(this.buffer);
      merged.set(samples, this.buffer.length);
      const frames = [];
      let offset = 0;
      while (offset + this.size <= merged.length) {
        frames.push(merged.slice(offset, offset + this.size));
        offset += this.size;
      }
      this.buffer = merged.slice(offset);
      return frames;
    }
  }

  /** 16-bit mono PCM WAV file bytes. */
  function encodeWav(samples, sampleRate) {
    const bytes = new Uint8Array(44 + samples.length * 2);
    const view = new DataView(bytes.buffer);
    const writeText = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
    writeText(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeText(8, 'WAVE');
    writeText(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);            // PCM
    view.setUint16(22, 1, true);            // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeText(36, 'data');
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    }
    return bytes;
  }

  function bytesToBase64(bytes) {
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(binary);
  }

  function base64ToBytes(text) {
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }

  const api = { rms, Resampler, Framer, encodeWav, bytesToBase64, base64ToBytes };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FreshMartAudio = api;
})(typeof window !== 'undefined' ? window : globalThis);
