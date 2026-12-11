/* Voice activity detection: cuts the microphone stream into spoken chunks, and spots interruptions.
 *
 * It only knows about loudness. Whether the customer has really finished a sentence is decided
 * on the server from the words (app/turn/detector.py). So the silence here is kept short.
 */
(function (root) {
  'use strict';
  const { rms } = (typeof require !== 'undefined' && typeof module !== 'undefined') ? require('./audio-utils.js') : root.FreshMartAudio;

  const DEFAULTS = {
    frameMs: 20,
    silenceMs: 500,        // quiet this long ends a chunk
    minSpeechMs: 120,      // louder than this long starts one (ignores clicks)
    minUtteranceMs: 200,   // chunks with less speech than this are thrown away
    preRollMs: 300,        // audio kept from before the speech started, so the first syllable survives
    trailingKeepMs: 200,   // quiet kept after the last speech
    bargeInMs: 250,        // speech this long, while the agent is talking, counts as an interruption
    maxUtteranceMs: 15000,
    minThreshold: 0.012,   // never treat anything quieter than this (RMS) as speech
    speechFactor: 3.0,     // speech must be this many times louder than the background noise
    playingFactor: 1.8,    // ...and louder still while the agent is talking (its voice leaks into the mic)
    noiseSmoothing: 0.05,
    calibrationMs: 500,    // at the start, just listen to the room to learn how noisy it is
    maxNoiseFloor: 0.03,   // never learn a floor above this, so speaking right at the start still gets noticed
  };

  class SpeechDetector {
    constructor(options = {}) {
      this.cfg = Object.assign({}, DEFAULTS, options);
      this.noiseFloor = 0.004;
      this.lastLevel = 0;       // for the on-screen microphone meter
      this.lastThreshold = 0;
      this.calibratedMs = 0;
      this._resetUtterance();
      this.preRoll = [];
    }

    _resetUtterance() {
      this.inSpeech = false;
      this.candidateMs = 0;
      this.speechMs = 0;
      this.silenceMs = 0;
      this.frames = [];
      this.lastSpeechIndex = -1;
      this.lastSpeechAt = 0;
      this.bargeInSent = false;
      this.startedWhilePlaying = false;
    }

    threshold(playing) {
      const base = Math.max(this.cfg.minThreshold, this.noiseFloor * this.cfg.speechFactor);
      return playing ? base * this.cfg.playingFactor : base;
    }

    /** Feed one frame. Returns a list of events: speech_start, barge_in, speech_end, speech_discarded. */
    process(frame, nowMs, playing = false) {
      const cfg = this.cfg;
      const level = rms(frame);
      const events = [];
      this.lastLevel = level;
      this.lastThreshold = this.threshold(playing);

      if (this.calibratedMs < cfg.calibrationMs) {
        // A fan or street noise must not be mistaken for speech just because it is louder than a quiet room.
        this.noiseFloor = Math.min(cfg.maxNoiseFloor, this.calibratedMs === 0 ? level : this.noiseFloor + 0.2 * (level - this.noiseFloor));
        this.calibratedMs += cfg.frameMs;
        this.preRoll.push(frame);
        while (this.preRoll.length > Math.ceil(cfg.preRollMs / cfg.frameMs)) this.preRoll.shift();
        return events;
      }

      const isSpeech = level > this.threshold(playing);

      if (!this.inSpeech) {
        this.preRoll.push(frame);
        const keep = Math.ceil(cfg.preRollMs / cfg.frameMs);
        while (this.preRoll.length > keep) this.preRoll.shift();

        if (isSpeech) {
          this.candidateMs += cfg.frameMs;
        } else {
          this.candidateMs = 0;
          if (!playing) this.noiseFloor = Math.min(cfg.maxNoiseFloor, this.noiseFloor + cfg.noiseSmoothing * (level - this.noiseFloor));
        }
        if (this.candidateMs >= cfg.minSpeechMs) {
          this.inSpeech = true;
          this.startedWhilePlaying = playing;
          this.frames = this.preRoll.slice();
          this.lastSpeechIndex = this.frames.length - 1;
          this.lastSpeechAt = nowMs;
          this.speechMs = this.candidateMs;
          this.silenceMs = 0;
          events.push({ type: 'speech_start', playing });
        }
        return events;
      }

      this.frames.push(frame);
      if (isSpeech) {
        this.silenceMs = 0;
        this.speechMs += cfg.frameMs;
        this.lastSpeechIndex = this.frames.length - 1;
        this.lastSpeechAt = nowMs;
      } else {
        this.silenceMs += cfg.frameMs;
      }

      if (playing && !this.bargeInSent && this.speechMs >= cfg.bargeInMs) {
        this.bargeInSent = true;
        events.push({ type: 'barge_in' });
      }

      const tooLong = this.frames.length * cfg.frameMs >= cfg.maxUtteranceMs;
      if (this.silenceMs >= cfg.silenceMs || tooLong) {
        events.push(this._finish());
      }
      return events;
    }

    _finish() {
      const cfg = this.cfg;
      // Started while the agent was talking but never became a real interruption: a cough, a click.
      const noise = (this.startedWhilePlaying && !this.bargeInSent) || this.speechMs < cfg.minUtteranceMs;
      let event;
      if (noise) {
        event = { type: 'speech_discarded', speechMs: this.speechMs };
      } else {
        const keepFrames = Math.ceil(cfg.trailingKeepMs / cfg.frameMs);
        const used = this.frames.slice(0, Math.min(this.frames.length, this.lastSpeechIndex + 1 + keepFrames));
        const samples = new Float32Array(used.length * (used[0] ? used[0].length : 0));
        used.forEach((f, i) => samples.set(f, i * f.length));
        event = { type: 'speech_end', samples, durationMs: used.length * cfg.frameMs, speechMs: this.speechMs, lastSpeechAtMs: this.lastSpeechAt };
      }
      this._resetUtterance();
      this.preRoll = [];
      return event;
    }
  }

  const api = { SpeechDetector, DEFAULTS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FreshMartVAD = api;
})(typeof window !== 'undefined' ? window : globalThis);
