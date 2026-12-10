/* Plays the agent's sentences as they arrive, back to back, and knows exactly how much of each was heard. */
(function (root) {
  'use strict';

  class ChunkPlayer {
    /** `ctx` is an AudioContext (or a stand-in in tests). `nowMs()` returns a millisecond clock. */
    constructor({ ctx, nowMs = () => performance.now(), onFirstSound = () => {}, onIdle = () => {} }) {
      this.ctx = ctx;
      this.nowMs = nowMs;
      this.onFirstSound = onFirstSound;
      this.onIdle = onIdle;
      this.turn = null;
      this.stoppedTurns = new Set();
      this.chunks = [];           // scheduled chunks of the current turn
      this.pending = new Map();   // decoded but waiting for earlier sentences
      this.nextSeq = 0;
      this.nextStart = 0;
      this.firstSoundReported = false;
    }

    /** True while any sentence is scheduled or playing. */
    isActive() {
      return this.chunks.some((chunk) => chunk.end > this.ctx.currentTime) || this.pending.size > 0;
    }

    async enqueue({ turn, seq, wavBytes }) {
      if (this.stoppedTurns.has(turn) || (this.turn !== null && turn < this.turn)) return; // late chunk of a cancelled turn
      if (turn !== this.turn) this._startTurn(turn);

      const buffer = await this.ctx.decodeAudioData(wavBytes.slice(0).buffer);
      if (this.stoppedTurns.has(turn) || this.turn !== turn) return; // stopped while decoding
      this.pending.set(seq, buffer);
      this._schedule();
    }

    _startTurn(turn) {
      this._silence();
      this.turn = turn;
      this.nextSeq = 0;
      this.firstSoundReported = false;
    }

    _schedule() {
      while (this.pending.has(this.nextSeq)) {
        const seq = this.nextSeq++;
        const buffer = this.pending.get(seq);
        this.pending.delete(seq);

        const source = this.ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(this.ctx.destination);
        const startAt = Math.max(this.ctx.currentTime + 0.03, this.nextStart);
        source.start(startAt);
        this.nextStart = startAt + buffer.duration;
        const chunk = { turn: this.turn, seq, start: startAt, end: this.nextStart, source };
        source.onended = () => { if (!this.isActive()) this.onIdle(); };
        this.chunks.push(chunk);

        if (!this.firstSoundReported) {
          this.firstSoundReported = true;
          this.onFirstSound({ turn: this.turn, atMs: this.nowMs() + (startAt - this.ctx.currentTime) * 1000 });
        }
      }
    }

    /** How much of each sentence of the current turn has been played so far. */
    snapshotPlayed() {
      const now = this.ctx.currentTime;
      return this.chunks.map((chunk) => ({
        seq: chunk.seq,
        fraction: Math.max(0, Math.min(1, (now - chunk.start) / (chunk.end - chunk.start))),
      }));
    }

    /** Stops everything at once and returns what had been played. */
    stopAll() {
      const played = this.snapshotPlayed();
      if (this.turn !== null) this.stoppedTurns.add(this.turn);
      this._silence();
      return played;
    }

    _silence() {
      for (const chunk of this.chunks) {
        chunk.source.onended = null;
        try { chunk.source.stop(); } catch (err) { /* already finished */ }
      }
      this.chunks = [];
      this.pending.clear();
      this.nextStart = 0;
    }
  }

  const api = { ChunkPlayer };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FreshMartPlayer = api;
})(typeof window !== 'undefined' ? window : globalThis);
