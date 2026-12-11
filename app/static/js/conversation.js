/* Hands-free conversation: listens all the time, sends what you say when you pause, plays the answer
 * sentence by sentence, and stops talking the moment you talk over it.
 *
 * Messages with the server are described in app/conversation.py. This file has three parts:
 *   LiveConversation  the logic (no DOM, so it can be tested with fakes)
 *   createDomUi       draws the chat bubbles and the status line
 *   init              wires it to the real microphone, WebSocket and page
 */
(function (root) {
  'use strict';
  const node = typeof module !== 'undefined' && module.exports;
  const Audio16 = node ? require('./audio-utils.js') : root.FreshMartAudio;
  const { SpeechDetector } = node ? require('./vad.js') : root.FreshMartVAD;
  const { ChunkPlayer } = node ? require('./player.js') : root.FreshMartPlayer;
  const SAMPLE_RATE = 16000;

  const STATUS = {
    connecting: 'Connecting...',
    listening: 'Listening... just talk.',
    hearing: 'Hearing you...',
    thinking: 'Thinking...',
    speaking: 'Speaking... talk to interrupt.',
  };

  class LiveConversation {
    constructor({ ui, createSocket, createCapture, createPlayer, now = () => performance.now() }) {
      Object.assign(this, { ui, createSocket, createCapture, createPlayer, now });
      this.mode = 'off';
      this.socket = null;
      this.capture = null;
      this.player = null;
      this.detector = null;
      this.turnActive = false;
      this.lastSpeechEndAt = 0;
      this.utteranceCounter = 0;
      this._ready = null;
    }

    get isOn() { return this.mode !== 'off'; }

    async start() {
      if (this.isOn) return;
      this._setMode('connecting');
      try {
        this.player = this.createPlayer({
          onFirstSound: (event) => this._onFirstSound(event),
          onIdle: () => { if (!this.turnActive) this._setMode('listening'); },
        });
        const ready = new Promise((resolve, reject) => {
          this._ready = { resolve, reject, timer: setTimeout(() => reject(new Error('the server did not answer')), 8000) };
        });
        this.socket = this.createSocket();
        this.socket.onmessage = (event) => this._onMessage(JSON.parse(event.data));
        this.socket.onclose = () => this._onSocketClosed();
        this.socket.onerror = () => {};
        await ready;
        this.capture = await this.createCapture((frame, nowMs) => this._onFrame(frame, nowMs));
        this._setMode('listening');
      } catch (err) {
        this.ui.setStatus('Could not start the conversation: ' + err.message, true);
        await this.stop(true);
      }
    }

    async stop(keepStatus = false) {
      if (this._ready) { clearTimeout(this._ready.timer); this._ready = null; }
      const { capture, player, socket } = this;
      this.capture = this.player = this.socket = this.detector = null;
      this.turnActive = false;
      if (capture) { try { capture.stop(); } catch (err) { /* already stopped */ } }
      if (player) player.stopAll();
      if (socket) { socket.onclose = null; try { socket.close(); } catch (err) { /* already closed */ } }
      this._setMode('off');
      if (!keepStatus) this.ui.setStatus('Ready.');
    }

    reset() {
      if (this.player) this.player.stopAll();
      this.turnActive = false;
      this._send({ type: 'reset' });
    }

    // ------------------------------------------------------------------ microphone side
    _onFrame(frame, nowMs) {
      if (!this.detector || !this.isOn) return;
      const events = this.detector.process(frame, nowMs, this.player.isActive());
      this._frames = (this._frames || 0) + 1;
      if (this._frames % 3 === 0) this.ui.setLevel(this.detector.lastLevel, this.detector.lastThreshold);   // every 60 ms is plenty
      for (const event of events) {
        if (event.type === 'speech_start') this._setMode('hearing');
        else if (event.type === 'barge_in') this._bargeIn();
        else if (event.type === 'speech_end') this._sendUtterance(event);
        else if (event.type === 'speech_discarded') this._setMode(this._idleMode());
      }
    }

    _bargeIn() {
      const played = this.player.stopAll();          // silence first, ask questions later
      this._send({ type: 'barge_in', played });
    }

    _sendUtterance(event) {
      this.lastSpeechEndAt = event.lastSpeechAtMs;
      this.turnActive = true;
      this._setMode('thinking');
      this._send({
        type: 'utterance', id: ++this.utteranceCounter, filename: 'utterance.wav',
        audio_b64: Audio16.bytesToBase64(Audio16.encodeWav(event.samples, SAMPLE_RATE)),
        played: this.player.snapshotPlayed(),
      });
    }

    _idleMode() {
      if (this.player && this.player.isActive()) return 'speaking';
      return this.turnActive ? 'thinking' : 'listening';
    }

    // ------------------------------------------------------------------ server side
    _onMessage(message) {
      switch (message.type) {
        case 'ready':
          this.detector = new SpeechDetector({ silenceMs: message.vad_silence_ms, bargeInMs: message.barge_in_ms });
          if (this._ready) { clearTimeout(this._ready.timer); this._ready.resolve(); this._ready = null; }
          break;
        case 'transcript':
          this.ui.showUserText(message.combined, true);
          break;
        case 'turn_decision':
          if (message.complete) this.ui.finalizeUserBubble();
          break;
        case 'listening_more':
          this.ui.showUserText(message.text + ' ...', true);
          this.turnActive = false;
          this._setMode('listening');
          this.ui.setStatus('Take your time, I am waiting for you to finish...');
          break;
        case 'no_speech':
          this.turnActive = false;
          this._setMode(this._idleMode());
          this.ui.setStatus('I did not catch that.');
          break;
        case 'audio':
          this.turnActive = true;
          this.ui.finalizeUserBubble();
          this.ui.appendAgentText(message.turn, message.text);
          this.player.enqueue({ turn: message.turn, seq: message.seq, wavBytes: Audio16.base64ToBytes(message.audio_b64) })
            .catch((err) => this.ui.setStatus('Could not play the answer: ' + err.message, true));
          this._setMode('speaking');
          break;
        case 'turn_done':
          this.turnActive = false;
          this.ui.finishAgentBubble(message.turn, message.spoken_text, message.interrupted);
          this.ui.showTimings(message.timings, message.interrupted);
          this._setMode(this._idleMode());
          if (message.error) this.ui.setStatus('Note: ' + message.error, true);
          break;
        case 'error':
          this.turnActive = false;
          this._setMode(this._idleMode());                    // first the mode (it rewrites the status line)...
          this.ui.setStatus(message.stage + ': ' + message.message, true);   // ...then the error on top
          break;
        case 'reset_done':
          this.ui.clearChat();
          break;
        default:
          break; // pong and anything newer
      }
    }

    _onFirstSound({ turn, atMs }) {
      const perceived = Math.round(atMs - this.lastSpeechEndAt);  // from your last word to the first sound
      this._send({ type: 'metrics', turn, perceived_ms: perceived });
      this.ui.showPerceived(perceived);
    }

    _onSocketClosed() {
      if (!this.isOn) return;
      this.ui.setStatus('The connection to the server was lost.', true);
      this.stop(true);
    }

    _send(message) {
      if (this.socket && this.socket.readyState === 1) this.socket.send(JSON.stringify(message));
    }

    _setMode(mode) {
      this.mode = mode;
      this.ui.setMode(mode, STATUS[mode]);
    }
  }

  // ---------------------------------------------------------------------------------- page drawing
  function createDomUi({ doc, chatEl, statusEl, liveBtn, recordBtn, timingsBox, timingsSummary, meterFill, meterMark }) {
    let userBubble = null;
    const agentBubbles = new Map();   // turn -> { el, heard, full }
    let lastTimings = '';

    const emptyState = () => {
      const el = doc.createElement('div');
      el.className = 'empty';
      el.textContent = 'Press Start conversation and just talk, for example "Do you have Pepsi?".';
      chatEl.replaceChildren(el);
    };
    const scroll = () => { chatEl.scrollTop = chatEl.scrollHeight; };
    const addBubble = (className) => {
      const empty = chatEl.querySelector('.empty');
      if (empty) empty.remove();
      const el = doc.createElement('div');
      el.className = 'msg ' + className;
      chatEl.appendChild(el);
      return el;
    };

    return {
      setMode(mode, text) {
        const on = mode !== 'off';
        doc.body.dataset.live = mode;
        liveBtn.textContent = on ? 'Stop conversation' : 'Start conversation';
        liveBtn.classList.toggle('on', on);
        recordBtn.disabled = on;
        if (text) this.setStatus(text);
      },
      setLevel(level, threshold) {
        if (!meterFill) return;
        const scale = (value) => Math.min(100, Math.sqrt(value / 0.25) * 100);   // square root: quiet sounds stay visible
        meterFill.style.width = scale(level) + '%';
        meterFill.classList.toggle('hot', level > threshold);
        if (meterMark) meterMark.style.left = scale(threshold) + '%';
      },
      setStatus(text, isError = false) {
        statusEl.textContent = text;
        statusEl.classList.toggle('error', isError);
      },
      showUserText(text, pending) {
        if (!userBubble) userBubble = addBubble('user');
        userBubble.classList.toggle('pending', pending);
        userBubble.textContent = text;
        scroll();
      },
      finalizeUserBubble() {
        if (userBubble) userBubble.classList.remove('pending');
        userBubble = null;
      },
      appendAgentText(turn, text) {
        let bubble = agentBubbles.get(turn);
        if (!bubble) {
          const el = addBubble('agent');
          const heard = doc.createElement('span');
          heard.className = 'heard';
          el.appendChild(heard);
          bubble = { el, heard, full: '' };
          agentBubbles.set(turn, bubble);
        }
        bubble.full = bubble.full ? bubble.full + ' ' + text : text;
        bubble.heard.textContent = bubble.full;
        scroll();
      },
      finishAgentBubble(turn, spokenText, interrupted) {
        const bubble = agentBubbles.get(turn);
        if (!bubble || !interrupted) return;
        const heard = (spokenText || '').replace(/\s*\u2026$/, '');
        bubble.el.classList.add('interrupted');
        if (!heard) { bubble.heard.textContent = ''; }
        else bubble.heard.textContent = heard;
        if (bubble.full.startsWith(heard)) {
          const rest = doc.createElement('span');
          rest.className = 'unheard';
          rest.textContent = bubble.full.slice(heard.length);
          bubble.el.appendChild(rest);
        }
      },
      showTimings(timings, interrupted) {
        const parts = ['speech-to-text ' + timings.stt_ms + ' ms', 'turn check ' + timings.detect_ms + ' ms'];
        if (timings.first_audio_ms !== null && timings.first_audio_ms !== undefined) parts.push('first audio ' + timings.first_audio_ms + ' ms');
        parts.push('total ' + timings.total_ms + ' ms');
        lastTimings = 'Last turn' + (interrupted ? ' (interrupted)' : '') + ': ' + parts.join(' \u00b7 ');
        timingsSummary.textContent = lastTimings;
        timingsBox.hidden = false;
      },
      showPerceived(ms) {
        timingsSummary.textContent = lastTimings + ' \u00b7 you waited ' + ms + ' ms';
        timingsBox.hidden = false;
      },
      clearChat() {
        userBubble = null;
        agentBubbles.clear();
        emptyState();
        timingsBox.hidden = true;
      },
    };
  }

  // ---------------------------------------------------------------------------------- the real thing
  async function createBrowserCapture(onFrame) {
    // Open the page with ?mic=raw to switch off the browser's own noise suppression, echo cancellation and
    // automatic gain. They help with speakers and hurt with some microphones: try both and compare the transcripts.
    const raw = new URLSearchParams(location.search).get('mic') === 'raw';
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: !raw, noiseSuppression: !raw, autoGainControl: !raw },
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    try {
      await ctx.audioWorklet.addModule('/static/js/worklet.js');
    } catch (err) {
      stream.getTracks().forEach((track) => track.stop());
      throw err;
    }
    const source = ctx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(ctx, 'capture-processor');
    const resampler = new Audio16.Resampler(ctx.sampleRate, SAMPLE_RATE);
    const framer = new Audio16.Framer(SAMPLE_RATE / 50);          // 20 ms frames
    worklet.port.onmessage = (event) => {
      for (const frame of framer.push(resampler.push(event.data))) onFrame(frame, performance.now());
    };
    const mute = ctx.createGain();                                // keeps the worklet running without playing the mic back
    mute.gain.value = 0;
    source.connect(worklet);
    worklet.connect(mute);
    mute.connect(ctx.destination);
    return {
      stop() {
        worklet.port.onmessage = null;
        source.disconnect();
        worklet.disconnect();
        stream.getTracks().forEach((track) => track.stop());
        ctx.close();
      },
    };
  }

  function init() {
    const liveBtn = document.getElementById('live');
    if (!liveBtn) return;
    const ui = createDomUi({
      doc: document,
      chatEl: document.getElementById('chat'),
      statusEl: document.getElementById('status'),
      liveBtn,
      recordBtn: document.getElementById('record'),
      timingsBox: document.getElementById('timings-box'),
      timingsSummary: document.getElementById('timings-summary'),
      meterFill: document.getElementById('meter-fill'),
      meterMark: document.getElementById('meter-mark'),
    });

    const supported = window.WebSocket && window.AudioWorkletNode && navigator.mediaDevices;
    if (!supported) {
      liveBtn.disabled = true;
      liveBtn.title = 'This browser cannot do hands-free mode. Use a recent Chrome, Edge or Firefox.';
      return;
    }

    let playbackContext = null;
    const conversation = new LiveConversation({
      ui,
      createSocket: () => new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/conversation'),
      createCapture: createBrowserCapture,
      createPlayer: (callbacks) => {
        playbackContext = playbackContext || new (window.AudioContext || window.webkitAudioContext)();
        playbackContext.resume();                                 // allowed: we are inside the click that started the conversation
        return new ChunkPlayer({ ctx: playbackContext, ...callbacks });
      },
    });
    liveBtn.addEventListener('click', () => { if (conversation.isOn) conversation.stop(); else conversation.start(); });
    document.getElementById('reset').addEventListener('click', () => { if (conversation.isOn) conversation.reset(); });
    window.freshmartConversation = conversation;
  }

  const api = { LiveConversation, createDomUi, STATUS };
  if (node) module.exports = api;
  else {
    root.FreshMartLive = api;
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
  }
})(typeof window !== 'undefined' ? window : globalThis);
