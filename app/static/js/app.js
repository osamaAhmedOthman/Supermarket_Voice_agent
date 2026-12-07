/* Voice side of the page: record, send to /api/voice, show the conversation, play the answer. */
(() => {
  const recordBtn = document.getElementById('record');
  const resetBtn = document.getElementById('reset');
  const statusEl = document.getElementById('status');
  const chatEl = document.getElementById('chat');
  const timingsBox = document.getElementById('timings-box');
  const timingsSummary = document.getElementById('timings-summary');
  const timingsEl = document.getElementById('timings');
  const player = document.getElementById('player');
  const layout = document.getElementById('layout');
  const tabs = document.querySelectorAll('.tab');

  const MIN_RECORDING_MS = 400;
  let stream = null;
  let recorder = null;
  let chunks = [];
  let recordingStartedAt = 0;
  let stopPressedAt = 0;
  let state = 'idle'; // idle | recording | processing

  const setStatus = (text, isError = false) => {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', isError);
  };

  const showEmptyState = () => {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'Press Record and ask about a product, for example "Do you have Pepsi?". Space also starts and stops.';
    chatEl.replaceChildren(empty);
  };

  const scrollChatToEnd = () => { chatEl.scrollTop = chatEl.scrollHeight; };

  const addMessage = (kind, text) => {
    const empty = chatEl.querySelector('.empty');
    if (empty) empty.remove();
    const el = document.createElement('div');
    el.className = 'msg ' + kind;
    el.textContent = text;
    chatEl.appendChild(el);
    scrollChatToEnd();
  };

  const pickMimeType = () => {
    const options = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
    return options.find((type) => window.MediaRecorder && MediaRecorder.isTypeSupported(type)) || '';
  };
  const extensionFor = (mime) => (mime.includes('ogg') ? 'ogg' : mime.includes('mp4') ? 'm4a' : 'webm');

  const setState = (next) => {
    state = next;
    recordBtn.classList.toggle('recording', next === 'recording');
    recordBtn.textContent = next === 'recording' ? 'Stop' : 'Record';
    recordBtn.disabled = next === 'processing';
  };

  async function startRecording() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
    } catch (err) {
      setStatus('Microphone not available: ' + err.message, true);
      return;
    }
    const mimeType = pickMimeType();
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    chunks = [];
    recorder.ondataavailable = (event) => { if (event.data.size > 0) chunks.push(event.data); };
    recorder.onstop = () => handleRecordingStopped(recorder.mimeType || mimeType || 'audio/webm');
    recorder.start();
    recordingStartedAt = performance.now();
    setState('recording');
    setStatus('Listening... press Stop when you are done.');
  }

  function stopRecording() {
    stopPressedAt = performance.now();
    setState('processing');
    setStatus('Thinking...');
    recorder.stop();
    stream.getTracks().forEach((track) => track.stop());
  }

  async function handleRecordingStopped(mimeType) {
    if (performance.now() - recordingStartedAt < MIN_RECORDING_MS) {
      setState('idle');
      setStatus('That was too short. Press Record and speak a little longer.', true);
      return;
    }
    const blob = new Blob(chunks, { type: mimeType });
    const form = new FormData();
    form.append('audio', blob, 'recording.' + extensionFor(mimeType));

    let data;
    try {
      const response = await fetch('/api/voice', { method: 'POST', body: form });
      data = await response.json();
      if (!response.ok) {
        const detail = data.message || data.detail || response.statusText;
        throw new Error((data.error ? data.error + ': ' : '') + detail);
      }
    } catch (err) {
      setState('idle');
      setStatus('Something went wrong: ' + err.message, true);
      return;
    }

    if (data.transcript) addMessage('user', data.transcript);
    else addMessage('note', '(no speech detected)');
    addMessage('agent', data.answer);
    renderTimings(data, null);
    if (data.error) setStatus('Note: ' + data.error, true);
    else setStatus('Ready.');
    setState('idle');

    if (data.audio_b64) playAnswer(data);
  }

  function playAnswer(data) {
    player.src = 'data:' + data.audio_mime + ';base64,' + data.audio_b64;
    player.hidden = false;
    player.onplaying = () => {
      player.onplaying = null; // report only the first sound of each answer
      const perceived = performance.now() - stopPressedAt; // what the user actually waited
      renderTimings(data, perceived);
      fetch('/api/client-timing', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ request_id: data.request_id, perceived_ms: perceived }),
      }).catch(() => {});
    };
    player.play().catch(() => setStatus('Press play on the audio bar to hear the answer.', true));
  }

  function renderTimings(data, perceivedMs) {
    const t = data.timings;
    let summary = 'Last answer: speech-to-text ' + t.stt_ms + ' ms \u00b7 agent ' + t.agent_ms + ' ms \u00b7 text-to-speech ' + t.tts_ms + ' ms';
    if (perceivedMs !== null) summary += ' \u00b7 you waited ' + Math.round(perceivedMs) + ' ms';
    timingsSummary.textContent = summary;

    const rows = [
      ['Speech-to-text', t.stt_ms + ' ms'],
      ['Agent total', t.agent_ms + ' ms'],
      ['  LLM calls', t.llm_ms.length ? t.llm_ms.join(' + ') + ' ms' : '-'],
      ['  Tool calls', t.tool_ms.length ? t.tool_ms.join(' + ') + ' ms' : '-'],
      ['Text-to-speech', t.tts_ms + ' ms (' + t.audio_seconds + ' s of audio)'],
      ['Server total', t.server_total_ms + ' ms'],
    ];
    if (data.tool_calls.length) {
      rows.push(['Tools used', data.tool_calls.map((c) => c.name + '(' + JSON.stringify(c.arguments) + ')').join(', ')]);
    }
    if (perceivedMs !== null) rows.push(['You waited (Stop to sound)', Math.round(perceivedMs) + ' ms']);

    timingsEl.replaceChildren();
    rows.forEach(([label, value]) => {
      const tr = document.createElement('tr');
      if (label.startsWith('You waited')) tr.className = 'perceived';
      const left = document.createElement('td');
      const right = document.createElement('td');
      left.textContent = label;
      right.textContent = value;
      tr.append(left, right);
      timingsEl.appendChild(tr);
    });
    timingsBox.hidden = false;
  }

  recordBtn.addEventListener('click', () => {
    if (state === 'idle') startRecording();
    else if (state === 'recording') stopRecording();
  });

  resetBtn.addEventListener('click', async () => {
    try { await fetch('/api/reset', { method: 'POST' }); } catch (err) { /* ignore */ }
    showEmptyState();
    timingsBox.hidden = true;
    player.hidden = true;
    player.removeAttribute('src');
    setStatus('New conversation started.');
  });

  document.addEventListener('keydown', (event) => {
    const target = event.target;
    const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA');
    if (event.code === 'Space' && !typing && target.tagName !== 'BUTTON') {
      event.preventDefault();
      recordBtn.click();
    }
  });

  tabs.forEach((tab) => tab.addEventListener('click', () => {
    layout.dataset.view = tab.dataset.view;
    tabs.forEach((other) => other.classList.toggle('active', other === tab));
  }));

  showEmptyState();
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    recordBtn.disabled = true;
    setStatus('This browser cannot record audio. Use a recent Chrome, Edge or Firefox on http://localhost.', true);
  }
})();
