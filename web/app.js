const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const LARGE_CORPUS_THRESHOLD = 2 * 1024 * 1024;
const state = {
  checkpoints: [],
  activeJobs: new Set(),
  corpusUploadId: null,
  corpusFileName: '',
  corpusFileSize: 0,
};

function toast(message, error = false) {
  const element = $('#toast');
  element.textContent = message;
  element.className = `toast show${error ? ' error' : ''}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.className = 'toast', 3500);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body ? { 'Content-Type': 'application/json' } : {},
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function numberValue(id) { return Number($(id).value); }

function switchView(name) {
  $$('.nav-item').forEach(item => item.classList.toggle('active', item.dataset.view === name));
  $$('.view').forEach(view => view.classList.toggle('active', view.id === `view-${name}`));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function refreshSystem() {
  try {
    const system = await api('/api/system');
    $('#runtime-device').textContent = system.runtime_label;
    $('#torch-version').textContent = `PyTorch ${system.torch_version}`;
    applyCheckpoints(system.checkpoints);
  } catch (error) {
    toast(error.message, true);
  }
}

function applyCheckpoints(checkpoints) {
  state.checkpoints = checkpoints;
  $('#checkpoint-count').textContent = checkpoints.length;
  ['#generate-checkpoint', '#benchmark-checkpoint'].forEach(id => {
    const select = $(id);
    const selected = select.value;
    select.innerHTML = '';
    if (!checkpoints.length) {
      select.add(new Option('Train a checkpoint first', ''));
      select.disabled = true;
    } else {
      checkpoints.forEach(checkpoint => select.add(new Option(checkpoint.name, checkpoint.path)));
      select.disabled = false;
      if (checkpoints.some(checkpoint => checkpoint.path === selected)) select.value = selected;
    }
  });
}

async function launchJob(endpoint, payload, onUpdate, onComplete, button) {
  button.disabled = true;
  let jobId;
  try {
    ({ job_id: jobId } = await api(endpoint, { method: 'POST', body: JSON.stringify(payload) }));
    state.activeJobs.add(jobId);
    while (state.activeJobs.has(jobId)) {
      const job = await api(`/api/jobs/${jobId}`);
      onUpdate?.(job);
      if (job.status === 'complete') {
        state.activeJobs.delete(jobId);
        onComplete(job.result);
        break;
      }
      if (job.status === 'failed') throw new Error(job.message);
      await new Promise(resolve => setTimeout(resolve, 450));
    }
  } catch (error) {
    if (jobId) state.activeJobs.delete(jobId);
    toast(error.message, true);
    onUpdate?.({ status: 'failed', message: error.message, progress: 0 });
  } finally {
    button.disabled = false;
  }
}

async function loadDemo() {
  try {
    const data = await api('/api/demo-corpus');
    clearStagedCorpus();
    setFileStatus();
    $('#corpus').value = data.corpus;
    updateCorpusCount();
    toast('Demo corpus loaded');
  } catch (error) { toast(error.message, true); }
}

function updateCorpusCount() {
  if (state.corpusUploadId) {
    $('#corpus-count').textContent = `${state.corpusFileName} · ${formatBytes(state.corpusFileSize)} · file-backed`;
  } else {
    $('#corpus-count').textContent = `${$('#corpus').value.length.toLocaleString()} characters`;
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setFileStatus(status = 'idle', title = 'Drop a text file', detail = 'or click to browse') {
  const drop = $('#corpus-file-drop');
  const icons = { idle: '↑', loading: '…', success: '✓', error: '!' };
  drop.classList.remove('loading', 'success', 'error');
  if (status !== 'idle') drop.classList.add(status);
  $('#corpus-file-icon').textContent = icons[status];
  $('#corpus-file-title').textContent = title;
  $('#corpus-file-detail').textContent = detail;
}

function clearStagedCorpus() {
  state.corpusUploadId = null;
  state.corpusFileName = '';
  state.corpusFileSize = 0;
  $('#corpus').disabled = false;
  $('#corpus').placeholder = 'Paste your training text here…';
}

async function stageLargeCorpus(file) {
  const response = await fetch('/api/corpus-upload', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Filename': encodeURIComponent(file.name),
    },
    body: file,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Upload failed (${response.status})`);
  state.corpusUploadId = data.upload_id;
  state.corpusFileName = data.name;
  state.corpusFileSize = data.size_bytes;
  $('#corpus').value = '';
  $('#corpus').disabled = true;
  $('#corpus').placeholder = 'Large corpus staged outside browser memory';
  updateCorpusCount();
}

function setTrainingJobState(status) {
  const panel = $('#train-job');
  const icons = { running: '↻', complete: '✓', failed: '!' };
  panel.classList.remove('running', 'complete', 'failed');
  panel.classList.add(status);
  $('#train-job-icon').textContent = icons[status];
}

function startTraining() {
  const button = $('#train-button');
  const panel = $('#train-job');
  panel.classList.remove('hidden');
  setTrainingJobState('running');
  $('#train-job-title').textContent = 'Training model';
  $('#train-job-message').textContent = 'Preparing the experiment…';
  $('#train-progress').style.width = '0%';
  const payload = {
    corpus: state.corpusUploadId ? '' : $('#corpus').value,
    name: $('#model-name').value,
    steps: numberValue('#steps'),
    batch_size: numberValue('#batch-size'),
    context_length: numberValue('#context-length'),
    embedding_dim: numberValue('#embedding-dim'),
    num_heads: numberValue('#num-heads'),
    num_layers: numberValue('#num-layers'),
    learning_rate: numberValue('#learning-rate'),
    seed: numberValue('#seed'),
    eval_interval: Math.max(1, Math.round(numberValue('#steps') / 10)),
    eval_batches: 3,
  };
  if (state.corpusUploadId) payload.corpus_upload_id = state.corpusUploadId;
  launchJob('/api/train', payload, job => {
    $('#train-progress').style.width = `${Math.round((job.progress || 0) * 100)}%`;
    $('#train-job-message').textContent = job.message;
    if (job.status === 'failed') {
      setTrainingJobState('failed');
      $('#train-job-title').textContent = 'Training failed';
    }
    if (job.metrics) {
      $('#train-loss').textContent = Number(job.metrics.train_loss).toFixed(4);
      $('#validation-loss').textContent = Number(job.metrics.validation_loss).toFixed(4);
    }
  }, async result => {
    setTrainingJobState('complete');
    $('#train-job-title').textContent = 'Checkpoint ready';
    $('#train-job-message').textContent = result.checkpoint;
    toast('Training complete — checkpoint saved');
    if (state.corpusUploadId) {
      clearStagedCorpus();
      $('#corpus-file').value = '';
      setFileStatus();
      updateCorpusCount();
    }
    await refreshSystem();
  }, button);
}

function startGeneration() {
  const button = $('#generate-button');
  const output = $('#generated-output');
  output.classList.add('empty');
  output.textContent = 'Generating…';
  $('#generation-status').textContent = 'Model running';
  launchJob('/api/generate', {
    checkpoint: $('#generate-checkpoint').value,
    prompt: $('#prompt').value,
    max_new_tokens: numberValue('#new-tokens'),
    temperature: numberValue('#temperature'),
    top_k: $('#top-k').value,
    use_cache: $('#use-cache').checked,
    seed: numberValue('#seed'),
  }, job => $('#generation-status').textContent = job.message, result => {
    output.classList.remove('empty');
    output.textContent = result.text;
    $('#generation-status').textContent = `Complete · ${result.device}`;
    $('#generation-count').textContent = `${result.characters} characters`;
    toast('Completion generated');
  }, button);
}

function renderBenchmark(result) {
  $('#speedup-value').textContent = `${result.speedup.toFixed(2)}×`;
  $('#benchmark-device').textContent = `${result.device.toUpperCase()} · ${result.parameter_count.toLocaleString()} parameters`;
  $('#uncached-latency').textContent = `${result.uncached.median_latency_ms.toFixed(2)} ms`;
  $('#cached-latency').textContent = `${result.cached.median_latency_ms.toFixed(2)} ms`;
  $('#uncached-throughput').textContent = `${result.uncached.tokens_per_second.toLocaleString()} tok/s · ${result.uncached.median_prefill_ms.toFixed(1)} ms prefill · ${result.uncached.median_decode_ms.toFixed(1)} ms decode`;
  $('#cached-throughput').textContent = `${result.cached.tokens_per_second.toLocaleString()} tok/s · ${result.cached.median_prefill_ms.toFixed(1)} ms prefill · ${result.cached.median_decode_ms.toFixed(1)} ms decode`;
  const maxLatency = Math.max(result.uncached.median_latency_ms, result.cached.median_latency_ms);
  $('#uncached-bar').style.width = `${Math.max(7, result.uncached.median_latency_ms / maxLatency * 100)}%`;
  $('#cached-bar').style.width = `${Math.max(7, result.cached.median_latency_ms / maxLatency * 100)}%`;
  const badge = $('#match-badge');
  badge.textContent = result.outputs_match ? '✓ OUTPUTS MATCH' : 'MISMATCH';
  badge.classList.toggle('success', result.outputs_match);
  $('#benchmark-summary').textContent = `${result.repeats} repetitions · ${result.prompt_tokens} prompt + ${result.generated_tokens} generated tokens · median latency`;
}

function startBenchmark() {
  const button = $('#benchmark-button');
  $('#match-badge').textContent = 'RUNNING…';
  launchJob('/api/benchmark', {
    checkpoint: $('#benchmark-checkpoint').value,
    prompt_length: numberValue('#prompt-length'),
    max_new_tokens: numberValue('#benchmark-tokens'),
    repeats: numberValue('#repeats'),
    warmups: numberValue('#warmups'),
    seed: numberValue('#seed'),
  }, job => $('#benchmark-summary').textContent = job.message, result => {
    renderBenchmark(result);
    toast(`Benchmark complete — ${result.speedup.toFixed(2)}× speedup`);
  }, button);
}

$$('.nav-item').forEach(item => item.addEventListener('click', () => switchView(item.dataset.view)));
$('#load-demo').addEventListener('click', loadDemo);
$('#corpus').addEventListener('input', () => {
  clearStagedCorpus();
  setFileStatus();
  updateCorpusCount();
});
$('#corpus-file').addEventListener('change', async event => {
  const [file] = event.target.files;
  if (!file) return;
  const trainButton = $('#train-button');
  trainButton.disabled = true;
  setFileStatus('loading', file.name, `Loading ${formatBytes(file.size)}…`);
  try {
    if (file.size > LARGE_CORPUS_THRESHOLD) {
      toast(`Staging ${file.name} locally…`);
      await stageLargeCorpus(file);
      toast(`${file.name} ready — using bounded memory`);
    } else {
      clearStagedCorpus();
      $('#corpus').value = await file.text();
      updateCorpusCount();
      toast(`${file.name} loaded locally`);
    }
    setFileStatus('success', file.name, `${formatBytes(file.size)} · ready to train`);
  } catch (error) {
    clearStagedCorpus();
    $('#corpus-file').value = '';
    updateCorpusCount();
    setFileStatus('error', 'Couldn’t load file', error.message);
    toast(error.message, true);
  } finally {
    trainButton.disabled = false;
  }
});
$('#train-button').addEventListener('click', startTraining);
$('#generate-button').addEventListener('click', startGeneration);
$('#benchmark-button').addEventListener('click', startBenchmark);
$('#new-tokens').addEventListener('input', event => $('#new-tokens-output').textContent = event.target.value);
$('#temperature').addEventListener('input', event => $('#temperature-output').textContent = event.target.value);
$('#copy-output').addEventListener('click', async () => {
  const text = $('#generated-output').textContent;
  await navigator.clipboard.writeText(text);
  toast('Output copied');
});

refreshSystem();
