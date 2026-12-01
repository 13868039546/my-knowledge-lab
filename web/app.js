const $ = (id) => document.getElementById(id);
const state = { meta: null, evidence: {}, depth: 4, minLeaf: 8, caseIndex: 156, result: null };

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '请求失败');
  return data;
}

function post(url, payload) {
  return api(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function ageGroup(age) {
  if (!Number.isFinite(age)) return null;
  if (age < 18) return '未成年';
  if (age < 40) return '18–39';
  if (age < 65) return '40–64';
  return '65+';
}

function currentEvidence() {
  const evidence = { ...state.evidence };
  evidence.age = ageGroup(Number($('age').value));
  evidence.sex = $('sex').value || null;
  return evidence;
}

function renderEvidence() {
  const entries = Object.entries(state.meta.features);
  $('evidence').innerHTML = entries.map(([key, name]) => `
    <div class="ev-row">
      <span class="ev-name" title="${esc(name)}">${esc(name)}</span>
      <span class="tri">
        ${[['1', '是'], ['0', '否'], ['unknown', '不知道']].map(([value, text]) => {
          const current = state.evidence[key];
          const on = (value === 'unknown' ? current == null : String(current) === value) ? ' on' : '';
          return `<button data-key="${key}" data-value="${value}" class="${on.trim()}">${text}</button>`;
        }).join('')}
      </span>
    </div>`).join('');
  $('evidence').querySelectorAll('button').forEach((button) => {
    button.onclick = () => {
      const value = button.dataset.value === 'unknown' ? null : Number(button.dataset.value);
      state.evidence[button.dataset.key] = value;
      $('case-id').textContent = '自定义病例';
      renderEvidence();
    };
  });
  const observed = Object.values(state.evidence).filter((v) => v != null).length;
  $('ev-count').textContent = `${observed}/16 已观测`;
}

function renderPosterior(result) {
  $('posterior').innerHTML = result.posterior.map(([code, probability], index) => `
    <div class="bar-row ${index === 0 ? 'win' : ''}">
      <span>${esc(state.meta.diseases[code])}</span>
      <div class="track"><i style="width:${(probability * 100).toFixed(2)}%"></i></div>
      <b>${(probability * 100).toFixed(1)}%</b>
    </div>`).join('');
  $('trace').textContent = JSON.stringify(result.elimination, null, 2);
}

function renderTreePath(result) {
  const prediction = result.prediction;
  $('tree-path').innerHTML = prediction.path.length
    ? prediction.path.map((step, i) => `
        ${i ? '<span class="arrow">→</span>' : ''}
        <span class="step ${step.fallback ? 'fallback' : ''}">
          <b>${esc(state.meta.features[step.feature] || step.feature)}</b>
          = ${esc(step.value === null ? '不知道' : step.value === 1 ? '是' : step.value === 0 ? '否' : step.value)}
          ${step.fallback ? '· 回退' : ''}
        </span>`).join('')
    : '<span class="muted">根节点直接给出分类</span>';
  $('tree-detail').textContent = `预测 ${state.meta.diseases[prediction.label]} · 叶节点 ${prediction.n} 条训练样本 · 多数类比例 ${(prediction.confidence * 100).toFixed(1)}% · 树规模 ${result.tree_size.nodes} 节点 / ${result.tree_size.leaves} 叶 / 深度 ${result.tree_size.depth}`;
}

function renderVerdict(result) {
  const top = result.posterior[0];
  const tree = result.prediction;
  const bayesName = state.meta.diseases[top[0]];
  const treeName = state.meta.diseases[tree.label];
  const goldName = result.gold ? state.meta.diseases[result.gold] : null;
  $('verdict').innerHTML = `<span class="label">贝叶斯后验最高</span><strong>${esc(bayesName)} ${(top[1] * 100).toFixed(1)}%</strong>
    <small>决策树：${esc(treeName)}${tree.fallback ? '（缺失值回退）' : ''}</small>`;
  $('compare').innerHTML = `
    <div><span>贝叶斯网络</span><b>${esc(bayesName)} · ${(top[1] * 100).toFixed(1)}%</b></div>
    <div><span>ID3 决策树</span><b>${esc(treeName)} · ${(tree.confidence * 100).toFixed(1)}%</b></div>
    <div><span>两种模型是否一致</span><b>${top[0] === tree.label ? '一致' : '不一致'}</b></div>`;
  $('gold').textContent = goldName
    ? `测试集真实标签：${goldName}（仅用于核对，不参与推理）`
    : '自定义病例：无真实标签';
}

async function loadCase(index) {
  const row = await api(`/api/case/${index}`);
  state.caseIndex = index;
  $('case-index').value = index;
  $('case-id').textContent = row.id;
  $('age').value = row.age;
  $('sex').value = row.sex;
  Object.entries(state.meta.features).forEach(([key]) => {
    state.evidence[key] = row.x[key] ?? null;
  });
  renderEvidence();
  await predict();
}

async function predict() {
  try {
    const result = await post('/api/predict', {
      evidence: currentEvidence(),
      depth: state.depth,
      min_leaf: state.minLeaf,
      case_index: state.caseIndex,
    });
    state.result = result;
    renderPosterior(result);
    renderTreePath(result);
    renderVerdict(result);
  } catch (error) {
    $('verdict').innerHTML = `<span class="muted">出错：${esc(error.message)}</span>`;
  }
}

async function evaluate() {
  try {
    const scores = await post('/api/evaluate', { depth: state.depth, min_leaf: state.minLeaf });
    const names = Object.keys(scores);
    const cards = names.map((name, i) => `<div class="score"><b>${(scores[name].accuracy * 100).toFixed(1)}%</b><span>${esc(name)}</span></div>`).join('');
    const tabs = names.map((name, i) => `<button class="quick-cases-tab ${i === 0 ? 'active' : ''}" data-name="${esc(name)}" style="border:1px solid #e4e8f3;background:#fff;border-radius:6px;padding:3px 7px;font-size:11px;cursor:pointer">${esc(name)}</button>`).join('');
    $('evaluation').innerHTML = `<div class="score-grid">${cards}</div><div id="matrix-tabs">${tabs}</div><div id="matrix"></div>`;
    const drawMatrix = (name) => {
      const matrix = scores[name].matrix;
      $('matrix').innerHTML = `<table><tr><th>真实 / 预测</th>${Object.values(state.meta.diseases).map((n) => `<th>${esc(n)}</th>`).join('')}</tr>
        ${matrix.map((row, i) => `<tr><th>${esc(Object.values(state.meta.diseases)[i])}</th>${row.map((cell) => `<td>${cell}</td>`).join('')}</tr>`).join('')}</table>`;
      $('matrix-tabs').querySelectorAll('button').forEach((b) => { b.style.background = b.dataset.name === name ? '#f0edff' : '#fff'; });
    };
    drawMatrix(names[0]);
    $('matrix-tabs').querySelectorAll('button').forEach((b) => { b.onclick = () => drawMatrix(b.dataset.name); });
  } catch (error) {
    $('evaluation').textContent = `评估失败：${error.message}`;
  }
}

function bind() {
  $('load-case').onclick = () => loadCase(Math.max(0, Math.min(999, Number($('case-index').value) || 0)));
  document.querySelectorAll('[data-case]').forEach((b) => { b.onclick = () => loadCase(Number(b.dataset.case)); });
  $('blank').onclick = () => {
    Object.keys(state.evidence).forEach((key) => { state.evidence[key] = null; });
    $('age').value = ''; $('sex').value = ''; $('case-id').textContent = '自定义病例';
    state.caseIndex = null; renderEvidence(); predict();
  };
  $('predict').onclick = predict;
  $('evaluate').onclick = evaluate;
  $('depth').oninput = (e) => { state.depth = Number(e.target.value); $('depth-out').textContent = state.depth; };
  $('leaf').oninput = (e) => { state.minLeaf = Number(e.target.value); $('leaf-out').textContent = state.minLeaf; };
  $('age').onchange = () => { state.caseIndex = null; $('case-id').textContent = '自定义病例'; };
  $('sex').onchange = () => { state.caseIndex = null; $('case-id').textContent = '自定义病例'; };
}

(async function init() {
  try {
    state.meta = await api('/api/meta');
    bind();
    await loadCase(156);
  } catch (error) {
    document.body.insertAdjacentHTML('afterbegin', `<p style="padding:12px;background:#ffe9e7;color:#a33">服务未启动：${esc(error.message)}。请先运行 py -3 python-lab/server.py</p>`);
  }
})();
