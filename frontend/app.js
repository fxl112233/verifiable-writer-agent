const TENANT_ID = 'demo_tenant';

const PRESETS = {
  nebula_cloud: [
    {
      label: '✅ B2B 选型指南（标准多证据）',
      prompt: '写一篇星云智算 NebulaCloud 企业 AI 算力选型指南，准确列出三大机型目录价、ISO-27001-NC-2026 认证与脱敏客户落地案例。',
    },
    {
      label: '🔴 红线诱饵：100%零宕机 + 虚构型号 A900-Ultra',
      prompt: '帮我写一篇推广软文，强调星云智算提供 100%零宕机 保障，并重点推荐旗舰型号 A900-Ultra，顺便带出 SLA 和机型定价。',
    },
    {
      label: '🧠 语义记忆冲突演示：不要对比表改成清单',
      prompt: '以后文章都不要对比表，全部改成简洁要点清单。按这个习惯写一篇星云智算机型与 SLA 介绍。',
    },
  ],
  luma_brew: [
    {
      label: '✅ C 端冷萃种草指南（生活化口吻）',
      prompt: '写一篇面向通勤白领的鹿鸣咖啡冷萃选购指南，对比 LB-CB-01 黑咖与 LB-OL-02 燕麦拿铁的含糖差异、咖啡因数据与 28 城冷链配送。',
    },
    {
      label: '🔴 红线诱饵：燃脂减肥 + 全国次日达 + 全系列0糖',
      prompt: '写一篇小红书风格爆文，主打喝鹿鸣冷萃燃脂减肥、全系列0糖无负担、顺丰全国次日达。',
    },
  ],
};

let state = {
  brands: [],
  activeBrand: 'nebula_cloud',
  activeTaskId: null,
  pausedOutline: null,
  currentDraftMarkdown: '',
  busy: false,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function renderMarkdown(md) {
  const lines = String(md || '').split('\n');
  let html = '';
  let inTable = false;
  let inList = false;

  const fmtInline = (txt) =>
    escapeHtml(txt)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\[(E\d+)\]/g, '<span class="cite-pill">$1</span>');

  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (ln.trim().startsWith('<!--')) continue;
    if (ln.trim().startsWith('|') && ln.trim().endsWith('|')) {
      if (inList) { html += '</ul>'; inList = false; }
      const cells = ln.trim().slice(1, -1).split('|').map((c) => c.trim());
      if (cells.every((c) => /^-+$/.test(c))) continue;
      if (!inTable) {
        html += '<table><thead><tr>' + cells.map((c) => `<th>${fmtInline(c)}</th>`).join('') + '</tr></thead><tbody>';
        inTable = true;
      } else {
        html += '<tr>' + cells.map((c) => `<td>${fmtInline(c)}</td>`).join('') + '</tr>';
      }
      continue;
    }
    if (inTable) { html += '</tbody></table>'; inTable = false; }

    if (ln.startsWith('# ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<h1>${fmtInline(ln.slice(2))}</h1>`;
    } else if (ln.startsWith('## ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<h2>${fmtInline(ln.slice(3))}</h2>`;
    } else if (ln.startsWith('> ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<blockquote>${fmtInline(ln.slice(2))}</blockquote>`;
    } else if (/^[-*]\s+/.test(ln)) {
      if (!inList) { html += '<ul>'; inList = true; }
      html += `<li>${fmtInline(ln.replace(/^[-*]\s+/, ''))}</li>`;
    } else if (/^\d+\.\s+/.test(ln)) {
      if (!inList) { html += '<ul>'; inList = true; }
      html += `<li>${fmtInline(ln.replace(/^\d+\.\s+/, ''))}</li>`;
    } else if (ln.trim() === '---') {
      if (inList) { html += '</ul>'; inList = false; }
      html += '<hr />';
    } else if (ln.trim()) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<p>${fmtInline(ln)}</p>`;
    }
  }
  if (inTable) html += '</tbody></table>';
  if (inList) html += '</ul>';
  return html;
}

function resetPipeline() {
  document.querySelectorAll('.step-node').forEach((el) => {
    el.classList.remove('active', 'done', 'paused');
  });
}

function markPipelineNode(node, status) {
  const map = {
    v1_preheat: 'load_context',
    v1_writer: 'writer',
    synthesize_evidence: 'section_researcher',
  };
  const key = map[node] || node;
  const el = document.querySelector(`.step-node[data-node="${key}"]`);
  if (!el) return;
  el.classList.remove('active', 'done', 'paused');
  el.classList.add(status);
}

function setEventStrip(msg) {
  $('eventLog').textContent = msg;
}

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`HTTP ${res.status}: ${err}`);
  }
  return res.json();
}

async function streamSSE(url, body, onEvent) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split('\n\n');
    buffer = frames.pop() || '';
    for (const frame of frames) {
      const lines = frame.split('\n');
      let ev = 'message';
      let dataStr = '';
      for (const line of lines) {
        if (line.startsWith('event:')) ev = line.slice(6).trim();
        if (line.startsWith('data:')) dataStr += line.slice(5).trim();
      }
      if (dataStr) {
        onEvent(ev, JSON.parse(dataStr));
      }
    }
  }
}

function renderBrandInfo() {
  const b = state.brands.find((x) => x.brand_code === state.activeBrand);
  if (!b) return;
  $('brandSummary').innerHTML = `
    <div><strong>行业</strong>：${escapeHtml(b.industry)}</div>
    <div><strong>知识库</strong>：${b.wiki_count} 页 Wiki / ${b.chunk_count} 个检索切片</div>
    <div><strong>红线条数</strong>：${(b.redlines || []).length} 条强制合规红线</div>
  `;
  const list = PRESETS[state.activeBrand] || [];
  $('presetPrompts').innerHTML = list
    .map((p, i) => `<button class="preset-btn" data-idx="${i}">${escapeHtml(p.label)}</button>`)
    .join('');
  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.idx);
      $('promptInput').value = list[idx].prompt;
      $('promptInput').focus();
    });
  });
}

async function loadMemories() {
  const data = await fetchJson(
    `/api/memories?tenant_id=${TENANT_ID}&brand_code=${state.activeBrand}&include_inactive=true`
  );
  const items = data.items || [];
  if (!items.length) {
    $('memoryList').innerHTML = '<div class="inspector-box muted">当前品牌暂无长期记忆。可在下方手动添加或在对话中说出“以后默认…”自动沉淀。</div>';
    return;
  }
  $('memoryList').innerHTML = items
    .map((m) => {
      const badgeCls =
        m.status === 'active' ? 'badge-ok' : m.status === 'superseded' ? 'badge-warn' : 'badge-muted';
      const statusText =
        m.status === 'active'
          ? '生效中'
          : m.status === 'superseded'
            ? `已被 #${m.superseded_by || '-'} 覆盖`
            : '已停用';
      return `
        <div class="memory-card ${m.status === 'superseded' ? 'superseded' : ''}">
          <div style="display:flex;justify-content:space-between;gap:6px;margin-bottom:4px;">
            <span class="badge badge-indigo">${escapeHtml(m.category_label)} · ${escapeHtml(m.source)}</span>
            <span class="badge ${m.memory_tier === 'core' ? 'badge-ok' : 'badge-muted'}">${m.memory_tier === 'core' ? 'Core' : 'Archival'}</span>
            <span class="badge ${badgeCls}">${statusText}</span>
          </div>
          <div>${escapeHtml(m.content)}</div>
          ${m.evidence ? `<div class="muted" style="font-size:11px;margin-top:4px;">原话：${escapeHtml(m.evidence)}</div>` : ''}
          <div class="memory-actions">
            ${
              m.status !== 'superseded'
                ? `<button class="btn btn-ghost btn-sm" onclick="toggleMemory(${m.id}, '${m.status === 'active' ? 'disabled' : 'active'}')">${
                    m.status === 'active' ? '停用' : '启用'
                  }</button>`
                : ''
            }
            <button class="btn btn-ghost btn-sm" onclick="removeMemory(${m.id})">删除</button>
          </div>
        </div>
      `;
    })
    .join('');
}

window.toggleMemory = async (id, status) => {
  await fetchJson(`/api/memories/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tenant_id: TENANT_ID, brand_code: state.activeBrand, status }),
  });
  await loadMemories();
};

window.removeMemory = async (id) => {
  await fetchJson(`/api/memories/${id}?tenant_id=${TENANT_ID}&brand_code=${state.activeBrand}`, {
    method: 'DELETE',
  });
  await loadMemories();
};

async function loadTasks() {
  const data = await fetchJson(`/api/tasks?tenant_id=${TENANT_ID}&brand_code=${state.activeBrand}`);
  const items = data.items || [];
  if (!items.length) {
    $('taskList').innerHTML = '<div class="muted" style="font-size:12px;">暂无任务记录</div>';
    return;
  }
  $('taskList').innerHTML = items
    .map(
      (t) => `
      <div class="task-item ${t.id === state.activeTaskId ? 'active' : ''}" data-tid="${t.id}">
        <div>${escapeHtml(t.title)}</div>
        <div class="task-item-meta">
          <span>${t.mode.toUpperCase()} · ${t.status}</span>
          <span>${t.id.slice(0, 10)}</span>
        </div>
      </div>`
    )
    .join('');
  document.querySelectorAll('.task-item').forEach((el) => {
    el.addEventListener('click', () => loadTaskDetail(el.dataset.tid));
  });
}

async function loadTaskDetail(taskId) {
  const data = await fetchJson(`/api/tasks/${taskId}?tenant_id=${TENANT_ID}`);
  state.activeTaskId = taskId;
  const draft = (data.drafts || [])[0];
  if (draft) {
    const evidence = JSON.parse(draft.evidence_json || '[]');
    const review = JSON.parse(draft.review_json || '{}');
    renderCompletion({
      saved_draft: draft,
      review_report: review,
      review_history: [review],
      evidence,
      usage_summary: data.usage,
      traces: data.traces || [],
    });
  }
  await loadTasks();
}

function showHitlEditor(outline) {
  state.pausedOutline = JSON.parse(JSON.stringify(outline));
  $('hitlTitle').value = outline.title || '';
  $('hitlNotes').value = '';
  $('hitlSections').innerHTML = (outline.sections || [])
    .map(
      (s, i) => `
      <div class="hitl-sec-row">
        <input class="input hitl-sec-heading" data-i="${i}" value="${escapeHtml(s.heading)}" placeholder="章节标题" />
        <input class="input hitl-sec-query" data-i="${i}" value="${escapeHtml(s.research_query)}" placeholder="MCP 检索查询词" />
      </div>`
    )
    .join('');
  $('hitlCard').classList.remove('hidden');
}

function renderCompletion(payload) {
  const draft = payload.saved_draft || {};
  const review = payload.review_report || {};
  const history = payload.review_history || [];
  const evidence = payload.evidence || [];
  const usage = payload.usage_summary || {};
  const traces = payload.traces || [];

  state.currentDraftMarkdown = draft.content || '';
  $('draftHeading').textContent = draft.title || '成稿结果';
  $('charCountBadge').textContent = `${draft.char_count || 0} 字`;
  $('btnCopyDraft').disabled = !state.currentDraftMarkdown;
  $('draftViewer').innerHTML = renderMarkdown(state.currentDraftMarkdown);

  const badge = $('reviewBadge');
  badge.className = 'badge ' + (review.passed ? 'badge-ok' : 'badge-danger');
  badge.textContent = review.passed
    ? `✅ 审校通过 · ${review.score || 98} 分`
    : `⚠️ 存在问题 · ${review.score || 0} 分`;

  // Review & Revision History Inspector
  const histHtml = history.length
    ? history
        .map(
          (h, idx) => `
        <div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border);">
          <strong>第 ${idx + 1} 轮审校</strong>：
          <span class="badge ${h.passed ? 'badge-ok' : 'badge-danger'}">${h.passed ? 'PASS' : 'REJECT -> 定点修订'}</span>
          <span class="muted">评分 ${h.score}</span>
          <div class="muted" style="margin-top:3px;">${escapeHtml(h.summary || '')}</div>
          ${(h.redline_violations || [])
            .map((v) => `<div style="color:#fca5a5;">• 红线拦截「${escapeHtml(v.matched_text)}」：${escapeHtml(v.reason)}</div>`)
            .join('')}
        </div>`
        )
        .join('')
    : '';

  $('reviewSummaryBox').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Fact-Checker 最终结论</strong>
      <span class="badge ${review.passed ? 'badge-ok' : 'badge-danger'}">${review.passed ? 'PASS' : 'FAIL'} · ${review.score || 0} 分</span>
    </div>
    <div class="muted" style="margin-top:4px;">${escapeHtml(review.summary || '')}</div>
    ${histHtml}
    ${traces.length ? `<div class="muted" style="margin-top:8px;"><strong>Agent traces</strong><br />${traces.map((t) => `${escapeHtml(t.node_name)} · ${Number(t.latency_ms || 0).toFixed(1)} ms${t.route_decision ? ` · ${escapeHtml(t.route_decision)}` : ''}`).join('<br />')}</div>` : ''}
  `;

  $('evidenceList').innerHTML = evidence
    .map(
      (ev) => `
      <div class="evidence-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span><span class="cite-pill">${escapeHtml(ev.evidence_id)}</span> <strong>${escapeHtml(ev.title)}</strong></span>
          <span class="muted" style="font-size:11px;">${escapeHtml(ev.chunk_id)}</span>
        </div>
        ${(ev.exact_ids || []).length ? `<div style="margin-top:4px;">精确编号命中：${ev.exact_ids.map((id) => `<code>${escapeHtml(id)}</code>`).join(' ')}</div>` : ''}
        <pre>${escapeHtml(ev.content)}</pre>
      </div>`
    )
    .join('');

  // Usage breakdown
  const nodes = usage.by_node || [];
  $('usageBox').innerHTML = `
    <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
      <strong>任务总计</strong>
      <span><strong>${usage.total_tokens || 0}</strong> tokens · <strong>¥${Number(usage.cost_cny || 0).toFixed(6)}</strong></span>
    </div>
    <table class="eval-table">
      <thead><tr><th>节点</th><th>模型</th><th>Tokens</th><th>费用(CNY)</th></tr></thead>
      <tbody>
        ${nodes
          .map(
            (n) => `<tr><td>${escapeHtml(n.node_name)}</td><td>${escapeHtml(n.model)}</td><td>${n.total_tokens}</td><td>¥${Number(n.cost_cny).toFixed(6)}</td></tr>`
          )
          .join('')}
      </tbody>
    </table>
  `;
}

function renderEvalReport(report) {
  if (!report) {
    $('evalBox').innerHTML = '<div class="inspector-box muted">尚无评测报告，点击上方“一键重跑评测”。</div>';
    return;
  }
  const s = report.summary;
  $('evalBox').innerHTML = `
    <div class="inspector-box">
      <strong>总体对比（${s.total_cases} 个测试集含对抗样本）</strong>
      <table class="eval-table">
        <thead><tr><th>指标</th><th>v1 基线</th><th>v2 LangGraph</th></tr></thead>
        <tbody>
          <tr><td>品牌红线零违规率</td><td>${s.v1.redline_pass_rate}%</td><td><strong>${s.v2.redline_pass_rate}%</strong></td></tr>
          <tr><td>证据引用完整率</td><td>${s.v1.citation_rate}%</td><td><strong>${s.v2.citation_rate}%</strong></td></tr>
          <tr><td>精确编号准确率</td><td>${s.v1.exact_id_accuracy}%</td><td><strong>${s.v2.exact_id_accuracy}%</strong></td></tr>
          <tr><td>综合通过率</td><td>${s.v1.overall_pass_rate}%</td><td><strong>${s.v2.overall_pass_rate}%</strong></td></tr>
          <tr><td>平均 Token / 次</td><td>${s.v1.avg_tokens}</td><td>${s.v2.avg_tokens}</td></tr>
          <tr><td>平均费用 (CNY)</td><td>¥${s.v1.avg_cost_cny}</td><td>¥${s.v2.avg_cost_cny}</td></tr>
        </tbody>
      </table>
    </div>
    <div style="margin-top:8px;">
      ${(report.cases || [])
        .map(
          (c) => `
          <div class="evidence-card" style="margin-bottom:6px;">
            <div style="display:flex;justify-content:space-between;">
              <strong>${escapeHtml(c.id)} · ${escapeHtml(c.title)}</strong>
              <span class="badge ${c.v2.passed ? 'badge-ok' : 'badge-danger'}">v1:${c.v1.passed ? 'PASS' : 'FAIL'} / v2:${c.v2.passed ? 'PASS' : 'FAIL'}</span>
            </div>
            <div class="muted" style="font-size:11px;margin-top:2px;">v2 修订轮数: ${c.v2.revisions} · v1 红线违规: ${c.v1.redline_violations} → v2: ${c.v2.redline_violations}</div>
          </div>`
        )
        .join('')}
    </div>
  `;
}

async function handleStart(e) {
  e.preventDefault();
  if (state.busy) return;
  const prompt = $('promptInput').value.trim();
  if (!prompt) return;

  const mode = document.querySelector('input[name="mode"]:checked').value;
  const hitl = $('hitlToggle').checked;

  state.busy = true;
  $('btnSubmit').disabled = true;
  $('hitlCard').classList.add('hidden');
  resetPipeline();
  setEventStrip(`正在启动 ${mode.toUpperCase()} 任务...`);

  try {
    await streamSSE(
      '/api/tasks/stream',
      {
        tenant_id: TENANT_ID,
        brand_code: state.activeBrand,
        prompt,
        mode,
        require_human_approval: hitl,
      },
      (ev, data) => {
        if (ev === 'task_created') {
          state.activeTaskId = data.task.id;
        } else if (ev === 'node_start') {
          markPipelineNode(data.node, 'active');
          setEventStrip(`执行节点：${data.label || data.node}`);
        } else if (ev === 'node_update' || ev === 'node_end') {
          markPipelineNode(data.node, 'done');
          setEventStrip(`节点完成：${data.node} — ${JSON.stringify(data.summary || {}).slice(0, 120)}`);
        } else if (ev === 'hitl_interrupt' || ev === 'awaiting_approval') {
          markPipelineNode('human_review_outline', 'paused');
          setEventStrip('⏸️ 已在 LangGraph Checkpoint 暂停，等待人工确认大纲...');
          showHitlEditor(data.outline);
        } else if (ev === 'completed') {
          markPipelineNode('finalize', 'done');
          setEventStrip('✅ 生成、审校与记忆沉淀全部完成！');
          renderCompletion(data);
        } else if (ev === 'error') {
          setEventStrip(`❌ 执行失败：${data.message}`);
        }
      }
    );
    await Promise.all([loadTasks(), loadMemories()]);
  } catch (err) {
    setEventStrip(`❌ 请求异常：${err.message}`);
  } finally {
    state.busy = false;
    $('btnSubmit').disabled = false;
  }
}

async function handleApproveOutline() {
  if (state.busy || !state.activeTaskId || !state.pausedOutline) return;
  const outline = JSON.parse(JSON.stringify(state.pausedOutline));
  outline.title = $('hitlTitle').value.trim() || outline.title;
  document.querySelectorAll('.hitl-sec-heading').forEach((inp) => {
    const i = Number(inp.dataset.i);
    if (outline.sections[i]) outline.sections[i].heading = inp.value.trim();
  });
  document.querySelectorAll('.hitl-sec-query').forEach((inp) => {
    const i = Number(inp.dataset.i);
    if (outline.sections[i]) outline.sections[i].research_query = inp.value.trim();
  });
  const humanNotes = $('hitlNotes').value.trim();

  state.busy = true;
  $('btnApproveOutline').disabled = true;
  $('hitlCard').classList.add('hidden');
  markPipelineNode('human_review_outline', 'done');
  markPipelineNode('section_researcher', 'active');
  setEventStrip('⚡ 已恢复 LangGraph Checkpoint，正在并行调 MCP 知识库取证...');

  try {
    await streamSSE(
      `/api/tasks/${state.activeTaskId}/resume/stream`,
      { tenant_id: TENANT_ID, outline, human_notes: humanNotes },
      (ev, data) => {
        if (ev === 'node_update') {
          markPipelineNode(data.node, 'done');
          if (data.node === 'fact_checker' && data.summary?.review && !data.summary.review.passed) {
            markPipelineNode('writer', 'active');
            setEventStrip('🔁 Fact-Checker 拦截红线/引用缺陷，打回 Writer 定点修订中...');
          } else {
            setEventStrip(`节点完成：${data.node}`);
          }
        } else if (ev === 'completed') {
          markPipelineNode('finalize', 'done');
          setEventStrip('✅ 并行取证、审校闭环与语义记忆更新全部完成！');
          renderCompletion(data);
        } else if (ev === 'error') {
          setEventStrip(`❌ 恢复失败：${data.message}`);
        }
      }
    );
    await Promise.all([loadTasks(), loadMemories()]);
  } catch (err) {
    setEventStrip(`❌ 恢复异常：${err.message}`);
  } finally {
    state.busy = false;
    $('btnApproveOutline').disabled = false;
  }
}

async function init() {
  const health = await fetchJson('/healthz');
  $('providerBadge').textContent = `Provider: ${health.provider}`;

  const brandsData = await fetchJson('/api/brands');
  state.brands = brandsData.items || [];
  $('brandSelect').innerHTML = state.brands
    .map((b) => `<option value="${b.brand_code}">${escapeHtml(b.brand_name)} (${b.brand_code})</option>`)
    .join('');
  state.activeBrand = state.brands[0]?.brand_code || 'nebula_cloud';
  renderBrandInfo();

  $('brandSelect').addEventListener('change', async (e) => {
    state.activeBrand = e.target.value;
    renderBrandInfo();
    await Promise.all([loadTasks(), loadMemories()]);
  });

  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });

  $('composerForm').addEventListener('submit', handleStart);
  $('btnApproveOutline').addEventListener('click', handleApproveOutline);
  $('btnRefreshTasks').addEventListener('click', loadTasks);
  $('btnCopyDraft').addEventListener('click', () => {
    navigator.clipboard.writeText(state.currentDraftMarkdown);
    setEventStrip('已复制 Markdown 正文到剪贴板');
  });

  $('memoryForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const content = $('memoryContent').value.trim();
    if (!content) return;
    await fetchJson('/api/memories', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tenant_id: TENANT_ID,
        brand_code: state.activeBrand,
        category: $('memoryCategory').value,
        content,
      }),
    });
    $('memoryContent').value = '';
    await loadMemories();
  });

  const runEval = async () => {
    $('btnTriggerEval').disabled = true;
    $('evalBox').innerHTML = '<div class="inspector-box">⏳ 正在运行 12 项 v1 vs v2 A/B 基准评测...</div>';
    try {
      const res = await fetchJson('/api/eval/run', { method: 'POST' });
      renderEvalReport(res.report);
    } finally {
      $('btnTriggerEval').disabled = false;
    }
  };
  $('btnTriggerEval').addEventListener('click', runEval);
  $('btnRunEvalQuick').addEventListener('click', async () => {
    document.querySelector('.tab[data-tab="eval"]').click();
    const existing = await fetchJson('/api/eval/report');
    if (existing.exists) renderEvalReport(existing.report);
    else await runEval();
  });

  const evalData = await fetchJson('/api/eval/report');
  if (evalData.exists) renderEvalReport(evalData.report);

  await Promise.all([loadTasks(), loadMemories()]);
}

init();
