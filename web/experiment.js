import {canvasContext, element} from './diagram.js';

const byId = id => document.getElementById(id);
const modes = ['separate', 'fused', 'learned', 'oracle'];
const modeLabel = mode => mode === 'oracle' ? 'Лучший по замеру' : mode;
const number = (value, digits = 3) => new Intl.NumberFormat('ru-RU', {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
}).format(value);
const percent = value => number(value * 100, 2) + '%';
const signedPercent = value => (value > 0 ? '+' : '') + percent(value);
const shapeLabel = form => form.shape.join(' × ');
const key = form => form.shape.join(':');
const wrong = form => form.prediction !== form.winner;
const gain = form => (form.separate - form.fused) / form.separate;
const splitLabel = split => split === 'test' ? 'Тест' : 'Обучение';

function table(headers) {
  const node = element('table', 'table');
  const header = node.createTHead().insertRow();
  for (const [index, text] of headers.entries()) {
    const th = element('th', index === 0 ? '' : 'num', text);
    th.scope = 'col';
    header.append(th);
  }
  return [node, node.createTBody()];
}

function addRow(body, values) {
  const row = body.insertRow();
  for (const [index, value] of values.entries()) {
    const cell = row.insertCell();
    if (index > 0) cell.className = 'num';
    if (value instanceof Node) cell.append(value);
    else cell.textContent = value;
  }
  return row;
}

function showSummary(forms) {
  const total = Object.fromEntries(modes.map(mode => [mode, 0]));
  for (const form of forms) {
    for (const [mode, chosen] of [['separate', 'separate'], ['fused', 'fused'],
                                 ['learned', form.prediction], ['oracle', form.winner]]) {
      total[mode] += form[chosen];
    }
  }

  const [summary, body] = table(['Стратегия', 'Сумма, мкс', 'Выше ориентира']);
  for (const mode of modes) {
    addRow(body, [
      modeLabel(mode), number(total[mode] / 1000),
      percent(total[mode] / total.oracle - 1),
    ]);
  }
  byId('strategy-summary').replaceChildren(summary);

  const bestFixed = total.fused < total.separate ? 'fused' : 'separate';
  const improvement = (total[bestFixed] - total.learned) / total[bestFixed];
  const fusion = (total.separate - total.fused) / total.separate;
  const errors = forms.filter(wrong).length;
  const notes = byId('experiment-notes');
  const identical = forms.every(form => form.prediction === 'fused');
  const sampleLabel = byId('split').value === 'test' ? 'На отложенной выборке' : 'В выбранной выборке';
  notes.replaceChildren(
    element('div', 'conclusion', identical ?
      sampleLabel + ' дерево и «всегда fused» выбрали fused для всех ' + forms.length + ' форм.' :
      sampleLabel + ' дерево выбрало fused на ' +
        forms.filter(form => form.prediction === 'fused').length + ' из ' + forms.length + ' форм.'),
    element('p', '', 'Ошибки дерева · ' + errors + ' из ' + forms.length + ' форм'),
    element('p', '', 'Слияние · ' + signedPercent(fusion) + ' экономии времени относительно separate'),
    element('p', '', 'Дерево · ' + signedPercent(improvement) + ' по экономии времени относительно ' + bestFixed),
    element('p', 'muted', 'Сумма медиан по формам. Больший процент экономии означает меньшее время.'),
  );
}

function showNetwork(data) {
  const host = byId('network-summary');
  byId('network-model').textContent = data.metadata.network_model || '';
  if (data.networkError) {
    host.replaceChildren(element('p', 'empty-note', data.networkError));
    return;
  }
  const [node, body] = table(['Режим', 'Медиана, нс/run()', 'Q1, нс', 'Q3, нс', 'Серий']);
  for (const run of data.network) {
    addRow(body, [run.mode, number(run.median), number(run.q1), number(run.q3), run.series]);
  }
  host.replaceChildren(node);
}

function showMeta(data) {
  const test = data.forms.filter(form => form.split === 'test').length;
  const items = [
    ['CPU', data.metadata.cpu || 'Не указан в metadata.json'],
    ['Сборка', data.metadata.build || 'Не указана'],
    ['Формы', data.forms.length],
    ['Обучение / тест', (data.forms.length - test) + ' / ' + test],
    ['Фрагменты', 'нс на вызов'],
  ];
  const parts = items.map(([label, value]) => {
    const item = element('span');
    item.append(element('strong', '', label), ' · ', String(value));
    return item;
  });
  byId('experiment-meta').replaceChildren(...parts);
}

function plotScale(forms, log) {
  const all = forms.flatMap(form => [form.separate, form.fused]);
  const max = Math.max(...all);
  if (log) {
    const lower = Math.floor(Math.log10(Math.min(...all)));
    const upper = Math.max(lower + 1, Math.ceil(Math.log10(max)));
    const ticks = Array.from({length: upper - lower + 1}, (_, index) => 10 ** (index + lower));
    const locate = value => ((Math.log10(value) - lower) / (upper - lower)) * .94 + .03;
    return {ticks, locate};
  }
  const unit = 10 ** Math.floor(Math.log10(max));
  const bound = Math.ceil(max / unit) * unit;
  const ticks = Array.from({length: 5}, (_, index) => (index / 4) * bound);
  return {ticks, locate: value => (value / bound) * .94 + .03};
}

function tickText(value) {
  if (value >= 1e6) return number(value / 1e6, 0) + 'млн';
  if (value >= 1000) return number(value / 1000, value % 1000 === 0 ? 0 : 1) + 'к';
  if (value > 0 && value < .01) return value.toExponential(0);
  return number(value, value % 1 === 0 ? 0 : value < .1 ? 3 : 1);
}

function renderScatter(forms, onSelect) {
  const host = byId('scatter');
  const {ticks, locate} = plotScale(forms, byId('scale').value === 'log');
  const chart = element('div', 'chart');
  chart.append(element('span', 'axis-title axis-y-title', 'fused, нс'));
  const pane = element('div', 'plot');
  pane.setAttribute('aria-label', 'Диаграмма сравнения времени separate и fused');
  const canvas = element('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  pane.append(canvas);
  chart.append(pane, element('span', 'axis-title', 'separate, нс'));
  host.replaceChildren(chart, element('p', 'chart-legend', 'Пунктир · равное время. Ниже линии быстрее fused.'));

  const size = pane.clientWidth;
  const context = canvasContext(canvas, size, size);
  context.lineWidth = 1;
  context.strokeStyle = '#dbe5ec';
  for (const tick of ticks) {
    const position = locate(tick);
    const px = size * position;
    const py = size * (1 - position);
    const x = element('span', 'axis axis-x', tickText(tick));
    const y = element('span', 'axis axis-y', tickText(tick));
    x.style.left = position * 100 + '%';
    y.style.top = (1 - position) * 100 + '%';
    pane.append(x, y);
    context.beginPath();
    context.moveTo(px, 0);
    context.lineTo(px, size);
    context.moveTo(0, py);
    context.lineTo(size, py);
    context.stroke();
  }
  context.setLineDash([4, 4]);
  context.strokeStyle = '#486579';
  context.beginPath();
  context.moveTo(0, size);
  context.lineTo(size, 0);
  context.stroke();

  for (const form of forms) {
    const dot = element('button', 'point' + (wrong(form) ? ' miss' : ''));
    dot.type = 'button';
    dot.dataset.key = key(form);
    dot.style.left = locate(form.separate) * 100 + '%';
    dot.style.top = (1 - locate(form.fused)) * 100 + '%';
    const description = 'Форма ' + shapeLabel(form) + (wrong(form) ? ' · ошибка дерева' : '');
    dot.title = description;
    dot.setAttribute('aria-label', description);
    dot.setAttribute('aria-pressed', 'false');
    dot.addEventListener('click', () => onSelect(form));
    pane.append(dot);
  }
}

function showPoint(form) {
  const detail = byId('point-detail');
  if (!form) {
    detail.replaceChildren(element('p', '', 'Выберите точку или строку таблицы.'));
    return;
  }
  detail.replaceChildren(
    element('strong', 'mono', 'M, K, N · ' + shapeLabel(form)),
    element('code', '', 'separate · ' + number(form.separate) + ' нс'),
    element('code', '', 'fused · ' + number(form.fused) + ' нс'),
    element('p', '', 'Прогноз · ' + form.prediction),
    element('p', '', 'По замеру · ' + form.winner),
    element('p', '', wrong(form) ? 'Дерево ошиблось.' : 'Прогноз совпал с замером.'),
    element('p', 'muted', 'Согласие парных серий · ' + percent(form.agreement)),
  );
}

function showForms(forms, onSelect) {
  const onlyErrors = byId('errors-only').checked;
  const visible = forms.filter(form => !onlyErrors || wrong(form));
  const sort = byId('sort').value;
  if (sort !== 'shape') visible.sort((a, b) => (gain(a) - gain(b)) * (sort === 'gain-asc' ? 1 : -1));
  const host = byId('forms-table');
  if (!visible.length) {
    host.replaceChildren(element('p', 'empty-note', 'В выбранной выборке нет ошибочных прогнозов.'));
    return;
  }
  const [node, body] = table([
    'M × K × N', 'Выборка', 'separate, нс', 'fused, нс', 'Экономия fused', 'Прогноз', 'Победитель', 'Проверка',
  ]);
  for (const form of visible) {
    const button = element('button', 'text-button mono', shapeLabel(form));
    button.type = 'button';
    button.setAttribute('aria-pressed', 'false');
    const row = addRow(body, [button, splitLabel(form.split), number(form.separate), number(form.fused),
                              signedPercent(gain(form)), form.prediction, form.winner,
                              wrong(form) ? 'Ошибка' : 'Совпало']);
    row.className = 'selectable';
    row.dataset.key = key(form);
    row.addEventListener('click', () => onSelect(form));
  }
  host.replaceChildren(node);
  host.scrollTop = 0;
}

export function createExperiment(api, message) {
  let data;
  let selected;
  let requestNumber = 0;
  let visible = [];

  function select(form) {
    selected = form;
    const id = form ? key(form) : '';
    for (const dot of byId('scatter').querySelectorAll('.point')) {
      dot.setAttribute('aria-pressed', String(dot.dataset.key === id));
    }
    for (const row of byId('forms-table').querySelectorAll('tbody tr')) {
      row.dataset.selected = row.dataset.key === id;
      row.querySelector('button').setAttribute('aria-pressed', row.dataset.selected);
    }
    showPoint(form);
  }

  function render() {
    if (!data) return;
    const split = byId('split').value;
    visible = data.forms.filter(form => split === 'all' || form.split === split);
    showSummary(visible);
    renderScatter(visible, select);
    showForms(visible, select);
    select(visible.find(form => selected && key(form) === key(selected)) || visible[0]);
  }

  async function open() {
    const request = ++requestNumber;
    const status = byId('experiment-message');
    message(status, 'Чтение результатов эксперимента…');
    byId('refresh-experiment').disabled = true;
    try {
      const result = await api('/api/experiment');
      if (request !== requestNumber) return;
      data = result;
      byId('experiment-content').hidden = false;
      showMeta(data);
      showNetwork(data);
      if (!byId('experiment-page').hidden) render();
      message(status, '');
    } catch (error) {
      if (request !== requestNumber) return;
      data = undefined;
      byId('experiment-content').hidden = true;
      message(status, 'Ошибка чтения результатов. ' + error.message, true);
    } finally {
      if (request === requestNumber) byId('refresh-experiment').disabled = false;
    }
  }

  byId('refresh-experiment').addEventListener('click', open);
  byId('split').addEventListener('change', render);
  byId('scale').addEventListener('change', render);
  for (const id of ['errors-only', 'sort']) {
    byId(id).addEventListener('change', () => {
      showForms(visible, select);
      select(selected);
    });
  }
  window.addEventListener('resize', () => {
    if (data && !byId('experiment-page').hidden) {
      renderScatter(visible, select);
      select(selected);
    }
  });
  return {open};
}
