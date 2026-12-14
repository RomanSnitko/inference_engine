import {element, renderDiagram, shapeText, tensorText} from './diagram.js';
import {createComparison} from './compare.js';
import {createExperiment} from './experiment.js';

const byId = id => document.getElementById(id);
let plan;
let originalInput;
let currentImage;
let files;
let stepSelection;
let requestNumber = 0;

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Ошибка HTTP ' + response.status);
  return result;
}

function message(host, text, error = false) {
  host.hidden = !text;
  host.dataset.error = error;
  host.textContent = text;
}

const engineMessage = (text, error) => message(byId('engine-message'), text, error);
const experiment = createExperiment(api, message);
createComparison(api, message);
const pages = ['compare', 'batches', 'graph', 'experiment'];

function navigate() {
  const current = pages.find(page => location.hash === '#' + page) || 'compare';
  for (const page of pages) {
    byId(page + '-page').hidden = page !== current;
    const link = byId('nav-' + page);
    if (page === current) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (current === 'experiment') experiment.open();
  if (current === 'graph') drawDiagrams();
}

for (const page of pages) {
  byId('nav-' + page).addEventListener('click', () => { location.hash = page; });
}
window.addEventListener('hashchange', navigate);

function fillSelect(id, files, preferred) {
  const select = byId(id);
  select.replaceChildren(...files.map(file => new Option(file, file)));
  if (files.includes(preferred)) select.value = preferred;
}

function config() {
  return {
    model: byId('model').value, input: byId('input-file').value,
    mode: byId('mode').value, tree: byId('tree').value,
  };
}

function updateInputFiles() {
  const isMnist = byId('model').value === 'mnist.model';
  fillSelect('input-file', isMnist ? files.images : files.inputs, isMnist ? 'test-00000.pgm' : 'demo.input');
}

function matrix(tensor, label, editable = false) {
  const table = element('table', 'matrix');
  table.setAttribute('aria-label', label);
  const body = table.createTBody();
  const [rows, cols] = tensor.shape;
  for (let row = 0; row < rows; row++) {
    const tr = body.insertRow();
    for (let col = 0; col < cols; col++) {
      const value = tensor.values[row * cols + col];
      const td = tr.insertCell();
      if (editable) {
        const input = element('input');
        input.type = 'text';
        input.inputMode = 'decimal';
        input.value = value;
        input.setAttribute('aria-label', 'Строка ' + (row + 1) + ', столбец ' + (col + 1));
        input.addEventListener('input', () => {
          input.removeAttribute('aria-invalid');
          resetOutput('Вход изменён. Выполните план для новых значений.');
        });
        td.append(input);
      } else {
        td.append(element('span', 'matrix-value', String(value)));
      }
    }
  }
  return table;
}

function showInputs(tensor, image) {
  currentImage = image;
  byId('input-heading').textContent = image ? 'Изображение MNIST' : 'Входная матрица';
  byId('output-heading').textContent = image ? 'Распознавание' : 'Выходная матрица';
  byId('input-shape').textContent = shapeText(tensor.shape);
  byId('io-actions').hidden = Boolean(image);
  const host = byId('input-matrix');
  if (!image) {
    host.replaceChildren(matrix(tensor, 'Редактируемый вход', true));
    return;
  }
  const picture = element('canvas', 'mnist-image');
  [picture.height, picture.width] = image.shape;
  picture.setAttribute('role', 'img');
  picture.setAttribute('aria-label', 'Пиксели ' + image.name);
  const context = picture.getContext('2d');
  const pixels = context.createImageData(picture.width, picture.height);
  image.pixels.forEach((pixel, index) => pixels.data.set([pixel, pixel, pixel, 255], index * 4));
  context.putImageData(pixels, 0, 0);
  const info = element('div', 'image-info');
  info.append(element('code', '', image.name),
              element('p', '', image.index == null ? 'Индекс неизвестен' : 'MNIST test · индекс ' + image.index),
              element('p', '', image.label == null ? 'Метка неизвестна' : 'Метка MNIST · ' + image.label));
  const frame = element('div', 'image-preview');
  frame.append(picture, info);
  host.replaceChildren(frame);
  if (image.benchmark) {
    const {cpu, input, network} = image.benchmark;
    const summary = element('div', 'mnist-timings');
    summary.append(element('p', 'muted', 'Архивный замер run() · ' + input.split('/').pop() + ' · ' + cpu));
    const modes = Object.entries(network).map(([mode, record]) =>
      mode + ' ' + (record.median_ns / 1000).toFixed(3) + ' мкс');
    summary.append(element('p', 'mono', modes.join(' · ')));
    host.append(summary);
  }
}

function editedInput() {
  const cells = [...byId('input-matrix').querySelectorAll('input')];
  const values = cells.map(input => {
    const text = input.value.trim().replace(',', '.');
    const number = Number(text);
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text) || !Number.isFinite(number)) {
      input.setAttribute('aria-invalid', 'true');
      return NaN;
    }
    return number;
  });
  if (values.some(Number.isNaN)) {
    byId('input-matrix').querySelector('[aria-invalid="true"]').focus();
    throw new Error('Введите число в каждой ячейке входной матрицы.');
  }
  return {shape: originalInput.shape, values};
}

function resetOutput(text = 'Нажмите «Выполнить», чтобы получить выходной тензор.') {
  byId('run-output').replaceChildren(element('p', 'muted', text));
}

function setBusy(busy) {
  byId('run').disabled = busy || !plan;
  byId('compare-inputs').disabled = busy || !plan;
  byId('reset-input').disabled = busy || !plan;
  byId('configuration').setAttribute('aria-busy', String(busy));
  for (const input of byId('input-matrix').querySelectorAll('input')) input.readOnly = busy;
}

function selectStep(id) {
  stepSelection = id;
  const step = plan.steps.find(item => item.id === id);
  const sourceIds = new Set(step?.sourceNodes || []);
  for (const button of byId('source-diagram').querySelectorAll('.diagram-node')) {
    button.setAttribute('aria-pressed', String(sourceIds.has(Number(button.dataset.id))));
  }
  for (const button of byId('plan-diagram').querySelectorAll('.diagram-node')) {
    button.setAttribute('aria-pressed', String(step?.id === Number(button.dataset.id)));
  }
  stepDetail(step);
}

function drawDiagrams() {
  if (!plan || byId('diagrams').hidden || byId('graph-page').hidden) return;
  renderDiagram(byId('source-diagram'), plan.graph.nodes, plan.graph, 'Узел', id => {
    selectStep(plan.steps.find(step => step.sourceNodes.includes(id))?.id);
  });
  renderDiagram(byId('plan-diagram'), plan.steps, plan.graph, 'Шаг', selectStep);
  selectStep(stepSelection);
}

function pair(label, ...value) {
  const row = element('div', 'detail-pair');
  row.append(element('span', '', label), ...value);
  return row;
}

function tensorList(ids) {
  const list = element('div', 'detail-tensors');
  for (const id of ids) list.append(element('code', '', tensorText(plan.graph.tensors[id])));
  return list;
}

function candidateDetail(candidate) {
  const card = element('section', 'candidate' + (candidate.allowed ? ' allowed' : ''));
  const origin = candidate.decisionSource;
  card.append(element('h3', candidate.allowed ? 'candidate-label' : '',
                      candidate.allowed ? 'Слияние допустимо' : 'Слияние заблокировано'));
  const features = candidate.features.map((value, index) => 'MKN'[index] + '=' + value);
  card.append(element('code', '', features.join(' · ')));
  if (!candidate.allowed) {
    const blockers = candidate.blockingValues.map(id => plan.graph.tensors[id].name);
    card.append(element('p', '', 'Промежуточное значение используется ещё одним операндом, узлом или выходом графа: ' + blockers.join(', ')));
  } else {
    card.append(element('p', '', 'У выходов MatMul и Add по одному потребителю.'));
  }
  const label = origin === 'tree' ? 'Решение дерева' : origin === 'user' ? 'Режим задан пользователем' : 'Проверка зависимостей';
  card.append(element('p', 'decision-source', label + ' · ' + candidate.strategy));
  if (origin === 'tree') {
    const trace = element('ol', 'trace');
    const tokens = candidate.trace.split(';').map(value => value.trim()).filter(Boolean);
    tokens.forEach((value, index) => trace.append(element(
      'li', 'mono', index === tokens.length - 1 ? 'лист ' + value : value,
    )));
    card.append(trace);
  }
  return card;
}

function stepDetail(step) {
  const host = byId('step-detail');
  host.replaceChildren();
  if (!step) {
    host.append(element('p', 'muted', 'У этого графа нет вычислительных шагов.'));
    return;
  }
  const title = element('div', 'detail-title');
  const nodeNames = step.sourceNodes.map(id => plan.graph.nodes[id].operation + ' #' + (id + 1));
  title.append(element('strong', 'mono', step.operation),
               element('span', 'muted', 'Шаг ' + (step.id + 1) + ' · ' + nodeNames.join(' → ')));
  host.append(title, pair('Ядро C++', element('code', '', step.kernel)),
              pair('Входы', tensorList(step.inputs)), pair('Выход', tensorList([step.output])));
  const candidates = plan.candidates.filter(candidate => candidate.nodes.some(id => step.sourceNodes.includes(id)));
  if (!candidates.length) host.append(element('p', 'muted', 'Шаг вне кандидатов на слияние.'));
  for (const candidate of candidates) host.append(candidateDetail(candidate));
}

function showConstant(tensor) {
  const pane = byId('constant-detail');
  const title = element('h3', 'mono', tensorText(tensor));
  const scroll = element('div', 'matrix-scroll');
  pane.hidden = false;
  pane.replaceChildren(title, scroll);
  if (tensor.constant) {
    scroll.append(matrix(tensor.constant, 'Константа ' + tensor.name));
    pane.scrollIntoView({block: 'nearest'});
    return;
  }

  const model = config().model;
  const [rows, columns] = tensor.shape;
  const controls = element('form', 'weight-controls');
  const offsets = [['Строка', rows], ['Столбец', columns]].map(([caption, max]) => {
    const label = element('label', '', caption);
    const input = element('input', 'mono');
    input.type = 'number';
    input.min = '1';
    input.max = max;
    input.value = '1';
    input.required = true;
    label.append(input);
    controls.append(label);
    return input;
  });
  const load = element('button', 'secondary', 'Показать фрагмент');
  load.type = 'submit';
  controls.append(load);
  pane.insertBefore(controls, scroll);

  async function preview() {
    const [row, column] = offsets.map(input => Number(input.value) - 1);
    load.disabled = true;
    try {
      const page = await api('/api/constant', {model, name: tensor.name, row, column});
      const range = 'Строки ' + (row + 1) + '–' + (row + page.shape[0]) +
        ' · столбцы ' + (column + 1) + '–' + (column + page.shape[1]);
      scroll.replaceChildren(element('p', 'muted mono', range), matrix(page, 'Константа ' + tensor.name));
    } catch (error) {
      scroll.replaceChildren(element('p', 'message', error.message));
    } finally {
      load.disabled = false;
    }
  }

  controls.addEventListener('submit', event => {
    event.preventDefault();
    preview();
  });
  preview();
  pane.scrollIntoView({block: 'nearest'});
}

function tensorTable() {
  const {graph, steps, workspaceBytes} = plan;
  const owners = new Map(steps.map(step => [step.output, step.id + 1]));
  const readers = new Map(graph.tensors.map(tensor => [tensor.id, []]));
  for (const step of steps) {
    for (const id of new Set(step.inputs)) readers.get(id).push(step.id + 1);
  }
  byId('tensor-caption').textContent = workspaceBytes + ' Б рабочих буферов';
  const table = element('table', 'table');
  const header = table.createTHead().insertRow();
  for (const text of ['Тензор', 'Форма', 'Размер, Б', 'Роль', 'Хранение в плане', 'Создаёт шаг', 'Читают шаги']) {
    const cell = element('th', '', text);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = table.createTBody();
  for (const tensor of graph.tensors) {
    const row = body.insertRow();
    const name = row.insertCell();
    if (tensor.storage === 'constant') {
      const button = element('button', 'text-button mono', tensor.name);
      button.type = 'button';
      button.addEventListener('click', () => showConstant(tensor));
      name.append(button);
    } else {
      name.append(element('code', '', tensor.name));
    }
    const roles = [];
    if (tensor.id === graph.input) roles.push('Вход');
    if (tensor.storage === 'constant') roles.push('Константа');
    if (tensor.id === graph.output) roles.push('Выход');
    const storage = {workspace: 'Рабочий буфер', constant: 'В модели', elided: 'Буфер не выделен'};
    const values = [
      [shapeText(tensor.shape), 'mono'], [tensor.bytes, 'mono'], [roles.join(' · ') || 'Промежуточный'],
      [storage[tensor.storage]], [owners.get(tensor.id) ?? '—', 'mono'],
      [readers.get(tensor.id).join(', ') || '—', 'mono'],
    ];
    for (const [text, style] of values) {
      const cell = row.insertCell();
      if (style) cell.className = style;
      cell.textContent = text;
    }
  }
  byId('tensor-table').replaceChildren(table);
  byId('constant-detail').hidden = true;
}

function updatePlan(newPlan, preserveSelection = false) {
  const oldSources = plan?.steps.find(step => step.id === stepSelection)?.sourceNodes || [];
  plan = newPlan;
  stepSelection = (preserveSelection && plan.steps.find(step => step.sourceNodes.includes(oldSources[0]))
    || plan.steps.find(step => step.sourceNodes.length > 1) || plan.steps[0])?.id;
  byId('graph-caption').textContent = tensorText(plan.graph.tensors[plan.graph.input]) + ' → ' +
    tensorText(plan.graph.tensors[plan.graph.output]);
  byId('node-count').textContent = plan.graph.nodes.length + ' узл.';
  byId('step-count').textContent = plan.steps.length + ' шаг.';
  byId('workspace-caption').textContent = 'Рабочие буферы · ' + plan.workspaceBytes + ' Б';
  byId('workspace').hidden = false;
  drawDiagrams();
  tensorTable();
}

async function inspect(preserveInput = false) {
  const request = ++requestNumber;
  const options = config();
  byId('tree').disabled = options.mode !== 'learned';
  setBusy(true);
  engineMessage('Подготовка плана…');
  try {
    const result = await api('/api/inspect', options);
    if (request !== requestNumber) return;
    updatePlan(result.plan, preserveInput);
    originalInput = result.input;
    if (result.image || !preserveInput || !byId('input-matrix').children.length) {
      showInputs(originalInput, result.image);
    }
    resetOutput();
    engineMessage('');
  } catch (error) {
    if (request !== requestNumber) return;
    plan = undefined;
    byId('workspace').hidden = true;
    byId('graph-caption').textContent = '';
    byId('input-matrix').replaceChildren();
    engineMessage(error.message, true);
  } finally {
    if (request === requestNumber) setBusy(false);
  }
}

function showRuns(runs) {
  const host = byId('run-output');
  host.replaceChildren();
  if (runs.length === 2) host.append(element('p', 'muted', 'Один процесс C++ · один подготовленный план'));
  for (const [index, run] of runs.entries()) {
    if (run.digit !== undefined) {
      showDigit(host, run);
      continue;
    }
    const block = element('div', 'run-block');
    const caption = runs.length === 2 ? (index === 0 ? 'Вход из файла' : 'Вход из редактора') : 'Результат';
    block.append(element('p', '', caption + ' · ' + shapeText(run.output.shape)));
    const matrices = element('div', 'run-matrices');
    if (runs.length === 2) matrices.append(matrix(run.input, caption));
    matrices.append(matrix(run.output, 'Выход ' + (index + 1)));
    block.append(matrices);
    host.append(block);
  }
}

function showDigit(host, run) {
  const result = element('p', 'digit-result', 'Предсказанная цифра · ');
  result.append(element('strong', 'mono', run.digit));
  if (currentImage.label != null) {
    result.append(element('span', 'muted', ' · метка ' + currentImage.label));
  }
  const scores = element('table', 'table digit-scores');
  scores.setAttribute('aria-label', 'Логиты классов');
  const headers = scores.createTHead().insertRow();
  for (const name of ['Класс', 'Логит', 'Класс', 'Логит']) {
    const th = element('th', 'num', name);
    th.scope = 'col';
    headers.append(th);
  }
  const body = scores.createTBody();
  for (let index = 0; index < 5; index++) {
    const row = body.insertRow();
    for (const digit of [index, index + 5]) {
      row.insertCell().append(element('span', 'mono', digit));
      const value = run.output.values[digit];
      const td = row.insertCell();
      td.dataset.digit = digit;
      td.className = digit === run.digit ? 'num digit-selected' : 'num';
      td.textContent = Number(value).toFixed(5);
      td.title = String(value);
    }
  }
  const scroll = element('div', 'table-scroll');
  scroll.append(scores);
  host.append(result, element('p', 'muted', 'Логиты для классов 0–9'), scroll);
}

async function execute(compare) {
  let edited;
  try {
    if (!currentImage) edited = editedInput();
  } catch (error) {
    engineMessage(error.message, true);
    return;
  }
  const request = ++requestNumber;
  setBusy(true);
  engineMessage('Выполнение плана…');
  try {
    const result = await api('/api/run', {...config(), edited, compare});
    if (request !== requestNumber) return;
    updatePlan(result.plan, true);
    showInputs(result.runs[result.runs.length - 1].input, result.image);
    showRuns(result.runs);
    engineMessage('');
  } catch (error) {
    if (request === requestNumber) engineMessage(error.message, true);
  } finally {
    if (request === requestNumber) setBusy(false);
  }
}

byId('configuration').addEventListener('submit', event => {
  event.preventDefault();
  if (plan && !byId('run').disabled) execute(false);
});
byId('compare-inputs').addEventListener('click', () => execute(true));
byId('reset-input').addEventListener('click', () => {
  showInputs(originalInput);
  resetOutput();
  engineMessage('');
});
for (const id of ['model', 'input-file', 'mode', 'tree']) {
  byId(id).addEventListener('change', () => {
    if (id === 'model') updateInputFiles();
    inspect(id === 'mode' || id === 'tree');
  });
}

function showTensors(show) {
  byId('diagrams').hidden = show;
  byId('tensor-panel').hidden = !show;
  byId('show-diagrams').setAttribute('aria-pressed', String(!show));
  byId('show-tensors').setAttribute('aria-pressed', String(show));
  if (!show) drawDiagrams();
}

byId('show-diagrams').addEventListener('click', () => showTensors(false));
byId('show-tensors').addEventListener('click', () => showTensors(true));
window.addEventListener('resize', drawDiagrams);

try {
  files = await api('/api/files');
  fillSelect('model', files.models, 'demo.model');
  updateInputFiles();
  fillSelect('tree', files.trees, 'optimizer.tree');
  fillSelect('compare-example', files.images, 'test-00000.pgm');
  for (const id of ['compare-tree', 'batches-tree']) fillSelect(id, files.trees, 'optimizer.tree');
  if (!files.trees.length) byId('mode').value = 'separate';
  navigate();
  await inspect();
} catch (error) {
  engineMessage(error.message, true);
  message(byId('recognition-message'), error.message, true);
}
