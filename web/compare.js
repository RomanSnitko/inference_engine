import {element, renderDiagram, shapeText} from './diagram.js';

const byId = id => document.getElementById(id);
const micro = ns => (ns / 1000).toFixed(3);
const deltaLabel = delta => 'парный Q1–Q3 ' + micro(delta.q1_ns) + '…' + micro(delta.q3_ns) + ' мкс';
const median = timing => micro(timing.median_ns) + ' [' + micro(timing.q1_ns) + '…' + micro(timing.q3_ns) + ']';

function table(host, headings, rows) {
  const result = element('table', 'table comparison-data');
  const header = result.createTHead().insertRow();
  for (const heading of headings) {
    const cell = element('th', '', heading);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = result.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
    }
  }
  host.replaceChildren(result);
}

function facts(host, rows) {
  const list = element('dl', 'result-facts');
  for (const [label, text] of rows) {
    const row = element('div');
    row.append(element('dt', '', label), element('dd', '', text));
    list.append(row);
  }
  host.replaceChildren(list);
}

function downloadReport(name, report) {
  const body = new Blob([JSON.stringify(report, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(body);
  const link = element('a');
  link.download = name;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function rasterPreview(image, digit) {
  const canvas = element('canvas', 'prepared-digit');
  canvas.width = canvas.height = 28;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Фактический вход сети, 28 на 28 пикселей');
  const context = canvas.getContext('2d');
  const raster = context.createImageData(28, 28);
  image.pixels.forEach((v, index) => raster.data.set([v, v, v, 255], index * 4));
  context.putImageData(raster, 0, 0);
  const info = element('div', 'prepared-info');
  const label = image.label === null ? 'Метка неизвестна' :
    (image.label_source === 'mnist' ? 'Метка MNIST · ' : 'Ваша метка · ') + image.label;
  info.append(element('span', 'muted', 'Ответ сети'), element('strong', 'prediction-number mono', digit),
              element('p', '', label));
  if (image.label !== null) {
    info.append(element('p', '', digit === image.label ? 'Совпал с меткой' : 'Отличается от метки'));
  }
  if (image.index !== null) info.append(element('p', 'mono muted', 'MNIST test · ' + image.index));
  const panel = element('div', 'prepared-layout');
  panel.append(canvas, info);
  byId('recognition-image').replaceChildren(
    panel, element('p', 'muted', 'Тёмный фон · светлый штрих · float32(pixel / 255)'),
    element('p', 'muted', image.name + (image.inverted ? ' · яркость инвертирована' : '')),
  );
}

function showComparison(result) {
  const runs = result.runs;
  const [separate, learned, fused] = runs;
  rasterPreview(result.image, separate.digits[0]);
  byId('recognition-results').hidden = false;
  byId('comparison-hardware').textContent = result.metadata.cpu + ' · ' + result.build + ' · ' + result.series + ' серий';
  table(byId('comparison-table'), ['Стратегия', 'Первый слой', 'Шаги', 'Ответ', 'run(), мкс [Q1…Q3]', 'Ускорение'],
        runs.map(run => {
          const mode = run.plan.mode;
          const choice = run.plan.candidates[0].strategy === 'fused' ? 'Слитное ядро' : 'MatMul + Add + ReLU';
          return [element('code', '', mode), mode === 'learned' ? 'Дерево: ' + choice : choice,
            run.plan.steps.length, run.digits[0], element('code', '', median(run.timing)), run.speedup.toFixed(2) + '×'];
        }));
  const sameClass = runs.every(run => run.vs_separate.same_digits);
  const sameLogits = runs.every(run => run.vs_separate.within_tolerance);
  const maxError = Math.max(...runs.map(run => run.vs_separate.max_abs));
  const accuracy = 'Класс ' + (sameClass ? 'совпал' : 'различается') + '. Логиты ' +
    (sameLogits ? 'в пределах допуска' : 'вне допуска') + '. Макс. |Δ| = ' + maxError.toExponential(2) + '.';
  const fusion = fused.speedup.toFixed(3) + '× к separate, ' + deltaLabel(result.fused_minus_separate) +
    (result.fused_minus_separate.within_spread ? '. Интервал включает ноль.' : '.');
  const learnedOverBest = ((result.learned_to_best - 1) * 100).toFixed(2);
  const equivalent = result.equivalent_fixed;
  let choiceText = learned.plan.candidates[0].strategy + ' · победитель по медиане ' + result.best_fixed +
    ' · ' + (result.learned_matches_winner ? 'план совпал' : 'план отличается') + '. ' +
    'Время learned к победителю: ' + (Number(learnedOverBest) > 0 ? '+' : '') + learnedOverBest + '%, ' +
    deltaLabel(result.learned_minus_best) + '.';
  if (result.learned_minus_best.within_spread) choiceText += ' Интервал включает ноль.';
  if (equivalent.length) {
    choiceText += ' Исполняемый план learned идентичен ' + equivalent.join(' / ') +
      '. Разницу замеров одинакового плана нельзя приписать дереву.';
  }
  const findings = [['Численный результат', accuracy], ['Эффект слияния', fusion], ['Выбор дерева', choiceText]];
  if (result.image.reference_logits) {
    const reference = result.image.reference_logits;
    const refDigit = reference.indexOf(Math.max(...reference));
    const refGap = Math.max(...runs.map(run => run.vs_pytorch.max_abs));
    const refStatus = refDigit === result.image.label ? '' : ' Эталон тоже отличается от метки.';
    findings.push(['Эталон PyTorch', 'Класс ' + refDigit + ' · макс. |Δ| C++ = ' + refGap.toExponential(2) +
      (runs.every(run => run.vs_pytorch.within_tolerance) ? ' · логиты в пределах допуска.' : ' · логиты вне допуска.') + refStatus]);
  }
  facts(byId('comparison-findings'), findings);

  const rows = separate.output.values.map((_, digit) => [
    digit, ...runs.map(run => element('code', '', run.output.values[digit].toPrecision(9))),
  ]);
  table(byId('comparison-logits'), ['Класс', ...runs.map(run => run.plan.mode)], rows);
}

function displayPlans(result) {
  const details = byId('comparison-plans');
  if (!result || !details.open || byId('compare-page').hidden) return;
  const run = result.runs.find(item => item.plan.mode === byId('comparison-mode').value);
  const plan = run.plan;
  const graphHost = byId('comparison-graph');
  const planHost = byId('comparison-plan');
  const candidate = plan.candidates[0];
  const learned = result.runs.find(item => item.plan.mode === 'learned').plan.candidates[0];

  function select(id) {
    const step = plan.steps.find(item => item.id === id);
    const nodes = new Set(step.sourceNodes);
    for (const button of graphHost.querySelectorAll('.diagram-node')) {
      button.setAttribute('aria-pressed', String(nodes.has(Number(button.dataset.id))));
    }
    for (const button of planHost.querySelectorAll('.diagram-node')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.id) === id));
    }

    const related = candidate.nodes.some(node => nodes.has(node));
    const [m, k, n] = learned.features;
    const output = plan.graph.tensors[step.output];
    const rows = [
      ['Выбранный шаг', step.operation + ' · ' + step.kernel + '()'],
      ['Выход шага', output.name + ' ' + shapeText(output.shape)],
    ];
    if (related) {
      const path = learned.trace.split(';').map(part => part.trim()).join(' → ');
      const ops = candidate.nodes.map(index => plan.graph.nodes[index].operation + ' #' + (index + 1));
      const buffers = result.runs.map(item => {
        const tensors = item.plan.graph.tensors;
        const names = candidate.nodes.slice(0, 2).map(id => item.plan.graph.nodes[id].output)
          .map(id => tensors[id]).filter(tensor => tensor.storage === 'workspace').map(tensor => tensor.name);
        return item.plan.mode + ' · ' + (names.join(', ') || 'нет буферов MatMul/Add');
      });
      rows.push(['Кандидат', ops.join(' → ')],
                ['Допустимость', candidate.allowed ? 'У промежуточных выходов MatMul и Add по одному потребителю.'
                  : 'Промежуточный результат нужен другому потребителю.'],
                ['Признаки дерева', 'M=' + m + ' · K=' + k + ' · N=' + n],
                ['Основание выбора learned', path || learned.decisionSource],
                ['Проверка замером', 'Лучший фиксированный по медиане · ' + result.best_fixed],
                ['Материализация выходов MatMul и Add', buffers.join(' | ')]);
    }
    facts(byId('comparison-plan-detail'), rows);
  }

  renderDiagram(graphHost, plan.graph.nodes, plan.graph, 'Узел', id =>
    select(plan.steps.find(step => step.sourceNodes.includes(id)).id));
  renderDiagram(planHost, plan.steps, plan.graph, 'Шаг', select);
  select(plan.steps.find(step => step.sourceNodes.includes(candidate.nodes[0])).id);
}

function showBatches(result) {
  byId('batches-results').hidden = false;
  const metadata = result.metadata;
  byId('batches-hardware').textContent = metadata.cpu + ' · ' + metadata.build + ' · ' + metadata.series + ' серий';
  const modes = ['separate', 'learned', 'fused'];
  table(byId('batches-table'), ['M', 'Выбор дерева', 'Победитель',
                               ...modes.map(mode => mode + ' · мкс [Q1…Q3]'),
                               'learned · мкс/кадр', 'learned · кадр/с', 'Argmax к одиночному'],
        result.batches.map(row => [
          row.M, row.choice, row.best_fixed + (row.learned_matches_winner ? ' · совпал' :
            row.fused_minus_separate.within_spread ? ' · в разбросе' : ' · дерево выбрало другой'),
          ...modes.map(mode => element('code', '', median(row.modes[mode]))),
          row.modes.learned.us_per_image.toFixed(2), Math.round(row.modes.learned.images_per_second),
          Math.min(...modes.map(mode => row.modes[mode].matches_single_digits)) + '/' + row.M,
        ]));
  const batches = result.batches;
  const matches = batches.filter(row => row.learned_matches_winner).length;
  const largestError = Math.max(...batches.flatMap(row => modes.map(mode => row.modes[mode].vs_single.max_abs)));
  const comparable = batches.every(row => modes.every(mode => row.modes[mode].vs_single.within_tolerance &&
    row.modes[mode].vs_separate.within_tolerance && row.modes[mode].vs_separate.same_digits &&
    row.modes[mode].matches_single_digits === row.M));
  const choices = new Set(batches.map(row => row.trace));
  let choiceText = 'Совпадение с победителем по медиане на ' + matches + ' из ' + batches.length + ' форм.';
  if (choices.size === 1) choiceText += ' Общий путь дерева: ' + batches[0].trace;
  if (batches.every(row => row.best_fixed === batches[0].best_fixed)) {
    choiceText += ' Лучший фиксированный вариант на всех формах — ' + batches[0].best_fixed + '.';
  }
  if (batches.every(row => row.equivalent_fixed.includes(batches[0].choice))) {
    choiceText += ' На всех размерах дерево повторяет одну фиксированную стратегию.';
  }
  facts(byId('batches-findings'), [
    ['Численная проверка', (comparable ? 'Классы совпали, логиты в пределах допуска.' :
      'Обнаружено расхождение с одиночным запуском или между планами.') +
      ' Максимум |Δ| к одиночному запуску: ' + largestError.toExponential(2) + '.'],
    ['Дерево и измерения', choiceText],
    ['Формы в обучении MVP', batches.some(row => row.seen_in_training === null) ?
      'Артефакты разбиения недоступны.' : batches.filter(row => row.seen_in_training).length +
      ' из ' + batches.length + ' точных форм встречались в обучении.'],
  ]);
}

export function createComparison(api, message) {
  const canvas = byId('digit-draw');
  const context = canvas.getContext('2d');
  const form = byId('recognition-form');
  let drawing = false;
  let hasStroke = false;
  let source = 'draw';
  let latest;
  let latestBatches;
  let previous;
  let inputVersion = 0;

  function invalidate() {
    inputVersion += 1;
    if (!latest) return;
    latest = undefined;
    byId('recognition-results').hidden = true;
    byId('recognition-image').replaceChildren(element('p', 'muted', 'Запустите сравнение для нового входа.'));
  }

  function clear() {
    context.fillStyle = '#000';
    context.fillRect(0, 0, canvas.width, canvas.height);
    hasStroke = false;
  }
  function point(event) {
    const box = canvas.getBoundingClientRect();
    return [(event.clientX - box.left) * canvas.width / box.width,
            (event.clientY - box.top) * canvas.height / box.height];
  }
  clear();
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drawing) return;
    event.preventDefault();
    invalidate();
    canvas.setPointerCapture(event.pointerId);
    previous = point(event);
    context.fillStyle = context.strokeStyle = '#fff';
    context.lineWidth = 19;
    context.lineCap = context.lineJoin = 'round';
    context.beginPath();
    context.arc(...previous, context.lineWidth / 2, 0, 2 * Math.PI);
    context.fill();
    drawing = hasStroke = true;
  });
  canvas.addEventListener('pointermove', event => {
    if (!drawing || !canvas.hasPointerCapture(event.pointerId)) return;
    const next = point(event);
    context.beginPath();
    context.moveTo(...previous);
    context.lineTo(...next);
    context.stroke();
    previous = next;
  });
  canvas.addEventListener('lostpointercapture', () => { drawing = false; });
  byId('draw-clear').addEventListener('click', () => {
    clear();
    invalidate();
  });

  for (const button of form.querySelectorAll('[data-source]')) {
    button.addEventListener('click', () => {
      if (source !== button.dataset.source) invalidate();
      source = button.dataset.source;
      for (const tab of form.querySelectorAll('[data-source]')) {
        tab.setAttribute('aria-pressed', String(tab === button));
        byId('recognition-' + tab.dataset.source).hidden = tab !== button;
      }
      byId('digit-label-wrap').hidden = source === 'example';
    });
  }
  for (const id of ['compare-example', 'compare-tree', 'digit-ink', 'digit-file', 'digit-label']) {
    byId(id).addEventListener('change', invalidate);
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const version = inputVersion;
    const report = byId('recognition-message');
    const button = byId('recognize');
    button.disabled = true;
    message(report, 'Подготовка входа и замеры трёх планов…');
    try {
      const payload = {source, tree: byId('compare-tree').value};
      if (source === 'example') payload.name = byId('compare-example').value;
      else {
        const value = byId('digit-label').value;
        if (value !== '') payload.label = Number(value);
        if (source === 'draw') {
          if (!hasStroke) throw new Error('Сначала нарисуйте цифру.');
          payload.content = canvas.toDataURL('image/png').split(',')[1];
        } else {
          const file = byId('digit-file').files[0];
          if (!file || file.size > 1_250_000) throw new Error('Выберите изображение до 1,25 МБ.');
          payload.name = file.name;
          payload.ink = byId('digit-ink').value;
          const bytes = new Uint8Array(await file.arrayBuffer());
          let binary = '';
          for (const byte of bytes) binary += String.fromCharCode(byte);
          payload.content = btoa(binary);
        }
      }
      const result = await api('/api/compare-digit', payload);
      if (version === inputVersion) {
        latest = result;
        showComparison(latest);
        displayPlans(latest);
      }
      message(report, '');
    } catch (error) {
      if (version === inputVersion) message(report, error.message, true);
      else message(report, '');
    } finally {
      button.disabled = false;
    }
  });

  byId('comparison-mode').addEventListener('change', () => displayPlans(latest));
  byId('comparison-plans').addEventListener('toggle', () => displayPlans(latest));
  byId('download-comparison').addEventListener('click', () => downloadReport('inferforge-image.json', latest));
  byId('download-batches').addEventListener('click', () => downloadReport('inferforge-batches.json', latestBatches));
  window.addEventListener('hashchange', () => requestAnimationFrame(() => displayPlans(latest)));
  window.addEventListener('resize', () => displayPlans(latest));
  byId('batches-form').addEventListener('submit', async event => {
    event.preventDefault();
    const button = byId('run-batches');
    const report = byId('batches-message');
    button.disabled = true;
    message(report, 'Проверка одиночных входов и замеры семи пакетов…');
    try {
      latestBatches = await api('/api/compare-batches', {tree: byId('batches-tree').value});
      showBatches(latestBatches);
      message(report, '');
    } catch (error) {
      message(report, error.message, true);
    } finally {
      button.disabled = false;
    }
  });
}
