export function element(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = text;
  return result;
}

export const shapeText = shape => '[' + shape.join(' × ') + ']';
export const tensorText = tensor => tensor.name + ' ' + shapeText(tensor.shape);

export function canvasContext(canvas, width, height) {
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  const context = canvas.getContext('2d');
  context.scale(scale, scale);
  return context;
}

export function renderDiagram(host, nodes, graph, label, onSelect) {
  host.replaceChildren();
  if (!nodes.length) {
    const output = graph.tensors[graph.output];
    host.append(element('p', 'diagram-empty', 'Узлов нет · выход ' + tensorText(output)));
    return;
  }

  const producer = new Map();
  const levels = [];
  const positions = new Map();
  const edges = [];
  for (const node of nodes) {
    const parents = [...new Set(node.inputs)].filter(id => producer.has(id));
    const level = Math.max(0, ...parents.map(id => positions.get(producer.get(id)).level + 1));
    const row = (levels[level] ??= []);
    positions.set(node.id, {level, column: row.length});
    row.push(node.id);
    for (const id of parents) edges.push({from: producer.get(id), to: node.id, tensor: id});
    producer.set(node.output, node.id);
  }

  const nodeWidth = 246;
  const slotWidth = 270;
  const nodeHeight = 42;
  const rowGap = 25;
  const inset = 14;
  const maxColumns = Math.max(...levels.map(row => row.length));
  const width = Math.max(host.clientWidth, maxColumns * slotWidth);
  const height = 2 * inset + levels.length * (nodeHeight + rowGap) + 16;
  const stage = element('div', 'diagram');
  Object.assign(stage.style, {width: width + 'px', height: height + 'px'});
  const canvas = element('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  stage.append(canvas);
  const context = canvasContext(canvas, width, height);

  for (const pos of positions.values()) {
    const fromCenter = pos.column - (levels[pos.level].length - 1) / 2;
    pos.x = width / 2 + fromCenter * slotWidth;
    pos.y = inset + pos.level * (nodeHeight + rowGap);
  }

  function drawLink(fromX, fromY, toX, toY, text) {
    const middle = fromY + (toY - fromY) / 2;
    context.strokeStyle = '#78909e';
    context.lineWidth = 1.1;
    context.beginPath();
    context.moveTo(fromX, fromY);
    context.bezierCurveTo(fromX, middle, toX, middle, toX, toY);
    context.moveTo(toX - 3, toY - 4);
    context.lineTo(toX, toY);
    context.lineTo(toX + 3, toY - 4);
    context.stroke();
    if (text) {
      const caption = element('span', 'edge-label', text);
      // Keep the vertical line visible beside its tensor label.
      context.font = '0.71rem monospace';
      const alongside = fromX === toX && toX + 15 + context.measureText(text).width <= width;
      const labelX = alongside ? toX + 7 : (fromX + toX) / 2;
      Object.assign(caption.style, {left: labelX + 'px', top: (middle - 7) + 'px'});
      if (alongside) caption.style.transform = 'none';
      stage.append(caption);
    }
  }

  for (const edge of edges) {
    const from = positions.get(edge.from);
    const to = positions.get(edge.to);
    drawLink(from.x, from.y + nodeHeight, to.x, to.y, tensorText(graph.tensors[edge.tensor]));
  }

  const seen = new Set();
  for (const node of nodes) {
    const {x, y} = positions.get(node.id);
    const output = graph.tensors[node.output];
    const button = element('button', 'diagram-node');
    button.type = 'button';
    button.dataset.id = node.id;
    button.setAttribute('aria-label', label + ' ' + (node.id + 1) + ' · ' + node.operation + ' · ' + output.name);
    button.setAttribute('aria-pressed', 'false');
    Object.assign(button.style, {
      top: y + 'px', left: (x - nodeWidth / 2) + 'px', width: nodeWidth + 'px', height: nodeHeight + 'px',
    });
    const title = element('span', 'node-main');
    title.append(element('strong', 'operation', node.operation),
                 element('span', 'node-index', String(node.id + 1).padStart(2, '0')));
    button.append(title);
    const external = node.inputs.filter(id => !seen.has(id)).map(id => {
      const {name, shape} = graph.tensors[id];
      return name + ' [' + shape.join('×') + ']';
    });
    if (external.length) {
      const detail = element('span', 'node-external', external.join(' · '));
      detail.title = external.join(' · ');
      button.append(detail);
    } else {
      button.append(element('span', 'node-external', 'выход · ' + tensorText(output)));
    }
    seen.add(node.output);
    button.addEventListener('click', () => onSelect(node.id));
    stage.append(button);

    if (node.output === graph.output) {
      const endpoint = element('span', 'endpoint', 'выход · ' + tensorText(output));
      Object.assign(endpoint.style, {left: x + 'px', top: (y + nodeHeight + 14) + 'px'});
      drawLink(x, y + nodeHeight, x, y + nodeHeight + 14);
      stage.append(endpoint);
    }
  }

  host.append(stage);
}
