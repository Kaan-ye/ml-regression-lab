// Enlarges figures and draws the sliders. All results were computed in Python and are only shown here.
{
  const BLUE = '#2a78d6', ORANGE = '#eb6834', AQUA = '#1baf7a', YELLOW = '#eda100', GREY = '#b9b8b0', INK = '#0b0b0b', SOFT = '#52514e';
  const percent = v => (100 * v).toFixed(1) + '%';

  const zoom = document.getElementById('zoom');
  for (const button of document.querySelectorAll('.shot button')) button.addEventListener('click', () => {
    const from = button.querySelector('img'), to = zoom.querySelector('img');
    to.src = from.src; to.alt = from.alt; zoom.showModal();
  });
  zoom.addEventListener('click', () => zoom.close());

  // A plot area with axes; draw(c, x, y) receives functions that turn values into pixels.
  function plot(canvas, o, draw) {
    const width = canvas.clientWidth, height = Math.round(Math.min(width * Math.max(o.ratio || .6, width < 460 ? .8 : 0), 440)), scale = devicePixelRatio || 1;
    if (!width) return;
    canvas.width = width * scale; canvas.height = height * scale; canvas.style.height = height + 'px';
    const c = canvas.getContext('2d'), left = 60, right = 18, top = 10, bottom = 44;
    c.scale(scale, scale); c.font = '13px Inter, system-ui, sans-serif'; c.lineJoin = 'round';
    const x = v => left + (v - o.x[0]) / (o.x[1] - o.x[0]) * (width - left - right);
    const y = v => height - bottom - (v - o.y[0]) / (o.y[1] - o.y[0]) * (height - top - bottom);
    c.strokeStyle = '#e1e0d9'; c.fillStyle = SOFT; c.lineWidth = 1;
    const xt = width < 460 ? o.xt.filter((_, i) => i % 2 === 0) : o.xt;
    c.textAlign = 'center';
    for (const t of xt) c.fillText(t, x(t), height - bottom + 18);
    c.fillText(o.xl, (left + width - right) / 2, height - 6);
    c.textAlign = 'right';
    for (const t of o.yt) { c.fillText(t, left - 7, y(t) + 4); c.beginPath(); c.moveTo(left, y(t)); c.lineTo(width - right, y(t)); c.stroke(); }
    c.save(); c.translate(13, (top + height - bottom) / 2); c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.fillText(o.yl, 0, 0); c.restore();
    c.save(); c.beginPath(); c.rect(left, top, width - left - right, height - top - bottom); c.clip();
    draw(c, x, y); c.restore();
  }
  const dot = (c, x, y, r, color) => { c.fillStyle = color; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); };
  const line = (c, points, color, width = 2.5) => {
    c.strokeStyle = color; c.lineWidth = width; c.beginPath();
    points.forEach((p, i) => i ? c.lineTo(...p) : c.moveTo(...p)); c.stroke();
  };
  const names = list => '<div class="names">' + list.map(([n, color]) => `<span style="--c:${color}">${n}</span>`).join('') + '</div>';
  const slider = (id, label, max, value) => `<label for="${id}"><span id="${id}-text">${label}</span><input type="range" id="${id}" min="0" max="${max}" value="${value}"></label>`;

  const mix = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);

  // Play button and slider for a sequence. show(i, f) draws step i, moved by the fraction f towards the next one.
  const controls = (id, max) => `<div class="run"><button type="button" class="play" id="${id}-play">Play</button>${slider(id, '', max, 0)}</div><output></output>`;
  function player(box, id, seconds, text, show) {
    const range = box.querySelector('#' + id), button = box.querySelector('#' + id + '-play'), max = +range.max;
    const calm = matchMedia('(prefers-reduced-motion: reduce)');
    let running = 0;
    const draw = (i, f = 0) => { const t = text(i); box.querySelector(`#${id}-text`).textContent = t; range.setAttribute('aria-valuetext', t); show(i, f); };
    const stop = () => { cancelAnimationFrame(running); running = 0; button.textContent = +range.value === max ? 'Replay' : 'Play'; };
    button.addEventListener('click', () => {
      if (running) { stop(); return draw(+range.value); }
      if (+range.value === max) range.value = 0;
      const from = +range.value; let start;
      button.textContent = 'Pause';
      const tick = now => {
        start ??= now;
        const at = Math.min(max, from + (now - start) / 1000 / seconds * max), i = Math.floor(at);
        range.value = i; draw(i, calm.matches ? 0 : at - i);
        if (at < max) running = requestAnimationFrame(tick); else stop();
      };
      running = requestAnimationFrame(tick);
    });
    range.addEventListener('input', stop);
    return () => { if (!running) draw(+range.value); };
  }

  const demos = {
    descent(box, d) {
      box.innerHTML = `<h3>Watch it learn: gradient descent</h3><p>My own NumPy version starts with a flat line at zero. Every update moves it a little downhill on the loss curve.</p>
        <div class="two wide2"><canvas role="img" aria-label="Houses with the current line"></canvas><canvas role="img" aria-label="Loss after every update"></canvas></div>
        ${names([['700 of the training houses', GREY], ['line so far', BLUE], ['exact solution', INK]])}${controls('descent-n', d.steps.length - 1)}`;
      const [left, right] = box.querySelectorAll('canvas'), last = d.steps.length - 1, top = Math.ceil(d.steps[0].loss);
      return player(box, 'descent-n', 7, i => `Update ${i}`, (i, f) => {
        const s = d.steps[i], n = d.steps[Math.min(i + 1, last)], [a, b] = mix(s.line, n.line, f), loss = s.loss + (n.loss - s.loss) * f;
        plot(left, {x: [0, 15], y: [-.3, 7], xt: [0, 3, 6, 9, 12, 15], yt: [0, 2, 4, 6], xl: 'Median income ($10,000s)', yl: 'Value ($100,000s)'}, (c, x, y) => {
          d.points.forEach(p => dot(c, x(p[0]), y(p[1]), 2, GREY));
          c.setLineDash([6, 5]); line(c, [0, 15].map(v => [x(v), y(d.exact[0] * v + d.exact[1])]), INK, 1.5); c.setLineDash([]);
          line(c, [0, 15].map(v => [x(v), y(a * v + b)]), BLUE, 3.5);
        });
        plot(right, {ratio: .92, x: [0, last], y: [0, top], xt: [0, 10, 20, 30, 40], yt: Array.from({length: top + 1}, (_, v) => v), xl: 'Update', yl: 'Loss (MSE)'}, (c, x, y) => {
          line(c, d.steps.map((p, j) => [x(j), y(p.loss)]), '#d5d4cc', 2);
          line(c, [...d.steps.slice(0, i + 1).map((p, j) => [x(j), y(p.loss)]), [x(i + f), y(loss)]], BLUE);
          dot(c, x(i + f), y(loss), 6, ORANGE);
        });
        box.querySelector('output').innerHTML = `<span><b>${s.loss.toFixed(2)}</b> loss</span><span><b>${s.line[0].toFixed(2)}</b> slope, exact: ${d.exact[0].toFixed(2)}</span>`;
      });
    },
    kmeans(box, d) {
      const colors = [BLUE, ORANGE, AQUA], rounds = d.steps.length;
      box.innerHTML = `<h3>Watch it learn: K-Means</h3><p>Two moves repeat: colour every customer by the closest centre, then move each centre to the middle of its colour. Shown with two of the four features and three centres.</p>
        <canvas role="img" aria-label="Customers coloured by cluster with moving centres"></canvas>${controls('kmeans-n', 2 * rounds - 1)}`;
      const at = i => i % 2 ? `Round ${(i + 1) / 2}: colour` : i ? `Round ${i / 2}: move` : 'Start';
      return player(box, 'kmeans-n', 14, at, (i, f) => {
        // Odd steps show new colours, even steps the centres after they moved.
        const r = Math.floor(i / 2), s = d.steps[r], labels = i % 2 ? s.labels : r ? d.steps[r - 1].labels : null;
        const next = i % 2 && r + 1 < rounds ? d.steps[r + 1].centres : s.centres, ease = f * f * (3 - 2 * f);
        plot(box.querySelector('canvas'), {x: [-.5, 20.5], y: [-.03, 1.03], xt: [0, 5, 10, 15, 20], yt: [0, .2, .4, .6, .8, 1], xl: 'Visits per month', yl: 'Discount share'}, (c, x, y) => {
          c.globalAlpha = .55; d.points.forEach((p, j) => dot(c, x(p[0]), y(p[1]), 2.6, labels ? colors[labels[j]] : GREY)); c.globalAlpha = 1;
          s.centres.forEach((from, j) => {
            const trail = d.steps.slice(0, r + 1).map(t => [x(t.centres[j][0]), y(t.centres[j][1])]), m = mix(from, next[j], ease), px = x(m[0]), py = y(m[1]);
            line(c, [...trail, [px, py]], INK, 1.5); dot(c, px, py, 11, '#fff'); dot(c, px, py, 9, INK); dot(c, px, py, 5, colors[j]);
          });
        });
        // Between two colourings the numbers of the last one stay visible.
        const seen = i % 2 ? r : r - 1, moved = seen > 0 ? [...d.steps[seen].labels].filter((v, j) => v !== d.steps[seen - 1].labels[j]).length : null;
        box.querySelector('output').innerHTML = `<span><b>${seen < 0 ? '–' : d.steps[seen].inertia.toFixed(0)}</b> inertia, lower is tighter</span><span><b>${moved ?? '–'}</b> customers changed group</span>`;
      });
    },
    perceptron(box, d) {
      box.innerHTML = `<h3>Watch it learn: perceptron</h3><p>It looks at one fruit at a time. Only a fruit on the wrong side moves the border.</p>
        <canvas role="img" aria-label="Fruits with the current border"></canvas>${names([['apple', BLUE], ['pear', ORANGE], ['ring: fruit that caused the correction', INK]])}${controls('perceptron-n', d.steps.length - 1)}`;
      const last = d.steps.length - 1, xr = [65, 245], yr = [0, 1];
      return player(box, 'perceptron-n', 16, i => `Correction ${i + 1}`, (i, f) => {
        const s = d.steps[i], n = d.steps[Math.min(i + 1, last)], ease = Math.min(1, f * 2), w = mix(s.border, n.border, ease);
        plot(box.querySelector('canvas'), {x: xr, y: yr, xt: [75, 100, 125, 150, 175, 200, 225], yt: [0, .2, .4, .6, .8, 1], xl: 'Weight (g)', yl: 'Redness'}, (c, x, y) => {
          // Tint both sides by clipping the plot area with the border.
          const side = v => w[0] * v[0] + w[1] * v[1] + w[2], corners = [[xr[0], yr[0]], [xr[1], yr[0]], [xr[1], yr[1]], [xr[0], yr[1]]], cut = [];
          for (const [sign, color] of [[1, '#dbe8f9'], [-1, '#fce3d9']]) {
            const area = [];
            corners.forEach((p, j) => {
              const q = corners[(j + 1) % 4], a = side(p), b = side(q);
              if (a * sign >= 0) area.push(p);
              if (a * b < 0) { const m = mix(p, q, a / (a - b)); area.push(m); if (sign === 1) cut.push(m); }
            });
            if (area.length) { c.fillStyle = color; c.beginPath(); area.forEach(p => c.lineTo(x(p[0]), y(p[1]))); c.fill(); }
          }
          if (cut.length === 2) line(c, cut.map(p => [x(p[0]), y(p[1])]), INK, 3);
          d.points.forEach((p, j) => dot(c, x(p[0]), y(p[1]), 3.2, d.labels[j] === '1' ? BLUE : ORANGE));
          const p = d.points[(ease < 1 && f ? n : s).row]; c.strokeStyle = INK; c.lineWidth = 2.5; c.beginPath(); c.arc(x(p[0]), y(p[1]), 9, 0, 7); c.stroke();
        });
        box.querySelector('output').innerHTML = `<span><b>${s.wrong}</b> of ${d.points.length} fruits on the wrong side</span><span>pass ${s.pass} over the data</span>`;
      });
    },
    knn(box, d) {
      const colors = [ORANGE, BLUE, AQUA], light = ['#f9d3c4', '#bfd7f3', '#bbe7d7'];
      box.innerHTML = `<h3>Try it: how many neighbours should vote?</h3><p>Dots are known plants. The background is the species that would be predicted there.</p>
        <canvas role="img" aria-label="Map of predicted species"></canvas>${names(d.names.map((n, i) => [n, colors[i]]))}
        ${slider('knn-k', 'k', d.steps.length - 1, 0)}<label class="check"><input type="checkbox" id="knn-best"> Show the best possible map</label><output></output>`;
      const range = box.querySelector('#knn-k'), best = box.querySelector('#knn-best');
      return () => {
        const s = d.steps[range.value], map = best.checked ? d.best : s.map;
        box.querySelector('#knn-k-text').textContent = `k = ${s.k}`; range.setAttribute('aria-valuetext', `${s.k} neighbours`);
        plot(box.querySelector('canvas'), {x: d.x, y: d.y, xt: [0, 10, 20, 30, 40], yt: [0, 500, 1000, 1500, 2000], xl: 'Temperature (°C)', yl: 'Rainfall (mm)'}, (c, x, y) => {
          const w = (d.x[1] - d.x[0]) / d.columns, h = (d.y[1] - d.y[0]) / d.rows;
          for (let i = 0; i < map.length; i++) {
            const col = i % d.columns, row = (i - col) / d.columns, px = x(d.x[0] + col * w), py = y(d.y[0] + (row + 1) * h);
            c.fillStyle = light[map[i]]; c.fillRect(px, py, x(d.x[0] + (col + 1) * w) - px + .6, y(d.y[0] + row * h) - py + .6);
          }
          d.points.forEach((p, i) => dot(c, x(p[0]), y(p[1]), 2, colors[d.labels[i]]));
        });
        box.querySelector('output').innerHTML = best.checked ? '<span>This is the rule used by the generator. No model can do better.</span>'
          : `<span><b>${percent(s.train)}</b> on training plants</span><span><b>${percent(s.validation)}</b> on held-out plants</span>`;
      };
    },
    threshold(box, d) {
      box.innerHTML = `<h3>Try it: when should the shop act?</h3><p>1,000 test customers. A missed customer costs 5, a false alarm costs 1.</p>
        <div class="two"><canvas role="img" aria-label="Average cost for every threshold"></canvas><div class="matrix"></div></div>
        ${slider('threshold-t', 'Threshold', 98, 49)}<output></output>`;
      const range = box.querySelector('input'), top = Math.max(...d.steps.map(s => s.cost)) * 1.1;
      return () => {
        const s = d.steps[range.value];
        box.querySelector('#threshold-t-text').textContent = `Threshold ${s.t.toFixed(2)}`; range.setAttribute('aria-valuetext', s.t.toFixed(2));
        plot(box.querySelector('canvas'), {x: [0, 1], y: [0, top], xt: [0, .25, .5, .75, 1], yt: [0, .5, 1], xl: 'Threshold', yl: 'Cost per customer'}, (c, x, y) => {
          line(c, d.steps.map(p => [x(p.t), y(p.cost)]), BLUE); dot(c, x(s.t), y(s.cost), 8, '#fff'); dot(c, x(s.t), y(s.cost), 6, ORANGE);
        });
        box.querySelector('.matrix').innerHTML = [['Left, and was found', s.tp, '#d9ecff'], ['Left, but was missed', s.fn, '#fbdccf'], ['Stayed, false alarm', s.fp, '#fdeee7'], ['Stayed, left alone', s.tn, '#eef4fc']]
          .map(([n, v, color]) => `<div style="background:${color}"><b>${v}</b>${n}</div>`).join('');
        box.querySelector('output').innerHTML = `<span><b>${s.cost.toFixed(2)}</b> cost per customer</span><span><b>${percent((s.tp + s.tn) / (s.tp + s.tn + s.fp + s.fn))}</b> accuracy</span>`;
      };
    },
    dbscan(box, d) {
      const colors = [BLUE, ORANGE, AQUA, YELLOW, '#8a5cc2'];
      box.innerHTML = `<h3>Try it: how close is close?</h3><p>Points within the radius of each other can join the same cluster.</p>
        <canvas role="img" aria-label="Map of delivery addresses coloured by cluster"></canvas>
        ${names([['largest cluster', BLUE], ['second', ORANGE], ['third', AQUA], ['fourth', YELLOW], ['all smaller clusters', '#8a5cc2'], ['noise', GREY]])}
        ${slider('dbscan-eps', 'Radius', d.steps.length - 1, 2)}<output></output>`;
      const range = box.querySelector('input');
      return () => {
        const s = d.steps[range.value];
        box.querySelector('#dbscan-eps-text').textContent = `Radius ${s.eps.toFixed(2)} km`; range.setAttribute('aria-valuetext', `${s.eps} kilometres`);
        plot(box.querySelector('canvas'), {x: [-.3, 14.3], y: [-.3, 10.3], xt: [0, 2, 4, 6, 8, 10, 12, 14], yt: [0, 5, 10], xl: 'East (km)', yl: 'North (km)'}, (c, x, y) =>
          d.points.forEach((p, i) => dot(c, x(p[0]), y(p[1]), 2.6, s.labels[i] === '.' ? GREY : colors[s.labels[i]])));
        box.querySelector('output').innerHTML = `<span><b>${s.clusters}</b> cluster${s.clusters === 1 ? '' : 's'}</span><span><b>${percent(s.noise)}</b> noise</span><span><b>${s.ari.toFixed(2)}</b> agreement with the truth (ARI)</span>`;
      };
    },
    boosting(box, d) {
      box.innerHTML = `<h3>Try it: add one small tree at a time</h3><p>Dots are single hours on dry working days. The line is the prediction so far.</p>
        <canvas role="img" aria-label="Rentals by hour with the current prediction"></canvas>${slider('boosting-n', 'Trees', d.steps.length - 1, 3)}<output></output>`;
      const range = box.querySelector('input');
      return () => {
        const s = d.steps[range.value];
        box.querySelector('#boosting-n-text').textContent = `${s.trees} tree${s.trees === 1 ? '' : 's'}`;
        plot(box.querySelector('canvas'), {x: [-.7, 23.7], y: [0, 270], xt: [0, 3, 6, 9, 12, 15, 18, 21], yt: [0, 50, 100, 150, 200, 250], xl: 'Hour of day', yl: 'Rentals'}, (c, x, y) => {
          d.points.forEach((p, i) => dot(c, x(p[0] + (i * 7 % 11 - 5) * .06), y(p[1]), 1.8, GREY));
          line(c, s.line.flatMap((v, h) => [[x(h - .5), y(v)], [x(h + .5), y(v)]]), BLUE, 3);
        });
        box.querySelector('output').innerHTML = `<span><b>${s.rmse.toFixed(1)}</b> typical error on these hours (RMSE)</span>${s.trees ? '' : '<span>Without trees the prediction is the mean.</span>'}`;
      };
    },
    poly(box, d) {
      box.innerHTML = `<h3>Try it: bend the curve and watch the future</h3><p>The model sees 2000 to 2019. The last five years are the test.</p>
        <canvas role="img" aria-label="CO2 series with the fitted curve and its forecast"></canvas>${names([['simulated CO₂', GREY], ['fit', BLUE], ['forecast', ORANGE]])}
        ${slider('poly-d', 'Degree', 7, 3)}<label class="check"><input type="checkbox" id="poly-s"> Add a yearly cycle</label><output></output>`;
      const range = box.querySelector('#poly-d'), season = box.querySelector('#poly-s');
      return () => {
        const degree = +range.value + 1, s = d.steps[degree + (season.checked ? 's' : '')], year = i => 2000 + i / 12;
        box.querySelector('#poly-d-text').textContent = `Degree ${degree}`; range.setAttribute('aria-valuetext', `degree ${degree}`);
        plot(box.querySelector('canvas'), {x: [2000, 2025], y: [360, 450], xt: [2000, 2005, 2010, 2015, 2020, 2025], yt: [360, 380, 400, 420, 440], xl: 'Year', yl: 'CO₂ (ppm)'}, (c, x, y) => {
          c.fillStyle = '#fdf1eb'; c.fillRect(x(2020), 0, x(2025) - x(2020), 1000);
          const at = (v, i) => [x(year(i)), y(v)];
          line(c, d.actual.map(at), '#9b9a93', 1.8);
          line(c, s.line.map(at).slice(0, d.split), BLUE); line(c, s.line.map(at).slice(d.split - 1), ORANGE);
        });
        box.querySelector('output').innerHTML = `<span><b>${s.train.toFixed(2)}</b> ppm error on the past</span><span><b>${s.test.toFixed(2)}</b> ppm error on the future</span>`;
      };
    },
  };

  for (const box of document.querySelectorAll('[data-demo]')) {
    const key = box.dataset.demo, update = demos[key](box, JSON.parse(document.getElementById('demo-' + key).textContent));
    box.addEventListener('input', update);
    let width = 0;
    const watch = new ResizeObserver(() => { const w = box.clientWidth; if (w !== width) { width = w; update(); } });
    watch.observe(box); document.fonts?.ready.then(update);
  }
}
