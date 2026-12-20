/* Weka Web — page "AI for Business — Project 1: Customer Support Message Routing".
 * Guided workflow over the Text Lab (js/textlab.js): data → StringToWordVector → FilteredClassifier × 5 models on the same
 * stratified folds → comparison, confusion matrices, explanations, playground, exports (CSV / JSON / PDF / Colab). */
(function () {
  'use strict';
  const W = window.WEKA, U = W.Utils, App = window.App, h = App.h, C = App.charts, T = W.TextLab;

  const FLOW_DEFAULT = [L`Customer message`, L`Text preprocessing (StringToWordVector)`, L`ML model (FilteredClassifier)`, L`Predicted category`, L`Support team or chatbot`];
  const P1 = (App.p1 = {
    client: null, clientData: null, prepared: null, run: null, partial: [], running: false, vocab: null, vocabQ: '', sel: null, matrixSel: null, pred: null,
    filterOpts: Object.assign(T.defaultFilterOptions(), App.store.get('p1.filter', {})),
    cfg: Object.assign({ mode: 'cv', folds: 10, seed: 1, percentage: 80, models: T.MODELS.map((m) => m.id), threshold: 0.6 }, App.store.get('p1.cfg', {})),
    depts: Object.assign({}, T.DEPARTMENTS, App.store.get('p1.depts', {})),
    flow: App.store.get('p1.flow', null) || FLOW_DEFAULT.slice(),
    message: '', playModel: null,
  });
  const save = () => { App.store.set('p1.filter', P1.filterOpts); App.store.set('p1.cfg', P1.cfg); App.store.set('p1.depts', P1.depts); };
  const saveFlow = (edited) => App.store.set('p1.flow', edited ? P1.flow : null); // stored only after an edit, else it follows the language
  const ATTRIBUTION = 'Bitext Innovations (2024). Bitext Customer Service Tagged Training Dataset for LLM-based Virtual Assistants. Hugging Face. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset';
  const f4 = (v) => (v === null || v === undefined || v !== v ? 'NaN' : v.toFixed(4));
  const f2 = (v) => (v === null || v === undefined || v !== v ? '–' : U.d2s(v, 2));
  const secs = (v) => (v < 10 ? U.d2s(v, 2) : U.d2s(v, 1)) + ' s';

  /** The data of the page: the current data set made ready for text classification (copy; the original is not changed). */
  function prepared() {
    const d = App.state.data;
    if (!d) return null;
    if (P1.prepared && P1.prepared.src === d) return P1.prepared;
    const p = T.prepare(d);
    P1.prepared = { src: d, data: p.data, notes: p.notes, stats: T.stats(p.data) };
    return P1.prepared;
  }
  /** Opens a data file and stays on this page (App.openData would switch to Preprocess). */
  const openHere = async () => {
    const f = await App.openFileDialog();
    if (!f) return;
    try { const d = await App.parseFile(f); App.loadNew(d, f.name); App.go('project1'); } catch (e) { App.error(e); }
  };
  const ready = (p) => p && T.textAttribute(p.data) >= 0 && p.data.classIndex >= 0 && p.data.classAttr.type === 'nominal';
  const results = () => (P1.run ? P1.run.results : P1.partial);

  // ------------------------------------------------------------------ layout helpers
  const card = (id, icon, title, body, ...extra) => h('div.card.p1-card', { id: 'p1-' + id }, App.cardHead(icon, title, ...extra), h('div.card-body', body));
  const note = (text, warn) => h('div.callout' + (warn ? '.warn' : ''), App.icon('info'), h('div', text));
  const go = (id) => { const el = document.getElementById('p1-' + id); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); };

  function stepsCard(p) {
    const ok = ready(p), res = results();
    const steps = [
      { id: 'data', t: L`Load customer_support.arff or .csv`, done: ok },
      { id: 'data', t: L`Explore the messages and the 11 categories`, done: ok },
      { id: 'filter', t: L`Text preprocessing: StringToWordVector (lower-case)`, done: ok },
      { id: 'filter', t: L`Preview the vocabulary`, done: !!P1.vocab },
      { id: 'run', t: L`Run the 5 classifiers (FilteredClassifier, 10-fold CV)`, done: !!P1.run },
      { id: 'results', t: L`Compare accuracy, weighted F1 and confusion matrices`, done: !!P1.run },
      { id: 'explain', t: L`Explain the models and test new messages`, done: !!P1.pred },
      { id: 'export', t: L`Export the results and the Colab notebook`, done: !!P1.exported },
    ];
    let current = steps.findIndex((s) => !s.done);
    void res;
    return card('steps', 'list', L`Guided workflow`, h('ol.p1-steps', steps.map((s, i) => h('li' + (s.done ? '.done' : i === current ? '.current' : ''), { on: { click: () => go(s.id) } },
      h('span.n', s.done ? '✓' : String(i + 1)), h('span', s.t)))));
  }

  // ------------------------------------------------------------------ flowchart (editable)
  function flowCard() {
    const box = h('div.p1-flow');
    const draw = () => {
      App.clear(box);
      P1.flow.forEach((t, i) => {
        if (i) box.appendChild(h('div.p1-arrow', '→'));
        const n = h('div.p1-node' + (i === 2 ? '.model' : ''), { contenteditable: 'true', spellcheck: 'false', title: L`Click to edit`,
          on: { input: () => { P1.flow[i] = n.textContent.trim(); saveFlow(true); }, keydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); n.blur(); } } } }, t);
        box.appendChild(n);
      });
    };
    draw();
    const svgExport = () => {
      const w = 190, gap = 46, hgt = 74, n = P1.flow.length, width = n * w + (n - 1) * gap + 20;
      const esc = App.esc;
      const wrap = (t) => { const words = t.split(/\s+/), lines = []; let cur = ''; for (const x of words) { if ((cur + ' ' + x).trim().length > 22) { if (cur) lines.push(cur); cur = x; } else cur = (cur + ' ' + x).trim(); } if (cur) lines.push(cur); return lines.slice(0, 3); };
      let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${hgt + 20}" font-family="Arial, sans-serif" font-size="13"><defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4f46e5"/></marker></defs>`;
      P1.flow.forEach((t, i) => {
        const x = 10 + i * (w + gap);
        s += `<rect x="${x}" y="10" width="${w}" height="${hgt}" rx="12" fill="${i === 2 ? '#eef0ff' : '#ffffff'}" stroke="#4f46e5" stroke-width="1.6"/>`;
        const ls = wrap(t);
        ls.forEach((l, k) => { s += `<text x="${x + w / 2}" y="${10 + hgt / 2 + (k - (ls.length - 1) / 2) * 16 + 4}" text-anchor="middle" fill="#1f2340">${esc(l)}</text>`; });
        if (i < n - 1) s += `<line x1="${x + w + 4}" y1="${10 + hgt / 2}" x2="${x + w + gap - 6}" y2="${10 + hgt / 2}" stroke="#4f46e5" stroke-width="2" marker-end="url(#a)"/>`;
      });
      App.download('project1-flowchart.svg', s + '</svg>', 'image/svg+xml');
    };
    return card('flow', 'layers', L`Flowchart: automatic routing of a support message`, h('div',
      box,
      h('div.row', { style: { marginTop: '12px' } },
        h('button.btn.sm', { on: { click: () => { P1.flow.push(L`New step`); saveFlow(true); draw(); } } }, App.icon('plus'), L`Add step`),
        h('button.btn.sm', { on: { click: () => { if (P1.flow.length > 2) { P1.flow.pop(); saveFlow(true); draw(); } } } }, App.icon('trash'), L`Remove last`),
        h('button.btn.sm', { on: { click: () => { P1.flow = FLOW_DEFAULT.slice(); saveFlow(false); draw(); } } }, L`Reset`),
        h('button.btn.sm', { on: { click: svgExport } }, App.icon('download'), 'SVG'),
        h('span.muted.small', L`Click a box to edit its text.`))));
  }

  // ------------------------------------------------------------------ data
  function dataCard(p) {
    if (!p) {
      return card('data', 'data', L`1 · Data`, h('div',
        h('p', L`Open the file of the project (customer_support.arff or customer_support.csv). It is read here, in the browser; nothing is uploaded.`),
        h('div.btn-group', h('button.btn.primary', { on: { click: openHere } }, App.icon('upload'), L`Open file`)),
        h('p.small.muted', { style: { marginTop: '10px' } }, L`Data source: `, ATTRIBUTION)));
    }
    const s = p.stats, d = p.data;
    const body = h('div');
    for (const n of p.notes) body.appendChild(note(n));
    if (!ready(p)) {
      body.appendChild(note(L`This data set has no text (string) attribute and nominal class. Open customer_support.arff / .csv, or a CSV file with a text column and a category column.`, true));
      body.appendChild(h('div.btn-group', { style: { marginTop: '10px' } }, h('button.btn.primary', { on: { click: openHere } }, App.icon('upload'), L`Open file`)));
      return card('data', 'data', L`1 · Data`, body);
    }
    const stat = (label, value, sub) => h('div.stat', h('div.label', label), h('div.value', value), sub ? h('div.sub', sub) : null);
    body.appendChild(h('div.stats', { style: { marginTop: p.notes.length ? '12px' : 0 } },
      stat(L`Messages`, s.instances.toLocaleString(I18N.locale()), App.state.fileName || d.relation),
      stat(L`Text attribute`, s.textAttribute, L`string`),
      stat(L`Class`, s.classAttribute, L`${s.classes.length} categories`),
      stat(L`Words per message`, U.d2s(s.avgWords, 1), L`min ${s.minWords} · max ${s.maxWords}`),
      stat(L`Placeholders {{…}}`, s.placeholders, L`in ${s.placeholderMessages || 0} messages, e.g. {{Order Number}}`),
      stat(L`Duplicates / empty`, `${s.duplicates} / ${s.empty}`, L`missing text: ${s.missingText}`)));
    const tot = U.sum(s.classes.map((c) => c.count));
    const unusual = s.classes.filter((c) => T.LABEL_NOTES[c.label]);
    body.appendChild(h('div.grid.p1-datagrid', { style: { marginTop: '16px', alignItems: 'start' } },
      h('div', h('div.field-label', { style: { marginBottom: '6px' } }, L`Class distribution`),
        C.bars(s.classes.map((c, i) => ({ label: c.label, value: c.count, color: App.color(i) })), { width: 470, labelW: 120, fmt: (v) => v + ' (' + U.d2s((100 * v) / Math.max(1, tot), 1) + '%)' })),
      h('div', h('div.field-label', { style: { marginBottom: '6px' } }, L`Sample messages`),
        h('div.p1-samples', sampleRows(d, 8)),
        unusual.length ? note(L`The file uses the labels ${unusual.map((c) => c.label + ' (≈ ' + T.LABEL_NOTES[c.label] + ')').join(', ')}; the assignment names the categories in brackets. Weka Web keeps the labels of the file.`) : null)));
    body.appendChild(h('p.small.muted', { style: { marginTop: '12px' } }, L`Data source: `, ATTRIBUTION));
    return card('data', 'data', L`1 · Data`, body);
  }
  function sampleRows(d, n) {
    const j = T.textAttribute(d), ci = d.classIndex, out = [];
    const k = d.attributes[ci].values.length, seen = new Set();
    for (let i = 0; i < d.numInstances && out.length < n; i++) {
      const c = d.rows[i][ci];
      if (seen.has(c) && seen.size < Math.min(n, k)) continue;
      seen.add(c);
      out.push(h('div.p1-sample', h('span.pill', d.attributes[ci].values[c]), h('span', d.attributes[j].values[d.rows[i][j]])));
    }
    return out;
  }

  // ------------------------------------------------------------------ filter + vocabulary
  function filterCard(p) {
    const spec = W.Text.STWV;
    const cmd = h('div.cmdline');
    const upd = () => { cmd.textContent = spec.path + ' ' + W.optionString(spec, P1.filterOpts); save(); };
    const formBox = h('div');
    const renderForm = () => { App.clear(formBox).appendChild(App.optionsForm(spec, P1.filterOpts, (v) => { P1.filterOpts = v; P1.vocab = null; upd(); renderVocab(); }).el); upd(); };
    const preset = (o) => { P1.filterOpts = Object.assign(T.defaultFilterOptions(), o); P1.vocab = null; renderForm(); renderVocab(); };
    const vocabBox = h('div');
    const renderVocab = () => {
      App.clear(vocabBox);
      if (!P1.vocab) { vocabBox.appendChild(h('p.muted.small', L`Press “Preview vocabulary” to see the words and their frequencies.`)); return; }
      const v = P1.vocab, q = P1.vocabQ.trim().toLowerCase();
      const rows = v.words.filter((w) => !q || w.word.toLowerCase().includes(q)).slice(0, 300);
      const mx = v.words.length ? v.words[0].tf : 1;
      const search = h('input.input', { placeholder: L`Search a word…`, value: P1.vocabQ, on: { input: () => { P1.vocabQ = search.value; renderVocab(); const s = vocabBox.querySelector('input'); if (s) { s.focus(); s.setSelectionRange(s.value.length, s.value.length); } } } });
      vocabBox.append(
        h('div.row', { style: { marginBottom: '8px' } }, h('b', L`${v.size} words`), h('span.muted.small', L`from ${v.documents} messages`), h('div.grow'), search),
        h('div.table-wrap', { style: { maxHeight: '340px' } }, h('table.tbl.compact', h('thead', h('tr', h('th', '#'), h('th', L`Word`), h('th.num', L`Frequency`), h('th.num', L`Messages (df)`), h('th.num', 'IDF = ln(N/df)'), h('th', ''))),
          h('tbody', rows.map((w) => h('tr', h('td.muted', v.words.indexOf(w) + 1), h('td.mono', w.word), h('td.num', w.tf), h('td.num', w.df), h('td.num', U.d2s(w.idf, 3)), h('td', { style: { width: '30%' } }, h('div.bar', { style: { width: (100 * w.tf) / mx + '%' } }))))))),
        note(L`Preview on all ${v.documents} messages, for exploration only. The classifiers never use this vocabulary: inside FilteredClassifier, StringToWordVector is fitted again on the training part of every fold.`));
    };
    const preview = async () => {
      try {
        const c = await client(p);
        btn.disabled = true;
        P1.vocab = await c.vocabulary(P1.filterOpts, 5000);
        renderVocab(); refreshSteps();
      } catch (e) { App.error(e); } finally { btn.disabled = false; }
    };
    const btn = h('button.btn.primary', { disabled: !ready(p), on: { click: preview } }, App.icon('search'), L`Preview vocabulary`);
    renderForm(); renderVocab();
    return card('filter', 'filter', L`2 · Text preprocessing: StringToWordVector`, h('div.grid', { style: { gridTemplateColumns: 'minmax(0,1fr) minmax(0,1.25fr)', gap: '22px', alignItems: 'start' } },
      h('div',
        h('div.field-label', { style: { marginBottom: '6px' } }, L`Representation`),
        h('div.btn-group', { style: { marginBottom: '12px' } },
          h('button.btn.sm', { on: { click: () => preset({}) } }, L`Binary presence (WEKA default)`),
          h('button.btn.sm', { on: { click: () => preset({ C: true }) } }, L`Word counts`),
          h('button.btn.sm', { on: { click: () => preset({ C: true, T: true }) } }, 'TF'),
          h('button.btn.sm', { on: { click: () => preset({ I: true }) } }, 'IDF'),
          h('button.btn.sm', { on: { click: () => preset({ C: true, T: true, I: true }) } }, 'TF-IDF'),
          h('button.btn.sm', { on: { click: () => preset({ tokenizer: 'ngram', ngramMin: 1, ngramMax: 2 }) } }, L`Unigrams + bigrams`)),
        formBox,
        h('div.field', h('label', L`WEKA command line`), cmd),
        h('div.p1-legend', h('b', L`Exact WEKA options: `), L`every option above maps to a StringToWordVector option of WEKA 3.8.7 (tokenizer, stop words and stemmer included) and gives the same words and values. `,
          h('b', L`Extra in Weka Web: `), L`presets, the vocabulary preview, automatic detection of text columns in CSV files. `, L`Lower-casing is on here (the assignment asks for lowerCaseTokens = True); WEKA's default is off.`)),
      h('div', h('div.row', { style: { marginBottom: '10px' } }, btn), vocabBox)));
  }

  // ------------------------------------------------------------------ run
  async function client(p) {
    if (!P1.client || P1.clientData !== p.data) {
      if (P1.client) P1.client.terminate();
      P1.client = new T.Client();
      P1.clientData = p.data;
      P1.run = null; P1.partial = []; P1.pred = null;
      await P1.client.load(p.data);
    } else if (!P1.client.loaded) await P1.client.load(p.data);
    return P1.client;
  }
  let runner = null, refreshResults = () => {}, refreshSteps = () => {};
  function runCard(p) {
    runner = App.runner();
    const sel = new Set(P1.cfg.models);
    const checks = T.MODELS.map((m) => {
      const inp = h('input', { type: 'checkbox', checked: sel.has(m.id), on: { change: () => { if (inp.checked) sel.add(m.id); else sel.delete(m.id); P1.cfg.models = T.MODELS.filter((x) => sel.has(x.id)).map((x) => x.id); save(); } } });
      return h('label.p1-check', inp, h('span', h('b', m.id), h('span.muted.small', ' ' + W.findClassifier(m.base).path + (m.opts ? ' ' + m.opts : ''))));
    });
    const modeSel = h('select.select', { on: { change: () => { P1.cfg.mode = modeSel.value; save(); syncMode(); } } },
      h('option', { value: 'cv', selected: P1.cfg.mode === 'cv' }, L`Stratified cross-validation (WEKA)`),
      h('option', { value: 'stratsplit', selected: P1.cfg.mode === 'stratsplit' }, L`Stratified hold-out (e.g. 80/20)`),
      h('option', { value: 'split', selected: P1.cfg.mode === 'split' }, L`Percentage split (WEKA, not stratified)`));
    const num = (key, min, max) => h('input.input', { type: 'number', value: P1.cfg[key], min, max, style: { width: '90px' }, on: { input: (e) => { const v = Math.trunc(+e.target.value); if (v >= min && v <= max) { P1.cfg[key] = v; save(); } } } });
    const foldsF = h('div.field', h('label', L`Folds`), num('folds', 2, 50));
    const pctF = h('div.field', h('label', L`Training %`), num('percentage', 10, 95));
    const syncMode = () => { foldsF.style.display = P1.cfg.mode === 'cv' ? '' : 'none'; pctF.style.display = P1.cfg.mode === 'cv' ? 'none' : ''; };
    syncMode();
    const runBtn = h('button.btn.primary.lg', { disabled: !ready(p) || P1.running, on: { click: () => start() } }, App.icon('play'), L`Run All Text Classifiers`);
    const stopBtn = h('button.btn.lg', { disabled: true, on: { click: () => stop() } }, App.icon('stop'), L`Stop`);
    const where = h('div.muted.small');
    const start = async () => {
      if (P1.running) return;
      const models = T.MODELS.filter((m) => sel.has(m.id));
      if (!models.length) { App.toast(L`Select at least one model.`, 'error'); return; }
      P1.running = true; runBtn.disabled = true; stopBtn.disabled = false; stopBtn.dataset.hard = '';
      P1.run = null; P1.partial = []; P1.pred = null; P1.matrixPicked = false; refreshResults();
      runner.start();
      const t0 = performance.now();
      try {
        const c = await client(p);
        where.textContent = c.mode === 'worker' ? L`Running in a Web Worker: the page stays responsive.` : L`Running on the page (Web Workers need http://; open Weka Web from a web server for a responsive page).`;
        const cfg = { models, filterOptions: P1.filterOpts, mode: P1.cfg.mode, folds: P1.cfg.folds, seed: P1.cfg.seed, percentage: P1.cfg.percentage };
        const run = await c.run(cfg, (f, msg) => { runner.progress(f, msg + ' · ' + secs((performance.now() - t0) / 1000)); }, (r) => { P1.partial.push(r); refreshResults(); });
        run.filterOptions = Object.assign({}, P1.filterOpts); run.cfg = cfg; run.created = new Date().toISOString(); run.mode = c.mode;
        P1.run = run; P1.sel = P1.playModel = (run.results.find((r) => r.id === 'NaiveBayesMultinomial') || run.results[0]).id;
        runner.done(L`Done in ${secs((performance.now() - t0) / 1000)}`);
        App.toast(L`${run.results.length} models evaluated.`, 'success');
      } catch (e) {
        runner.fail(e.message);
        if (!/Cancel/i.test(e.message)) App.error(e); else App.toast(L`Stopped. Results of the finished models are kept.`, 'info');
      } finally {
        P1.running = false; runBtn.disabled = false; stopBtn.disabled = true;
        refreshResults(); refreshSteps();
      }
    };
    const stop = () => {
      if (!P1.client) return;
      if (stopBtn.dataset.hard) { P1.client.terminate(); P1.partial = []; refreshResults(); return; }
      P1.client.cancel(); stopBtn.dataset.hard = '1';
      runner.progress(0, L`Stopping after the current fold… (press Stop again to stop at once)`);
    };
    return card('run', 'play', L`3 · Run the classifiers`, h('div.grid', { style: { gridTemplateColumns: 'minmax(0,1.2fr) minmax(0,1fr)', gap: '22px', alignItems: 'start' } },
      h('div', h('div.field-label', { style: { marginBottom: '6px' } }, L`Models (each one is FilteredClassifier + StringToWordVector + the base classifier)`), h('div.p1-checks', checks)),
      h('div',
        h('div.row', { style: { alignItems: 'flex-end' } }, h('div.field', h('label', L`Evaluation`), modeSel), foldsF, pctF, h('div.field', h('label', 'Seed'), num('seed', 0, 1e9))),
        h('div.btn-group', runBtn, stopBtn), runner.el, where,
        note(L`No data leakage: in every fold the vocabulary (and the IDF weights, if used) is learnt from the training messages only, then applied to the test messages. All models use the same folds (WEKA's randomize + stratify with the seed).`))));
  }

  // ------------------------------------------------------------------ results
  function resultsBox() {
    const box = h('div#p1-results');
    refreshResults = () => {
      App.clear(box);
      const res = results();
      if (!res.length) { box.appendChild(card('results', 'chart', L`4 · Results`, h('p.muted', P1.running ? L`The first results appear when the first model finishes…` : L`Run the classifiers to see the comparison.`))); renderLower(); return; }
      const best = res.reduce((a, r) => ((r.weightedF1 ?? -1) > (a.weightedF1 ?? -1) ? r : a), res[0]);
      const tbl = h('table.tbl', h('thead', h('tr', [L`Model`, L`Accuracy %`, L`Weighted precision`, L`Weighted recall`, L`Weighted F1`, 'Kappa', L`Time (train / eval)`, L`Most confused (actual → predicted)`, L`Most confused pair (both ways)`].map((t, i) => h(i && i < 7 ? 'th.num' : 'th', t)))),
        h('tbody', res.map((r) => h('tr' + (r === best ? '.selected' : ''), h('td', h('b', r.id)), h('td.num', r.accuracy.toFixed(2)), h('td.num', f4(r.weightedPrecision) + (r.perClass.some((c) => c.precision === null) ? ' *' : '')),
          h('td.num', f4(r.weightedRecall)), h('td.num', f4(r.weightedF1) + (r.perClass.some((c) => c.f1 === null) ? ' *' : '')), h('td.num', f4(r.kappa)), h('td.num', secs(r.trainTime) + ' / ' + secs(r.evalTime)),
          h('td', r.mostConfused ? `${r.mostConfused.actual} → ${r.mostConfused.predicted} (${r.mostConfused.count})` : '–'),
          h('td', r.mostConfusedPair ? `${r.mostConfusedPair.a} ↔ ${r.mostConfusedPair.b}: ${r.mostConfusedPair.count} (${r.mostConfusedPair.aAsB} + ${r.mostConfusedPair.bAsA})` : '–')))));
      const anyStar = res.some((r) => r.perClass.some((c) => c.precision === null));
      const testMode = res[0].testMode;
      if (!P1.matrixPicked || !res.some((r) => r.id === P1.matrixSel)) P1.matrixSel = best.id;
      const mBox = h('div');
      const drawMatrix = () => {
        const r = res.find((x) => x.id === P1.matrixSel);
        App.clear(mBox).append(
          h('div.seg', { style: { marginBottom: '12px' } }, res.map((x) => h('button' + (x.id === P1.matrixSel ? '.active' : ''), { on: { click: () => { P1.matrixSel = x.id; P1.matrixPicked = true; drawMatrix(); } } }, x.id))),
          h('div.row', { style: { alignItems: 'flex-start', gap: '22px' } },
            h('div', { style: { flex: '1 1 640px', minWidth: 0 } }, C.confusion(r.confusion, r.labels)),
            h('div', { style: { flex: '0 1 300px' } }, pairsList(r))));
      };
      drawMatrix();
      box.append(
        card('results', 'chart', L`4 · Comparison of the models`, h('div',
          h('p.small.muted', { style: { marginTop: 0 } }, testMode + ' · ' + L`${res[0].instances} messages` + (P1.running ? ' · ' + L`running…` : '')),
          h('div.table-wrap', tbl),
          anyStar ? h('p.small.muted', L`* Undefined for classes that are never predicted (e.g. ZeroR): WEKA prints NaN; here those classes are left out of the weighted average. Counted as 0 (as scikit-learn's zero_division=0), the weighted F1 is the same for ZeroR.`) : null,
          h('p.small.muted', L`Times: total over the folds, measured in this browser (training = building the filter and the model; evaluation = classifying the test messages).`),
          P1.run && P1.run.mode ? h('p.small.muted', L`Vocabulary size per training fold: `, res.map((r) => r.foldVocabulary.filter((x) => x !== null)).find((v) => v.length)?.join(', ') || '–') : null)),
        card('matrix', 'grid', L`5 · Confusion matrices`, mBox));
      renderLower();
    };
    return box;
  }
  function pairsList(r) {
    const k = r.labels.length, pairs = [], cells = [];
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) if (a !== b && r.confusion[a][b] > 0) cells.push({ a, b, n: r.confusion[a][b] });
    for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) { const n = r.confusion[a][b] + r.confusion[b][a]; if (n > 0) pairs.push({ a, b, n, ab: r.confusion[a][b], ba: r.confusion[b][a] }); }
    cells.sort((x, y) => y.n - x.n); pairs.sort((x, y) => y.n - x.n);
    const L_ = r.labels, errs = r.incorrect;
    return h('div',
      h('div.field-label', L`Largest errors (actual → predicted)`),
      h('ol.p1-errs', cells.slice(0, 6).map((c) => h('li', h('b', `${L_[c.a]} → ${L_[c.b]}`), `: ${U.d2s(c.n, 0)}`))),
      h('div.field-label', { style: { marginTop: '10px' } }, L`Pairs of categories confused (both directions)`),
      h('ol.p1-errs', pairs.slice(0, 6).map((p) => h('li', h('b', `${L_[p.a]} ↔ ${L_[p.b]}`), `: ${U.d2s(p.n, 0)} (${U.d2s(p.ab, 0)} + ${U.d2s(p.ba, 0)})`))),
      h('p.small.muted', L`${U.d2s(errs, 0)} wrong predictions in total out of ${U.d2s(r.instances, 0)}.`));
  }

  // ------------------------------------------------------------------ explain + playground + export
  let lowerBox = null;
  function renderLower() {
    if (!lowerBox) return;
    App.clear(lowerBox);
    const res = (P1.run ? P1.run.results : P1.partial).filter((r) => r.explain);
    lowerBox.append(explainCard(res), playCard(res), exportCard());
  }
  function explainCard(res) {
    if (!res.length) return card('explain', 'sparkles', L`6 · Important words / model explainability`, h('p.muted', L`Available after the run: the explanations come from the models trained on all the messages.`));
    if (!P1.sel || !res.some((r) => r.id === P1.sel)) P1.sel = res[0].id;
    const r = res.find((x) => x.id === P1.sel), ex = r.explain;
    const seg = h('div.seg', { style: { marginBottom: '12px' } }, res.map((x) => h('button' + (x.id === P1.sel ? '.active' : ''), { on: { click: () => { P1.sel = x.id; renderLower(); } } }, x.id)));
    const body = h('div', seg);
    if (ex.kind === 'nbm') {
      body.appendChild(h('div.p1-wordgrid', ex.classes.map((c, i) => h('div.p1-wordcard', h('div.t', { style: { borderColor: App.color(i) } }, c.label),
        h('table.tbl.compact', h('tbody', c.words.slice(0, 10).map((w) => h('tr', h('td.mono', w.word), h('td.num', U.d2s(w.score, 2)), h('td.num.muted', U.d2s(w.prob, 4))))))))));
      body.appendChild(h('p.small.muted', L`Columns: word, score, P(word | class). `, ex.note));
    } else if (ex.kind === 'j48') {
      body.append(h('p', L`The pruned tree has ${ex.size} nodes and ${ex.leaves} leaves and tests ${ex.words.length} words:`),
        h('div.pill-list', ex.words.slice(0, 60).map((w) => h('span.pill', { title: L`depth ${w.minDepth}, ${w.nodes} node(s)` }, h('span.mono', w.word), h('span.muted.small', 'd' + w.minDepth)))),
        h('p.small.muted', ex.note),
        h('details', h('summary', L`J48 tree (text)`), h('pre.output', { style: { maxHeight: '420px' } }, r.modelText)));
      if (r.graph && ex.leaves <= 45) body.appendChild(h('div.treebox', { style: { marginTop: '10px' } }, C.tree(r.graph, (c) => App.color(c))));
    } else if (ex.kind === 'rf') {
      body.append(C.bars(ex.words.slice(0, 25).map((w) => ({ label: w.word, value: w.importance })), { width: 620, labelW: 150, fmt: (v) => U.d2s(v, 4) }), h('p.small.muted', ex.note));
    } else {
      body.appendChild(note(ex.note + (ex.predicts ? ' (' + ex.predicts + ').' : '.')));
    }
    return card('explain', 'sparkles', L`6 · Important words / model explainability`, body);
  }
  function playCard(res) {
    if (!res.length) return card('play', 'text', L`7 · Text classifier playground`, h('p.muted', L`Available after the run.`));
    if (!P1.playModel || !res.some((r) => r.id === P1.playModel)) P1.playModel = (res.find((r) => r.id === 'NaiveBayesMultinomial') || res[0]).id;
    const ta = h('textarea.input', { rows: 3, placeholder: L`Type a customer message, e.g. “I need to change the shipping address of my order”`, on: { input: () => { P1.message = ta.value; } } });
    ta.value = P1.message;
    const modelSel = h('select.select', { on: { change: () => { P1.playModel = modelSel.value; } } }, res.map((r) => h('option', { value: r.id, selected: r.id === P1.playModel }, r.id)));
    const thr = h('input.input', { type: 'number', min: 0, max: 1, step: 0.05, value: P1.cfg.threshold, style: { width: '90px' }, on: { input: () => { const v = +thr.value; if (v >= 0 && v <= 1) { P1.cfg.threshold = v; save(); } } } });
    const out = h('div');
    const predict = async () => {
      const text = ta.value.trim();
      if (!text) { App.toast(L`Type a message first.`, 'error'); return; }
      try { P1.pred = await P1.client.predict(P1.playModel, text, { threshold: P1.cfg.threshold }); drawPred(); refreshSteps(); } catch (e) { App.error(e); }
    };
    const randomMsg = () => {
      const p = prepared(), d = p.data, j = T.textAttribute(d), i = Math.floor(Math.random() * d.numInstances);
      ta.value = P1.message = d.attributes[j].values[d.rows[i][j]];
      App.toast(L`A message of the data set (category ${d.attributes[d.classIndex].values[d.rows[i][d.classIndex]]}). The final model was trained on it, so this is not a test.`, 'info', 5000);
    };
    const drawPred = () => {
      App.clear(out);
      const q = P1.pred;
      if (!q) return;
      const order = q.dist.map((v, c) => [v, c]).sort((a, b) => b[0] - a[0]);
      const dept = P1.depts[q.predicted] || L`(no team set)`;
      out.appendChild(h('div',
        h('div.p1-pred' + (q.lowConfidence ? '.low' : ''),
          h('div', h('div.muted.small', L`Predicted category`), h('div.big', q.predicted)),
          h('div', h('div.muted.small', L`Suggested team`), h('div.big', q.lowConfidence ? L`Person review` : dept), q.lowConfidence ? h('div.small', L`(model suggestion: ${dept})`) : null),
          h('div', h('div.muted.small', L`Estimated probability`), h('div.big', U.d2s(q.top, 3)), h('div.small', L`runner-up ${q.runnerUp}, margin ${U.d2s(q.margin, 3)}`))),
        q.lowConfidence ? note(L`Low confidence: ${q.reasons.join('; ')}. Route the message to a person or ask the customer to clarify.`, true) : null,
        note(L`The values are the class probabilities estimated by ${q.model}; they are not calibrated confidence. `
          + (q.cvAccuracyAtThisLevel ? L`In the cross-validation, predictions of this model with probability ${U.d2s(q.cvAccuracyAtThisLevel.from, 2)}–${U.d2s(q.cvAccuracyAtThisLevel.to, 2)} were correct ${U.d2s(100 * q.cvAccuracyAtThisLevel.accuracy, 1)}% of the time (${q.cvAccuracyAtThisLevel.n} messages).` : '')),
        h('div.grid.cols-2', { style: { marginTop: '12px', alignItems: 'start' } },
          h('div', h('div.field-label', L`Class probabilities`), C.bars(order.map(([v, c]) => ({ label: q.labels[c], value: v, color: App.color(c) })), { width: 440, labelW: 120, fmt: (v) => U.d2s(v, 4) })),
          h('div', h('div.field-label', L`Contributing words (leave-one-word-out)`),
            q.contributions.length ? h('table.tbl.compact', h('thead', h('tr', h('th', L`Word`), h('th.num', L`Value`), h('th.num', L`Δ P(${q.predicted})`), q.contributions[0].logRatio !== undefined ? h('th.num', L`log-ratio vs ${q.runnerUp}`) : null)),
              h('tbody', q.contributions.slice(0, 12).map((c) => h('tr', h('td.mono', c.word, c.changesPrediction ? ' ⚑' : ''), h('td.num', U.d2s(c.value, 3)), h('td.num', (c.delta >= 0 ? '+' : '') + U.d2s(c.delta, 4)), c.logRatio !== undefined ? h('td.num', U.d2s(c.logRatio, 3)) : null)))) : h('p.muted', L`No word of the message is in the vocabulary.`),
            h('p.small.muted', L`Δ = probability of the predicted class minus the probability without the word. ⚑ = removing the word changes the prediction.`),
            q.unknownWords.length ? h('div.small', h('b', L`Not in the training vocabulary (ignored): `), q.unknownWords.join(', ')) : null,
            q.path ? h('div', { style: { marginTop: '8px' } }, h('div.field-label', L`J48 decision path`), h('ol.p1-errs', q.path.map((s) => h('li', h('span.mono', s.word), ' ', s.test)))) : null,
            q.neighbours ? h('div', { style: { marginTop: '8px' } }, h('div.field-label', L`Nearest training messages (IBk)`), h('ol.p1-errs', q.neighbours.slice(0, 5).map((n) => h('li', h('span.pill', n.label), ' ', n.text, h('span.muted.small', '  d=' + U.d2s(n.distance, 3)))))) : null))));
    };
    drawPred();
    const deptBox = h('details', { style: { marginTop: '12px' } }, h('summary', L`Category → support team (editable)`),
      h('div.p1-depts', (P1.run ? P1.run.labels : res[0].labels).map((l) => h('label.field', h('span.small', h('b', l)), h('input.input', { value: P1.depts[l] || '', on: { input: (e) => { P1.depts[l] = e.target.value; save(); } } })))));
    return card('play', 'text', L`7 · Text classifier playground`, h('div',
      ta,
      h('div.row', { style: { marginTop: '10px' } }, h('div.field', h('label', L`Model`), modelSel), h('div.field', h('label', L`Low-confidence threshold`), thr),
        h('div.btn-group', { style: { alignSelf: 'flex-end', marginBottom: '12px' } }, h('button.btn.primary', { on: { click: predict } }, App.icon('play'), L`Predict`), h('button.btn', { on: { click: randomMsg } }, L`Message from the data`))),
      h('p.small.muted', { style: { marginTop: 0 } }, L`Uses the final model trained on all messages and its vocabulary; words it has not seen are ignored.`),
      out, deptBox));
  }
  function exportCard() {
    const has = !!P1.run;
    const mark = () => { P1.exported = true; refreshSteps(); };
    const base = 'project1-results';
    const colab = (fmt) => {
      const g = T.colab({ filterOptions: P1.filterOpts, run: P1.run, fileName: (App.state.fileName || 'customer_support.csv').replace(/\.arff$/i, '.csv'), seed: P1.cfg.seed });
      App.download(g.title + (fmt === 'py' ? '.py' : '.ipynb'), fmt === 'py' ? g.py : g.ipynb, fmt === 'py' ? 'text/x-python' : 'application/json');
      mark();
    };
    return card('export', 'download', L`8 · Export`, h('div',
      h('div.btn-group',
        h('button.btn', { disabled: !has, on: { click: () => { App.download(base + '.csv', T.toCSV(P1.run), 'text/csv'); mark(); } } }, App.icon('download'), 'CSV'),
        h('button.btn', { disabled: !has, on: { click: () => { App.download(base + '.json', T.toJSON(P1.run, { filterOptions: P1.filterOpts, wekaFilter: W.Text.stwvCmdline(P1.filterOpts), departments: P1.depts, flowchart: P1.flow, dataset: ATTRIBUTION }), 'application/json'); mark(); } } }, App.icon('download'), 'JSON'),
        h('button.btn', { disabled: !has, on: { click: () => { printReport(); mark(); } } }, App.icon('report'), 'PDF'),
        h('button.btn.primary', { on: { click: () => colab('ipynb') } }, App.icon('code'), L`Colab notebook (.ipynb)`),
        h('button.btn', { on: { click: () => colab('py') } }, App.icon('download'), '.py')),
      h('p.small.muted', L`The notebook repeats the pipeline in scikit-learn (TfidfVectorizer, DummyClassifier, MultinomialNB, DecisionTreeClassifier, RandomForestClassifier, KNeighborsClassifier(n_neighbors=5)) with a stratified 80/20 split and 10-fold CV, and has an optional python-weka-wrapper3 cell for the real WEKA. Its numbers are computed when it runs. ` + (has ? L`The Weka Web results of this run are added as a comparison table.` : ''))));
  }

  // ------------------------------------------------------------------ PDF
  function printReport() {
    const run = P1.run, res = run.results;
    const paper = h('div.paper',
      h('div.rhead', h('h1', L`AI for Business — Project 1: Customer Support Message Routing`),
        h('p.small', L`Weka Web Text Lab · ${new Date(run.created).toLocaleString(I18N.locale())} · ${run.instances} messages · ${res[0].testMode}`)),
      h('h2', L`Pipeline`), h('p', P1.flow.join('  →  ')),
      h('p.small', h('b', L`Filter: `), h('span.mono', W.Text.STWV.path + ' ' + W.Text.stwvCmdline(run.filterOptions))),
      h('h2', L`Comparison`),
      h('table.rtbl', h('thead', h('tr', [L`Model`, L`Accuracy %`, L`Weighted F1`, L`Weighted precision`, L`Weighted recall`, L`Train time`, L`Most confused (actual → predicted)`, L`Most confused pair`].map((t) => h('th', t)))),
        h('tbody', res.map((r) => h('tr', h('td', r.id), h('td.num', r.accuracy.toFixed(2)), h('td.num', f4(r.weightedF1)), h('td.num', f4(r.weightedPrecision)), h('td.num', f4(r.weightedRecall)), h('td.num', secs(r.trainTime)),
          h('td', r.mostConfused ? `${r.mostConfused.actual} → ${r.mostConfused.predicted} (${r.mostConfused.count})` : '–'), h('td', r.mostConfusedPair ? `${r.mostConfusedPair.a} ↔ ${r.mostConfusedPair.b} (${r.mostConfusedPair.count})` : '–'))))),
      res.map((r) => h('div.fig', h('h3', L`Confusion matrix — ${r.id}`), C.confusion(r.confusion, r.labels))),
      res.filter((r) => r.explain && r.explain.kind === 'nbm').map((r) => h('div', h('h2', L`Important words — ${r.id}`),
        h('table.rtbl', h('tbody', r.explain.classes.map((c) => h('tr', h('td', h('b', c.label)), h('td', c.words.slice(0, 8).map((w) => w.word).join(', '))))), h('p.small', r.explain.note)))),
      h('h2', L`Notes`),
      h('ul.small', h('li', L`StringToWordVector is fitted inside FilteredClassifier on the training part of each fold (no data leakage).`),
        h('li', L`All models use the same folds (seed ${run.cfg.seed}).`), h('li', L`Data: `, ATTRIBUTION)),
      h('div.paper-foot', 'Weka Web — ' + location.href.split('#')[0]));
    let root = document.getElementById('print-root');
    if (root) root.remove();
    root = h('div#print-root', paper);
    document.body.appendChild(root);
    document.body.classList.add('printing');
    const old = document.title;
    document.title = 'project1-customer-support-routing';
    setTimeout(() => { window.print(); setTimeout(() => { const r = document.getElementById('print-root'); if (r) r.remove(); document.body.classList.remove('printing'); document.title = old; }, 300); }, 50);
  }

  // ------------------------------------------------------------------ page
  App.pages.project1 = {
    render() {
      const p = prepared();
      const page = h('div.page.p1');
      page.appendChild(App.pageHead(L`AI for Business — Project 1: Customer Support Message Routing`,
        L`Classify customer-support messages into categories with WEKA's text pipeline (StringToWordVector + FilteredClassifier), compare five models and route each message to a team. Everything runs in your browser.`,
        h('button.btn', { on: { click: openHere } }, App.icon('upload'), L`Open file`)));
      const stepsHolder = h('div');
      refreshSteps = () => App.clear(stepsHolder).appendChild(stepsCard(prepared()));
      refreshSteps();
      page.append(stepsHolder, flowCard(), dataCard(p));
      if (ready(p)) {
        page.append(filterCard(p), runCard(p));
        const rb = resultsBox();
        lowerBox = h('div.grid');
        page.append(rb, lowerBox);
        refreshResults();
      } else { lowerBox = null; page.appendChild(card('export', 'code', L`Colab notebook`, h('div', h('p', L`You can download the Colab notebook now; it asks for customer_support.csv when it runs.`), h('button.btn.primary', { on: { click: () => { const g = T.colab({ filterOptions: P1.filterOpts }); App.download(g.title + '.ipynb', g.ipynb, 'application/json'); } } }, App.icon('code'), L`Colab notebook (.ipynb)`)))); }
      page.appendChild(h('p.small.muted', L`Data source: `, ATTRIBUTION));
      return page;
    },
  };
})();
