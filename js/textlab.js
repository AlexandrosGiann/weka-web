/* Weka Web — Text Lab: runs the text classifiers of a project (FilteredClassifier + StringToWordVector) on the same
 * stratified cross-validation folds, summarises the results, explains the trained models and classifies new messages.
 * The same code runs in a Web Worker (js/textlab-worker.js) or, when workers are not available, on the page.
 * Every number comes from models trained here; nothing is precomputed. */
(function () {
  'use strict';
  const W = window.WEKA, U = W.Utils;
  const T = (W.TextLab = {});

  /** The five models of the assignment (base classifier + WEKA options). */
  T.MODELS = [
    { id: 'ZeroR', base: 'ZeroR', opts: '' },
    { id: 'NaiveBayesMultinomial', base: 'NaiveBayesMultinomial', opts: '' },
    { id: 'J48', base: 'J48', opts: '-C 0.25 -M 2' },
    { id: 'RandomForest', base: 'RandomForest', opts: '-P 100 -I 100 -num-slots 1 -K 0 -M 1.0 -V 0.001 -S 1' },
    { id: 'IBk (K=5)', base: 'IBk', opts: '-K 5 -W 0' },
  ];
  /** StringToWordVector settings of the assignment: WEKA defaults plus lowerCaseTokens = true. */
  T.defaultFilterOptions = () => Object.assign(W.defaultOptions(W.Text.STWV), { L: true });

  /** Suggested support team for each category of the Bitext data (editable on the page; a suggestion, not part of the data). */
  T.DEPARTMENTS = {
    ACCOUNT: 'Account management', CANCEL: 'Orders & cancellations', CONTACT: 'Customer service desk', DELIVERY: 'Logistics & delivery',
    FEEDBACK: 'Customer experience', INVOICE: 'Billing', ORDER: 'Orders & cancellations', PAYMENT: 'Billing & payments',
    REFUND: 'Refunds', SHIPPING: 'Logistics & delivery', SUBSCRIPTION: 'Marketing (newsletter)',
  };
  /** Assignment names vs the labels found in the Bitext file. */
  T.LABEL_NOTES = { CANCEL: 'CANCELLATION_FEE', SHIPPING: 'SHIPPING_ADDRESS', SUBSCRIPTION: 'NEWSLETTER' };

  // ------------------------------------------------------------------ dataset
  /** Index of the text attribute (first string attribute that is not the class). */
  T.textAttribute = (d) => d.attributes.findIndex((a, j) => a.type === 'string' && j !== d.classIndex);
  /** Makes the data ready for text classification: nominal free-text columns become string; the class defaults to a nominal
   * attribute named category/label/intent/class, else the last nominal attribute. Returns {data, notes}. */
  T.prepare = function (d) {
    const notes = [];
    d = d.copy ? d.copy() : d;
    d.attributes = d.attributes.map((a, j) => {
      if (a.type === 'nominal' && j !== d.classIndex && W.looksLikeText(a.values) && a.values.length > 0.3 * d.numInstances) {
        notes.push(L`Attribute "${a.name}" was read as nominal and is used as text (string).`);
        return { name: a.name, type: 'string', values: a.values.slice() };
      }
      return a;
    });
    const pref = d.attributes.findIndex((a) => a.type === 'nominal' && /^(category|label|class|intent|department|target)$/i.test(a.name));
    if (d.classIndex < 0 || d.attributes[d.classIndex].type !== 'nominal') {
      let ci = pref;
      if (ci < 0) for (let j = d.numAttributes - 1; j >= 0; j--) if (d.attributes[j].type === 'nominal') { ci = j; break; }
      if (ci >= 0) { d.classIndex = ci; notes.push(L`Class attribute: ${d.attributes[ci].name}.`); }
    }
    return { data: d, notes };
  };
  /** Descriptive statistics of a text data set (whole file; used for display only, never for training). */
  T.stats = function (d) {
    const j = T.textAttribute(d), ci = d.classIndex;
    const out = { instances: d.numInstances, textAttribute: j >= 0 ? d.attributes[j].name : null, classAttribute: ci >= 0 ? d.attributes[ci].name : null, classes: [], missingText: 0, empty: 0, duplicates: 0, placeholders: 0, nonAscii: 0 };
    if (ci >= 0) {
      const cnt = new Array(d.attributes[ci].values.length).fill(0);
      let miss = 0;
      for (const r of d.rows) { if (r[ci] !== r[ci]) miss++; else cnt[r[ci]]++; }
      out.classes = d.attributes[ci].values.map((v, k) => ({ label: v, count: cnt[k] }));
      out.missingClass = miss;
    }
    if (j < 0) return out;
    let words = 0, chars = 0, maxW = 0, minW = Infinity;
    const seen = new Set(), vocab = new Set();
    for (const r of d.rows) {
      if (r[j] !== r[j]) { out.missingText++; continue; }
      const s = d.attributes[j].values[r[j]];
      if (!s.trim()) out.empty++;
      if (seen.has(s)) out.duplicates++; else seen.add(s);
      const ph = s.match(/\{\{[^}]*\}\}/g); if (ph) { out.placeholders += ph.length; out.placeholderMessages = (out.placeholderMessages || 0) + 1; }
      if (/[^\x00-\x7f]/.test(s)) out.nonAscii++;
      const toks = W.Text.wordTokens(s);
      words += toks.length; chars += s.length; maxW = Math.max(maxW, toks.length); minW = Math.min(minW, toks.length);
      for (const t of toks) vocab.add(t.toLowerCase());
    }
    const n = d.numInstances - out.missingText;
    Object.assign(out, { avgWords: n ? words / n : 0, avgChars: n ? chars / n : 0, maxWords: maxW, minWords: n ? minW : 0, distinctTokensLower: vocab.size });
    return out;
  };

  // ------------------------------------------------------------------ folds
  /** WEKA's cross-validation partitions: copy, randomize(new Random(seed)), stratify(folds); fold f = testCV(folds, f).
   * Returns the original row indices of every test fold. The same partitions are used for every model. */
  T.partitions = function (data, folds, seed) {
    const d = data.withRows(data.rows.map((r, i) => r.concat([i])), data.weights.slice());
    d.attributes = d.attributes.concat([{ name: '__row', type: 'numeric' }]);
    const rand = new W.JavaRandom(seed);
    d.randomize(rand);
    if (d.classIsNominal()) d.stratify(folds);
    const last = d.attributes.length - 1, out = [];
    for (let f = 0; f < folds; f++) out.push(d.testCV(folds, f).rows.map((r) => r[last]));
    return out;
  };

  // ------------------------------------------------------------------ evaluation summary
  function summarize(e, labels) {
    const k = labels.length, cm = e.confusion.map((r) => r.slice());
    let worst = null, pair = null;
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
      if (a === b) continue;
      if (!worst || cm[a][b] > worst.count) worst = { actual: labels[a], predicted: labels[b], count: cm[a][b] };
      if (a < b) { const c = cm[a][b] + cm[b][a]; if (!pair || c > pair.count) pair = { a: labels[a], b: labels[b], count: c, aAsB: cm[a][b], bAsA: cm[b][a] }; }
    }
    const nan = (v) => (v === v ? v : null);
    return {
      instances: e.withClass, correct: e.correct, incorrect: e.incorrect,
      accuracy: e.pctCorrect(), kappa: e.kappa(),
      weightedPrecision: nan(e.weighted(e.precision)), weightedRecall: nan(e.weighted(e.recall)), weightedF1: nan(e.weighted(e.fMeasure)),
      // WEKA leaves the weighted precision/F-measure undefined (NaN) when a class is never predicted (e.g. ZeroR);
      // the value above skips undefined classes, like Weka Web's own report; the next two treat them as 0 (as scikit-learn does)
      weightedPrecisionZero: wz(e, e.precision), weightedF1Zero: wz(e, e.fMeasure),
      perClass: labels.map((l, c) => ({ label: l, precision: nan(e.precision(c)), recall: nan(e.recall(c)), f1: nan(e.fMeasure(c)), support: e.classCount(c) })),
      confusion: cm, mostConfused: worst && worst.count > 0 ? worst : null, mostConfusedPair: pair && pair.count > 0 ? pair : null,
      summaryText: e.toSummaryString(), detailText: e.toClassDetailsString ? e.toClassDetailsString() : '', matrixText: e.toMatrixString ? e.toMatrixString() : '',
    };
  }
  T._summarize = (e, labels) => summarize(e, labels);
  function wz(e, fn) { let s = 0, t = 0; for (let c = 0; c < e.numClasses; c++) { const w = e.classCount(c), v = fn.call(e, c); s += w * (v === v ? v : 0); t += w; } return t ? s / t : null; }
  /** Empirical accuracy of the cross-validation predictions per band of the model's top probability. */
  function reliability(preds) {
    const bands = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0000001];
    const out = [];
    for (let b = 0; b + 1 < bands.length; b++) {
      let n = 0, ok = 0;
      for (const p of preds) if (p.top >= bands[b] && p.top < bands[b + 1]) { n++; if (p.ok) ok++; }
      out.push({ from: bands[b], to: Math.min(1, bands[b + 1]), n, accuracy: n ? ok / n : null });
    }
    return out;
  }

  // ------------------------------------------------------------------ session
  /** A Text Lab session holds the data and the models trained on all of it (for explanations and the playground). */
  class Session {
    constructor(data) {
      if (data.classIndex < 0) throw new Error(L`Select the class attribute (category) first.`);
      this.data = data.withoutMissingClass();
      this.labels = this.data.classAttr.values.slice();
      this.textAttr = T.textAttribute(this.data);
      if (this.textAttr < 0) throw new Error(L`The data has no text (string) attribute. Open customer_support.arff, or a CSV file with a text column.`);
      this.models = {};
      this.results = {};
      this.cancelled = false;
    }
    makeSpec(m, filterOptions) {
      const spec = W.findClassifier('FilteredClassifier');
      const bspec = W.findClassifier(m.base);
      if (!bspec) throw new Error(L`Unknown classifier: ${m.base}`);
      const bOptions = W.parseOptions(bspec, m.opts || '');
      const options = { F: 'StringToWordVector', filterOptions: Object.assign({}, filterOptions), W: m.base, classifierOptions: bOptions };
      return { spec, options, cmdline: spec.path + ' ' + spec.cmdline(options) };
    }
    /**
     * cfg: {models:[{id, base, opts}], filterOptions, mode:'cv'|'split'|'stratsplit', folds, seed, percentage, finalModels}
     * progress(fraction, message). Returns {results, partitions} with plain (cloneable) objects.
     */
    async run(cfg, progress = () => {}, pause = W.nextFrame, onModel = () => {}) {
      const data = this.data, labels = this.labels, models = cfg.models || T.MODELS;
      const fo = Object.assign(T.defaultFilterOptions(), cfg.filterOptions || {});
      const mode = cfg.mode || 'cv', seed = cfg.seed ?? 1;
      const folds = mode === 'cv' ? Math.max(2, Math.min(cfg.folds || 10, data.numInstances)) : 1;
      let plan; // list of {train, test, trainIdx, testIdx}
      if (mode === 'cv') {
        // exactly WEKA's Evaluation.crossValidateModel: randomize, stratify, testCV / trainCV(folds, f, rand)
        const d = data.withRows(data.rows.map((r, i) => r.concat([i])), data.weights.slice());
        d.attributes = d.attributes.concat([{ name: '__row', type: 'numeric' }]);
        plan = { d, rand: null };
      }
      const total = models.length * (folds + (cfg.finalModels === false ? 0 : 1));
      let step = 0;
      const out = [];
      for (const m of models) {
        if (this.cancelled) throw new Error(L`Cancelled.`);
        const { spec, options, cmdline } = this.makeSpec(m, fo);
        const make = () => spec.create(Object.assign({}, options));
        let evaluation, trainTime = 0, evalTime = 0, label, foldVocab = [];
        const preds = [];
        const evalSet = (model, test, idx) => {
          const t = performance.now();
          const ci = test.classIndex;
          for (let i = 0; i < test.numInstances; i++) {
            const row = test.rows[i], dist = model.distributionForRow(row);
            evaluation.record(dist, row[ci], test.weights[i], idx ? idx[i] : i, row);
            let top = 0, p = -1; for (let c = 0; c < dist.length; c++) if (dist[c] > top) { top = dist[c]; p = c; }
            preds.push({ index: idx ? idx[i] : i, actual: row[ci], predicted: p, top, ok: p === row[ci] });
          }
          evalTime += (performance.now() - t) / 1000;
        };
        if (mode === 'cv') {
          label = `${folds}-fold cross-validation (stratified, seed ${seed})`;
          const rand = new W.JavaRandom(seed);
          const d = plan.d.copy();
          d.randomize(rand);
          d.stratify(folds);
          const last = d.attributes.length - 1;
          const strip = (part) => { const x = part.withRows(part.rows.map((r) => r.slice(0, last)), part.weights); x.attributes = data.attributes; return x; };
          evaluation = new W.Evaluation(data);
          for (let f = 0; f < folds; f++) {
            if (this.cancelled) throw new Error(L`Cancelled.`);
            progress(step / total, `${m.id}: fold ${f + 1} / ${folds}`);
            await pause();
            const trainRaw = d.trainCV(folds, f, rand), testRaw = d.testCV(folds, f);
            const train = strip(trainRaw), test = strip(testRaw);
            evaluation.setPriors(train);
            const t = performance.now();
            const model = make(); model.build(train);
            trainTime += (performance.now() - t) / 1000;
            foldVocab.push(model.filter && model.filter.words ? model.filter.words.length : null);
            evalSet(model, test, testRaw.rows.map((r) => r[last]));
            step++;
          }
        } else {
          const pct = cfg.percentage ?? 80;
          const d = data.withRows(data.rows.map((r, i) => r.concat([i])), data.weights.slice());
          d.attributes = d.attributes.concat([{ name: '__row', type: 'numeric' }]);
          const last = d.attributes.length - 1;
          d.randomize(new W.JavaRandom(seed));
          let trainRaw, testRaw;
          if (mode === 'stratsplit') {
            // stratified hold-out: the test part is one fold of a stratified k-fold split with k = round(100 / (100 − pct))
            const k = Math.max(2, Math.round(100 / Math.max(1, 100 - pct)));
            d.stratify(k);
            testRaw = d.testCV(k, 0);
            const n0 = testRaw.numInstances;
            trainRaw = d.withRows(d.rows.slice(n0), d.weights.slice(n0));
            label = `stratified hold-out: ${Math.round(100 - 100 / k)}% train / ${Math.round(100 / k)}% test (seed ${seed})`;
          } else {
            const n = Math.round(d.numInstances * pct / 100);
            trainRaw = d.withRows(d.rows.slice(0, n), d.weights.slice(0, n));
            testRaw = d.withRows(d.rows.slice(n), d.weights.slice(n));
            label = `split ${pct}% train, remainder test (WEKA percentage split, seed ${seed})`;
          }
          const strip = (part) => { const x = part.withRows(part.rows.map((r) => r.slice(0, last)), part.weights); x.attributes = data.attributes; return x; };
          const train = strip(trainRaw), test = strip(testRaw);
          progress(step / total, `${m.id}: ${L`training`}`);
          await pause();
          evaluation = new W.Evaluation(train);
          const t = performance.now();
          const model = make(); model.build(train);
          trainTime = (performance.now() - t) / 1000;
          foldVocab.push(model.filter.words.length);
          evalSet(model, test, testRaw.rows.map((r) => r[last]));
          step++;
        }
        const res = Object.assign({ id: m.id, base: m.base, opts: m.opts || '', cmdline, testMode: label, labels, trainTime, evalTime, foldVocabulary: foldVocab },
          summarize(evaluation, labels));
        res.reliability = reliability(preds);
        res.predictions = preds.map((p) => [p.index, p.actual, p.predicted, Math.round(p.top * 1e4) / 1e4]);
        if (cfg.finalModels !== false) {
          if (this.cancelled) throw new Error(L`Cancelled.`);
          progress(step / total, `${m.id}: ${L`final model on all data`}`);
          await pause();
          const t = performance.now();
          const full = make(); full.build(data);
          res.finalTrainTime = (performance.now() - t) / 1000;
          this.models[m.id] = { model: full, result: res };
          res.vocabularySize = full.filter.words.length;
          res.explain = this.explain(m.id);
          res.modelText = full.toString();
          res.graph = full.graph ? full.graph() : null;
        }
        this.results[m.id] = res;
        out.push(res);
        onModel(res);
      }
      progress(1, L`Done`);
      return { results: out, partitions: mode === 'cv' ? T.partitions(data, folds, seed) : null, labels, instances: data.numInstances };
    }

    // ---------------------------------------------------------------- explanations (from the trained final models)
    explain(id, top = 15) {
      const entry = this.models[id];
      if (!entry) throw new Error(L`Train the models first.`);
      const fc = entry.model, base = fc.model, f = fc.filter, h = fc.filteredHeader, ci = h.classIndex, labels = this.labels;
      const words = f.words, off = f.offset;
      const out = { kind: 'none', vocabularySize: words.length, note: '' };
      const name = base.constructor.name;
      if (name === 'NaiveBayesMultinomial') {
        // log-probability ratio: log P(w | c) − log mean_{c' ≠ c} P(w | c'), from the trained word probabilities
        out.kind = 'nbm';
        out.note = 'score = log P(word | class) − log(mean of P(word | other classes)); P(word | class) are the learned (Laplace-smoothed) word probabilities of NaiveBayesMultinomial';
        out.classes = labels.map((l, c) => {
          const rows = [];
          for (let k = 0; k < words.length; k++) {
            const j = off + k;
            let other = 0; for (let q = 0; q < labels.length; q++) if (q !== c) other += Math.exp(base.prob[q][j]);
            other /= Math.max(1, labels.length - 1);
            rows.push({ word: words[k], score: base.prob[c][j] - Math.log(other), prob: Math.exp(base.prob[c][j]) });
          }
          rows.sort((a, b) => b.score - a.score);
          return { label: l, words: rows.slice(0, top) };
        });
      } else if (name === 'J48') {
        out.kind = 'j48';
        const used = new Map();
        let leaves = 0, size = 0;
        const rec = (t, depth) => {
          size++;
          if (t.isLeaf) { leaves++; return; }
          const a = h.attributes[t.model.att].name;
          const u = used.get(a) || { word: a, nodes: 0, minDepth: depth };
          u.nodes++; u.minDepth = Math.min(u.minDepth, depth); used.set(a, u);
          t.sons.forEach((s) => rec(s, depth + 1));
        };
        rec(base.root, 0);
        out.words = [...used.values()].sort((a, b) => a.minDepth - b.minDepth || b.nodes - a.nodes);
        out.leaves = leaves; out.size = size;
        out.note = 'words tested in the rules of the pruned J48 tree (depth 0 = root)';
      } else if (name === 'RandomForest') {
        out.kind = 'rf';
        const imp = base.importance();
        const rows = [];
        for (let k = 0; k < words.length; k++) rows.push({ word: words[k], importance: imp[off + k] });
        rows.sort((a, b) => b.importance - a.importance);
        out.words = rows.slice(0, 30);
        out.note = 'mean decrease in impurity (entropy gain × share of training weight at the node), averaged over the 100 trees; a Weka Web measure — WEKA 3.8.7 offers it only with -attribute-importance, which Weka Web does not replicate exactly';
      } else if (name === 'IBk') {
        out.kind = 'ibk';
        out.note = 'IBk stores the training messages and has no word weights; the playground shows the nearest training messages instead';
      } else if (name === 'ZeroR') {
        out.kind = 'zeror';
        out.note = 'ZeroR ignores the words and always predicts the most frequent class of the training data';
        out.predicts = labels[U.maxIndex(base.distributionForRow(new Array(h.numAttributes).fill(0)))];
      }
      void ci;
      return out;
    }

    // ---------------------------------------------------------------- playground
    /** Classifies a new message with a trained final model. The fitted vocabulary is reused; unknown words are ignored. */
    predict(id, text, opt = {}) {
      const entry = this.models[id];
      if (!entry) throw new Error(L`Train the models first.`);
      const fc = entry.model, f = fc.filter, base = fc.model, labels = this.labels;
      const { dist, vector } = fc.distributionForText(text, this.textAttr);
      const order = dist.map((p, c) => [p, c]).sort((a, b) => b[0] - a[0]);
      const pred = order[0][1], second = order[1] ? order[1][1] : pred;
      const tokens = f.tokens(text);
      const known = [], unknown = [];
      for (const t of tokens) (f.dict.has(t) ? known : unknown).push(t);
      const present = [];
      for (let k = 0; k < f.words.length; k++) if (vector[f.offset + k] !== 0) present.push(k);
      // leave-one-word-out: change of the predicted class probability when the word is removed
      const contributions = present.map((k) => {
        const v = vector.slice(); v[f.offset + k] = 0;
        const d2 = base.distributionForRow(v);
        const row = { word: f.words[k], value: vector[f.offset + k], delta: dist[pred] - d2[pred], changesPrediction: U.maxIndex(d2) !== pred };
        if (base.constructor.name === 'NaiveBayesMultinomial') row.logRatio = vector[f.offset + k] * (base.prob[pred][f.offset + k] - base.prob[second][f.offset + k]);
        return row;
      }).sort((a, b) => b.delta - a.delta);
      const out = {
        model: id, labels, dist, predicted: labels[pred], runnerUp: labels[second], top: order[0][0], margin: order[0][0] - (order[1] ? order[1][0] : 0),
        knownWords: known, unknownWords: [...new Set(unknown)], contributions,
      };
      const thr = opt.threshold ?? 0.6, mthr = opt.marginThreshold ?? 0.2;
      out.lowConfidence = out.top < thr || out.margin < mthr || present.length === 0;
      out.reasons = [];
      if (present.length === 0) out.reasons.push(L`none of the words is in the training vocabulary`);
      if (out.top < thr) out.reasons.push(L`top probability ${out.top.toFixed(2)} < ${thr}`);
      if (out.margin < mthr) out.reasons.push(L`margin to the runner-up ${out.margin.toFixed(2)} < ${mthr}`);
      // empirical accuracy of the cross-validation predictions with a similar top probability
      const rel = entry.result.reliability || [];
      const band = rel.find((b) => out.top >= b.from && (out.top < b.to || b.to === 1));
      out.cvAccuracyAtThisLevel = band && band.n ? { from: band.from, to: band.to, n: band.n, accuracy: band.accuracy } : null;
      const name = base.constructor.name;
      if (name === 'J48') {
        const path = [], h = fc.filteredHeader;
        let t = base.root;
        while (t && !t.isLeaf) {
          const s = t.model.whichSubset(vector);
          path.push({ word: h.attributes[t.model.att].name, value: vector[t.model.att], test: t.model.rightSide(Math.max(0, s), h).trim() });
          t = s >= 0 ? t.sons[s] : null;
        }
        out.path = path;
      }
      if (name === 'IBk') {
        const nb = base.neighbours(vector, base.k);
        const tr = this.data, ci = tr.classIndex;
        out.neighbours = nb.slice(0, 10).map(([d, i]) => ({ distance: d, label: labels[base.train.rows[i][base.train.classIndex]], text: findText(tr, this.textAttr, base.train.rows[i], fc) }));
        void ci;
      }
      return out;
    }
    /** Vocabulary of the filter fitted on all the data (or on the given training rows). */
    vocabulary(filterOptions, limit = 2000) {
      const f = new W.StringToWordVector(Object.assign(T.defaultFilterOptions(), filterOptions || {}));
      f.setInput(this.data);
      const v = f.vocabulary().sort((a, b) => b.tf - a.tf || (a.word < b.word ? -1 : 1));
      return { size: v.length, words: v.slice(0, limit), documents: f.numDocs };
    }
  }
  /** Text of a training message for a filtered row (looked up by its vector; first match). */
  function findText(data, j, fRow, fc) {
    if (!fc._textIndex) {
      fc._textIndex = new Map();
      for (const r of data.rows) { const key = fc.filter.convertRow(r).join(','); if (!fc._textIndex.has(key)) fc._textIndex.set(key, data.attributes[j].values[r[j]]); }
    }
    return fc._textIndex.get(fRow.join(',')) || '';
  }
  T.Session = Session;

  // ------------------------------------------------------------------ client: Web Worker over http(s), the page itself on file://
  /** Same API as Session, but asynchronous; runs in js/textlab-worker.js when possible so the page never freezes. */
  class Client {
    constructor() {
      this.useWorker = typeof Worker !== 'undefined' && typeof location !== 'undefined' && /^https?:$/.test(location.protocol);
      this.worker = null; this.session = null; this.pending = new Map(); this.seq = 0; this.loaded = false;
    }
    get mode() { return this.useWorker ? 'worker' : 'page'; }
    ensureWorker() {
      if (this.worker) return;
      this.worker = new Worker('js/textlab-worker.js');
      this.worker.onmessage = (e) => {
        const m = e.data, p = this.pending.get(m.id);
        if (!p) return;
        if (m.type === 'progress') { p.onProgress && p.onProgress(m.p, m.msg); return; }
        if (m.type === 'model') { p.onModel && p.onModel(m.result); return; }
        this.pending.delete(m.id);
        if (m.type === 'error') p.reject(new Error(m.message)); else p.resolve(m.result);
      };
      this.worker.onerror = (e) => {
        // e.g. the worker script could not be loaded: continue on the page
        e.preventDefault && e.preventDefault();
        const err = new Error(L`The Web Worker failed (${e.message || 'unknown error'}); running on the page instead.`);
        for (const p of this.pending.values()) p.reject(err);
        this.pending.clear();
        this.worker.terminate(); this.worker = null; this.useWorker = false; this.loaded = false;
      };
      this.call('init', { lang: typeof I18N !== 'undefined' ? I18N.lang : 'en' });
    }
    call(type, payload = {}, onProgress, onModel) {
      const id = ++this.seq;
      return new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject, onProgress, onModel });
        this.worker.postMessage(Object.assign({ id, type }, payload));
      });
    }
    async load(data) {
      this.data = data;
      if (this.useWorker) {
        try {
          this.ensureWorker();
          await this.call('load', { arff: W.toARFF(data), classIndex: data.classIndex });
          this.loaded = true; return;
        } catch (e) { if (this.useWorker) throw e; }
      }
      this.session = new Session(data); this.loaded = true;
    }
    async run(cfg, onProgress, onModel) {
      if (this.useWorker) {
        try { return await this.call('run', { cfg }, onProgress, onModel); } catch (e) { if (this.useWorker) throw e; await this.load(this.data); }
      }
      this.session.cancelled = false;
      return this.session.run(cfg, (p, msg) => onProgress && onProgress(p, msg), W.nextFrame, (r) => onModel && onModel(r));
    }
    /** Stops a run after the current fold. Models finished before stay available. */
    cancel() { if (this.useWorker && this.worker) this.worker.postMessage({ type: 'cancel' }); else if (this.session) this.session.cancelled = true; }
    /** Stops at once (terminates the worker; all trained models are lost). */
    terminate() {
      if (this.worker) { this.worker.terminate(); this.worker = null; }
      for (const p of this.pending.values()) p.reject(new Error(L`Cancelled.`));
      this.pending.clear(); this.loaded = false;
    }
    async predict(id, text, opt) { return this.useWorker ? this.call('predict', { model: id, text, opt }) : this.session.predict(id, text, opt); }
    async vocabulary(filterOptions, limit) { return this.useWorker ? this.call('vocabulary', { filterOptions, limit }) : this.session.vocabulary(filterOptions, limit); }
  }
  T.Client = Client;

  // ------------------------------------------------------------------ exports
  const csvCell = (v) => { const s = v === null || v === undefined ? '' : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  T.toCSV = function (run) {
    const head = ['model', 'test_mode', 'accuracy_pct', 'weighted_precision', 'weighted_recall', 'weighted_f1', 'kappa', 'train_time_s', 'eval_time_s', 'most_confused_actual', 'most_confused_predicted', 'most_confused_count', 'most_confused_pair', 'pair_errors', 'weka_command'];
    const lines = [head.join(',')];
    for (const r of run.results) {
      lines.push([r.id, r.testMode, r.accuracy.toFixed(4), fx(r.weightedPrecision), fx(r.weightedRecall), fx(r.weightedF1), r.kappa.toFixed(4), r.trainTime.toFixed(3), r.evalTime.toFixed(3),
        r.mostConfused ? r.mostConfused.actual : '', r.mostConfused ? r.mostConfused.predicted : '', r.mostConfused ? r.mostConfused.count : '',
        r.mostConfusedPair ? r.mostConfusedPair.a + ' / ' + r.mostConfusedPair.b : '', r.mostConfusedPair ? r.mostConfusedPair.count : '', r.cmdline].map(csvCell).join(','));
    }
    lines.push('');
    for (const r of run.results) {
      lines.push(csvCell('confusion matrix: ' + r.id + ' (rows = actual, columns = predicted)'));
      lines.push(['actual \\ predicted'].concat(r.labels).map(csvCell).join(','));
      r.confusion.forEach((row, a) => lines.push([r.labels[a]].concat(row).map(csvCell).join(',')));
      lines.push('');
    }
    return lines.join('\r\n');
  };
  const fx = (v) => (v === null || v === undefined ? '' : v.toFixed(4));
  T.toJSON = function (run, extra = {}) {
    const slim = run.results.map((r) => { const o = Object.assign({}, r); delete o.graph; delete o.predictions; return o; });
    return JSON.stringify(Object.assign({ generator: 'Weka Web Text Lab', created: new Date().toISOString(), instances: run.instances, labels: run.labels, results: slim }, extra), null, 2);
  };
})();
