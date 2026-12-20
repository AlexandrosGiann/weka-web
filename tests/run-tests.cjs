#!/usr/bin/env node
/* Weka Web — automated tests for the text-classification features (and a check of existing algorithms).
 *
 *   node tests/run-tests.cjs                 fast tests (tiny data set, about 10 s)
 *   node tests/run-tests.cjs --full          + the customer-support data set with all five models (several minutes)
 *
 * The customer-support data set is not part of the repository. Give its path with --data <file.arff|.csv>
 * or the CUSTOMER_SUPPORT environment variable; the tests that need it are skipped otherwise.
 * Reference values in tests/fixtures/*.json were produced with the real WEKA 3.8.7 (weka.jar) — see tests/README.md. */
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');
const ROOT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const FULL = args.includes('--full');
const dataArg = args.includes('--data') ? args[args.indexOf('--data') + 1] : process.env.CUSTOMER_SUPPORT;

// ---------------------------------------------------------------- load the browser scripts into Node
global.window = global;
const mem = {};
global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
for (const f of ['js/i18n.js', 'js/i18n-en.js', 'js/i18n-el.js', 'js/core.js', 'js/evaluation.js', 'js/classifiers-basic.js', 'js/trees.js', 'js/filters.js',
  'js/functions.js', 'js/meta.js', 'js/jrip.js', 'js/classifiers-extra.js', 'js/clusterers.js', 'js/lovins.js', 'js/text.js', 'js/textlab.js', 'js/python-bridge.js', 'js/textlab-colab.js']) {
  vm.runInThisContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), { filename: f });
}
const W = global.WEKA, T = W.TextLab;

// ---------------------------------------------------------------- tiny test runner
const tests = [];
const test = (name, fn, opt = {}) => tests.push({ name, fn, opt });
class Skip extends Error {}
const skip = (why) => { throw new Skip(why); };
const assert = (c, msg) => { if (!c) throw new Error(msg || 'assertion failed'); };
const eq = (a, b, msg) => { if (a !== b) throw new Error(`${msg || 'not equal'}: expected ${JSON.stringify(b)}, got ${JSON.stringify(a)}`); };
const near = (a, b, tol, msg) => { if (!(Math.abs(a - b) <= tol)) throw new Error(`${msg || 'not near'}: expected ${b} ± ${tol}, got ${a}`); };
const deepEq = (a, b, msg) => eq(JSON.stringify(a), JSON.stringify(b), msg);
const FIX = path.join(__dirname, 'fixtures');
const tinyText = fs.readFileSync(path.join(FIX, 'tiny-text.arff'), 'utf8');
const tiny = () => { const d = W.parseARFF(tinyText); d.classIndex = d.numAttributes - 1; return d; };
const quiet = async () => {};
let realData = null;
const real = () => {
  if (realData) return realData;
  if (!dataArg || !fs.existsSync(dataArg)) skip('customer-support data set not given (--data <file> or CUSTOMER_SUPPORT)');
  const txt = fs.readFileSync(dataArg, 'utf8');
  const d = /\.arff$/i.test(dataArg) ? W.parseARFF(txt) : W.parseCSV(txt, path.basename(dataArg));
  realData = T.prepare(d).data;
  return realData;
};

// ================================================================ 1. parsing
test('CSV: quotes, commas, apostrophes, Unicode, {{placeholders}}; text column detected as string', () => {
  const rows = [
    ['"Hello, I can\'t log in to my account"', 'ACCOUNT'], ['"Where is order {{Order Number}}, please?"', 'ORDER'], ['"He said ""refund"" twice"', 'REFUND'],
    ['"Καλημέρα, θέλω επιστροφή χρημάτων"', 'REFUND'], ['"Zürich: deliver to café ""Ä"""', 'DELIVERY'], ['I need help with my bill today', 'INVOICE'],
    ['cancel the newsletter subscription now', 'SUBSCRIPTION'], ['what are the shipping options for Greece', 'SHIPPING'],
    ['I would like to leave some feedback', 'FEEDBACK'], ['how can I contact a real person', 'CONTACT'], ['change my payment method please', 'PAYMENT'],
  ];
  const csv = 'message,category\r\n' + rows.map((r) => r.join(',')).join('\r\n') + '\r\n';
  const d = W.parseCSV(csv, 'x.csv');
  eq(d.numInstances, rows.length, 'rows');
  eq(d.attributes[0].type, 'string', 'message type');
  eq(d.attributes[1].type, 'nominal', 'category type');
  eq(d.stringValue(d.rows[0], 0), "Hello, I can't log in to my account");
  eq(d.stringValue(d.rows[1], 0), 'Where is order {{Order Number}}, please?');
  eq(d.stringValue(d.rows[2], 0), 'He said "refund" twice');
  eq(d.stringValue(d.rows[3], 0), 'Καλημέρα, θέλω επιστροφή χρημάτων');
  eq(d.stringValue(d.rows[4], 0), 'Zürich: deliver to café "Ä"');
});
test('ARFF: string attribute with \\\' escapes, Unicode and missing values', () => {
  const d = tiny();
  eq(d.numInstances, 14);
  eq(d.attributes[0].type, 'string');
  eq(d.stringValue(d.rows[0], 0), "I can't pay my bill, the payment failed!");
  assert(d.stringValue(d.rows[10], 0).includes('Ελληνικά'), 'Greek text kept');
  assert(d.rows[12][0] !== d.rows[12][0], 'missing text is NaN');
  assert(d.rows[13][1] !== d.rows[13][1], 'missing class is NaN');
});
test('Text Lab prepare(): nominal free-text column becomes string, class = category', () => {
  const d = tiny();
  const n = new W.Dataset('x', [{ name: 'message', type: 'nominal', values: d.attributes[0].values.slice() }, d.attributes[1]], d.rows.slice(0, 12).map((r) => r.slice()), new Array(12).fill(1), -1);
  const p = T.prepare(n);
  eq(p.data.attributes[0].type, 'string'); eq(p.data.classIndex, 1);
});

// ================================================================ 2. tokenisation, stop words, stemming (vs WEKA)
const J = JSON.parse(fs.readFileSync(path.join(FIX, 'weka-stwv.json'), 'utf8'));
test('WordTokenizer = WEKA (delimiters \\r\\n\\t.,;:\'"()?! and space)', () => deepEq(W.Text.wordTokens("I can't pay: {{Order Number}} (twice)!\tok\"x\""), J.wordTokens));
test('NGramTokenizer = WEKA (largest n first)', () => deepEq(W.Text.ngramTokens('Where is my order, please?', 1, 3), J.ngrams));
test('Lower-casing on/off', () => {
  deepEq(new W.StringToWordVector({ L: true }).tokens('Refund REFUND refund'), ['refund', 'refund', 'refund']);
  deepEq(new W.StringToWordVector({ L: false }).tokens('Refund REFUND'), ['Refund', 'REFUND']);
});
test('Lovins stemmer = WEKA LovinsStemmer (30 words)', () => { for (const [w, s] of Object.entries(J.stems)) eq(window.LovinsStemmer.stem(w), s, w); });
test('Rainbow stop words = WEKA Rainbow', () => { for (const [w, s] of Object.entries(J.stopwords)) eq(W.Text.isRainbowStopword(w), s, w); eq(W.Text.RAINBOW.size, 525, 'distinct words (Rainbow.java adds 526 entries; "would" twice)'); assert(W.Text.isRainbowStopword('ll') && W.Text.isRainbowStopword('ve'), 'll, ve'); });

// ================================================================ 3. StringToWordVector values (vs WEKA, 15 option sets)
for (const [cmd, ref] of Object.entries(J.sets)) {
  test(`StringToWordVector ${cmd || '(WEKA defaults)'} = WEKA (dictionary, order, values, second batch)`, () => {
    const d = tiny(), f = new W.StringToWordVector(W.parseOptions(W.Text.STWV, cmd));
    f.setInput(d);
    const out = f.apply(d);
    deepEq(out.attributes.map((a) => a.name), ref.names, 'attribute names/order');
    eq(out.classIndex, ref.classIndex, 'class index');
    const cmp = (rows, refRows, tag) => refRows.forEach((r, i) => r.forEach((v, j) => {
      const x = rows[i][j], vx = x !== x ? null : x;
      if ((v === null) !== (vx === null) || (v !== null && Math.abs(v - vx) > 1e-9)) throw new Error(`${tag} row ${i} ${ref.names[j]}: WEKA ${v}, Weka Web ${vx}`);
    }));
    cmp(out.rows, ref.rows, 'fitted batch');
    cmp(d.rows.map((r) => f.convertRow(r)), ref.second, 'second batch');
  });
}
test('Command line round trip (optionString → parseOptions)', () => {
  const o = Object.assign(T.defaultFilterOptions(), { C: true, T: true, I: true, W: 500, M: 2, stopwords: 'rainbow', stemmer: 'lovins', tokenizer: 'ngram', ngramMin: 1, ngramMax: 2 });
  const s = W.optionString(W.Text.STWV, o), back = W.parseOptions(W.Text.STWV, s);
  for (const k of ['C', 'T', 'I', 'L', 'W', 'M', 'stopwords', 'stemmer', 'tokenizer', 'ngramMin', 'ngramMax']) eq(back[k], o[k], k);
  assert(/-tokenizer "weka\.core\.tokenizers\.NGramTokenizer -max 2 -min 1"/.test(s), s);
});
test('Counts, TF and TF-IDF by hand (3 documents)', () => {
  const d = new W.Dataset('h', [{ name: 't', type: 'string', values: ['a a b', 'b c', 'c c c'] }, { name: 'y', type: 'nominal', values: ['x'] }], [[0, 0], [1, 0], [2, 0]], [1, 1, 1], 1);
  const f = new W.StringToWordVector({ C: true, T: true, I: true }); f.setInput(d);
  const out = f.apply(d), col = (w) => out.attributes.findIndex((a) => a.name === w);
  near(out.rows[0][col('a')], Math.log(3) * Math.log(3 / 1), 1e-12, 'a: log(1+2)·log(3/1)');
  near(out.rows[0][col('b')], Math.log(2) * Math.log(3 / 2), 1e-12, 'b');
  near(out.rows[2][col('c')], Math.log(4) * Math.log(3 / 2), 1e-12, 'c');
  const fb = new W.StringToWordVector({}); fb.setInput(d); eq(fb.apply(d).rows[2][fb.out.attributes.findIndex((a) => a.name === 'c')], 1, 'binary presence');
});
test('Unknown words are ignored (zero vector), known words found', () => {
  const d = tiny(), f = new W.StringToWordVector({ L: true }); f.setInput(d);
  const row = new Array(d.numAttributes).fill(NaN); row[0] = -1;
  const v = f.convertRow(row, { 0: 'zzqx unseenword' });
  assert(v.slice(f.offset).every((x) => x === 0), 'all zeros');
  const v2 = f.convertRow(row, { 0: 'PASSWORD zzqx' });
  eq(v2[f.offset + f.words.indexOf('password')], 1, 'password present');
  eq(v2.slice(f.offset).filter((x) => x !== 0).length, 1, 'only one word');
});

// ================================================================ 4. leakage prevention
test('FilteredClassifier fits the vocabulary on training data only', () => {
  const d = tiny(), train = d.withRows(d.rows.slice(0, 8), d.weights.slice(0, 8));
  const fc = W.findClassifier('FilteredClassifier').create({ W: 'NaiveBayesMultinomial', classifierOptions: '', filterOptions: '-L' });
  fc.build(train);
  for (const w of ['password', 'account', 'delete', 'reset']) assert(!fc.filter.dict.has(w), `test-only word "${w}" leaked into the vocabulary`);
  assert(fc.filter.dict.has('shipping') && fc.filter.dict.has('bill'), 'training words present');
  eq(fc.filter.numDocs, 8, 'documents counted for IDF');
});
test('Cross-validation: every fold fits StringToWordVector without its test messages (all five models)', async () => {
  const d = tiny(), proto = W.StringToWordVector.prototype, orig = proto.compute, fits = [];
  proto.compute = function (data) { fits.push(data.rows.map((r) => (r[0] !== r[0] ? null : data.attributes[0].values[r[0]]))); return orig.call(this, data); };
  try {
    const s = new T.Session(d);
    const run = await s.run({ models: T.MODELS, folds: 3, seed: 7, finalModels: false }, () => {}, quiet);
    const n = s.data.numInstances;
    const parts = run.partitions.map((idx) => new Set(idx.map((i) => (s.data.rows[i][0] !== s.data.rows[i][0] ? null : s.data.attributes[0].values[s.data.rows[i][0]]))));
    eq(fits.length, T.MODELS.length * 3, 'one fit per model and fold');
    fits.forEach((texts, k) => {
      const fold = k % 3;
      assert(texts.length < n, 'a fold fit must not see all messages');
      for (const t of texts) if (t !== null) assert(!parts[fold].has(t), `fold ${fold}: test message seen while fitting: ${t}`);
    });
  } finally { proto.compute = orig; }
});
test('Hold-out splits fit the vocabulary on the training part only', async () => {
  const d = tiny(), proto = W.StringToWordVector.prototype, orig = proto.compute, sizes = [];
  proto.compute = function (data) { sizes.push(data.numInstances); return orig.call(this, data); };
  try {
    const s = new T.Session(d);
    const r1 = await s.run({ models: [T.MODELS[1]], mode: 'stratsplit', percentage: 67, finalModels: false }, () => {}, quiet);
    const r2 = await s.run({ models: [T.MODELS[1]], mode: 'split', percentage: 50, finalModels: false }, () => {}, quiet);
    eq(sizes[0] + r1.results[0].instances, s.data.numInstances, 'stratified split: train + test = all');
    eq(sizes[1], Math.round(s.data.numInstances * 0.5), 'percentage split train size');
    eq(r2.results[0].instances, s.data.numInstances - sizes[1], 'test size');
  } finally { proto.compute = orig; }
});
test('External test set: FilteredClassifier vectorises it with the training vocabulary', () => {
  const d = tiny(), fc = W.findClassifier('FilteredClassifier').create({ W: 'NaiveBayesMultinomial', classifierOptions: '', filterOptions: '-L' });
  fc.build(d.withRows(d.rows.slice(0, 8), d.weights.slice(0, 8)));
  const words = fc.filter.words.slice();
  const e = new W.Evaluation(d); e.evaluateModel(fc, d.withRows(d.rows.slice(8), d.weights.slice(8)));
  deepEq(fc.filter.words, words, 'vocabulary unchanged by the test set');
});

// ================================================================ 5. models, metrics, reproducibility (tiny data)
test('All five models train and predict through FilteredClassifier', async () => {
  const s = new T.Session(tiny());
  const run = await s.run({ models: T.MODELS, folds: 3, seed: 1 }, () => {}, quiet);
  eq(run.results.length, 5);
  for (const r of run.results) {
    eq(r.instances, s.data.numInstances, r.id + ' instances');
    const p = s.predict(r.id, 'my payment for the bill failed');
    near(p.dist.reduce((a, b) => a + b, 0), 1, 1e-9, r.id + ' probabilities sum to 1');
    assert(r.explain && r.explain.kind, r.id + ' explanation');
  }
});
test('Confusion matrix and weighted F1 are consistent', async () => {
  const s = new T.Session(tiny());
  const r = (await s.run({ models: [T.MODELS[1]], folds: 3, seed: 3, finalModels: false }, () => {}, quiet)).results[0];
  const cm = r.confusion, k = cm.length, n = cm.flat().reduce((a, b) => a + b, 0);
  eq(n, r.instances, 'matrix total');
  eq(cm.reduce((a, row, i) => a + row[i], 0), r.correct, 'diagonal = correct');
  let wf = 0;
  for (let c = 0; c < k; c++) {
    const tp = cm[c][c], fp = cm.reduce((a, row, i) => a + (i !== c ? row[c] : 0), 0), fn = cm[c].reduce((a, v, j) => a + (j !== c ? v : 0), 0);
    const p = tp + fp ? tp / (tp + fp) : 0, rc = tp + fn ? tp / (tp + fn) : 0, f = p + rc ? (2 * p * rc) / (p + rc) : 0;
    wf += f * (tp + fn);
  }
  near(r.weightedF1Zero, wf / n, 1e-12, 'weighted F1 (zero_division = 0)');
});
test('Most confused pair and direction', () => {
  const labels = ['A', 'B', 'C'];
  const ev = new W.Evaluation(new W.Dataset('x', [{ name: 'y', type: 'nominal', values: labels }], [], [], 0));
  ev.confusion = [[5, 3, 0], [1, 6, 0], [0, 2, 4]]; ev.withClass = 21; ev.correct = 15; ev.incorrect = 6;
  const sum = T._summarize(ev, labels);
  deepEq(sum.mostConfused, { actual: 'A', predicted: 'B', count: 3 });
  deepEq(sum.mostConfusedPair, { a: 'A', b: 'B', count: 4, aAsB: 3, bAsA: 1 });
});
test('Same seed → identical folds and results; all models share the folds', async () => {
  const s = new T.Session(tiny());
  const a = await s.run({ models: T.MODELS.slice(0, 3), folds: 3, seed: 11, finalModels: false }, () => {}, quiet);
  const b = await s.run({ models: T.MODELS.slice(0, 3), folds: 3, seed: 11, finalModels: false }, () => {}, quiet);
  deepEq(a.partitions, b.partitions, 'partitions');
  a.results.forEach((r, i) => { deepEq(r.confusion, b.results[i].confusion, r.id); });
  const idx = (r) => r.predictions.map((p) => p[0]).sort((x, y) => x - y).join();
  eq(idx(a.results[0]), idx(a.results[2]), 'same test instances for every model');
  const c = await s.run({ models: T.MODELS.slice(1, 2), folds: 3, seed: 12, finalModels: false }, () => {}, quiet);
  assert(JSON.stringify(c.partitions) !== JSON.stringify(a.partitions), 'another seed gives other folds');
});
test('FilteredClassifier inside W.runClassifier (Classify page path) equals the Text Lab result', async () => {
  const d = tiny(), spec = W.findClassifier('FilteredClassifier');
  const r1 = await W.runClassifier({ data: d, spec, options: Object.assign(W.defaultOptions(spec), { W: 'NaiveBayesMultinomial', filterOptions: '-L' }), mode: 'cv', folds: 3, seed: 5 });
  const s = new T.Session(d);
  const r2 = (await s.run({ models: [T.MODELS[1]], folds: 3, seed: 5, finalModels: false }, () => {}, quiet)).results[0];
  deepEq(r1.evaluation.confusion, r2.confusion);
});
test('Playground: low confidence flag, unknown words, contributions', async () => {
  const s = new T.Session(tiny());
  await s.run({ models: [T.MODELS[0], T.MODELS[1], T.MODELS[2]], folds: 3 }, () => {}, quiet);
  const z = s.predict('ZeroR', 'reset my password');
  assert(z.lowConfidence, 'ZeroR is always low-confidence here');
  const u = s.predict('NaiveBayesMultinomial', 'qqq zzz');
  assert(u.lowConfidence && u.unknownWords.length === 2 && u.contributions.length === 0, 'unknown-only message');
  const p = s.predict('NaiveBayesMultinomial', 'reset my password account');
  assert(p.contributions.length > 0 && p.contributions.every((c) => typeof c.delta === 'number'), 'contributions');
  const j = s.predict('J48', 'shipping address');
  assert(Array.isArray(j.path), 'J48 decision path');
});
test('Exports: CSV and JSON contain every model and the 11×11-style matrices', async () => {
  const s = new T.Session(tiny());
  const run = await s.run({ models: T.MODELS.slice(0, 2), folds: 3, finalModels: false }, () => {}, quiet);
  const csv = T.toCSV(run);
  assert(csv.split('\r\n')[0].startsWith('model,test_mode,accuracy_pct'), 'CSV header');
  assert(csv.includes('confusion matrix: NaiveBayesMultinomial'), 'CSV matrix');
  const j = JSON.parse(T.toJSON(run));
  eq(j.results.length, 2); assert(Array.isArray(j.results[1].confusion));
});

// ================================================================ 6. Colab notebook export
test('Colab notebook: valid .ipynb with the required scikit-learn pipeline', async () => {
  const s = new T.Session(tiny());
  const run = await s.run({ models: T.MODELS.slice(0, 2), folds: 3, finalModels: false }, () => {}, quiet);
  const g = T.colab({ run, fileName: 'customer_support.csv' });
  const nb = JSON.parse(g.ipynb);
  eq(nb.nbformat, 4);
  const src = nb.cells.map((c) => c.source.join('')).join('\n');
  for (const k of ['import pandas', 'TfidfVectorizer', 'Pipeline', 'DummyClassifier', 'MultinomialNB', 'DecisionTreeClassifier', 'RandomForestClassifier',
    'KNeighborsClassifier(n_neighbors=5)', 'train_test_split(X, y, test_size=0.2, stratify=y', 'StratifiedKFold(n_splits=10', 'f1_score', 'confusion_matrix',
    'feature_log_prob_', 'feature_importances_', 'python-weka-wrapper3', 'weka.filters.unsupervised.attribute.StringToWordVector', 'Bitext']) assert(src.includes(k), 'missing: ' + k);
  assert(/not the same algorithm/.test(src), 'notebook must say DecisionTreeClassifier is not J48');
  assert(!/identical to (WEKA )?J48/i.test(src), 'no claim that the tree equals J48');
  assert(src.includes('| NaiveBayesMultinomial |'), 'Weka Web results table');
});

// ================================================================ 7. existing functionality (unchanged algorithms)
test('Existing classifiers on weather.nominal / iris still give WEKA results', async () => {
  const load = (id) => { vm.runInThisContext(fs.readFileSync(path.join(ROOT, 'datasets', id + '.js'), 'utf8')); return W.parseSample(id); };
  const iris = load('iris'), weather = load('weather.nominal');
  const acc = async (d, name, opts = {}) => (await W.runClassifier({ data: d, spec: W.findClassifier(name), options: Object.assign(W.defaultOptions(W.findClassifier(name)), opts), mode: 'cv', folds: 10, seed: 1 })).evaluation.pctCorrect();
  // WEKA 3.8.7, 10-fold CV, seed 1
  near(await acc(iris, 'J48'), 96, 1e-9, 'J48 iris');
  near(await acc(iris, 'NaiveBayes'), 96, 1e-9, 'NaiveBayes iris');
  near(await acc(iris, 'IBk'), 95.3333, 1e-3, 'IBk iris');
  near(await acc(weather, 'J48'), 50, 1e-9, 'J48 weather');
  near(await acc(weather, 'ZeroR'), 64.2857, 1e-3, 'ZeroR weather');
});
test('String attributes are still refused by ordinary classifiers', () => {
  let msg = '';
  try { W.checkCapabilities(W.findClassifier('J48'), tiny()); } catch (e) { msg = e.message; }
  assert(msg.length > 0, 'J48 must refuse a string attribute');
});

// ================================================================ 8. the customer-support data set (optional)
test('customer_support: statistics', () => {
  const d = real(), st = T.stats(d);
  eq(st.instances, 2200); eq(st.classes.length, 11); assert(st.classes.every((c) => c.count === 200), '200 per class');
  eq(st.placeholderMessages, 292, 'messages with {{placeholders}}'); eq(st.placeholders, 307, 'placeholder occurrences');
  const f = new W.StringToWordVector({ L: true }); f.setInput(d); eq(f.words.length, 746, 'vocabulary of all data');
});
const REF_FILE = path.join(FIX, 'weka-customer-support.json');
const REF = fs.existsSync(REF_FILE) ? JSON.parse(fs.readFileSync(REF_FILE, 'utf8')) : null;
test('customer_support: 10-fold CV of the five models vs WEKA 3.8.7', async () => {
  const d = real(), s = new T.Session(d);
  if (!REF) skip('tests/fixtures/weka-customer-support.json missing');
  const models = FULL ? T.MODELS : T.MODELS.filter((m) => /ZeroR|Naive|IBk/.test(m.id));
  const run = await s.run({ models, folds: 10, seed: 1, finalModels: false }, () => {}, quiet);
  for (const r of run.results) {
    const ref = REF.results[r.id];
    if (r.id === 'RandomForest') {
      // documented difference: Weka Web's RandomForest is a re-implementation; not bit-identical to WEKA
      near(r.accuracy, ref.accuracy, 0.5, 'RandomForest accuracy within 0.5 percentage points');
      continue;
    }
    near(r.accuracy, ref.accuracy, 1e-9, r.id + ' accuracy');
    if (ref.weightedF1 !== null) near(r.weightedF1, ref.weightedF1, 1e-9, r.id + ' weighted F1');
    deepEq(r.confusion, ref.confusion, r.id + ' confusion matrix');
  }
  if (!FULL) console.log('      (J48 and RandomForest only with --full)');
}, { slow: true });

// ---------------------------------------------------------------- run
(async () => {
  let pass = 0, fail = 0, skipped = 0;
  const t0 = Date.now();
  for (const t of tests) {
    const s = Date.now();
    try { await t.fn(); pass++; console.log(`  ok    ${t.name}  (${Date.now() - s} ms)`); }
    catch (e) {
      if (e instanceof Skip) { skipped++; console.log(`  skip  ${t.name} — ${e.message}`); }
      else { fail++; console.log(`  FAIL  ${t.name}\n        ${e.stack.split('\n').slice(0, 3).join('\n        ')}`); }
    }
  }
  console.log(`\n${pass} passed, ${fail} failed, ${skipped} skipped (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
  process.exit(fail ? 1 : 0);
})();
