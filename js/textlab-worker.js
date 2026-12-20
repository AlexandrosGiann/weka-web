/* Weka Web — Web Worker of the Text Lab: trains and evaluates the text classifiers off the page, so the page stays responsive. */
/* global importScripts */
'use strict';
self.window = self;
const store = {};
self.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
let session = null;
const send = (m) => self.postMessage(m);
self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'cancel') { if (session) session.cancelled = true; return; }
  try {
    let result = null;
    if (m.type === 'init') {
      store['wekaweb.lang'] = JSON.stringify(m.lang || 'en');
      importScripts('i18n.js', 'i18n-en.js', 'i18n-el.js', 'core.js', 'evaluation.js', 'classifiers-basic.js', 'trees.js', 'filters.js', 'functions.js', 'meta.js', 'lovins.js', 'text.js', 'textlab.js');
      result = { ok: true };
    } else if (m.type === 'load') {
      const W = self.WEKA, d = W.parseARFF(m.arff);
      d.classIndex = m.classIndex;
      session = new W.TextLab.Session(d);
      result = { instances: session.data.numInstances };
    } else if (m.type === 'run') {
      session.cancelled = false;
      result = await session.run(m.cfg, (p, msg) => send({ id: m.id, type: 'progress', p, msg }), () => new Promise((r) => setTimeout(r, 0)), (res) => send({ id: m.id, type: 'model', result: res }));
    } else if (m.type === 'predict') result = session.predict(m.model, m.text, m.opt);
    else if (m.type === 'vocabulary') result = session.vocabulary(m.filterOptions, m.limit);
    send({ id: m.id, type: 'result', result });
  } catch (err) {
    send({ id: m.id, type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
