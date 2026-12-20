/* Weka Web — text mining: WEKA-compatible tokenizers, stop words, StringToWordVector, NominalToString and FilteredClassifier.
 * StringToWordVector follows weka.filters.unsupervised.attribute.StringToWordVector / weka.core.DictionaryBuilder (Weka 3.8.7):
 * per-class dictionaries (sorted), "words to keep" per class with ties, minimum term frequency, binary or count output,
 * TF = log(1+f), IDF = f·log(N/df) with df from the classes in which the word was kept, optional length normalisation.
 * The filter is fitted on the data passed to setInput() only; convertRow() reuses that dictionary, so inside
 * FilteredClassifier every cross-validation fold builds its own vocabulary from its training part (no leakage). */
(function () {
  'use strict';
  const W = window.WEKA, U = W.Utils;

  // ------------------------------------------------------------------ tokenizers (weka.core.tokenizers)
  const WEKA_DELIMITERS = ' \r\n\t.,;:\'"()?!';
  const delimRe = (delims) => new RegExp('[' + delims.replace(/[\\\]\[^-]/g, '\\$&') + ']+');
  /** WordTokenizer: java.util.StringTokenizer over the delimiter characters (empty tokens are skipped). */
  function wordTokens(s, delims = WEKA_DELIMITERS) { return String(s).split(delimRe(delims)).filter((t) => t !== ''); }
  /** NGramTokenizer: all n-grams from max down to min; within one n, left to right; words joined by one space. */
  function ngramTokens(s, min = 1, max = 3, delims = WEKA_DELIMITERS) {
    const w = wordTokens(s, delims), out = [];
    let n = Math.min(max, w.length);
    for (; n >= min && n > 0; n--) for (let p = 0; p + n <= w.length; p++) out.push(w.slice(p, p + n).join(' '));
    return out;
  }
  // ------------------------------------------------------------------ stop words (weka.core.stopwords.Rainbow)
  const RAINBOW = new Set("a able about above according accordingly across actually after afterwards again against all allow allows almost alone along already also although always am among amongst an and another any anybody anyhow anyone anything anyway anyways anywhere apart appear appreciate appropriate are around as aside ask asking associated at available away awfully b be became because become becomes becoming been before beforehand behind being believe below beside besides best better between beyond both brief but by c came can cannot cant cause causes certain certainly changes clearly co com come comes concerning consequently consider considering contain containing contains corresponding could course currently d definitely described despite did different do does doing done down downwards during e each edu eg eight either else elsewhere enough entirely especially et etc even ever every everybody everyone everything everywhere ex exactly example except f far few fifth first five followed following follows for former formerly forth four from further furthermore g get gets getting given gives go goes going gone got gotten greetings h had happens hardly has have having he hello help hence her here hereafter hereby herein hereupon hers herself hi him himself his hither hopefully how howbeit however i ie if ignored immediate in inasmuch inc indeed indicate indicated indicates inner insofar instead into inward is it its itself j just k keep keeps kept know knows known l last lately later latter latterly least less lest let like liked likely little ll look looking looks ltd m mainly many may maybe me mean meanwhile merely might more moreover most mostly much must my myself n name namely nd near nearly necessary need needs neither never nevertheless new next nine no nobody non none noone nor normally not nothing novel now nowhere o obviously of off often oh ok okay old on once one ones only onto or other others otherwise ought our ours ourselves out outside over overall own p particular particularly per perhaps placed please plus possible presumably probably provides q que quite qv r rather rd re really reasonably regarding regardless regards relatively respectively right s said same saw say saying says second secondly see seeing seem seemed seeming seems seen self selves sensible sent serious seriously seven several shall she should since six so some somebody somehow someone something sometime sometimes somewhat somewhere soon sorry specified specify specifying still sub such sup sure t take taken tell tends th than thank thanks thanx that thats the their theirs them themselves then thence there thereafter thereby therefore therein theres thereupon these they think third this thorough thoroughly those though three through throughout thru thus to together too took toward towards tried tries truly try trying twice two u un under unfortunately unless unlikely until unto up upon us use used useful uses using usually uucp v value various ve very via viz vs w want wants was way we welcome well went were what whatever when whence whenever where whereafter whereas whereby wherein whereupon wherever whether which while whither who whoever whole whom whose why will willing wish with within without wonder would would x y yes yet you your yours yourself yourselves z zero".split(' '));
  const isRainbowStopword = (w) => RAINBOW.has(w.trim().toLowerCase());

  // ------------------------------------------------------------------ StringToWordVector
  const STEMMERS = { none: (w) => w, lovins: (w) => window.LovinsStemmer.stem(w) };
  class StringToWordVector extends W.AttrFilter {
    constructor(o = {}) {
      super();
      this.R = o.R || 'first-last'; this.Wk = Math.max(1, o.W ?? 1000); this.M = Math.max(1, o.M ?? 1);
      this.L = o.L ?? true; this.C = !!o.C; this.T = !!o.T; this.I = !!o.I; this.O = !!o.O; this.N = +(o.N ?? 0);
      this.stop = o.stopwords || 'none'; this.stemmer = o.stemmer || 'none';
      this.tokenizer = o.tokenizer || 'word'; this.nmin = Math.max(1, o.ngramMin ?? 1); this.nmax = Math.max(this.nmin, o.ngramMax ?? 2);
      this.delims = o.delimiters ?? WEKA_DELIMITERS; this.prefix = o.P || '';
    }
    /** Tokens of one text after tokenisation, lower-casing and stemming (DictionaryBuilder order). */
    tokens(text) {
      const raw = this.tokenizer === 'ngram' ? ngramTokens(text, this.nmin, this.nmax, this.delims) : wordTokens(text, this.delims);
      const stem = STEMMERS[this.stemmer] || STEMMERS.none, out = [];
      for (let w of raw) { if (this.L) w = w.toLowerCase(); out.push(stem(w)); }
      return out;
    }
    compute(d) {
      const sel = new Set(U.parseRange(this.R, d.numAttributes));
      this.textAttrs = [];
      d.attributes.forEach((a, j) => { if (a.type === 'string' && sel.has(j) && j !== d.classIndex) this.textAttrs.push(j); });
      const ci = d.classIndex;
      const perClass = !this.O && ci >= 0 && d.attributes[ci].type === 'nominal';
      const nDict = perClass ? d.attributes[ci].values.length : 1;
      const dicts = Array.from({ length: nDict }, () => new Map());
      let count = 0;
      const stopword = this.stop === 'rainbow' ? isRainbowStopword : () => false;
      for (let i = 0; i < d.rows.length; i++) {
        const r = d.rows[i];
        let k = 0;
        if (perClass) { if (r[ci] !== r[ci]) continue; k = r[ci]; }
        const doc = new Map();
        for (const j of this.textAttrs) {
          if (r[j] !== r[j]) continue;
          for (const w of this.tokens(d.attributes[j].values[r[j]])) {
            if (stopword(w)) continue;
            doc.set(w, (doc.get(w) || 0) + 1);
          }
        }
        for (const [w, c] of doc) { const e = dicts[k].get(w); if (e) { e[0] += c; e[1] += 1; } else dicts[k].set(w, [c, 1]); }
        count++;
      }
      // per-class pruning to the top "words to keep" (ties kept), then consolidation in class order, words sorted
      const consolidated = new Map();
      dicts.forEach((m) => {
        const counts = [...m.values()].map((e) => e[0]);
        let prune = this.M;
        if (counts.length >= this.Wk) { counts.sort((a, b) => a - b); prune = Math.max(this.M, counts[counts.length - this.Wk]); }
        const words = [...m.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
        for (const w of words) {
          const e = m.get(w);
          if (e[0] < prune) continue;
          let c = consolidated.get(w);
          if (!c) { c = { index: consolidated.size, df: 0, tf: 0 }; consolidated.set(w, c); }
          c.df += e[1]; c.tf += e[0];
        }
      });
      this.dict = consolidated;
      this.words = [...consolidated.keys()];
      this.numDocs = count;
      // output header: all non-selected attributes in their order, then one numeric attribute per word
      const keep = [], attrs = [];
      let nci = -1;
      d.attributes.forEach((a, j) => { if (!this.textAttrs.includes(j)) { if (j === ci) nci = attrs.length; keep.push(j); attrs.push(a); } });
      this.keep = keep; this.offset = attrs.length;
      for (const w of this.words) attrs.push({ name: this.prefix + w, type: 'numeric' });
      this.makeOut(d, attrs, nci);
      this.idf = this.words.map((w) => Math.log(this.numDocs / consolidated.get(w).df));
      // average document length for -N (computed on the vectorised training data, before normalisation)
      this.avgDocLength = 0;
      if (this.N) {
        let s = 0;
        // WEKA (DictionaryBuilder.vectorizeBatch): mean vector length over every instance of the training batch
        for (const r of d.rows) { const v = this.vectorRaw(r); let q = 0; for (const x of v.vals) q += x * x; s += Math.sqrt(q); }
        this.avgDocLength = d.rows.length ? s / d.rows.length : 0;
      }
    }
    /** Sparse dictionary values of one row (indices into this.words), before length normalisation. */
    vectorRaw(r, texts) {
      const idx = new Map();
      for (const j of this.textAttrs) {
        const text = texts && j in texts ? texts[j] : r[j] !== r[j] ? null : this.inHeader.attributes[j].values[r[j]];
        if (text === null || text === undefined) continue;
        for (const w of this.tokens(text)) {
          const e = this.dict.get(w);
          if (!e) continue; // unknown word: ignored (it was not in the training vocabulary)
          idx.set(e.index, this.C ? (idx.get(e.index) || 0) + 1 : 1);
        }
      }
      const ids = [...idx.keys()].sort((a, b) => a - b), vals = ids.map((k) => idx.get(k));
      if (this.T) for (let q = 0; q < vals.length; q++) vals[q] = Math.log(vals[q] + 1);
      if (this.I) for (let q = 0; q < vals.length; q++) vals[q] = vals[q] * this.idf[ids[q]];
      return { ids, vals };
    }
    /** texts: optional {attributeIndex: raw string} to vectorise new text (e.g. a message typed by the user). */
    convertRow(r, texts) {
      const out = new Array(this.offset + this.words.length).fill(0);
      for (let q = 0; q < this.keep.length; q++) out[q] = r[this.keep[q]];
      const v = this.vectorRaw(r, texts);
      if (this.N && this.avgDocLength > 0) {
        let len = 0; for (const x of v.vals) len += x * x; len = Math.sqrt(len);
        if (len > 0) for (let q = 0; q < v.vals.length; q++) v.vals[q] = v.vals[q] * this.avgDocLength / len;
      }
      for (let q = 0; q < v.ids.length; q++) out[this.offset + v.ids[q]] = v.vals[q];
      return out;
    }
    /** Words of the fitted vocabulary with total frequency and document frequency (training data only). */
    vocabulary() { return this.words.map((w, k) => ({ word: w, tf: this.dict.get(w).tf, df: this.dict.get(w).df, idf: this.idf[k] })); }
  }
  W.StringToWordVector = StringToWordVector;

  /** The exact WEKA command line of the filter (also accepted back by parseOptions). */
  function stwvCmdline(o) {
    const p = [`-R ${o.R || 'first-last'}`, `-W ${o.W ?? 1000}`, '-prune-rate -1.0'];
    if (o.C) p.push('-C'); if (o.T) p.push('-T'); if (o.I) p.push('-I');
    p.push(`-N ${o.N ?? 0}`); if (o.L) p.push('-L'); if (o.O) p.push('-O');
    p.push('-stemmer ' + (o.stemmer === 'lovins' ? 'weka.core.stemmers.LovinsStemmer' : 'weka.core.stemmers.NullStemmer'));
    p.push('-stopwords-handler ' + (o.stopwords === 'rainbow' ? 'weka.core.stopwords.Rainbow' : 'weka.core.stopwords.Null'));
    p.push(`-M ${o.M ?? 1}`);
    p.push(o.tokenizer === 'ngram' ? `-tokenizer "weka.core.tokenizers.NGramTokenizer -max ${o.ngramMax ?? 2} -min ${o.ngramMin ?? 1}"` : '-tokenizer "weka.core.tokenizers.WordTokenizer"');
    return p.join(' ');
  }
  const STWV = {
    name: 'StringToWordVector', kind: 'attribute', supervised: false, path: 'weka.filters.unsupervised.attribute.StringToWordVector',
    desc: L`Turns text (string) attributes into word attributes: bag of words, binary presence or counts, with TF, IDF or TF-IDF. Exactly as WEKA's StringToWordVector.`,
    options: [
      { key: 'R', flag: 'R', label: L`Text attributes (range)`, type: 'text', default: 'first-last' },
      { key: 'W', flag: 'W', label: L`Words to keep (per class)`, type: 'int', default: 1000, min: 1 },
      { key: 'M', flag: 'M', label: L`Minimum term frequency`, type: 'int', default: 1, min: 1 },
      { key: 'L', flag: 'L', label: L`Lower-case tokens (WEKA default: off)`, type: 'bool', default: true },
      { key: 'C', flag: 'C', label: L`Output word counts (off = binary presence)`, type: 'bool', default: false },
      { key: 'T', flag: 'T', label: L`TF transform: log(1 + f)`, type: 'bool', default: false },
      { key: 'I', flag: 'I', label: L`IDF transform: f · log(N / df)`, type: 'bool', default: false },
      { key: 'N', flag: 'N', label: L`Normalise document length`, type: 'select', default: 0, numeric: true, choices: { 0: L`No normalisation`, 1: L`Normalise all data`, 2: L`Normalise test data only` } },
      { key: 'O', flag: 'O', label: L`One dictionary for all classes (-O)`, type: 'bool', default: false },
      { key: 'stopwords', label: L`Stop words`, type: 'select', default: 'none', choices: { none: L`None (WEKA Null)`, rainbow: L`Rainbow list (WEKA)` } },
      { key: 'stemmer', label: L`Stemmer`, type: 'select', default: 'none', choices: { none: L`None (WEKA NullStemmer)`, lovins: L`Lovins (WEKA LovinsStemmer)` } },
      { key: 'tokenizer', label: L`Tokenizer`, type: 'select', default: 'word', choices: { word: L`Words (WEKA WordTokenizer)`, ngram: L`Word n-grams (WEKA NGramTokenizer)` } },
      { key: 'ngramMin', label: L`n-gram minimum`, type: 'int', default: 1, min: 1, max: 3 },
      { key: 'ngramMax', label: L`n-gram maximum (2 = unigrams + bigrams)`, type: 'int', default: 2, min: 1, max: 3 },
    ],
    cmdline: stwvCmdline,
    create: (o) => new StringToWordVector(o),
  };
  W.filters.push(STWV);

  // ------------------------------------------------------------------ NominalToString
  class NominalToString extends W.AttrFilter {
    constructor(o = {}) { super(); this.C = o.C || 'last'; }
    compute(d) {
      const sel = new Set(U.parseRange(this.C, d.numAttributes));
      this.makeOut(d, d.attributes.map((a, j) => (a.type === 'nominal' && sel.has(j) && j !== d.classIndex ? { name: a.name, type: 'string', values: a.values.slice() } : a)), d.classIndex);
    }
    convertRow(r) { return r.slice(); }
  }
  W.filters.push({ name: 'NominalToString', kind: 'attribute', supervised: false, path: 'weka.filters.unsupervised.attribute.NominalToString',
    desc: L`Turns nominal attributes into string (text) attributes, e.g. a message column read as nominal.`,
    options: [{ key: 'C', flag: 'C', label: L`Attribute range`, type: 'text', default: 'last' }], create: (o) => new NominalToString(o) });

  // ------------------------------------------------------------------ option strings
  /** Splits a WEKA command line, honouring double quotes (nested options such as -tokenizer "…"). */
  function splitOptions(s) {
    const out = []; let cur = '', q = false, esc = false, any = false;
    for (const ch of String(s || '')) {
      if (esc) { cur += ch; esc = false; continue; }
      if (ch === '\\' && q) { esc = true; continue; }
      if (ch === '"') { q = !q; any = true; continue; }
      if (!q && /\s/.test(ch)) { if (cur || any) out.push(cur); cur = ''; any = false; continue; }
      cur += ch;
    }
    if (cur || any) out.push(cur);
    return out;
  }
  /** Reads a WEKA command line into Weka Web options for a classifier or filter spec. */
  W.parseOptions = function (spec, str) {
    const o = W.defaultOptions(spec), t = splitOptions(str);
    // a WEKA command line lists the switches that are on: a switch that is absent is off (e.g. no -L = no lower-casing)
    for (const op of spec.options || []) if (op.type === 'bool') { if (op.flag && !op.flagFalse) o[op.key] = false; else if (op.flagFalse && !op.flag) o[op.key] = true; }
    for (let i = 0; i < t.length; i++) {
      const f = t[i];
      if (!f.startsWith('-')) continue;
      const name = f.slice(1);
      if (spec === STWV) {
        if (name === 'stemmer') { o.stemmer = /Lovins/i.test(t[++i]) ? 'lovins' : 'none'; continue; }
        if (name === 'stopwords-handler') { o.stopwords = /Rainbow/i.test(t[++i]) ? 'rainbow' : 'none'; continue; }
        if (name === 'tokenizer') {
          const inner = splitOptions(t[++i]);
          if (/NGramTokenizer/.test(inner[0] || '')) {
            o.tokenizer = 'ngram';
            const mx = inner.indexOf('-max'), mn = inner.indexOf('-min');
            o.ngramMax = mx >= 0 ? +inner[mx + 1] : 3; o.ngramMin = mn >= 0 ? +inner[mn + 1] : 1;
          } else o.tokenizer = 'word';
          continue;
        }
        if (name === 'prune-rate') { i++; continue; }
      }
      const op = (spec.options || []).find((x) => x.flag === name || x.flagFalse === name || (x.cliFlags && Object.values(x.cliFlags).includes(name)));
      if (!op) continue;
      if (op.cliFlags && !op.flag) { o[op.key] = Object.keys(op.cliFlags).find((k) => op.cliFlags[k] === name); continue; }
      if (op.type === 'bool') { o[op.key] = name === op.flag; continue; }
      const v = t[++i];
      o[op.key] = op.type === 'int' || op.type === 'number' || op.numeric ? Number(v) : v;
    }
    return o;
  };
  W.splitOptions = splitOptions;
  // optionString: specs may give their own exact command line
  const baseOptionString = W.optionString;
  W.optionString = function (spec, options) { return spec && spec.cmdline ? spec.cmdline(options) : baseOptionString(spec, options); };

  // ------------------------------------------------------------------ FilteredClassifier
  const filterChoices = () => { const o = {}; for (const f of W.filters) o[f.name] = f.name; return o; };
  const baseChoices = () => { const o = {}; for (const s of W.classifiers) if (s.name !== 'FilteredClassifier') o[s.name] = s.name; return o; };
  class FilteredClassifier {
    constructor(o = {}) {
      this.filterName = o.F || 'StringToWordVector'; this.filterOpts = o.filterOptions ?? stwvCmdline(Object.assign(W.defaultOptions(STWV), { L: true }));
      this.baseName = o.W || 'J48'; this.baseOpts = o.classifierOptions ?? '';
    }
    build(data) {
      data = data.withoutMissingClass();
      const fspec = W.findFilter(this.filterName);
      if (!fspec) throw new Error(L`Unknown filter: ${this.filterName}`);
      const bspec = W.findClassifier(this.baseName);
      if (!bspec) throw new Error(L`Unknown classifier: ${this.baseName}`);
      this.fspec = fspec; this.bspec = bspec;
      this.fOptions = typeof this.filterOpts === 'object' ? this.filterOpts : W.parseOptions(fspec, this.filterOpts);
      this.bOptions = typeof this.baseOpts === 'object' ? this.baseOpts : W.parseOptions(bspec, this.baseOpts);
      this.filter = fspec.create(Object.assign({}, this.fOptions));
      this.header = data.emptyCopy();
      // fit on the training data only — the folds of cross-validation call build() with their own training part
      let train;
      if (fspec.kind === 'instance') { this.instanceFilter = true; train = this.filter.setInput(data).apply(data); }
      else { this.filter.setInput(data); train = this.filter.apply(data); }
      this.filteredHeader = train.emptyCopy();
      W.checkCapabilities(bspec, train);
      this.model = bspec.create(Object.assign({}, this.bOptions));
      this.model.build(train);
      this.trainSize = train.numInstances;
      if (this.model.graph) this.graph = () => this.model.graph();
      return this;
    }
    transformRow(row, texts) { return this.instanceFilter ? row : this.filter.convertRow(row, texts); }
    distributionForRow(row) { return this.model.distributionForRow(this.transformRow(row)); }
    /** Class distribution for a new text typed by the user (the fitted vocabulary is reused; unknown words are ignored). */
    distributionForText(text, attrIndex) {
      const h = this.header, j = attrIndex ?? (this.filter.textAttrs || [])[0];
      const row = new Array(h.numAttributes).fill(NaN);
      row[j] = -1;
      const tr = this.filter.convertRow(row, { [j]: text });
      return { dist: this.model.distributionForRow(tr), vector: tr };
    }
    toString() {
      const fl = this.fspec.path + ' ' + W.optionString(this.fspec, this.fOptions);
      const cl = this.bspec.path + (W.optionString(this.bspec, this.bOptions) ? ' ' + W.optionString(this.bspec, this.bOptions) : '');
      const fh = this.filteredHeader;
      const atts = fh.attributes.length > 40 ? fh.attributes.slice(0, 30).map((a) => a.name).join('\n') + `\n… (${fh.attributes.length} attributes in total)` : fh.attributes.map((a) => a.name).join('\n');
      return `FilteredClassifier using ${cl} on data filtered through ${fl}\n\nFiltered Header\n${atts}\n\nClassifier Model\n${this.model.toString()}`;
    }
  }
  W.FilteredClassifier = FilteredClassifier;
  W.registerClassifier({
    name: 'FilteredClassifier', group: 'meta', meta: true, path: 'weka.classifiers.meta.FilteredClassifier',
    desc: L`Runs a filter and then a classifier. The filter is fitted on the training data only (in every cross-validation fold), so text vectorisation never sees the test messages.`,
    caps: { stringAttrs: true },
    options: [
      { key: 'F', label: L`Filter`, type: 'select', default: 'StringToWordVector', choices: filterChoices },
      { key: 'filterOptions', label: L`Filter options (WEKA command line)`, type: 'text', default: stwvCmdline(Object.assign(W.defaultOptions(STWV), { L: true })) },
      { key: 'W', label: L`Classifier`, type: 'select', default: 'J48', choices: baseChoices },
      { key: 'classifierOptions', label: L`Classifier options (WEKA command line, e.g. -K 5 for IBk)`, type: 'text', default: '' },
    ],
    cmdline: (o) => {
      const f = W.findFilter(o.F), b = W.findClassifier(o.W);
      const fo = f ? W.optionString(f, typeof o.filterOptions === 'object' ? o.filterOptions : W.parseOptions(f, o.filterOptions)) : '';
      const bo = b ? W.optionString(b, typeof o.classifierOptions === 'object' ? o.classifierOptions : W.parseOptions(b, o.classifierOptions)) : '';
      return `-F "${(f ? f.path : o.F) + (fo ? ' ' + fo.replace(/\\/g, '\\\\').replace(/"/g, '\\"') : '')}" -S 1 -W ${b ? b.path : o.W}` + (bo ? ' -- ' + bo : '');
    },
    create: (o) => new FilteredClassifier(o),
  });

  // ------------------------------------------------------------------ text helpers
  /** True for attributes that look like free text (used to recognise text columns in CSV files). */
  W.looksLikeText = function (values) {
    const v = values.filter((s) => s !== undefined && s !== null && String(s).trim() !== '' && String(s).trim() !== '?');
    if (v.length < 5) return false;
    const distinct = new Set(v).size;
    let words = 0, chars = 0;
    for (const s of v) { const t = String(s); chars += t.length; words += t.trim().split(/\s+/).length; }
    return distinct / v.length > 0.3 && distinct >= 10 && (words / v.length >= 3 || chars / v.length >= 25);
  };
  W.Text = { wordTokens, ngramTokens, WEKA_DELIMITERS, isRainbowStopword, RAINBOW, STWV, stwvCmdline, splitOptions };
})();
