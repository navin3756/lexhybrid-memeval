"""lexhybrid: self-contained hybrid lexical memory retriever for memeval.

Python 3 standard library only. No network, no model calls, no embeddings
service: the "embedding-style" signal is character/word n-gram TF-IDF cosine
computed in-process over the ingested corpus.

Design (see README.md):
  * BM25 lexical ranking with the exact tokenisation / k1 / b of the
    harness's built-in bm25 baseline (internal/adapter/baseline.go).
  * Word unigram+bigram TF-IDF cosine and character 3-5 gram TF-IDF cosine,
    computed per chunk (long events are split with overlap) and max-pooled
    back to the source event, so provenance stays at event granularity.
  * Exact-phrase and alias / canonical-name entity boosts.
  * Guarded fuzzy token matching (single Damerau edit, differing position
    >= 2, or prefix extension) for typo tolerance without mango->mongo
    style false fires.
  * Corpus query expansion (pseudo-relevance feedback from the top BM25
    documents, low weight).
  * Owner isolation, explicit-scope filtering when the corpus carries
    scope attributes, as_of cutoff when timestamps are comparable, and a
    minimum-score threshold so weak matches return an empty result
    instead of junk (the harness scores empty-result behaviour).
  * Recency is a tie-breaker only.
  * typed_context output replicates the baseline's disclosed metadata
    routing (owner / scope / state filtering, pinned routing, persona
    prelude from universal-scope events) with hybrid ranking for the
    relevantBeliefs tier.
"""
import math
import re
from collections import Counter

try:  # The harness copies suts/_bridge/python into the SUT image.
    from memeval_bridge import AdapterBase, Unsupported, handle, visible, limited
except ImportError:  # Local unit tests / mini-evaluator: identical fallbacks.
    class Unsupported(NotImplementedError):
        pass

    class AdapterBase:
        def __init__(self, config):
            self.config = config

    def handle(sequence, count):
        return {"batch_seq": sequence, "accepted": count, "filtered": 0, "failed": 0}

    def visible():
        return {"visible": True, "stages": [{"name": "memory", "status": "ok"}], "warnings": []}

    def limited(items, req):
        budget = req["budget"]
        limit = max(0, budget["top_k"])
        remaining = max(0, budget["max_context_chars"])
        out = []
        for item in items:
            if len(out) >= limit:
                break
            if len(item["text"]) > remaining:
                continue
            out.append(item)
            remaining -= len(item["text"])
        return {"items": out}


# --------------------------------------------------------------------------
# Tokenisation: mirrors internal/adapter/baseline.go Tokens().
# --------------------------------------------------------------------------
STOP_WORDS = set(
    "a an the is are was were be been to of for from in on at and or as by with "
    "my me i we our you your it this that these those how what why when where "
    "should would can could do does did about any all so use using us its into "
    "has have had tell give please".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+|[㐀-鿿]")

# Minimum combined score for a retrieval hit; below this the result is empty.
# 0.22 tuned 2026-12-01 on a stratified tuning split of the kit's public
# dev cases and confirmed on the held-out split (BUILD-LOG.md section 9);
# the original build used 0.16.
MIN_SCORE = 0.22
# A hit also needs at least one hard signal unless cosine is very strong.
CHAR_COS_OVERRIDE = 0.42


def tokens(text):
    """Content tokens with stopwords removed (baseline parity)."""
    text = (text or "").replace("İ", "i̇").lower()
    return [t for t in TOKEN_RE.findall(text) if t not in STOP_WORDS]


def raw_tokens(text):
    text = (text or "").replace("İ", "i̇").lower()
    return TOKEN_RE.findall(text)


def char_ngrams(tok, lo=3, hi=5):
    padded = "#" + tok + "#"
    out = []
    for n in range(lo, hi + 1):
        for i in range(len(padded) - n + 1):
            out.append(padded[i:i + n])
    return out


def damerau_one(a, b):
    """True if a and b differ by exactly one Damerau edit whose first
    differing position is >= 2 (prefix guard), or one is a prefix
    extension of the other by <= 2 chars with the shorter length >= 4."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        # Prefix extension, e.g. mongod -> mongo.
        if min(la, lb) >= 4 and abs(la - lb) <= 2:
            short, long_ = (a, b) if la < lb else (b, a)
            return long_.startswith(short)
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return diff[0] >= 2
        if len(diff) == 2:  # transposition
            i, j = diff
            return j == i + 1 and a[i] == b[j] and a[j] == b[i] and i >= 2
        return False
    # One insertion / deletion.
    short, long_ = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return i >= 2 and short[i:] == long_[i + 1:]


def chunk_text(text, max_chars=480, overlap=90):
    """Split long texts into overlapping chunks on whitespace boundaries."""
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            cut = text.rfind(" ", start + max_chars // 2, end)
            if cut > start:
                end = cut
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


class EventDoc:
    __slots__ = ("event", "seq", "doc_text", "toks", "tok_counts", "alias_toks",
                 "chunks", "chunk_word_tf", "chunk_char_tf")

    def __init__(self, event, seq):
        self.event = event
        self.seq = seq
        attrs = event.get("attributes") or {}
        canonical = str(attrs.get("canonical_name") or "").replace("_", " ")
        aliases = attrs.get("aliases") or []
        if not isinstance(aliases, list):
            aliases = [str(aliases)]
        self.doc_text = " ".join(
            [event.get("content") or "", canonical] + [str(a) for a in aliases])
        self.toks = tokens(self.doc_text)
        self.tok_counts = Counter(self.toks)
        self.alias_toks = set(tokens(canonical)) | set(
            t for a in aliases for t in tokens(str(a)))
        self.chunks = chunk_text(self.doc_text)
        self.chunk_word_tf = []
        self.chunk_char_tf = []
        for ch in self.chunks:
            ctoks = tokens(ch)
            feats = Counter(ctoks)
            feats.update("B:" + a + " " + b for a, b in zip(ctoks, ctoks[1:]))
            self.chunk_word_tf.append(feats)
            cfeats = Counter()
            for t in set(ctoks):
                cfeats.update(char_ngrams(t))
            self.chunk_char_tf.append(cfeats)


class HybridIndex:
    """In-memory index over one namespace's events."""

    def __init__(self):
        self.docs = []
        self.df = Counter()
        self.word_df = Counter()
        self.char_df = Counter()
        self.avg_len = 1.0

    def add(self, events, start_seq=0):
        for i, e in enumerate(events):
            d = EventDoc(e, start_seq + i)
            self.docs.append(d)
            for t in d.tok_counts:
                self.df[t] += 1
            seen_w, seen_c = set(), set()
            for wf, cf in zip(d.chunk_word_tf, d.chunk_char_tf):
                seen_w.update(wf)
                seen_c.update(cf)
            for f in seen_w:
                self.word_df[f] += 1
            for f in seen_c:
                self.char_df[f] += 1
        total = sum(len(d.toks) for d in self.docs)
        self.avg_len = (total / len(self.docs)) if self.docs else 1.0
        if self.avg_len == 0:
            self.avg_len = 1.0

    # -- scoring pieces ----------------------------------------------------
    def _idf(self, df_map, term):
        n = max(1, len(self.docs))
        df = df_map.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def bm25(self, qtoks, doc):
        score = 0.0
        n = len(self.docs)
        for w in set(qtoks):
            tf = doc.tok_counts.get(w, 0)
            if tf:
                idf = math.log(1 + (n - self.df.get(w, 0) + 0.5) / (self.df.get(w, 0) + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(doc.toks) / self.avg_len))
        return score

    def _tfidf_vec(self, feats, df_map):
        vec = {}
        for f, c in feats.items():
            vec[f] = (1 + math.log(c)) * self._idf(df_map, f) if c else 0.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {f: v / norm for f, v in vec.items()}

    def _cosine_max_chunk(self, qfeats, doc, kind):
        if not qfeats:
            return 0.0
        df_map = self.word_df if kind == "word" else self.char_df
        qvec = self._tfidf_vec(qfeats, df_map)
        best = 0.0
        chunk_tfs = doc.chunk_word_tf if kind == "word" else doc.chunk_char_tf
        for cf in chunk_tfs:
            dvec = self._tfidf_vec(cf, df_map)
            if len(qvec) <= len(dvec):
                dot = sum(v * dvec.get(f, 0.0) for f, v in qvec.items())
            else:
                dot = sum(v * qvec.get(f, 0.0) for f, v in dvec.items())
            if dot > best:
                best = dot
        return best

    def expand_query(self, qtoks, ranked_docs):
        """Pseudo-relevance feedback: high tf-idf terms from the top-2
        BM25 documents that are not already in the query."""
        extra = []
        seen = set(qtoks)
        cand = Counter()
        for d in ranked_docs[:2]:
            for t, c in d.tok_counts.items():
                if t not in seen and len(t) >= 3:
                    cand[t] += c * self._idf(self.df, t)
        for t, _ in cand.most_common(4):
            extra.append(t)
        return extra

    def score_all(self, query):
        """Return list of (doc, final_score, hard_signal) sorted best-first."""
        qtoks = tokens(query)
        if not qtoks or not self.docs:
            return []
        # Fuzzy-match query tokens against the corpus vocabulary.
        vocab = set(self.df)
        fuzzy_map = {}
        for qt in set(qtoks):
            if qt not in vocab and len(qt) >= 4:
                hits = [v for v in vocab if len(v) >= 4 and damerau_one(qt, v)]
                if hits:
                    hits.sort(key=lambda v: -self.df.get(v, 0))
                    fuzzy_map[qt] = hits[0]
        eff_qtoks = [fuzzy_map.get(t, t) for t in qtoks]
        qword = Counter(eff_qtoks)
        qword.update("B:" + a + " " + b for a, b in zip(eff_qtoks, eff_qtoks[1:]))
        qchar = Counter()
        for t in set(eff_qtoks):
            qchar.update(char_ngrams(t))
        qphrase = " ".join(eff_qtoks)

        base = [(d, self.bm25(eff_qtoks, d)) for d in self.docs]
        base.sort(key=lambda x: -x[1])
        expanded = self.expand_query(eff_qtoks, [d for d, s in base if s > 0])
        exp_qtoks = eff_qtoks + expanded

        out = []
        for d in self.docs:
            bm = self.bm25(eff_qtoks, d)
            if expanded:
                bm = 0.85 * bm + 0.15 * self.bm25(exp_qtoks, d)
            bm_norm = bm / (bm + 8.0) if bm > 0 else 0.0
            wcos = self._cosine_max_chunk(qword, d, "word")
            ccos = self._cosine_max_chunk(qchar, d, "char")
            score = 0.50 * bm_norm + 0.24 * wcos + 0.16 * ccos
            hard = bm > 0
            # Exact-phrase boost (contiguous token sequence, length >= 2).
            if len(eff_qtoks) >= 2 and qphrase in " ".join(d.toks):
                score += 0.12
                hard = True
            # Entity boost: query token is an alias / canonical-name token.
            alias_hits = len(set(eff_qtoks) & d.alias_toks)
            if alias_hits:
                score += 0.05 * alias_hits
                hard = True
            if fuzzy_map and any(fuzzy_map.get(t, t) in d.tok_counts for t in set(qtoks) if t in fuzzy_map):
                hard = True
            if not hard and ccos < CHAR_COS_OVERRIDE:
                continue
            if score < MIN_SCORE:
                continue
            out.append((d, score))
        # Score descending; recency (higher ingest sequence) breaks ties only.
        out.sort(key=lambda x: (-round(x[1], 9), -x[0].seq))
        return out


# --------------------------------------------------------------------------
# Adapter
# --------------------------------------------------------------------------
def _truthy(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v != ""
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return v is not None


def _str_list(v):
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return []


class Adapter(AdapterBase):
    def __init__(self, config):
        super().__init__(config or {})
        self.ns = None
        self.sequence = 0
        self.events = []
        self.index = HybridIndex()

    def describe(self):
        return {
            "name": "lexhybrid",
            "version": "1.0.0",
            "capabilities": ["retrieve", "typed_context", "dump", "read_only_queries"],
            "read_only_queries": True,
            "config": {
                "backend": "bm25 + word/char n-gram tf-idf cosine (python stdlib)",
                "llm": "none",
                "embedding": "none (local tf-idf features only)",
                "min_score": MIN_SCORE,
            },
            "limitations": [
                "as_of applied only when event timestamps and as_of are non-empty ISO strings (lexicographic comparison)",
                "scope filtering in plain retrieval applies only when events carry explicit scope attributes",
                "no learned or LLM judgments; ranking is deterministic lexical/statistical",
            ],
        }

    def reset(self, ns):
        self.ns = ns
        self.sequence = 0
        self.events = []
        self.index = HybridIndex()

    def ingest(self, ns, events):
        start = len(self.events)
        self.events.extend(events)
        self.index.add(events, start_seq=start)
        self.sequence += 1
        return handle(self.sequence, len(events))

    def ready(self, ns, h, deadline):
        return visible()

    # -- eligibility -------------------------------------------------------
    def _eligible(self, req, strict_owner=False):
        user = req.get("user") or ""
        events = self.events
        if user:
            owned = [e for e in events if (e.get("owner") or "") == user]
            if owned or strict_owner:
                events = owned
            elif any((e.get("owner") or "") for e in events):
                events = []  # user exists in no event and owners are set: isolation
        as_of = req.get("as_of") or ""
        if as_of:
            kept = []
            for e in events:
                ts = e.get("timestamp") or ""
                if ts and ts > as_of:
                    continue
                kept.append(e)
            events = kept
        return events

    _TEMPORAL = {"previous", "previously", "before", "old", "used", "replaced",
                 "history", "originally", "earlier", "former", "past"}

    def _state_filter(self, events, query):
        """Exclude superseded / archived / resolved memories from plain
        retrieval (the same state rule the baseline applies in typed
        mode): they are not current evidence. Corpora without these
        attributes are unaffected, a query with explicit temporal intent
        keeps them (demoted by the caller via ranking), and if filtering
        would empty the corpus the original list is kept."""
        def stale(e):
            attrs = e.get("attributes") or {}
            return (str(attrs.get("epistemic_status") or "") in ("superseded", "archived")
                    or _truthy(attrs.get("resolved_at")) or _truthy(attrs.get("superseded_by")))
        if not any(stale(e) for e in events):
            return events
        if self._TEMPORAL & set(tokens(query)):
            return events
        kept = [e for e in events if not stale(e)]
        return kept if kept else events

    def _scoped(self, events, req):
        """Hard scope filter when events carry scope attributes and the
        request names scopes; falls back to all events if nothing passes."""
        scopes = req.get("scope") or []
        if not scopes:
            return events
        def ev_scopes(e):
            return _str_list((e.get("attributes") or {}).get("scope"))
        if not any(ev_scopes(e) for e in events):
            return events
        passed = [e for e in events
                  if not ev_scopes(e) or "user:universal" in ev_scopes(e)
                  or any(s in ev_scopes(e) for s in scopes)]
        return passed if passed else events

    def _rank(self, events, query):
        idx = HybridIndex()
        idx.add(events, start_seq=0)
        # Preserve original ingest order for the recency tie-break.
        order = {id(e): i for i, e in enumerate(self.events)}
        ranked = idx.score_all(query)
        return ranked

    def retrieve(self, ns, req):
        budget = req.get("budget") or {}
        top_k = budget.get("top_k", 0)
        max_chars = budget.get("max_context_chars", 0)
        if top_k <= 0 or max_chars < 0:
            if req.get("output_format") == "typed_context":
                return self._typed(req, [], budget)
            return {"items": []}
        if req.get("output_format") == "typed_context":
            return self._typed(req, self._eligible(req, strict_owner=True), budget)
        query = req.get("query") or ""
        if not query.strip():
            return {"items": []}
        events = self._scoped(self._eligible(req), req)
        events = self._state_filter(events, query)
        if not events:
            return {"items": []}
        idx = HybridIndex()
        idx.add(events)
        ranked = idx.score_all(query)
        # One-hop relation expansion: a retrieved relation event's
        # participant events are evidence for the same query.
        by_id = {e.get("id"): e for e in events}
        have = {d.event.get("id") for d, _ in ranked}
        expanded = list(ranked)
        for d, score in ranked[:3]:
            attrs = d.event.get("attributes") or {}
            if str(attrs.get("type") or "") != "relation":
                continue
            for pid in _str_list(attrs.get("participants")):
                if pid in by_id and pid not in have:
                    pd = next((x for x in idx.docs if x.event.get("id") == pid), None)
                    if pd is not None:
                        expanded.append((pd, score * 0.85))
                        have.add(pid)
        expanded.sort(key=lambda x: (-round(x[1], 9), -x[0].seq))
        items = []
        used = 0
        for d, score in expanded:
            if len(items) >= top_k:
                break
            text = d.event.get("content") or ""
            if used + len(text) <= max_chars:
                items.append({"id": d.event.get("id"), "text": text,
                              "source_ids": [d.event.get("id")], "score": round(score, 6)})
                used += len(text)
        return {"items": items}

    # -- typed_context (PMB): baseline routing + hybrid ranking ------------
    def _typed(self, req, events, budget):
        top_k = budget.get("top_k", 0)
        max_chars = budget.get("max_context_chars", 0)
        max_beliefs = budget.get("maxBeliefs", 20)
        if max_beliefs is None:
            max_beliefs = 20
        tiers = {"pinnedFacts": [], "relevantBeliefs": [], "openQuestions": []}
        universal, domain = [], []
        for e in events:
            attrs = e.get("attributes") or {}
            state = str(attrs.get("epistemic_status") or "")
            if state in ("superseded", "archived") or _truthy(attrs.get("resolved_at")) or _truthy(attrs.get("superseded_by")):
                continue
            scopes = _str_list(attrs.get("scope"))
            if "user:universal" in scopes:
                universal.append(e)
            elif any(s in scopes for s in (req.get("scope") or [])):
                domain.append(e)
        prelude = "\n".join(e.get("content") or "" for e in universal)[:max_chars]
        remaining = max_chars - len(prelude)
        pinned, questions, candidates = [], [], []
        for e in domain:
            attrs = e.get("attributes") or {}
            is_q = str(attrs.get("type") or "") == "open_question"
            is_p = _truthy(attrs.get("pinned"))
            if is_p and not is_q:
                pinned.append(e)
            elif is_p and is_q:
                questions.append(e)
            elif not is_q:
                candidates.append(e)
        relevant = []
        query = req.get("query") or ""
        if candidates and query.strip():
            idx = HybridIndex()
            idx.add(candidates)
            relevant = [d.event for d, _ in idx.score_all(query)][:top_k]
        count = 0
        for rows, dest in ((pinned, tiers["pinnedFacts"]),
                           (questions, tiers["openQuestions"]),
                           (relevant, tiers["relevantBeliefs"])):
            for e in rows:
                text = e.get("content") or ""
                if count < max_beliefs and len(text) <= remaining:
                    dest.append({"id": e.get("id"), "text": text, "source_ids": [e.get("id")]})
                    count += 1
                    remaining -= len(text)
        return {"tiers": tiers, "personaPrelude": prelude}

    def dump(self, ns):
        return {"items": [{"id": e.get("id"), "text": e.get("content") or "",
                           "timestamp": e.get("timestamp", ""), "layer": "raw"}
                          for e in self.events]}

    def close(self):
        pass
