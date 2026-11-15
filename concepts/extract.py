# ./concepts/extract.py
"""
Deterministic concept-candidate extraction with spaCy.

Two output shapes, built from the same internal candidate records:

* ``extract(texts)``         -> one dict of candidate strings per text, grouped
                                by extractor (useful for inspection).
* ``extract_mentions(segs)`` -> one list of ``core.schema.Mention`` per segment, with
                                character spans, a lemma key computed from the
                                candidate's own tokens, and every extractor that
                                produced the same span. This feeds the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypedDict

from spacy.symbols import ADJ, ADP, AUX, CCONJ, CONJ, NOUN, PROPN, PUNCT, SCONJ, VERB
from spacy.tokens import Doc, Token

from core.schema import Mention, Method, Provenance, Segment
from core.schema.ids import stable_id

__all__ = ["GetConceptCandidates", "ConceptCandidates", "EXTRACTOR_VERSION"]

EXTRACTOR_VERSION = "concepts.extract/0.3.0"

# Extractor names, in the order their outputs are unioned.
EXTRACTORS = (
    "noun_noun", "adj_noun", "coord_adj_noun", "single_nouns", "rake", "prep_nouns",
    "entities", "propn_seq", "pred_adj",
)

EXTRACTOR_NOTES = {
    "noun_noun":      "adjacent NOUN NOUN",
    "adj_noun":       "ADJ (or participle amod) + NOUN",
    "coord_adj_noun": "ADJ and ADJ NOUN -> each ADJ NOUN",
    "single_nouns":   "single NOUN/PROPN",
    "rake":           "stopword/POS-bounded chunks",
    "prep_nouns":     "NOUN of NOUN chains (+ inverted, + leading modifiers)",
    "entities":       "spaCy named entities (ORG, PRODUCT, LAW, PERSON, ...)",
    "propn_seq":      "runs of 2+ proper nouns (with of/&/for/in connectors)",
    "pred_adj":       "predicative adjectives ('X is soluble')",
}

HYPHENS = {"-", "\u2013", "\u2011"}
POSSESSIVE_TEXT = {"'s", "\u2019s"}
ENTITY_LABELS = {"ORG", "PRODUCT", "LAW", "EVENT", "WORK_OF_ART", "FAC", "PERSON", "NORP"}
PROPN_CONNECTORS = {"of", "&", "for", "in"}


def _is_possessive(tok: Token) -> bool:
    return tok.tag_ == "POS" or tok.text in POSSESSIVE_TEXT


def _is_modifier(tok: Token) -> bool:
    """Adjective, or a participle acting as one ('ionizing radiation', 'fixed costs')."""
    return tok.pos == ADJ or (tok.tag_ in ("VBG", "VBN") and tok.dep_ == "amod")


class ConceptCandidates(TypedDict):
    text: str
    noun_noun: List[str]
    adj_noun: List[str]
    coord_adj_noun: List[str]
    single_nouns: List[str]
    rake: List[str]
    prep_nouns: List[str]
    entities: List[str]
    propn_seq: List[str]
    pred_adj: List[str]
    concepts_raw: List[str]      # unique surface forms across all extractors
    concepts_lemmas: List[str]   # unique lowercased lemma keys, aligned to concepts_raw


def _empty_candidates(text: str = "") -> ConceptCandidates:
    return {
        "text": text,
        "noun_noun": [],
        "adj_noun": [],
        "coord_adj_noun": [],
        "single_nouns": [],
        "rake": [],
        "prep_nouns": [],
        "entities": [],
        "propn_seq": [],
        "pred_adj": [],
        "concepts_raw": [],
        "concepts_lemmas": [],
    }


@dataclass
class _Candidate:
    """Tokens behind one candidate, in output order (inverted forms reorder them)."""

    extractor: str
    tokens: Tuple[Token, ...]
    possessive: Tuple[str, ...]   # attached possessive text per token ('' if none)
    form: str = "contiguous"

    @property
    def surface(self) -> str:
        return " ".join(t.text + p for t, p in zip(self.tokens, self.possessive))

    @property
    def lemma(self) -> str:
        return " ".join(
            t.lemma_.lower() + ("'s" if p else "") for t, p in zip(self.tokens, self.possessive)
        )

    @property
    def start_char(self) -> int:
        return min(t.idx for t in self.tokens)

    @property
    def end_char(self) -> int:
        ends = []
        for t, p in zip(self.tokens, self.possessive):
            last = t.nbor(1) if p else t   # include the attached "'s" token
            ends.append(last.idx + len(last.text))
        return max(ends)


def _cand(
    extractor: str,
    tokens: Sequence[Token],
    possessive: Optional[Sequence[str]] = None,
    form: str = "contiguous",
) -> _Candidate:
    toks = tuple(tokens)
    poss = tuple(possessive) if possessive is not None else ("",) * len(toks)
    return _Candidate(extractor=extractor, tokens=toks, possessive=poss, form=form)


class GetConceptCandidates:
    def __init__(self, nlp):
        self.nlp = nlp
        self.stopwords = self.nlp.Defaults.stop_words
        meta = getattr(nlp, "meta", {}) or {}
        self._agent = f"spacy:{meta.get('lang', '?')}_{meta.get('name', '?')}@{meta.get('version', '?')}"

    # ------------------------------------------------------------------ #
    #  Batching helper                                                     #
    # ------------------------------------------------------------------ #

    def _batch(self, texts: List[str], fn: Callable, empty_factory: Callable, **kwargs) -> list:
        """Filter invalid texts, pipe through spaCy, apply a doc-level fn. Index-aligned."""
        results = [empty_factory() for _ in texts]
        valid = [(i, t) for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        for doc, idx in self.nlp.pipe(((t, i) for i, t in valid), as_tuples=True):
            results[idx] = fn(doc, **kwargs) if len(doc) else empty_factory()
        return results

    # ------------------------------------------------------------------ #
    #  Candidate extractors (token-level; every string output derives here)
    # ------------------------------------------------------------------ #

    def _noun_noun(self, doc: Doc) -> List[_Candidate]:
        return [
            _cand("noun_noun", (doc[j], doc[j + 1]))
            for j in range(len(doc) - 1)
            if doc[j].pos == NOUN and doc[j + 1].pos == NOUN
        ]

    def _adj_noun(self, doc: Doc) -> List[_Candidate]:
        return [
            _cand("adj_noun", (doc[i], doc[i + 1]))
            for i in range(len(doc) - 1)
            if _is_modifier(doc[i]) and doc[i + 1].pos == NOUN
        ]

    def _coord_adj_noun(self, doc: Doc) -> List[_Candidate]:
        """
        Coordinated ADJ-NOUN pairs:
          1) ADJ CCONJ|CONJ ADJ NOUN
          2) ADJ , ADJ , CCONJ|CONJ ADJ NOUN  (commas optional)
        Each pair is non-contiguous in the text; its span covers the whole
        coordination. Unique by surface, first occurrence wins.
        """
        conj_pos = (CCONJ, CONJ)
        out: List[_Candidate] = []
        seen: Set[str] = set()

        def add(adj: Token, noun: Token) -> None:
            c = _cand("coord_adj_noun", (adj, noun))
            if c.surface not in seen:
                seen.add(c.surface)
                out.append(c)

        n, i = len(doc), 0
        while i < n:
            if (
                i + 3 < n
                and doc[i].pos == ADJ
                and doc[i + 1].pos in conj_pos
                and doc[i + 2].pos == ADJ
                and doc[i + 3].pos == NOUN
            ):
                add(doc[i], doc[i + 3])
                add(doc[i + 2], doc[i + 3])
                i += 4
                continue

            if doc[i].pos == ADJ:
                j = self._skip_punct(doc, i + 1, n)
                if j < n and doc[j].pos == ADJ:
                    k = self._skip_punct(doc, j + 1, n)
                    if k < n and doc[k].pos in conj_pos:
                        m = k + 1
                        if m + 1 < n and doc[m].pos == ADJ and doc[m + 1].pos == NOUN:
                            noun = doc[m + 1]
                            add(doc[i], noun)
                            add(doc[j], noun)
                            add(doc[m], noun)
                            i = m + 2
                            continue
            i += 1
        return out

    def _single_nouns(self, doc: Doc, include_propn: bool = True) -> List[_Candidate]:
        return [
            _cand("single_nouns", (tok,))
            for tok in doc
            if (tok.pos == NOUN or (include_propn and tok.pos == PROPN)) and len(tok.text) > 1
        ]

    def _rake(self, doc: Doc) -> List[_Candidate]:
        """
        RAKE-style chunks split on stopwords and VERB/ADP/AUX/SCONJ/PUNCT.
        Single-token chunks are kept only if NOUN/PROPN and longer than 1 char.
        Possessive "'s" is attached to the preceding token.
        """
        boundary = {VERB, ADP, AUX, SCONJ, PUNCT}
        out: List[_Candidate] = []
        cur_tokens: List[Token] = []
        cur_possess: List[str] = []

        def flush() -> None:
            if cur_tokens and (
                len(cur_tokens) > 1
                or (cur_tokens[0].pos in (NOUN, PROPN) and len(cur_tokens[0].text) > 1)
            ):
                out.append(_cand("rake", cur_tokens, cur_possess))
            cur_tokens.clear()
            cur_possess.clear()

        for tok in doc:
            if _is_possessive(tok) and cur_tokens:
                cur_possess[-1] = tok.text
                continue
            if tok.is_stop or tok.pos in boundary:
                flush()
            else:
                cur_tokens.append(tok)
                cur_possess.append("")
        flush()
        return out

    def _prep_nouns(self, doc: Doc) -> List[_Candidate]:
        """
        NOUN (of (ADJ)* NOUN)+ chains. Single-bridge chains are also emitted
        inverted: "charge of ions" -> "ions charge" (form='inverted').
        """
        out: List[_Candidate] = []
        n, i = len(doc), 0
        while i < n:
            if doc[i].pos != NOUN:
                i += 1
                continue
            phrase: List[Token] = [doc[i]]
            j, bridges = i + 1, 0
            while j < n:
                if doc[j].pos != ADP or doc[j].text.lower() != "of":
                    break
                k = j + 1
                while k < n and doc[k].pos == ADJ:
                    k += 1
                if k >= n or doc[k].pos != NOUN:
                    break
                phrase.extend(doc[j : k + 1])
                bridges += 1
                j = k + 1

            if len(phrase) > 1:
                out.append(_cand("prep_nouns", phrase))
                if bridges == 1:
                    out.append(_cand("prep_nouns", phrase[2:] + [phrase[0]], form="inverted"))
                # Leading modifiers: "second law of thermodynamics"
                lead = i
                while lead > 0 and _is_modifier(doc[lead - 1]):
                    lead -= 1
                if lead < i:
                    out.append(_cand("prep_nouns", list(doc[lead:i]) + phrase))
            i += 1
        return out

    def _entities(self, doc: Doc) -> List[_Candidate]:
        """spaCy NER spans of concept-bearing types, minus leading determiners."""
        out = []
        for ent in doc.ents:
            if ent.label_ not in ENTITY_LABELS:
                continue
            toks = [t for t in ent if not (t.i == ent.start and t.pos_ == "DET")]
            while toks and (toks[-1].is_punct or _is_possessive(toks[-1])):
                toks.pop()
            if toks and not all(t.is_stop for t in toks) and sum(len(t.text) for t in toks) > 1:
                out.append(_cand("entities", toks))
        return out

    def _propn_seq(self, doc: Doc) -> List[_Candidate]:
        """
        Maximal runs of proper nouns, allowing of/&/for/in between them and an
        attached possessive: 'University of Florida', "Ben & Jerry's".
        Kept when the run has at least two proper nouns.
        """
        out, n, i = [], len(doc), 0
        while i < n:
            if doc[i].pos != PROPN:
                i += 1
                continue
            toks, poss, j = [doc[i]], [""], i + 1
            while j < n:
                if _is_possessive(doc[j]):
                    poss[-1] = doc[j].text
                    j += 1
                    break
                if doc[j].pos == PROPN:
                    toks.append(doc[j]); poss.append(""); j += 1
                elif (doc[j].text.lower() in PROPN_CONNECTORS and j + 1 < n
                      and doc[j + 1].pos == PROPN):
                    toks.extend([doc[j], doc[j + 1]]); poss.extend(["", ""]); j += 2
                else:
                    break
            if sum(t.pos == PROPN for t in toks) >= 2:
                out.append(_cand("propn_seq", toks, poss))
            i = j
        return out

    def _pred_adj(self, doc: Doc) -> List[_Candidate]:
        """Predicative adjectives as single-word terms: 'AgCl is insoluble'."""
        return [
            _cand("pred_adj", (t,))
            for t in doc
            if t.pos == ADJ and t.dep_ in ("acomp", "oprd") and not t.is_stop
            and len(t.text) > 3 and t.is_alpha
        ]

    # ------------------------------------------------------------------ #
    #  Tokenization repair                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _prepare(doc: Doc) -> Doc:
        """
        Merge intra-word hyphenated compounds into one token so extractors see
        'acid-base', 'half-life', 'Coca-Cola', 'purpose-driven' as units.
        The merged token takes NOUN/PROPN from its last part, otherwise ADJ.
        Idempotent; mutates and returns the Doc.
        """
        if doc.user_data.get("fkg_prepared"):
            return doc
        spans, n, i = [], len(doc), 0

        def joinable(k: int) -> bool:
            return (
                k + 2 < n
                and doc[k + 1].text in HYPHENS
                and not doc[k].whitespace_ and not doc[k + 1].whitespace_
                and not doc[k].is_punct and not doc[k + 2].is_punct
                and not doc[k + 2].is_space
            )

        while i < n:
            k = i
            while joinable(k):
                k += 2
            if k > i:
                spans.append((i, k + 1))
                i = k + 1
            else:
                i += 1

        if spans:
            with doc.retokenize() as retok:
                for start, end in spans:
                    span, last = doc[start:end], doc[end - 1]
                    pos = last.pos_ if last.pos_ in ("NOUN", "PROPN") else "ADJ"
                    tag = {"NOUN": "NN", "PROPN": "NNP"}.get(pos, "JJ")
                    lemma = "".join(t.text for t in span[:-1]).lower() + last.lemma_.lower()
                    retok.merge(span, attrs={"POS": pos, "TAG": tag, "LEMMA": lemma})
        doc.user_data["fkg_prepared"] = True
        return doc

    def _all_candidates(self, doc: Doc) -> Dict[str, List[_Candidate]]:
        doc = self._prepare(doc)
        return {
            "noun_noun": self._noun_noun(doc),
            "adj_noun": self._adj_noun(doc),
            "coord_adj_noun": self._coord_adj_noun(doc),
            "single_nouns": self._single_nouns(doc),
            "rake": self._rake(doc),
            "prep_nouns": self._prep_nouns(doc),
            "entities": self._entities(doc),
            "propn_seq": self._propn_seq(doc),
            "pred_adj": self._pred_adj(doc),
        }

    # ------------------------------------------------------------------ #
    #  Doc-level string extractors (unchanged public signatures)           #
    # ------------------------------------------------------------------ #

    def noun_noun_pairs_from_doc(self, doc) -> List[str]:
        self._prepare(doc)
        return [c.surface for c in self._noun_noun(doc)]

    def adjective_noun_pairs_from_doc(self, doc) -> List[str]:
        self._prepare(doc)
        return [c.surface for c in self._adj_noun(doc)]

    def coord_adj_noun_pairs_from_doc(self, doc) -> List[str]:
        self._prepare(doc)
        return [c.surface for c in self._coord_adj_noun(doc)]

    def single_nouns_from_doc(self, doc, include_propn: bool = True, lowercase: bool = False) -> List[str]:
        self._prepare(doc)
        out = [c.surface for c in self._single_nouns(doc, include_propn=include_propn)]
        return [s.lower() for s in out] if lowercase else out

    def rake_candidates_from_doc(self, doc) -> List[str]:
        self._prepare(doc)
        return [c.surface for c in self._rake(doc)]

    def prepositional_noun_phrases_from_doc(self, doc) -> List[str]:
        self._prepare(doc)
        return [c.surface for c in self._prep_nouns(doc)]

    # ------------------------------------------------------------------ #
    #  Single-pass: legacy dict shape                                      #
    # ------------------------------------------------------------------ #

    def _candidates_dict(self, doc: Doc) -> ConceptCandidates:
        cands = self._all_candidates(doc)
        by_extractor = {name: [c.surface for c in cands[name]] for name in EXTRACTORS}

        # First candidate seen for each surface supplies its lemma key.
        first: Dict[str, _Candidate] = {}
        for name in EXTRACTORS:
            for c in cands[name]:
                first.setdefault(c.surface, c)

        all_surfaces = list(first)  # insertion-ordered union across extractors

        # Drop single nouns that already appear inside a multi-word candidate.
        single_lower = {s.lower() for s in by_extractor["single_nouns"]}
        in_multi = {
            tok.lower() for s in all_surfaces if len(s.split()) > 1 for tok in s.split()
        }
        kept = [
            s for s in all_surfaces
            if not (len(s.split()) == 1 and s.lower() in single_lower and s.lower() in in_multi)
        ]

        return {
            "text": doc.text,
            **by_extractor,
            "concepts_raw": kept,
            "concepts_lemmas": list(dict.fromkeys(first[s].lemma for s in kept)),
        }

    def extract(self, texts: List[str]) -> List[ConceptCandidates]:
        """
        Parse each text once and return every extractor's output together.
        Index-aligned with `texts`; invalid or empty texts get empty results.
        """
        results: List[ConceptCandidates] = [
            _empty_candidates(t if isinstance(t, str) else "") for t in texts
        ]
        valid = [(i, t) for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        for doc, idx in self.nlp.pipe(((t, i) for i, t in valid), as_tuples=True):
            if len(doc):
                results[idx] = self._candidates_dict(doc)
        return results

    # ------------------------------------------------------------------ #
    #  Single-pass: Mentions for the knowledge graph                       #
    # ------------------------------------------------------------------ #

    def mentions_from_doc(self, doc: Doc, segment: Segment) -> List[Mention]:
        """
        One Mention per distinct (span, surface). Extractors that produced the
        same span and surface are merged into `extractors`, so agreement is
        visible downstream. Nothing is filtered here: subsumption and
        agreement thresholds are aggregation-layer decisions.
        """
        if doc.text != segment.text:
            raise ValueError("Doc text must equal segment.text so offsets line up.")

        groups: Dict[Tuple[int, int, str], Tuple[_Candidate, Set[str]]] = {}
        cands = self._all_candidates(doc)
        for name in EXTRACTORS:
            for c in cands[name]:
                key = (c.start_char, c.end_char, c.surface)
                if key not in groups:
                    groups[key] = (c, set())
                groups[key][1].add(name)

        prov = Provenance(
            method=Method.DETERMINISTIC, agent=self._agent, pipeline_version=EXTRACTOR_VERSION
        )
        mentions = [
            Mention(
                id=stable_id(segment.id, s, e, surface),
                domain_id=segment.domain_id,
                segment_id=segment.id,
                surface=surface,
                lemma=c.lemma,
                start_char=s,
                end_char=e,
                form=c.form,  # type: ignore[arg-type]
                extractors=sorted(names, key=EXTRACTORS.index),
                provenance=prov,
            )
            for (s, e, surface), (c, names) in groups.items()
        ]
        mentions.sort(key=lambda m: (m.start_char, m.end_char, m.surface))
        return mentions

    def extract_mentions(self, segments: Iterable[Segment]) -> List[List[Mention]]:
        """Index-aligned list of Mentions per segment; one spaCy pass in total."""
        segments = list(segments)
        results: List[List[Mention]] = [[] for _ in segments]
        valid = [(i, s) for i, s in enumerate(segments) if s.text and s.text.strip()]
        for doc, idx in self.nlp.pipe(((s.text, i) for i, s in valid), as_tuples=True):
            if len(doc):
                results[idx] = self.mentions_from_doc(doc, segments[idx])
        return results

    # ------------------------------------------------------------------ #
    #  Batch wrappers (one extractor at a time)                            #
    # ------------------------------------------------------------------ #

    def get_noun_noun_pairs(self, texts: List[str]) -> List[List[str]]:
        return self._batch(texts, self.noun_noun_pairs_from_doc, empty_factory=list)

    def get_adjective_noun_pairs(self, texts: List[str]) -> List[List[str]]:
        return self._batch(texts, self.adjective_noun_pairs_from_doc, empty_factory=list)

    def get_coord_adj_noun_pairs(self, texts: List[str]) -> List[List[str]]:
        return self._batch(texts, self.coord_adj_noun_pairs_from_doc, empty_factory=list)

    def get_single_nouns(
        self, texts: List[str], include_propn: bool = True, lowercase: bool = False
    ) -> List[List[str]]:
        return self._batch(
            texts, self.single_nouns_from_doc, empty_factory=list,
            include_propn=include_propn, lowercase=lowercase,
        )

    def get_rake_candidates(self, texts: List[str]) -> List[List[str]]:
        return self._batch(texts, self.rake_candidates_from_doc, empty_factory=list)

    def get_prepositional_noun_phrases(self, texts: List[str]) -> List[List[str]]:
        return self._batch(texts, self.prepositional_noun_phrases_from_doc, empty_factory=list)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _skip_punct(doc, start: int, n: int) -> int:
        """Advance past consecutive comma tokens."""
        j = start
        while j < n and doc[j].pos == PUNCT and doc[j].text == ",":
            j += 1
        return j
