import re
from difflib import get_close_matches
from typing import List, Tuple, Optional
import os


def load_qa_pairs(path: str = 'dataset.txt') -> List[Tuple[str, str]]:
    """Charge des paires Q/A depuis un fichier avec le format:
    Q: question\nA: answer\n\nQ: ...\nA: ...
    """
    text = open(path, encoding='utf-8').read().strip()
    blocks = [b.strip() for b in text.split('\n\n') if b.strip()]
    pairs: List[Tuple[str, str]] = []
    for b in blocks:
        q_match = re.search(r'^Q:\s*(.*)$', b, flags=re.M)
        a_match = re.search(r'^A:\s*(.*)$', b, flags=re.M)
        if q_match and a_match:
            q = q_match.group(1).strip()
            a = a_match.group(1).strip()
            pairs.append((q, a))
    return pairs


class SimpleRetriever:
    def __init__(self, path: str = 'dataset.txt', cutoff: float = 0.6):
        # resolve relative path to this file's directory if necessary
        if not os.path.isabs(path):
            base_dir = os.path.dirname(__file__)
            candidate = os.path.join(base_dir, path)
            if os.path.exists(candidate):
                path = candidate

        self.pairs = load_qa_pairs(path)
        self.questions = [q for q, _ in self.pairs]
        self.qa_map = {q: a for q, a in self.pairs}
        self.cutoff = cutoff
        # precompute normalized forms for faster/more tolerant matching
        self.norm_map = {self._normalize(q): q for q in self.questions}

    def _normalize(self, s: str) -> str:
        s = s.lower().strip()
        # remove simple punctuation (quotes, punctuation marks)
        s = re.sub(r'["\'“”«»?!.,:;()\-]', '', s)
        s = re.sub(r"\s+", " ", s)
        return s

    def get_exact(self, user_q: str) -> Optional[str]:
        # exact or case-insensitive exact
        if user_q in self.qa_map:
            return self.qa_map[user_q]
        low = user_q.lower().strip()
        lower_map = {q.lower(): a for q, a in self.pairs}
        if low in lower_map:
            return lower_map[low]
        # normalized exact
        norm = self._normalize(user_q)
        if norm in self.norm_map:
            orig_q = self.norm_map[norm]
            return self.qa_map[orig_q]
        return None

    def get_fuzzy(self, user_q: str) -> Optional[Tuple[str, float]]:
        # use difflib to find the closest question
        matches = get_close_matches(user_q, self.questions, n=1, cutoff=self.cutoff)
        if matches:
            best = matches[0]
            # estimated score: compute ratio via simple heuristic using sequence matcher
            from difflib import SequenceMatcher

            score = SequenceMatcher(None, user_q, best).ratio()
            return best, score
        return None

    def retrieve(self, user_q: str) -> Optional[str]:
        # try exact
        ans = self.get_exact(user_q)
        if ans:
            return ans

        # try substring match (common in small datasets)
        uq = user_q.lower()
        for q in self.questions:
            if uq in q.lower() or q.lower() in uq:
                return self.qa_map[q]

        # fuzzy
        f = self.get_fuzzy(user_q)
        if f:
            q_matched, score = f
            if score >= self.cutoff:
                return self.qa_map[q_matched]
        return None


if __name__ == '__main__':
    r = SimpleRetriever('dataset.txt')
    print('Loaded', len(r.pairs), 'QA pairs')
    print('Questions:', r.questions)