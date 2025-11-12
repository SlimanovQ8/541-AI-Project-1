#!/usr/bin/env python3
# smart_crawler.py
# Heuristic Web Crawler with A* and Greedy Best-First
# pip install requests beautifulsoup4

from __future__ import annotations
import argparse
import heapq
import time
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple, Dict

from urllib.parse import urlparse, urljoin, urldefrag
from urllib import robotparser

import requests
from bs4 import BeautifulSoup, Tag


# =========================
# Configuration & Node
# =========================

@dataclass(frozen=True)
class Config:
    start_url: str
    keywords: List[str]
    user_agent: str = "CS541-SearchBot/1.0 (+student; academic use)"
    max_pages: int = 200
    max_depth: int = 6
    polite_delay: float = 0.6
    goal_threshold: int = 8  # page score threshold to accept as goal
    verbose: bool = True


@dataclass(order=True)
class Node:
    """
    Search node for priority queues.
    Ordering by 'f' allows heapq to pop the best candidate.
    """
    f: float
    h: float
    g: int
    url: str
    parent: Optional["Node"] = None


# =========================
# Utility helpers
# =========================

def _clean_text(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()

def _normalize_url(base: str, href: Optional[str]) -> Optional[str]:
    """
    Build an absolute, fragment-free URL. Treat empty/fragment-only links as 'base'.
    """
    if href is None:
        return None
    if href == "" or href == "#":
        return urldefrag(base)[0] if base else None
    joined = urljoin(base, href)
    clean, _ = urldefrag(joined)
    return clean

def _same_domain(url: str, root_netloc: str) -> bool:
    return urlparse(url).netloc == root_netloc

def _count_occurrences(text: str, keywords: List[str]) -> int:
    t = _clean_text(text)
    return sum(t.count(k) for k in keywords)

def _astar_h_from_score(score: int) -> float:
    """
    Convert 'relevance score' (higher is better) to a cost (lower is better).
    """
    return 1.0 / (1.0 + max(0, score))


# =========================
# Crawler
# =========================

class Crawler:
    """
    Heuristic crawler that supports A* and Greedy Best-First using the same heuristic.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.start_url = urldefrag(cfg.start_url)[0]
        if not self.start_url:
            raise RuntimeError("Start URL is empty/invalid.")

        self.root_netloc = urlparse(self.start_url).netloc
        self.rp = self._init_robots(self.start_url, cfg.user_agent)

        # Simple cache: url -> (soup, page_score)
        self._cache: Dict[str, Tuple[BeautifulSoup, int]] = {}

    # ---------- robots.txt ----------

    def _init_robots(self, start_url: str, user_agent: str) -> robotparser.RobotFileParser:
        parsed = urlparse(start_url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = robotparser.RobotFileParser()
        try:
            rp.set_url(robots_url)
            rp.read()
        except Exception:
            pass
        if not self._robots_allowed(start_url, rp, user_agent):
            raise RuntimeError(f"robots.txt disallows fetching start URL: {start_url}")
        return rp

    def _robots_allowed(self, url: str, rp: robotparser.RobotFileParser, user_agent: str) -> bool:
        try:
            return rp.can_fetch(user_agent, url)
        except Exception:
            return False

    # ---------- network & parsing ----------

    def _fetch(self, url: str, timeout: int = 10) -> str:
        headers = {"User-Agent": self.cfg.user_agent, "Accept-Language": "en"}
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.text

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> Iterable[Tuple[Tag, str]]:
        for a in soup.find_all("a", href=True):
            abs_url = _normalize_url(base_url, a["href"])
            if abs_url:
                yield a, abs_url

    # ---------- heuristic ----------

    def _page_score(self, soup: BeautifulSoup, page_url: str) -> int:
        """
        Relevance score (higher is better).
        Weights: title>h1>h2>paragraphs>anchor texts + URL path bonus.
        """
        kws = self.cfg.keywords
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        h1s = " ".join(h.get_text(" ", strip=True) for h in soup.find_all("h1"))
        h2s = " ".join(h.get_text(" ", strip=True) for h in soup.find_all("h2"))
        paragraphs = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
        link_texts = " ".join(a.get_text(" ", strip=True) for a in soup.find_all("a"))

        score = 0
        score += 6 * _count_occurrences(title, kws)
        score += 4 * _count_occurrences(h1s, kws)
        score += 3 * _count_occurrences(h2s, kws)
        score += 2 * _count_occurrences(paragraphs, kws)
        score += 1 * _count_occurrences(link_texts, kws)

        # URL path bonus
        path_part = urlparse(page_url).path.lower()
        for k in kws:
            if k in path_part:
                score += 4
        return score

    def _link_hint(self, a_tag: Tag) -> int:
        """
        Cheap 'preview' score for not-yet-fetched links (text + href tokens).
        """
        kws = self.cfg.keywords
        txt = a_tag.get_text(" ", strip=True)
        hint = 0
        hint += 5 * _count_occurrences(txt, kws)
        href = (a_tag.get("href") or "").lower()
        for k in kws:
            if k in href:
                hint += 3
        return hint

    def _goal_test(self, soup: BeautifulSoup, url: str) -> Tuple[bool, int]:
        score = self._page_score(soup, url)
        return score >= self.cfg.goal_threshold, score

    # ---------- cache fetch ----------

    def _get_soup_and_score(self, url: str) -> Tuple[BeautifulSoup, int]:
        if url in self._cache:
            return self._cache[url]
        html = self._fetch(url)
        soup = BeautifulSoup(html, "html.parser")
        score = self._page_score(soup, url)
        self._cache[url] = (soup, score)
        return soup, score

    # ---------- search: shared steps ----------

    def _expand_children(self, parent: Node, soup: BeautifulSoup, visited: Set[str]) -> List[Node]:
        """
        Generate child nodes with provisional 'h' based on link hints (no fetch yet).
        """
        children: List[Node] = []
        for a, href in self._extract_links(soup, parent.url):
            if not href:
                continue
            if not _same_domain(href, self.root_netloc):
                continue
            if href in visited:
                continue
            if not self._robots_allowed(href, self.rp, self.cfg.user_agent):
                continue

            hint = self._link_hint(a)  # integer score (higher=better)
            h = _astar_h_from_score(hint)  # map to cost
            g = parent.g + 1
            f = g + h
            children.append(Node(f=f, h=h, g=g, url=href, parent=parent))

        # Push promising links first (descending hint => ascending h => already in f)
        children.sort(key=lambda n: n.f)
        return children

    def _reconstruct(self, node: Node) -> List[str]:
        path: List[str] = []
        while node:
            path.append(node.url)
            node = node.parent  # type: ignore[assignment]
        return list(reversed(path))

    # ---------- A* ----------

    def run_astar(self) -> Dict[str, object]:
        """
        A* search with f = g + h, g = depth, h from heuristic.
        """
        cfg = self.cfg
        visited: Set[str] = set()
        expanded = 0

        # Seed
        soup0, score0 = self._get_soup_and_score(self.start_url)
        goal0, final0 = self._goal_test(soup0, self.start_url)
        if cfg.verbose:
            print(f"[INIT A*] score={score0} goal={goal0}  {self.start_url}")
        if goal0:
            return {"found": True, "path": [self.start_url], "expanded": 1, "final_score": final0}

        h0 = _astar_h_from_score(score0)
        start = Node(f=0 + h0, h=h0, g=0, url=self.start_url, parent=None)
        pq: List[Tuple[float, int, Node]] = []
        counter = 0
        heapq.heappush(pq, (start.f, counter, start))
        counter += 1

        while pq and expanded < cfg.max_pages:
            _, _, cur = heapq.heappop(pq)
            if cur.url in visited:
                continue
            visited.add(cur.url)
            expanded += 1

            if cfg.verbose:
                print(f"[POP A*] depth={cur.g} f={cur.f:.4f} h={cur.h:.4f}  {cur.url}")

            # Fetch from cache (ensures real score at goal test)
            soup, _ = self._get_soup_and_score(cur.url)
            is_goal, final = self._goal_test(soup, cur.url)
            if is_goal:
                if cfg.verbose:
                    print(f"[GOAL A*] score={final}  {cur.url}")
                return {"found": True, "path": self._reconstruct(cur), "expanded": expanded, "final_score": final}

            if cur.g >= cfg.max_depth:
                if cfg.verbose:
                    print("  [CUT] max depth")
                continue

            for child in self._expand_children(cur, soup, visited):
                heapq.heappush(pq, (child.f, counter, child))
                counter += 1

            if cfg.polite_delay > 0:
                time.sleep(cfg.polite_delay)

        return {"found": False, "path": [], "expanded": expanded, "final_score": None, "error": "Goal not found within limits"}

    # ---------- Greedy Best-First ----------

    def run_greedy(self) -> Dict[str, object]:
        """
        Greedy Best-First: priority on smallest h only (ignores g).
        """
        cfg = self.cfg
        visited: Set[str] = set()
        expanded = 0

        # Seed
        soup0, score0 = self._get_soup_and_score(self.start_url)
        goal0, final0 = self._goal_test(soup0, self.start_url)
        if cfg.verbose:
            print(f"[INIT GREEDY] score={score0} goal={goal0}  {self.start_url}")
        if goal0:
            return {"found": True, "path": [self.start_url], "expanded": 1, "final_score": final0}

        h0 = _astar_h_from_score(score0)
        start = Node(f=h0, h=h0, g=0, url=self.start_url, parent=None)
        pq: List[Tuple[float, int, Node]] = []
        counter = 0
        heapq.heappush(pq, (start.h, counter, start))
        counter += 1

        while pq and expanded < cfg.max_pages:
            _, _, cur = heapq.heappop(pq)
            if cur.url in visited:
                continue
            visited.add(cur.url)
            expanded += 1

            if cfg.verbose:
                print(f"[POP GREEDY] depth={cur.g} h={cur.h:.4f}  {cur.url}")

            soup, _ = self._get_soup_and_score(cur.url)
            is_goal, final = self._goal_test(soup, cur.url)
            if is_goal:
                if cfg.verbose:
                    print(f"[GOAL GREEDY] score={final}  {cur.url}")
                return {"found": True, "path": self._reconstruct(cur), "expanded": expanded, "final_score": final}

            if cur.g >= cfg.max_depth:
                if cfg.verbose:
                    print("  [CUT] max depth")
                continue

            # children prioritized ONLY by h (ignore g)
            for child in self._expand_children(cur, soup, visited):
                heapq.heappush(pq, (child.h, counter, child))
                counter += 1

            if cfg.polite_delay > 0:
                time.sleep(cfg.polite_delay)

        return {"found": False, "path": [], "expanded": expanded, "final_score": None, "error": "Goal not found within limits"}


# =========================
# CLI
# =========================

def parse_cli() -> Config:
    p = argparse.ArgumentParser(description="Heuristic Web Crawler (A* and Greedy)")
    p.add_argument("--algo", choices=["astar", "greedy"], default="greedy", help="Search algorithm")
    p.add_argument("--start", default="https://www.gust.edu.kw/", help="Start URL (single-domain)")
    p.add_argument("--keywords", default="bad",
                   help="Comma-separated goal keywords")
    p.add_argument("--goal-threshold", type=int, default=1, help="Page score threshold to accept as goal")
    p.add_argument("--max-pages", type=int, default=150, help="Max pages to expand")
    p.add_argument("--max-depth", type=int, default=10, help="Max depth (clicks from start)")
    p.add_argument("--delay", type=float, default=0.6, help="Polite delay (seconds)")
    p.add_argument("--ua", default="CS541-SearchBot/1.0 (+student; academic use)", help="User-Agent")
    p.add_argument("--quiet", action="store_true", help="Less verbose logging")
    args = p.parse_args()

    kws = [k.strip().lower() for k in args.keywords.split(",") if k.strip()]
    if not kws:
        raise SystemExit("Please provide at least one keyword.")

    return Config(
        start_url=args.start,
        keywords=kws,
        user_agent=args.ua,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        polite_delay=args.delay,
        goal_threshold=args.goal_threshold,
        verbose=not args.quiet,
    )

def main():
    cfg = parse_cli()
    crawler = Crawler(cfg)

    if "--algo greedy" in " ".join(__import__("sys").argv):
        result = crawler.run_greedy()
    else:
        result = crawler.run_astar()

    print("\n=== RESULT ===")
    print(f"found: {result.get('found')}")
    print(f"expanded_pages: {result.get('expanded')}")
    path = result.get("path") or []
    if path:
        print("path:")
        for u in path:
            print("  -", u)
    if result.get("final_score") is not None:
        print(f"final_page_score: {result['final_score']}")
    if result.get("error"):
        print(f"error: {result['error']}")

if __name__ == "__main__":
    main()
