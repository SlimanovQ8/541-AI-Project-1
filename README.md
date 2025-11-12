# 541-AI-Project-1
# Intelligent Web Crawler Using Heuristic Search

This project implements a heuristic-based web crawler that supports **A\*** and **Greedy Best-First Search** algorithms.  
It intelligently explores a single-domain website by prioritizing pages most relevant to specified keywords.

---

## Setup

### Install Requirements
Ensure Python 3.9+ is installed, then run:
```bash
pip install requests beautifulsoup4
```

Or install from the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

##  How to Run

### 🟩 Run with Greedy Best-First Search (default)
```bash
python smart_crawler.py --algo greedy --start https://www.gust.edu.kw/ --keywords "bad"
```

###  Run with A* Search
```bash
python smart_crawler.py --algo astar --start https://www.gust.edu.kw/ --keywords "bad"
```

### Example with Custom Parameters
You can adjust the crawler’s behavior using command-line options:
```bash
python smart_crawler.py \
  --algo astar \
  --start https://www.gust.edu.kw/ \
  --keywords "research,academic" \
  --goal-threshold 3 \
  --max-pages 100 \
  --max-depth 8 \
  --delay 0.5 \
  --ua "CS541-SearchBot/1.0 (+student; academic use)"
```

---

##  Command-Line Parameters

| Argument | Description | Default |
|-----------|-------------|----------|
| `--algo` | Search algorithm: `astar` or `greedy` | `greedy` |
| `--start` | Starting URL (single-domain root) | `https://www.gust.edu.kw/` |
| `--keywords` | Comma-separated goal keywords | `bad` |
| `--goal-threshold` | Minimum page score to accept as goal | `1` |
| `--max-pages` | Maximum number of pages to expand | `150` |
| `--max-depth` | Maximum crawl depth (link levels) | `10` |
| `--delay` | Polite delay between HTTP requests (seconds) | `0.6` |
| `--ua` | Custom User-Agent string | `CS541-SearchBot/1.0 (+student; academic use)` |
| `--quiet` | Suppress verbose log output | *(off)* |

