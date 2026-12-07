# Tool Attention in practice: videos and findings

A four-episode video series that walks through this repo's README, one step an episode, on the code at
[`cd0905b`](https://github.com/asadani/tool-attention/commit/cd0905b865e373a50e198abf0c2ef82f274a4469). Every command
and number in the videos was run on an Apple-silicon Mac, on the CPU, with the repo's own catalog (seed 42). The
live model calls use Claude Haiku. Each episode is also available in Hinglish (Hindi and English).

While filming, a few places came up where the README, the paper or the code disagree with what the code does when
run. They're listed under [Findings](#findings), each with where it shows in the videos. They're offered as
notes, not complaints: the approach held up throughout.

## Videos

Playlists: [English](https://www.youtube.com/playlist?list=PLNZgpsyIVbC4) ·
[English Shorts](https://www.youtube.com/playlist?list=PLAspYWNndLAQ) ·
[Hinglish](https://www.youtube.com/playlist?list=PLaDqOsS2aago) ·
[Hinglish Shorts](https://www.youtube.com/playlist?list=PLQb9oKvCGDv0)

| # | Episode | README section | English | Hinglish |
|---|---------|----------------|---------|----------|
| 1 | The MCP tools tax: install, build the catalog, run the benchmark, and compare with what Claude bills | Installation, Quick start | [video](https://youtu.be/jfZMdQkCbQM) | [video](https://youtu.be/iBy2-qACSko) |
| 2 | Only the tools this turn needs: `before_model` on real requests, small talk loads nothing, lazy loading over a session, Claude picks the right tool | Minimal library usage | [video](https://youtu.be/EXCChcluTrY) | [video](https://youtu.be/Bs3p3m_JKLU) |
| 3 | Keep your agent inside its permissions: a precondition on sign-in scopes, and the hallucination rejection gate with a live retry | State-aware gating, Hallucination rejection gate | [video](https://youtu.be/sPKEtp5cJVM) | [video](https://youtu.be/aiiaucv_ZPQ) |
| 4 | Tune it to your own tools: threshold sweep, MiniLM against bge-large, a remote schema fetcher, reproducibility | Extending, Reproducibility | [video](https://youtu.be/w6QUFF0mWlM) | [video](https://youtu.be/yev3lQlzmk0) |

### Shorts

| Episode | English | Hinglish |
|---------|---------|----------|
| 1 | [57,452 tokens every turn, measured](https://youtube.com/shorts/8bEbxJTzyxg) · [120 MCP tools from six servers](https://youtube.com/shorts/AP3A_DL-A3I) | [57,452 से 787 tokens](https://youtube.com/shorts/_HPWLJYB_0k) · [120 MCP tools का test catalog](https://youtube.com/shorts/xf3yPK9F2GQ) · [हर turn में सारे MCP tool schemas?](https://youtube.com/shorts/7uFd78tu8I8) |
| 2 | [Weather question, zero schemas](https://youtube.com/shorts/AAc3YNLv77M) · [Only the tools each request needs](https://youtube.com/shorts/oOpqOHYRm9g) · [27 of 120 schemas read all session](https://youtube.com/shorts/yvDyxDKvwOw) | [हर request पर सिर्फ़ 10 GitHub tools](https://youtube.com/shorts/8RXAR7VWjfI) · [Paris के weather पर 0 tools](https://youtube.com/shorts/T3nzTUu2cko) · [120 में से सिर्फ़ 27 schemas](https://youtube.com/shorts/LDEXko1_C6Y) |
| 3 | [Read-only agent: close tools held back](https://youtube.com/shorts/vwr-byJIkCY) · [A tool it lacks: refused](https://youtube.com/shorts/2UBcCb7fJnQ) · [Close and comment need a write sign-in](https://youtube.com/shorts/KR9_kwgUakc) | [Read-only sign-in पर close tools gate](https://youtube.com/shorts/D2ukyCD8tas) · [github:write मिलते ही 10 tools](https://youtube.com/shorts/DMLOZMEChmY) |
| 4 | [bge-large gains 13.3 F1](https://youtube.com/shorts/akTRzhjzjn0) · [10 schemas fetched, then 0 from cache](https://youtube.com/shorts/S1bo7hOiazw) · [F1 peaks at 0.80](https://youtube.com/shorts/JrovW13Lf1Q) | [बड़ा encoder: F1 13.3 points ज़्यादा](https://youtube.com/shorts/KaSHIY3NM5k) · [Threshold sweep: best F1 0.80 पर](https://youtube.com/shorts/IDkKC7aM5R4) · [पहली बार fetch, दूसरी बार cache से](https://youtube.com/shorts/djRS9NQsEdE) |

## Findings

Nine notes, in README order after the first. A separate pull request offers fixes for the README and code ones
(2 to 8). The paper's figure (1) is for the author to decide.

### 1. The paper's 95.0% reduction could not be reproduced from the repo

**Where:** `paper.md` line 17 (abstract), line 40 (contribution 4) and line 317 (results); `latex/paper.tex` lines
71 and 389.

The paper reports that Tool Attention "directly reduces measured per-turn tool tokens by 95.0% (47.3k→2.4k)". Run
as the Quick start says, `benchmark.py` prints 57,452 tokens for full schemas and a 90.5% reduction for Tool
Attention's first turn (98.6% for Phase-1 alone, 91.9% for Phase-2 alone), the same as the README's table. Nothing
in the repo prints 47.3k, 2.4k or 95.0%. The reduction is large either way; it would help readers to know which run
gives the paper's figures, or to see the paper and the reference implementation agree.

**In the video:** [episode 1 at 1:19](https://youtu.be/jfZMdQkCbQM?t=79), the benchmark's table.

### 2. "Minimal library usage" fails with a KeyError

**Where:** `README.md` lines 104-120.

The snippet indexes two example tools, `github__list_open_prs` and `slack__search`, then loads schemas from
`catalog/schemas`. Those ids aren't in the catalog `build_catalog.py` writes (its ids look like
`github__list_pull_request_25`), so `before_model` raises `KeyError: "no schema registered for tool
'github__list_open_prs'"` from `lazy_loader.py` on the first routed tool. Indexing `catalog/tools.json` instead makes
the snippet run. The README's own request then routes to ten GitHub tools.

**In the video:** [episode 2 at 0:38](https://youtu.be/EXCChcluTrY?t=38) (the index holds the catalog's tools) and
[0:50](https://youtu.be/EXCChcluTrY?t=50) (the README's request).

### 3. The State-aware gating example gates every GitHub tool

**Where:** `README.md` lines 133-138.

`if tool_id.startswith("github__") and not state.authenticated("github:write"): return False` reads as "no GitHub
write tools without write access", but it removes every GitHub tool, reads included. An agent signed in for reading
gets no GitHub tool at all. Checking the tool's verb (create, close, comment) keeps the read tools. `state` isn't
defined in the repo, which is fine for a sketch, but worth a comment.

**In the video:** [episode 3 at 0:35](https://youtu.be/sPKEtp5cJVM?t=35) (a verb-aware predicate) and
[1:20](https://youtu.be/sPKEtp5cJVM?t=80) (the README's predicate as written: nothing loads).

### 4. The LangGraph wiring doesn't exist

**Where:** `README.md` line 163; `code/tool_attention.py` line 7.

The README shows `graph.add_middleware(before_model=..., after_model=...)` on a LangGraph `StateGraph`, and the
docstring shows `agent.set_middleware(...)`. `StateGraph` has no `add_middleware`, the two texts name different
methods, and neither library is in `requirements.txt`. LangChain 1.0 takes middleware as objects passed to the agent,
and its `before_model` receives the agent state, not a query string. The videos call `before_model` and `after_model`
around the model call, as the library section does.

### 5. Swapping the encoder also needs the store's `dim`

**Where:** `README.md`, Extending, "Swap the encoder".

bge-large gives 1024-dim vectors. The README's store is `ToolVectorStore(dim=384)`, and FAISS refuses vectors of
another width, so following the bullet as written fails until `dim` is changed.

**In the video:** [episode 4 at 1:32](https://youtu.be/w6QUFF0mWlM?t=92): the swap, with the store built at the
encoder's width.

### 6. Token counts are `cl100k_base`, not a provider's bill

**Where:** `code/benchmark.py` line 42.

The benchmark counts the tool JSON with OpenAI's `cl100k_base` tokenizer. Sent the same 120 tools as tool
definitions, Claude Haiku billed 91,554 input tokens for one Slack question, and 9,076 through Tool Attention: 90.1%
fewer. The reduction holds; the absolute numbers depend on the provider. One README line would set expectations.

**In the video:** [episode 1 at 0:00](https://youtu.be/jfZMdQkCbQM) and [2:01](https://youtu.be/jfZMdQkCbQM?t=121).

### 7. The threshold's "typical optimum" didn't hold, and there's no sweep to check it

**Where:** `README.md` lines 180-182.

The README suggests ≥100 labelled pairs and says the typical optimum is 0.22-0.32 for MiniLM-L6. The repo ships seven
unlabelled sample queries and no sweep script. On 162 requests written from the catalog's own verbs, objects and
servers, MiniLM's best F1 was 0.501 at a threshold of 0.80; at 0.28, recall is 1.000 but precision is 0.161. Those
requests are worded close to the summaries, which pushes scores up, so the optimum depends on the requests. That's
the README's own point, and a sweep script would let each user find theirs.

**In the video:** [episode 4 at 0:42](https://youtu.be/w6QUFF0mWlM?t=42) (the sweep) and
[1:02](https://youtu.be/w6QUFF0mWlM?t=62) (0.22-0.32 against the measured best).

### 8. bge-large: a larger gain and a higher cost than the README expects

**Where:** `README.md`, Extending, "Swap the encoder": "~2–4 pp retrieval improvement ... ~3× latency cost".

On the same 162 requests, bge-large's best F1 was 0.634 at 0.84, 13.3 points above MiniLM. Routing a request took 15
to 17 times as long on the Mac's CPU. Stating the catalog and hardware behind the README's figures would help.

**In the video:** [episode 4 at 1:40](https://youtu.be/w6QUFF0mWlM?t=100).

### 9. `chromadb` is installed but unused

**Where:** `code/requirements.txt` line 3.

`chromadb>=0.5.0` is installed, but no module imports it and no Chroma store ships ("Swap the backend" describes one).
Open PR #1 adds a Chroma backend; if that isn't merged, dropping the line would make the install lighter.

## How the videos were made

The videos were made with Walker, an AI-driven tool that writes, films and narrates demo videos from a repo's own
code. Nothing in this folder needs it.
