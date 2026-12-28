```
 █████╗ ██╗      ██████╗ ███████╗████████╗███████╗ ██████╗████████╗
██╔══██╗██║      ██╔══██╗██╔════╝╚══██╔══╝██╔════╝██╔════╝╚══██╔══╝
███████║██║█████╗██║  ██║█████╗     ██║   █████╗  ██║        ██║
██╔══██║██║╚════╝██║  ██║██╔══╝     ██║   ██╔══╝  ██║        ██║
██║  ██║██║      ██████╔╝███████╗   ██║   ███████╗╚██████╗   ██║
╚═╝  ╚═╝╚═╝      ╚═════╝ ╚══════╝   ╚═╝   ╚══════╝ ╚═════╝   ╚═╝
```
<div align="center">

### `SCORE YOUR OWN PROSE // BEFORE A TEACHER SCORES IT FOR YOU`

*a local, offline AI-writing detector and IB word counter for drafts you actually wrote*

![pypi](https://img.shields.io/badge/pypi-aidetect-3775A9?style=flat-square&labelColor=111111)
![language](https://img.shields.io/badge/language-python-3776AB?style=flat-square&labelColor=111111)
![runs](https://img.shields.io/badge/runs-offline-2ea043?style=flat-square&labelColor=111111)
![model](https://img.shields.io/badge/model-Vanguard_ModernBERT-8957e5?style=flat-square&labelColor=111111)
![license](https://img.shields.io/badge/license-MIT-2ea043?style=flat-square&labelColor=111111)
![telemetry](https://img.shields.io/badge/telemetry-0_(it's_your_essay)-111111?style=flat-square&labelColor=111111)

![aidetect](.github/assets/aidetect.gif)

</div>

---

## 🔍 What is this

A command-line tool that reads a `.docx` or `.txt` and scores each paragraph
0–1 on how AI-generated it reads, using the
[Vanguard](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector)
ModernBERT model (MIT, 2nd place at PAN-CLEF 2026). Everything runs
on your own machine; `aidetect download` fetches the model once, and the only
other command that touches the network is `generate`, which builds calibration
sets through NVIDIA NIM. Scoring never does. You point it at your Extended Essay, it
tells you which paragraphs sound like a language model wrote them.

The point isn't to cheat a detector. It's the opposite: I write my own drafts,
and sometimes my own honest prose still trips these classifiers because that's
what earnest formal writing looks like to them. This flags those paragraphs so
I can reword before a teacher runs Turnitin and has an awkward conversation
with me about it.

It is directional, not oracular. A high score means "reword this," not "you're
caught." It is not, and cannot be, the number Turnitin shows a teacher.

```console
nick@aidetect:~$ aidetect score EE-clean.txt
P  1   0.08  [##------------------]
P  2   0.98  [####################]  <-- AI-ish
average AI score: 0.34   |   1/6 paragraphs flagged
reminder: directional only, not a Turnitin score.
```

## 🧠 The detection engine

| | feature | what it actually does |
|---|---|---|
| 01 | **per-paragraph scoring** | what it actually catches — splits your draft and scores each paragraph, so you fix the two bad ones instead of rewriting everything |
| 02 | **docx + txt input** | reads Word files through the same walker `count` uses — no cover page, no contents, no headings, no bibliography — or plain text split on blank lines |
| 03 | **prose extractor** | `aidetect extract` dumps a draft's countable prose to a `.txt` so you can eyeball exactly what got counted |
| 04 | **offline, enforced** | `aidetect download` fetches models and `generate` calls NVIDIA NIM for calibration sets; they are the only commands that touch the network. Everything else runs with `HF_HUB_OFFLINE=1` and fails fast if a model is missing — your essay never leaves the laptop |
| 05 | **optional third opinion** | [Ejhfast/fast-ai-detector], a separate lighter tool, for when both built-in detectors agree and you still want another read. Not part of any verdict |
| 06 | **Binoculars (Gemma 4)** | a training-free perplexity-ratio detector — near chance with small Qwen pairs, but 92% on the labelled set once swapped to a Gemma 4 pair; see below |
| 07 | **IB word count** | `aidetect count` (`--json` for scripts and agents) counts what the IB counts — no cover page, contents, headings, captions, tables, footnotes, citations or bibliography — and splits the total by section and sub-section, so an over-long draft tells you *where* |
| 08 | **Turnitin-shaped segments** | `score --segments` slides overlapping 7-sentence windows through each paragraph — short connective paragraphs included, the ones paragraph mode skips — and reports *% of prose in flagged segments*, the same shape as Turnitin's headline number. Windows never cross a paragraph edge, so one AI paragraph cannot paint its human neighbours red |
| 09 | **combined verdict** | `aidetect check` runs the Vanguard segments and Binoculars over the same draft and takes the worst opinion per sentence, with Binoculars capped at amber. Disagreement surfaces instead of averaging away, but only the stronger detector can turn a sentence red |

## 🚀 Run it

```bash
uv tool install aidetect      # or: pipx install aidetect
```

```bash
aidetect                                   # list the subcommands
aidetect download                          # fetch the Vanguard model once (~1.6GB)
aidetect download ~/models                 # same, into that folder, remembered for every run
aidetect download --pair gemma --mlx       # plus the Gemma 4 pair for bino/check
aidetect count "draft.docx" --limit 4000   # IB word count, by section
aidetect count "draft.docx" --json         # same, as one JSON object
aidetect extract "draft.docx"              # -> "draft prose.txt", what got counted
aidetect extract "draft.docx" OUT.txt      # same, into a file you name
aidetect score "draft.docx"                # score a whole draft, paragraph by paragraph
aidetect score "draft.docx" --segments     # Turnitin-shaped: % of prose in flagged windows
aidetect score --text "one sentence"       # score a single string
aidetect bino  "draft.docx" --mlx --pair gemma
aidetect bino  "draft.docx" --mlx --pair gemma --tag tech --threshold 0.8   # genre tag, or your own cut-off
aidetect check "draft.docx"                # both detectors, worst opinion wins (Binoculars capped at amber)
aidetect check "draft.docx" --pair gemma --no-mlx --tag tech   # --pair, --mlx/--no-mlx and --tag
```

`bino` defaults to the `small` pair and `--mlx` is off unless you pass it; `check` defaults to the `gemma` pair and turns `--mlx` on for Apple Silicon. `--threshold` overrides the calibrated cut-off, and `--tag` picks the Binoculars thresholds calibrated with the same tag. Vanguard's red and amber cut-offs are fixed and not genre-tagged.

`count` and `extract` are instant and need no model. `score` and `bino` need a
machine that can hold a transformer: built and tested on an 18GB Apple Silicon
Mac, MPS-accelerated. Run `aidetect download` once first; every other command
sets `HF_HUB_OFFLINE=1` before importing anything, so a run never phones home,
not even the Hub's "is there a newer revision" check. A missing model exits
with code 3 and tells you to download it.

Models go where Hugging Face puts them, `~/.cache/huggingface`, unless you
hand `download` a folder: `aidetect download ~/models` fetches into it and
writes the path to `~/.config/aidetect/models-dir`, which every later run
picks up as `HF_HOME`. An `HF_HOME` already in your environment wins over the
saved one. The locally quantized MLX observer lives in `$AIDETECT_MLX_CACHE`
(default `~/.cache/ai-detect-mlx`).

On Apple Silicon the Gemma 4 MLX pair installs automatically. Elsewhere it is
skipped and the Qwen pairs still work.

### `--json`

`count` takes `--json` and prints exactly one object on stdout, nothing else:

```json
{"sections": [{"title": "Introduction", "words": 812, "level": 1},
              {"title": "Analysis", "words": 0, "level": 1},
              {"title": "Porter's Five Forces", "words": 1021, "level": 2}],
 "total": 3940, "limit": 4000, "over": -60}
```

Every key is always present. `limit` and `over` are `null` when no `--limit` was
given — that means "does not apply", not "could not be read". A draft with no
prose is an empty `sections` list and exit 0. Errors go to stderr with a non-zero
exit, so consumers branch on the exit code rather than parsing error text.

`words` is a section's *own* words, never its children's, so `sum(words)` equals
`total` and nothing double-counts. The table you see rolls sub-sections up into
their parent for display; do the same yourself with `level` if you want subtotals.

### What counts

Excluded by *position*, not by wording: everything before the first heading (the
cover page), the Table of Contents section, headings themselves, `Figure 3: ...`
captions, tables, footnotes, and everything from the Bibliography heading on.
In-text citations are stripped from the paragraphs that survive.

Block quotes and body bullet lists **do** count — they are assessed prose. A
caption needs its colon to be dropped, so `Figure 4 shows revenue rising` is
counted while `Figure 4: Revenue, 2021–2025` is not. A draft with no headings at
all is counted whole, with a note, rather than reporting a confident zero.

## 🔩 Under the hood

```mermaid
flowchart LR
    A[".docx"] --> B["walk()<br/>structure: drop cover, contents,<br/>headings, captions, bibliography"]
    B --> C["aidetect count<br/>strip citations,<br/>total by section"]
    B --> P["is_prose()<br/>style floor: >= 25 words,<br/>no lists, tables or scaffolding"]
    B --> S["sentence windows<br/>7 sentences, stride 3,<br/>inside each paragraph<br/>no length floor"]
    P --> D1["Vanguard ModernBERT<br/>per paragraph"]
    P --> BN["Binoculars<br/>Gemma 4 pair<br/>per paragraph"]
    S --> D2["Vanguard ModernBERT<br/>per window"]
    D1 --> O1["aidetect score<br/>0-1 + flags"]
    D2 --> O2["score --segments<br/>% of prose flagged"]
    BN --> O3["aidetect bino<br/>vs calibrated threshold"]
    O2 --> K["aidetect check<br/>worst opinion per sentence,<br/>Binoculars capped at amber"]
    O3 --> K
```

One walker decides what is *in* the document; everything downstream is a
different question asked of the same paragraphs. A 6-word sentence is a word the
examiner counts and noise to a paragraph scorer, which is why `count` and
`is_prose` are separate filters rather than one.

The two scoring paths differ on purpose. List items never reach either detector. Bullets, `1.`/`1)` numbering, labelled
criteria like `SC12` or `FR3`, and tab-separated table rows are filtered by
`is_list_item()` in `text.py`, which `is_prose()` calls. This matters most in
segment mode, which drops the word floor on purpose: without the filter a CS
IA's success-criteria table and its numbered design breakdown reached the
detector as prose and drove 16% of that draft into the flagged bucket, which
measures formatting rather than writing. Single-letter items (`a)`) and roman
numerals are deliberately *not* filtered, because they cannot be told apart
from an initial opening a sentence, and dropping a paragraph that begins
"T. S. Eliot wrote..." is the worse error. `count` is unaffected: the examiner
counts those words, so the IB word count still does too.

**Paragraph mode** applies the 25-word
floor, because a fragment scores as noise on its own. **Segment mode** drops it
and slides overlapping windows through each paragraph instead, so short
connective sentences are scored too, and formulaic linking prose is exactly
what detectors flag. A paragraph shorter than a window is scored on its own;
Vanguard flags only 1-2% of 1-3 sentence human chunks, so that is safe. `check`
runs the segment path and Binoculars together and takes the worse verdict per
sentence, Binoculars capped at amber.

| file | job |
|---|---|
| `src/aidetect/cli.py` | the `aidetect` entry point — dispatches subcommands, importing each lazily so `count` never loads torch, and sets `HF_HUB_OFFLINE` first for everything but `download` |
| `src/aidetect/download.py` | the command that fetches models: the Vanguard model and, on request, a Binoculars pair, into the folder you name or the Hugging Face default |
| `src/aidetect/text.py` | shared, torch-free: `walk()` reads a `.docx`'s structure once, `is_prose()` is the detector's separate style filter, `sample_problem()` vets a generated calibration sample before it is saved |
| `src/aidetect/count.py` | the IB word count — sections, rollup, citation stripping, budget |
| `src/aidetect/detect.py` | loads Vanguard, scores each paragraph (input stripped: a trailing newline alone can flip a verdict), prints the bars and flags |
| `src/aidetect/segments.py` | torch-free window arithmetic for `--segments` and `check`: sentence split, overlapping windows inside each paragraph, worst-window scores, the red/amber cut-offs |
| `src/aidetect/check.py` | runs both detectors over one draft and unions the verdicts — worst opinion wins, Binoculars capped at amber, no ensemble weights |
| `src/aidetect/extract.py` | dumps a `.docx`'s countable prose into a `.txt`, the same words `count` counts |
| `src/aidetect/binoculars.py` | training-free perplexity-ratio scorer over a base+instruct LM pair (Qwen, or Gemma 4 via `--mlx`; see below) |
| `src/aidetect/calibrate.py` | fits a threshold on a labelled set you supply, saves it to `~/.config/aidetect` |
| `src/aidetect/generate.py` | generates the AI half of a calibration set through NVIDIA NIM, with no system prompt and no style guidance, so the adversary stays fair |
| `src/aidetect/paths.py` | where thresholds are looked up — `~/.config/aidetect` first, then the ones in the package — and where the models folder from `download <dir>` is remembered |
| `src/aidetect/thresholds/` | the thresholds shipped with the package; a threshold you fit yourself wins over these |
| `pyproject.toml` sdist excludes | `corpora`, `tests`, `tools`, `*-clean.txt` (my own drafts) and `fast-ai-detector` — `tests/fixtures/` holds the same essay excerpts as `corpora/`, so shipping the tests would redistribute what `corpora/` is withheld to protect |
| `corpora/` | labelled calibration sets: `human`/`ai` (humanities) and `human-tech`/`ai-tech` (maths, science, ITGS). Repo-only, deliberately not shipped in the package, and **not covered by this repo's MIT licence** — see `corpora/README.md` |
| `tools/fetch_exemplars.sh` | downloads the 48 IBO exemplars from the Wayback Machine |
| `tools/ocr.swift` | macOS Vision OCR for one page image; prints text plus line geometry as TSV. Compiled on demand by `run_ocr.sh`, never committed |
| `tools/run_ocr.sh`, `tools/ocr_all.sh` | render a scan to 200 dpi pages and OCR it, one essay or a whole folder |
| `tools/build_corpus.py` | turns scanned Extended Essays into corpus samples: paragraphs rebuilt from line geometry, footnote superscripts stripped, three paragraphs picked per essay |
| `tools/ocr_bias.py` | measures what OCR does to a score, on the same prose read both ways |
| `tools/benchmark.py` | scores the corpora with Vanguard and Binoculars and prints the AUROC and flag-rate tables below; the harness for testing the next candidate model |
| `tests/` | count rules, Binoculars math, segment windows, corpus stripping, calibration grouping and the offline guard, all self-checking; the one Vanguard test (input stripping) needs `pytest` and skips when the model is not downloaded |
| `tests/fixtures/known_clean/` | the 24 hand-picked samples that predate the OCR pipeline; the strip rules must never edit them |
| `pyproject.toml` | package metadata and dependencies — torch · transformers · python-docx, plus mlx-vlm on Apple Silicon |

## 🔭 Binoculars: shelved, then revived by Gemma 4

[Binoculars](https://arxiv.org/abs/2401.12070) is a training-free detector: run
text through two LMs that share a tokenizer (a base "observer" and an instruct
"performer") and divide perplexity by cross-perplexity. Its designed model pair
is Falcon-7B ×2 (~28GB) — too big for an 18GB Mac, so the fallback was a small
same-family pair (Qwen2.5-0.5B or 1.5B) that fits.

`aidetect calibrate` scores a labelled set and finds the best separating
threshold. Mine is 144 paragraphs from 48 real pre-2020 IB Extended Essays,
three per essay (93 humanities from 31 essays, 51 technical from 17), against
one LLM-written paragraph each on the same topic and from the same position in
the essay.

The shipped Gemma thresholds are fitted on all of that. The pair comparison
below is the older 12-vs-12 measurement; the Qwen pairs were never refitted on
the full corpus, because a pair sitting at chance does not improve with more
data:

| pair | best separation | chance |
|---|---|---|
| Qwen2.5-0.5B | 62% | 50% |
| Qwen2.5-1.5B | 67% | 50% |
| **Gemma 4 E2B** | **92%** | 50% |

The Qwen pairs sit near a coin flip: their human and AI score clusters almost
completely overlap, because the perplexity gap Binoculars exploits is sharp in
larger models and mush in sub-2B ones. That was the original negative result.
Swapping in a **Gemma 4** pair opens a clean gap (human mean 0.91 against AI
0.66) and separates the set at 91.9% leave-one-essay-out. Gemma 4 ships as a multimodal checkpoint, so
`--mlx` quantizes it to 4-bit and runs it text-only through
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm), fitting the 18GB Mac in ~6GB:

```bash
aidetect bino IA-clean.txt --mlx --pair gemma   # uses the shipped threshold

# refit the threshold on your own labelled set
aidetect calibrate --human-dir corpora/human --ai-dir corpora/ai --mlx --pair gemma

# ...and score a draft with the new threshold in the same run
aidetect calibrate --human-dir corpora/human --ai-dir corpora/ai --mlx --pair gemma --check draft.txt
```

### The AI class has to be a fair adversary

`aidetect generate` builds the AI half of a calibration set by calling a hosted
model through [NVIDIA NIM](https://build.nvidia.com) with **no system prompt and
no style guidance** — only a topic and a word count:

```bash
export NVIDIA_API_KEY=nvapi-...     # you set it; aidetect only reads the env var
aidetect generate --topics corpora/human-tech/manifest.json \
                  --out-dir corpora/ai-tech --prefix ta --seed 7
```

`--words N` sets the target length of each paragraph (default 110).

By default it reads NIM's live catalog and **samples popular models across
vendors**, one per topic, so the class carries a spread of tokenizers,
architectures and training mixes rather than one model's habits. Models that
NIM has stopped serving are dropped rather than 404-ing mid-run, `--seed` makes
an assignment reproducible, and `--model` pins exact ids instead.

When a human entry records a `position` (which third of the essay its paragraph
came from), the prompt asks for that section. It is a structural instruction,
the same kind as the word count, and it exists so the AI class carries the same
introduction/analysis/conclusion spread the human class does. Without it every
AI sample lands in the same generic mid-essay register, and that difference is
learnable without being anything to do with human versus machine.

`--workers` requests several completions at once, which matters when the usable
models differ in speed by more than 10x: one large model can legitimately take
around two minutes while others answer in ten seconds, and sequentially the slow
ones block everything. Raise it too far and NIM answers 429. `--timeout` sets how
long one completion may take; the default of 180s is deliberately generous
because a tighter limit retires working models as though they were dead.

Transient failures are counted **per sample, not per model**. A 429 says that
*model* is busy this minute and nothing about your account: build.nvidia.com is
free and rate limited rather than credit based, "dependent on model, use-case
and the amount of current overall traffic using the same access". Measured, two
models can return 429 while four others answer 200 in the same second, so a 429
switches model rather than sleeping, and only a 429 from every model is worth
waiting out. Commentary, or a reasoning trace instead of a paragraph, is one bad
roll at temperature 1.0. Counting either over a model's whole run guarantees
that any model which slips occasionally is retired somewhere in a long corpus,
which silently collapses the class onto the two or three models that never slip.
Running out of models is not final either: the pool is swept up to three times
for one sample before it is abandoned, because a lost sample leaves the AI class
one paragraph short of the human one it was matched to. The Gemma
family is never sampled: it is the detector's own pair, and scoring Gemma output
with a Gemma observer/performer would flatter the detector.

Every generated sample is checked before it is written. `sample_problem()` in
`text.py` rejects anything under 60 words or over 260, anything starting or
ending mid-sentence, list items and markdown. Each rule was added after a run
produced a difference between the two classes that had nothing to do with
authorship: a reasoning trace, a one-word answer, a paragraph cut off
mid-clause. `--append` merges new samples into the manifest already in the
output folder, so a corpus that has grown by three essays costs three calls
rather than a hundred.

This exists because of a real failure. An earlier AI set was written by an
assistant carrying house style rules (write tightly, no em dashes, active voice)
and came out stylometrically *indistinguishable from the human class* it was
supposed to oppose — mean sentence length 25.8 against the humans' 24.5, where the
clean-room set that replaced it ran to 31.5. A too-human AI class pulls the clusters
together, lowers the threshold and makes the detector **more lenient**, which is
the false-negative direction this tool exists to avoid. That set was
withdrawn; `corpora/ai-tech/README.md` has the numbers.

Repeat `--model` to rotate models across topics so the class is not one model's
quirks, and prefer a family different from the detector's own pair. The output
manifest records the model, temperature and exact prompt template for every
sample, so any threshold fitted on it can be audited.

### Genre thresholds: `--tag`

The boundary is not only per model pair, it is **per genre**, though the effect
is much smaller than the first fit suggested. Both tags are now fitted on the
full rebuilt corpora: 93 humanities paragraphs from 31 essays and 51 technical
ones from 17. Human technical prose means **0.888** where humanities prose means
**0.914**, a gap of 0.026 where the 12-paragraph fit read 0.073.

`--tag` keeps a second calibration beside the first instead of overwriting it:

```bash
aidetect calibrate --human-dir corpora/human-tech --ai-dir corpora/ai-tech \
                   --mlx --pair gemma --tag tech      # -> threshold-gemma-mlx-tech.json
aidetect check "IA Graph Theory.docx" --tag tech      # judged against technical prose
```

| calibration | threshold | human mean | AI mean | held-out accuracy |
|---|---|---|---|---|
| default (humanities EEs) | 0.784 | 0.914 | 0.664 | 91.9% over 31 essays |
| `--tag tech` (maths/CS/science) | 0.802 | 0.888 | 0.713 | 95.1% over 17 essays |

Both accuracies are leave-one-essay-out, not training fits. The tech tag holds
up better, and its held-out number equals its in-sample one, meaning no single
essay is carrying the cutoff.

**The ordering flipped when the corpora grew.** On 12 paragraphs a side the tech
threshold sat *below* the humanities one (0.753 against 0.826), which read as
"technical prose scores lower for everyone, so move the boundary down with it".
On the full corpora it sits slightly *above* (0.802 against 0.784), because the
technical AI class scores higher too (0.713 against 0.664) and closes the gap
from the other end. The genre split is still worth keeping, but as a small
correction rather than the large shift the first fit implied. The flag rates
measured on four of my own drafts (maths IA 28% to 13%, CS IA 51% to 32%,
humanities drafts unmoved) were taken against the old thresholds and have not
been re-measured against these.

An earlier run measured 79% for the tech tag and was wrongly read as
"Binoculars is weak on technical prose": that number came from a contaminated AI
class, and the story is in `corpora/ai-tech/README.md`.

Binoculars is the second opinion; Vanguard (below) is the primary detector. The
calibration sets are not shipped with the package —
clone the repo to reproduce the numbers, or point `--human-dir`/`--ai-dir` at
your own. Your fitted threshold lands in `~/.config/aidetect` and takes
precedence over the shipped one, so it survives an upgrade.

## 🎯 Vanguard replaced desklib (0.6.0)

Up to 0.5.3 the primary detector was desklib's DeBERTa model. It was picked
without a survey of the alternatives, and that was a mistake: Vanguard had been
on Hugging Face since May 2026. Benchmarked on the same 144 + 144 corpus
paragraphs (`tools/benchmark.py`), 2026-12-18:

| detector | AUROC | human paragraphs red | AI paragraphs red |
|---|---|---|---|
| **Vanguard** | **0.999** | **0/144** | **140/144** |
| Binoculars (Gemma 4) | 0.975 | 5/144 | 134/144 |
| desklib (removed) | 0.962 | 22/144 | 135/144 |

AUROC needs no threshold, so it is the fair column. Binoculars' thresholds were
fitted on these same paragraphs and it still loses; Vanguard's cut-offs were not
fitted here at all, and 57 of the 144 AI paragraphs come from a DeepSeek build
dated after Vanguard's last update.
Even at its best possible cut-off desklib tops out at 93.4% accuracy, because it
ranks some human paragraphs above AI ones.

**The cut-offs are two published numbers, not a fit.** Red is raw P(AI) ≥ 0.93,
the "AI, moderate" cut-off [GPTHero](https://github.com/Blueturboguy07/gpthero)
fitted on 11,315 texts from 20 models (MIT). Amber is 0.5 up to red, the model
card's own boundary. Amber is no longer empty, as desklib's always was: it holds
the remaining AI paragraphs and the few borderline human ones.

**Strip the input.** Vanguard is very sensitive to trailing whitespace: one human
paragraph scored logit −4.68 stripped and +3.21 with its trailing newline. Every
string is stripped before scoring and `tests/test_vanguard_strip.py` fails if
that ever stops.

**Windows stay inside paragraphs.** Vanguard is far more decisive than desklib,
which exposed a flaw in segment mode: a window straddling a human and an AI
paragraph scores red, and worst-window-wins then painted the human neighbours
red. On 40 synthetic drafts (3 human paragraphs + 1 AI):

| per-sentence rule | human words red | AI words red |
|---|---|---|
| worst window, windows cross paragraphs (old) | 34.3% | 93.6% |
| mean of covering windows | 8.9% | 77.1% |
| **worst window, windows inside each paragraph** | **0.0%** | **93.8%** |
| one score per paragraph | 0.0% | 95.3% |

**Binoculars is capped at amber in `check`.** On the corpora it puts 5 human
paragraphs past its threshold where Vanguard puts none, so a Binoculars-only red
would mostly be its own false alarm. It can still raise a sentence to amber.

What this does not test: paraphrased or "humanised" AI text. GPTHero reports
Vanguard misses about one in three of those, which is why Binoculars, a
training-free second opinion, stays in `check`.

### Three paragraphs per essay, and why they are grouped

The human corpora are built from scans. The IBO *50 Excellent Extended Essays*
PDFs are page images, so `pdftotext` returns the running header and nothing else.
`tools/build_corpus.py` renders each page at 200 dpi, OCRs it with macOS Vision,
and rebuilds paragraphs from line geometry: in a justified academic scan the
reliable signal is the vertical gap, since body lines step about 0.029 of page
height and a paragraph break about 0.061, while indentation is lost in the noise.

Footnote superscripts fuse to the word before them when OCR'd (`walnuts"|8`), so
those are stripped by rules that `tests/test_build_corpus.py` proves are a
byte-level no-op on all 24 samples that were hand-picked before the pipeline
existed. Nothing else edits the prose. Letting a model tidy OCR damage would put
model-shaped writing into the human class, which is the same contamination the
generator refuses for the AI class, mirrored and worse.

Three paragraphs per essay, one from each third of the body, because the desklib
amber band (removed in 0.6.0) was a 90th percentile of human window scores and a
dozen windows cannot support a percentile. Three rather than more because roughly 8% of a 4000-word
essay is a defensible excerpt.

Paragraphs by one author are **not independent observations**, so `calibrate`
groups samples by the digits in their id (`h07a`, `h07b`, `h07c` and their
matching `a07a`, `a07b`, `a07c` are all essay `07`) and reports two numbers:

```
    in-sample separation: <fit on every sample>   <- always optimistic
    leave-one-essay-out: <held-out accuracy>  over <n> essays   <- report this one
```

The shipped threshold is still fitted on everything; only the accuracy is
cross-validated. The held-out essay takes its AI samples with it, because
leaving them in would leak the essay's topic into the training set. Each
threshold file now records `n_essays` beside `n_human`, since the essay count is
the real sample size.

The amber edge is a percentile too, not a minimum. A minimum only ever moves down
as more samples are drawn, so the band would widen at every recalibration without
anything having been learned.

### What OCR does to a score

Measured rather than assumed, on 17 paragraphs read both ways — once from a
born-digital PDF's text layer, once by OCR of the same rendered pages:

| | gemma-mlx score |
|---|---|
| clean text layer, mean | 0.9111 |
| OCR of the same pages, mean | 0.9040 |
| **mean delta** | **-0.0071** |

Median character error rate 2.33%. OCR moves human prose slightly toward the
machine side, about 3.4% of the gap between the class means. Small, but the
unhelpful direction: a human class shifted down drags the cutoff down with it,
and a lower cutoff is a more lenient detector. Seventeen pairs from two essays
supports a direction, not a precise effect size.

## 🧪 Technical prose scores lower, whoever wrote it

Technical writing is more predictable token by token — database schemas, GUI
components, method-by-method justification — and that drags perplexity-ratio
scores down regardless of authorship. So a CS or maths draft scoring below the
humanities human mean means less than it looks.

The gap between the two verified human classes measures it:

| set | Binoculars mean |
|---|---|
| `human` (humanities EEs, verified pre-2020) | **0.91** |
| `human-tech` (maths, science, ITGS and CS EEs, verified) | **0.89** |
| `ai` (LLM-written, matched to `human`) | **0.66** |
| `ai-tech` (LLM-written, matched to `human-tech`) | **0.71** |

About **0.03** of the apparent signal on a technical draft is genre rather than
authorship. The first fit, on twelve paragraphs a side, put that at 0.07, and
the gap has shrunk every time the corpora grew: the technical AI class scores
higher too, closing it from the other end. Treat the genre effect as small and
loosely pinned down. Score technical work with `--tag tech` anyway, because that
threshold is fitted on verified technical essays and holds up better under
cross-validation (95.1% against 91.9%).

`human-tech` holds three computer science essays again: two IBO subject-report
exemplars from 2009 and one 2013 essay, each with its own dated provenance in
`sources-extra.json`. They came back in the archive restore after the first
rebuild dropped them.

**Stack:** python · pytorch · transformers · mlx-vlm · Vanguard ModernBERT

The cross-check that matters is built in: `aidetect check` runs both detectors
and takes the worse verdict. [Ejhfast/fast-ai-detector] is a separate, lighter
tool in its own repo, not vendored and not part of `check`'s verdict — reach for
it only when you want a read from a model neither detector shares.

---

<div align="center">

**[Nick Trimandylis](https://github.com/nitrimandylis)**

`I WRITE MY OWN ESSAYS — THIS JUST CHECKS THEY STILL READ LIKE IT`

MIT licensed — see [LICENSE](LICENSE).

</div>

[Ejhfast/fast-ai-detector]: https://github.com/Ejhfast/fast-ai-detector
