# Tandoor Junction: a Hinglish voice agent for restaurant phone orders

Call it from the browser, say *"do butter naan aur ek dal makhani, pickup"*, and it takes the order
by voice: it asks half or full when a dish has sizes, handles changes like *"nahi, teen kar do"*,
reads back the total and places the order only when you say yes. You can interrupt it mid-sentence.

Everything runs locally and free: **faster-whisper** for speech-to-text, **Qwen 2.5 7B on Ollama**
for the conversation, **Piper** for the voice. No API keys and no cloud account.

The part I care about is measurement. Voice agents fail in three places, and each has its own eval:

| What can go wrong | How it's measured | Script |
|---|---|---|
| It feels slow | Voice-to-voice latency p50 / p95, split by stage, at three end-of-turn settings | `eval/run_latency_eval.py` |
| It mishears Hinglish | Word error rate *and* whether the items and quantities survive transcription | `eval/run_wer_eval.py` |
| It gets the order wrong | 50 scripted calls (25 English, 25 Hinglish): exact final order, hallucinated prices, orders placed before "yes" | `eval/run_task_eval.py` |

## How it works

```mermaid
flowchart LR
    MIC([Browser mic<br/>16 kHz PCM]) -->|WebSocket| VAD[VAD + end-of-turn<br/>WebRTC VAD, 600 ms silence]
    VAD -->|utterance| STT[faster-whisper<br/>menu-name prompt]
    STT -->|transcript| LLM[Qwen 2.5 7B via Ollama<br/>streaming + tool calls]
    LLM <-->|search_menu, add_item,<br/>remove_item, set_quantity,<br/>view_order, set_fulfilment,<br/>confirm_order| ORD[(Order state<br/>prices, totals, rules)]
    LLM -->|text deltas| CH[Sentence chunker]
    CH -->|one sentence at a time| TTS[Piper TTS]
    TTS -->|audio chunks| SPK([Browser speaker])
    VAD -.->|caller speaks while bot talks:<br/>barge-in cancels LLM + TTS| SPK
```

## Design decisions

| Decision | Why |
|---|---|
| **The LLM never does arithmetic or quotes prices from memory** | Every item, price and total comes from a tool. The model decides *what the caller wants*; `order.py` decides whether it's valid and what it costs. The task eval counts any spoken price no tool returned. |
| **Rules the model kept breaking moved into code** | The first Qwen 2.5 7B run placed 10 of 50 orders before the caller said yes, despite the prompt. Now `confirm_order` itself refuses unless the order was read back in an earlier turn, hasn't changed since, and the caller's last words are a yes. Repeated identical `add_item` calls in one turn are ignored, and "full veg biryani" passed as an item name is split into item + size. |
| **Ambiguous names get a question, not a guess** | "Chicken" matches four dishes. The matcher returns suggestions instead of silently picking Chicken 65. Typos and transliterations (*panir*, *zeera*, *biriyani*, Devanagari) still match. |
| **Stream everything** | The reply is cut into sentences as the model writes, and the first sentence goes to TTS while the model is still writing the second. Latency is to the *first* audio, not the whole reply. |
| **End-of-turn silence is a measured trade-off** | Waiting 600 ms after the caller stops is the biggest single chunk of latency. Shorter feels snappier but cuts people off mid-thought ("do butter naan... aur ek dal"). The latency eval reports both sides at 400/600/800 ms. |
| **Barge-in** | If the caller starts talking while the bot speaks, playback stops, the LLM and TTS are cancelled, and the history records that the caller interrupted. |
| **Menu names in the Whisper prompt** | `initial_prompt` lists the dishes so Whisper spells *makhani* and *manchurian* correctly. The STT eval measures it on and off. |
| **WER isn't enough for Hinglish** | Whisper often writes Hindi words in Devanagari; that scores as 100% wrong against a Roman reference even when it heard you. The STT eval also checks whether the items and quantities pulled from the transcript are right, which is what matters for an order. |
| **A rule-based baseline** | `baseline.py` parses orders with keywords and calls the same tools. It runs the app and CI with no model, and gives the LLM a floor to beat. |
| **Pluggable models** | LLM, STT and TTS are injected, so the 55 tests run with fakes and no downloads. |

## Results

### Task success: rule-based baseline (measured)

`python eval/run_task_eval.py --provider rules` → [docs/EVAL_TASK_rules.md](docs/EVAL_TASK_rules.md)

| | Fully correct calls |
|---|---|
| All 50 | 80% (40/50) |
| English / Hinglish | 76% / 84% |
| Calls with a change of mind ("make that two", "skip the manchurian", "X instead") | 44% (8/18) |
| Every other call | 100% (32/32) |

The baseline was written alongside the scenarios, so 80% flatters it. Its failures are exactly the
turns that need understanding rather than keywords, which is where the LLM has to earn its place.

### LLM, latency and STT: run on your machine

These need the models, so they're run locally (RTX 4060 laptop). Each script writes its report to
`docs/` and the numbers go here:

| Eval | Command | Report |
|---|---|---|
| Task success, Qwen 2.5 7B | `python eval/run_task_eval.py --provider ollama --tag qwen2.5-7b` | `docs/EVAL_TASK_qwen2.5-7b.md` |
| Latency | `python eval/run_latency_eval.py --provider ollama --calls 10` | `docs/EVAL_LATENCY_local.md` |
| STT on your own voice | `python eval/record_clips.py` then `python eval/run_wer_eval.py` | `docs/EVAL_STT_large-v3-turbo.md` |

## Quick start

```bash
git clone https://github.com/AbhishekNadar1891/voice-agent && cd voice-agent
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                   # macOS/Linux: cp

# 1. LLM: install Ollama (https://ollama.com), then
ollama pull qwen2.5:7b

# 2. Voice for replies (one-off, ~60 MB)
python -m piper_tts.download_voices en_US-lessac-medium --download-dir voices

# 3. Try it as text first (no mic, no Whisper)
python -m voice_agent.chat --show-tools

# 4. Full voice call in the browser (use headphones so it doesn't hear itself)
uvicorn voice_agent.server:app --port 8000
# open http://localhost:8000 and press "Start call"
```

No GPU or no Ollama? `VOICE_AGENT_PROVIDER=rules` runs the baseline, and
`VOICE_AGENT_STT_MODEL=small VOICE_AGENT_STT_DEVICE=cpu VOICE_AGENT_STT_COMPUTE=int8` runs Whisper on CPU.

**Whisper on an NVIDIA GPU (Windows)** needs the CUDA 12 cuBLAS and cuDNN 9 libraries:
`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*`. If it still can't find them, see the
faster-whisper README (GPU section) or use the CPU setting above.

```bash
pytest -q        # 55 tests, no models or network needed
```

## Project layout

```
voice_agent/
  menu.py        menu + fuzzy matching (English, romanised Hinglish, Devanagari)
  order.py       order state: sizes, quantities, availability, delivery fee, confirmation rules
  numbers.py     "do", "teen", "दो", "a couple" -> 2, 3, 2, 2
  tools.py       the 7 tools the LLM can call, with JSON schemas
  llm.py         Ollama and OpenAI-compatible clients, streaming text + tool calls
  agent.py       system prompt, tool loop, barge-in aware history
  baseline.py    rule-based stand-in for the LLM
  audio.py       VAD, end-of-turn detection, sentence chunker
  stt.py         faster-whisper wrapper with menu prompt
  tts.py         Piper, Kokoro, and a beep stand-in for tests
  pipeline.py    one voice turn end to end, with per-stage timings
  server.py      FastAPI WebSocket server
  chat.py        text-only call in the terminal
  web/index.html browser client: mic capture (AudioWorklet), playback, live order panel
eval/
  make_scenarios.py, scenarios.json   50 scripted calls
  run_task_eval.py                    task success, hallucinated prices, early placement
  run_latency_eval.py                 voice-to-voice latency by stage
  record_clips.py, run_wer_eval.py    STT accuracy on your own recordings
tests/                                55 tests with fake models
docs/WALKTHROUGH.md                   how each piece works, for interviews
```

## Limitations

- **Scripted callers don't adapt.** Each test call is a fixed list of turns. If the agent asks
  something unexpected, the next scripted line may not answer it. A second LLM playing the caller
  would be more realistic but harder to reproduce exactly.
- **The baseline and scenarios were written together**, so the baseline score is optimistic.
- **Latency is measured on the server**, from the caller's last voiced frame to the first reply
  audio. Network and browser playback add more on a real call.
- **The caller audio in the latency eval is synthetic** (Piper reading the scenario lines). It's fine
  for timing, not for accuracy; STT accuracy uses real recordings.
- **Hinglish replies are spoken by an English voice**, so Hindi words sound anglicised. Kokoro's
  Hindi voice (`VOICE_AGENT_TTS=kokoro`, `VOICE_AGENT_TTS_LANG=h`) is the next thing to compare.
- One caller per server process in practice: Whisper and the LLM run on one GPU.
