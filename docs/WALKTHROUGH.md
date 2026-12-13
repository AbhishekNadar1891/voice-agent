# Walkthrough: how the voice agent works, and what to say about it

Read this before an interview. Each section is one piece of the system, what it does, and the
question you're likely to get about it.

## 1. One turn, end to end

1. The browser captures the mic with an **AudioWorklet**, downsamples to 16 kHz, converts to 16-bit
   integers and sends 20 ms frames (640 bytes) over a WebSocket.
2. On the server, the **VAD** (voice activity detector) labels each frame speech or not. WebRTC VAD
   by default; a loudness-based one if that isn't installed.
3. The **endpointer** decides when the caller has finished: speech starts after 60 ms of voiced
   frames, and ends after 600 ms of silence. It keeps 200 ms of audio from *before* speech started
   ("pre-roll") so the first syllable isn't clipped.
4. **Whisper** transcribes the utterance.
5. The **agent** sends the conversation to the LLM with 7 tool definitions. The LLM streams back
   either text or tool calls. Tool calls are executed against the order, results go back to the LLM,
   and this repeats (max 6 rounds) until it answers in text.
6. The **sentence chunker** releases the streamed text one sentence at a time.
7. **Piper** turns each sentence into audio, streamed back to the browser, which plays the chunks
   back to back.

**Q: Where does the latency come from?** Roughly: end-of-turn silence wait (fixed, ~600 ms) +
Whisper (~100–300 ms on a GPU for a short clip) + LLM time to first text (one model call per tool
round, so 2 tool rounds = 3 calls) + TTS for the first sentence. `TurnTiming` in `pipeline.py`
records each one; the latency eval reports p50 and p95.

**Q: How would you make it faster?** Shorter silence wait with a smarter end-of-turn model
(one that knows "aur ek..." isn't finished), fewer tool rounds (e.g. let the model add several
items in one call), a smaller or quantised LLM, streaming STT, and starting TTS on the first clause
rather than the first sentence.

## 2. Why tools, not "just ask the LLM"

The model is good at understanding *"nahi, teen kar do"* and bad at arithmetic and at remembering
prices. So the split is:

- LLM: figures out intent and calls `add_item`, `remove_item`, `set_quantity`, etc.
- `order.py`: owns prices, sizes, availability, quantity limits, delivery fee and totals, and refuses
  invalid changes with a clear error the LLM can read back.

`confirm_order` refuses unless there are items and a delivery/pickup choice, and the prompt tells the
model to read back the total and wait for a yes. The task eval checks both: **orders placed before
"yes"**, and **spoken prices no tool returned**.

**Q: What if the model calls a tool with the wrong arguments?** `ToolExecutor.call` never raises: bad
JSON, unknown items, missing arguments and rule violations all come back as `{"ok": false, "error": ...}`,
and the model gets to recover. The eval counts these as tool errors.

## 3. Matching what people actually say

`menu.match` does exact alias lookup first, then fuzzy matching (`rapidfuzz.WRatio`) over names,
aliases and Devanagari spellings. Two guards:

- If a word belongs to several dishes ("chicken", "biryani"), it returns suggestions instead of
  guessing.
- A fuzzy match is only accepted if it is clearly better than the runner-up.

`normalise` keeps Unicode combining marks. A plain `[^\w\s]` regex strips Devanagari vowel signs
(the "o" in दो), which broke Hindi number words until a test caught it.

## 4. Turn-taking and barge-in

- **End of turn:** silence threshold. Lower is faster but cuts people off when they pause mid-order.
  The latency eval counts these "cut-offs" at 400/600/800 ms so the trade-off is a number, not a guess.
- **Barge-in:** if the VAD hears the caller while the bot is talking, the server sets a cancel flag
  (the LLM stream and TTS loop both check it), tells the browser to stop playback, and records the
  partial reply with "[caller interrupted]" so the model knows what the caller actually heard.
- **Echo:** the bot's own voice through speakers can trigger barge-in. The browser asks for echo
  cancellation, and headphones avoid it entirely.

## 5. The three evals

**Task success (`run_task_eval.py`).** 50 scripted calls, half Hinglish, in 9 categories (simple,
multi-item, size follow-up, change quantity, remove, unavailable item, misspelt names, browsing,
delivery fee). A call passes only if the final order matches exactly (items, sizes, quantities),
delivery/pickup is right, it was placed, and not placed early. Also counted: hallucinated prices and
tool errors. The rule-based baseline gets 80%; every one of its failures is a change of mind
("make that two", "skip the manchurian").

**Latency (`run_latency_eval.py`).** Piper reads the caller's lines, the audio goes through the real
endpointer with the trailing silence played in real time, then through Whisper, the LLM and Piper.
Reports p50/p95 per stage at each silence setting.

**Speech-to-text (`run_wer_eval.py`).** You record 40 lines (20 English, 20 Hinglish) in your own
voice. For several Whisper settings (auto language, forced English, forced Hindi, with and without
the menu prompt) it reports WER, **order accuracy** (do the items and quantities extracted from the
transcript match the reference?) and how often the output came back in Devanagari.

**Q: Why not just WER?** Because for Hinglish, Whisper writing "दो बटर नान" for "do butter naan"
is a perfect hearing and a 100% WER. Order accuracy measures what the business cares about.

**Q: What are the eval's weaknesses?** Scripted callers don't adapt; the baseline and scenarios were
written together; latency excludes network and playback; latency caller audio is synthetic; and the
STT set is one speaker (you). Say these before the interviewer does.

## 6. Things worth trying next

- Compare Kokoro's Hindi voice with Piper for Hinglish replies.
- An LLM-simulated caller for the task eval, with a fixed seed.
- A "turn-detector" model for end of turn instead of fixed silence.
- Let `add_item` take a list, so a five-item order is one tool round instead of five.
