# Learn this codebase

Nine short steps, in order. Read the file, do the exercise, then answer the questions aloud without looking.

## 1. What an agent is
**Read:** `make_agent` in `examples/support_agent/agent.py`.
An agent is a loop: send messages to a model, run the tools it asks for, add the results, repeat until it answers.
**Try:** in this repo, `uv run causeproof run refund_late`, then find each step in the viewer.
- Why does the model return tool calls as data and not run them itself?
- What happens here if the model invents a tool or sends bad arguments?

## 2. Hybrid search (RAG)
**Read:** `examples/support_agent/search.py`.
Keyword search finds exact words, embeddings find similar meaning. Reciprocal rank fusion joins the two rankings.
**Try:** search for "too expensive to refund" with each ranking alone, then together.
- Why join ranks and not raw scores?
- Which policy did the real failures miss, and why did the search not return it?

## 3. Checking success in code
**Read:** `check` in `agent.py` and the `expect` values in `tasks.py`.
- Why not ask an LLM whether the run succeeded?
- When would you have no choice but an LLM judge, and how would you test that judge?

## 4. Recording
**Read:** `src/causeproof/record.py`.
A context variable holds the current session, so the agent's functions need no extra argument.
- What is a decorator? What does `@tool` add to a function?
- Why does `writes` have no default?

## 5. Replay
**Read:** `src/causeproof/replay.py` and `Session._step`.
Steps before the suspect come from the recording, the suspect step may be corrected, later steps are live.
**Try:** change one word of the prompt and see which test in `tests/test_replay.py` protects you.
- Why are recorded reads served but recorded writes redone?
- Why must an agent not be able to swallow a safety stop?

## 6. Diagnosis with structured output
**Read:** `src/causeproof/diagnose.py`.
The model must answer in JSON, Pydantic checks it, and unusable suspects are sent back once.
- Why may the LLM not write a corrected tool result itself?
- What goes wrong if an early step may be "corrected" with the final action?

## 7. Controlled trials (the core idea)
**Read:** `src/causeproof/verify.py`.
Fisher's exact test asks: if the correction did nothing, how often would a gap this large appear by luck?
**Try:** work out `fisher(3, 1, 4)` by hand. It is 17/70, about 0.24.
- Why is one passing retry not proof?
- Why divide the significance level by the number of suspects?
- Why is stopping as soon as p < 0.05 wrong, and why is this early stop safe?
- Why 16 trials and not 8? (8 detects a rise from 50% to 95% only 11% of the time, 16 detects it 68%.)

## 8. Fixes and regression tests
**Read:** `src/causeproof/fix.py`.
- Two proposed rules fixed the failing task and were still rejected. Why was that right?
- A hand-written rule passed the gate, then two unseen tasks got slightly worse. What does that tell you?
- What size of damage could three trials per task miss?

## 9. Cost control
**Read:** `src/causeproof/budget.py`.
- Why reserve the cost before a call and not add it up afterwards?
- Why is a timeout still counted as spent?

## Questions to expect in an interview
- **What did your benchmark show that you did not expect?** Controlled trials did not beat a single retry on the
  first benchmark, because it only kept faults that fail every time. A second and third benchmark were needed.
- **What are the weakest points?** Read "Limits" in the README and be ready to say them first.
- **How would you run this in production?** Sample failed traces, queue the replays, cap spend per failure, and
  give each tool a sandbox.
- **What would you do next?** Test a second agent and model, import traces from OpenTelemetry, support async.
