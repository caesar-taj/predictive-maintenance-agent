# Turbofan Predictive Maintenance Agent

An AI agent that watches simulated jet engine sensor data, predicts how many flight cycles each engine has left, and recommends what maintenance to do. It combines a machine learning model, a searchable maintenance guide (RAG), and an LLM that calls tools to look things up and take action.


> All data is simulated. The sensor data comes from NASA's CMAPSS dataset, and the maintenance guide in this repository is fictional, written for this project. It is not a real manufacturer manual and nothing here is meant for real aircraft.

## What it does

Engines slowly wear out, and their sensors drift before they fail. The system turns that drift into a decision a maintenance crew can use:

1. **Predicts** the remaining useful life (RUL) of each engine in cycles.
2. **Explains** which sensors look abnormal, measured in standard deviations (sigma) from a healthy baseline.
3. **Looks up** the maintenance guide to say what the pattern likely means and what to do.
4. **Acts** by opening a maintenance ticket for engines that are high or critical.

Example (engine 34): predicted about 6 cycles left, fuel flow ratio 4.9 sigma below healthy, HPC static pressure 4.4 sigma above, fan speed 4.2 sigma above. The agent classes it as critical, cites the high-pressure compressor section of the guide, and recommends inspection within 10 cycles. The engine's true remaining life was 7 cycles.

## How it works

```
Sensor data (NASA CMAPSS FD001)
      |
Prediction model (Random Forest) --> RUL + severity level
      |
LLM agent with 5 tools
  - scan_fleet                 rank all engines by risk
  - predict_rul                RUL and top deviating sensors for one engine
  - get_sensor_trend           recent trend of one sensor
  - search_manual              search the maintenance guide (RAG)
  - create_maintenance_ticket  open a ticket (high or critical only)
      |
Gradio dashboard: fleet overview, engine charts, agent chat, tickets
```

**Severity levels** (predicted RUL): critical under 50 cycles, high 50-74, watch 75-99, normal 100 and above. The critical cutoff was chosen from a threshold sweep that traded a few extra inspections for fewer missed failures.

**Safety guards in code, not only in the prompt:** tickets are refused for anything below high severity, and a second ticket for the same engine in a session is refused.

## Results

| Measure | Result |
|---|---|
| Test RMSE (100 test engines) | 17.39 cycles |
| Validation RMSE (20 held-out engines) | 17.73 cycles |
| Engines within 30 cycles of failure that were flagged critical | 22 of 25 (with the critical cutoff at 50) |
| Engines within 30 cycles of failure that were missed | 3 of 25 |

**Rolling-average features did not help.** Averages over 5, 10 and 20 cycles made test error worse (18.3, 20.4 and 21.0). A likely reason is that averages lag behind the fast changes near failure.

**Agent with vs without the maintenance guide:** FILL IN after running the evaluation cell. Summarize whether answers with the guide gave more specific reasons and actions (sensors, guide section, inspection window).

## Limitations

- The model can miss engines that look healthy on most sensors, so the agent can agree with a wrong prediction. In a real system predictions should be backed by scheduled inspections.
- The maintenance guide is simulated. Real manuals are not public.
- Only the FD001 subset of CMAPSS is used (one operating condition, one fault type).
- The free LLM tier has rate limits, so evaluation runs can be slow.

## Future work

- Sequence models such as an LSTM, which usually do better on CMAPSS than a Random Forest
- The other CMAPSS subsets (FD002 to FD004)
- A real maintenance document set and a feedback loop from inspection results

## How to run it

1. Download the CMAPSS data from NASA's Prognostics Data Repository (or a Kaggle mirror). You need `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt`. They are not included in this repository.
2. Open `jet_engine_agent.ipynb` in Google Colab (File, Upload notebook).
3. Add your LLM API key in Colab Secrets (key icon in the left sidebar) as `GEMINI_API_KEY` and turn on notebook access. 
4. Run all cells from the top (Runtime, Run all) and upload the three data files when asked.
5. The last cells launch the Gradio dashboard and run the evaluation.

If Colab disconnects, run everything again from the top. Session files are deleted when it disconnects.

## Tech stack

Python, pandas, scikit-learn, sentence-transformers, ChromaDB, Gradio, matplotlib, and an LLM API with tool calling (Gemini).

## Repository contents

- `jet_engine_agent.ipynb`: the full project notebook
- `maintenance_guide.md`: the simulated maintenance guide
- `agent_eval_results.csv`: agent answers with and without the guide
- `screenshots/`: dashboard screenshots

## Data and credits

Sensor data: NASA CMAPSS turbofan engine degradation simulation (Saxena and Goebel, 2008).
