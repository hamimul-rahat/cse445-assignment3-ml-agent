# CSE 445 Assignment 3

Md. Hamimul Haque Rahat, ID 2121194042
North South University

Problem 1 is Q-learning on a 2x2 GridWorld. Problem 2 is a machine learning agent that runs on a
local LLM (llama3.2:3b) with Ollama in WSL2.

## Files

| File | Purpose |
| --- | --- |
| `q_learning_gridworld.py` | Problem 1 code |
| `ml_tools.py` | The 6 tools the agent can call |
| `react_agent.py` | The ReAct agent |
| `benchmark_runner.py` | Compares 3 algorithms on 2 datasets |
| `latency_test.py` | Measures LLM speed on GPU and CPU |
| `compare_models.py` | Paired t-test on the cross-validation folds |
| `logs/` | Terminal output of the runs |

## Setup

Install Ubuntu from PowerShell:

```powershell
wsl --install -d Ubuntu-22.04
```

Then in Ubuntu, inside this folder:

```bash
sudo apt update && sudo apt install -y curl zstd python3-venv python3-pip
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python q_learning_gridworld.py
python react_agent.py "Give me a summary of the wine dataset."
python benchmark_runner.py
python latency_test.py
python compare_models.py
```

## Logs

The agent was improved between runs, so earlier logs come from earlier versions of `react_agent.py`.

- trace4: the agent got stuck repeating a wrong answer
- trace8: SVC, PCA and MLP comparison
- trace9: recovery from a NaN loss
- trace11: benchmark with all 6 rows correct
- trace10, trace12, trace13: too many PCA features, which the agent mostly failed to fix. The last line of trace13 is wrong because of a bug that was fixed later.
- latency: LLM speed on GPU and CPU
