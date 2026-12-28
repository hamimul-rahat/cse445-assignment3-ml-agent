# Measures how fast the local LLM answers in WSL2, on GPU and on CPU
import statistics
import requests
from react_agent import OLLAMA_URL, MODEL_NAME, SYSTEM_PROMPT

RUNS = 5
OUTPUT_TOKENS = 100

HISTORY = 'Observation: {"model": "random_forest", "test_accuracy": 0.9561, "cv_mean_accuracy": 0.9543}\n' * 40
TASK = "\nWrite a long and detailed explanation of how decision trees work."
PROMPTS = {
    "Short question": TASK,
    "Agent system prompt": SYSTEM_PROMPT + TASK,
    "System prompt + long history": SYSTEM_PROMPT + HISTORY + TASK,
}


def ask(prompt, use_gpu):
    options = {"temperature": 0.1, "num_ctx": 8192, "num_predict": OUTPUT_TOKENS}
    if not use_gpu:
        options["num_gpu"] = 0
    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False, "options": options}
    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    response.raise_for_status()
    return response.json()


def gpu_share():
    """Asks Ollama how much of the loaded model is in GPU memory."""
    models = requests.get(OLLAMA_URL.replace("generate", "ps"), timeout=30).json().get("models", [])
    for m in models:
        if m["name"] == MODEL_NAME:
            return f"{100 * m.get('size_vram', 0) / m['size']:.0f}% of the model on GPU"
    return "unknown"


if __name__ == "__main__":
    lines = [
        "| Device | Prompt | Prompt tokens | Latency mean (s) | Latency std (s) | Tokens per second |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for device in ["GPU", "CPU"]:
        use_gpu = device == "GPU"
        ask("Hello", use_gpu)  # warm-up, so loading the model is not measured
        print(f"{device} runs: {gpu_share()}")

        for name, prompt in PROMPTS.items():
            latencies, speeds = [], []
            for run in range(1, RUNS + 1):
                # The run number at the start stops Ollama from reusing its cached prompt
                data = ask(f"Run {device} {run}.\n{prompt}", use_gpu)
                latencies.append(data["total_duration"] / 1e9)
                speeds.append(data["eval_count"] / (data["eval_duration"] / 1e9))
                print(f"  {name}, run {run}: {latencies[-1]:.2f} s, {speeds[-1]:.1f} tokens/s")
            lines.append(f"| {device} | {name} | {data['prompt_eval_count']} | {statistics.mean(latencies):.2f} "
                         f"| {statistics.stdev(latencies):.2f} | {statistics.mean(speeds):.1f} |")

    table = "\n".join(lines)
    print("\n" + table)
    with open("latency_results.md", "w") as f:
        f.write(f"# Latency of {MODEL_NAME} in WSL2\n\n{RUNS} runs per prompt, "
                f"{OUTPUT_TOKENS} output tokens each.\n\n{table}\n")
    print("\nSaved to latency_results.md")
