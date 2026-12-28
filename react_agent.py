# ReAct agent that uses a local LLM through Ollama
import re
import sys
import json
import inspect
import requests
from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
MAX_CORRECTIONS = 3

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step-by-step and invoking external tools.
You have access to the following tools:
1. load_dataset_summary(dataset_name: str) -> JSON summary of dataset (iris, wine, breast_cancer).
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> JSON test/CV scores. model_type is decision_tree, logistic_regression or random_forest.
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01) -> JSON PyTorch metrics.
4. tune_hyperparameters(dataset_name: str, model_type: str) -> JSON best parameters and CV/test scores from GridSearchCV. model_type is svc or decision_tree.
5. reduce_features(dataset_name: str, method: str = "pca", n_features: int = 5) -> JSON CV scores with all features and with reduced features. method is pca or sfs (sequential feature selection).
6. train_regularized_mlp(dataset_name: str, hidden_dim: int = 64, dropout: float = 0.3, epochs: int = 100, lr: float = 0.01, scheduler: str = "step") -> JSON metrics of a PyTorch MLP with Dropout and BatchNorm. scheduler is step or cosine.

To use a tool, you MUST strictly use this format:
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {"param_name": "value"}

Rules:
- Use only one tool at a time, then wait for the Observation.
- Do every task the user asked for, and do not repeat a call that already worked.
- If a tool returns an error, explain the cause in your Thought and call it again with corrected values.
- Only report numbers that appear in an Observation. A higher accuracy is better.

When you have gathered all necessary observations, format your output as:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response.
Begin!
"""


def query_local_llm(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 8192, "stop": ["Observation:"]}
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.text}")
    return response.json().get("response", "")


def call_tool(tool_name, raw_input, completed, failed):
    """Runs one tool call and returns the text for the Observation."""
    if tool_name not in AVAILABLE_TOOLS:
        return f"Tool '{tool_name}' does not exist. Available tools: {', '.join(AVAILABLE_TOOLS)}."

    try:
        kwargs = json.loads(raw_input)
    except json.JSONDecodeError:
        return 'Action Input is not valid JSON. Example: {"dataset_name": "wine"}'

    for call in completed:
        if call["tool"] == tool_name and call["input"] == kwargs:
            return ("You already ran this exact call, so it was not run again. Do a different part "
                    "of the task. If every part is done, write the Final Answer without any Action.")
    for call in failed:
        if call["tool"] == tool_name and call["input"] == kwargs:
            return (f"This exact call already failed: {call['error']}. Do not run it again. Use different "
                    "values, or write the Final Answer if a corrected call has already worked.")

    try:
        result = AVAILABLE_TOOLS[tool_name](**kwargs)
        error = json.loads(result).get("error")
    except Exception as e:
        error = str(e)

    if error:
        failed.append({"tool": tool_name, "input": kwargs, "error": error})
        usage = f"{tool_name}{inspect.signature(AVAILABLE_TOOLS[tool_name])}"
        return f"Tool error: {error}. Correct usage: {usage}. Fix the Action Input and try again."

    completed.append({"tool": tool_name, "input": kwargs, "result": result})
    return result


def find_missing(required, completed):
    """Returns the required calls that are not done yet."""
    missing = []
    for need in required:
        done = False
        for call in completed:
            if call["tool"] == need["tool"] and need["input"].items() <= call["input"].items():
                done = True
        if not done:
            missing.append(need)
    return missing


def simplify(text):
    """Makes 'Breast Cancer' and 'breast_cancer' compare as equal."""
    return re.sub(r"[^a-z]", "", text.lower())


def rank_results(completed):
    """Sorts the models of each dataset from best to worst.
    Done in Python because the 3B model often compares decimals wrongly."""
    results = [json.loads(call["result"]) for call in completed]
    results = [r for r in results if "test_accuracy" in r]
    rankings = []
    for dataset in sorted({r["dataset"] for r in results}):
        group = [r for r in results if r["dataset"] == dataset]
        if len(group) < 2:
            continue
        # Use the CV mean only if every model has one
        metric = "test_accuracy"
        if all("cv_mean_accuracy" in r for r in group):
            metric = "cv_mean_accuracy"
        group.sort(key=lambda r: r[metric], reverse=True)
        rankings.append((dataset, metric, group))
    return rankings


def check_recommendation(answer, rankings):
    """Finds sentences that recommend a model which is not the best one."""
    mistakes = []
    for dataset, metric, group in rankings:
        best_score = group[0][metric]
        best = [r["model"] for r in group if r[metric] == best_score]
        # Longest names first, because one model name can be part of another
        names = sorted({r["model"] for r in group}, key=len, reverse=True)

        for sentence in re.split(r"\n|\.\s", answer):
            text = simplify(sentence)
            if "recommend" not in text or "notrecommend" in text:
                continue
            if len(rankings) > 1 and simplify(dataset) not in text:
                continue
            mentioned = []
            for name in names:
                if simplify(name) in text:
                    mentioned.append(name)
                    text = text.replace(simplify(name), " ")
            if mentioned and not any(name in best for name in mentioned):
                message = (f"You recommended {mentioned[0]} for {dataset}, but the best {metric} is "
                           f"{best_score} from {' and '.join(best)}. Recommend {best[0]} instead.")
                if message not in mistakes:
                    mistakes.append(message)
    return mistakes


def review_message(user_query, completed, failed):
    """Shows the model its real results before it writes the last answer."""
    lines = ["Check your answer before finishing. These calls are done:"]
    for call in completed:
        lines.append(f"{call['tool']} {json.dumps(call['input'])} -> {call['result']}")
    if not completed:
        lines.append("none")

    if failed:
        lines.append("These calls failed and must not be run again:")
        for call in failed:
            lines.append(f"{call['tool']} {json.dumps(call['input'])} -> {call['error']}")
        lines.append("In the Final Answer, say which value failed, why it failed, "
                     "and which value worked instead.")

    rankings = rank_results(completed)
    for dataset, metric, group in rankings:
        ranking = ", ".join(f"{i}. {r['model']} {r[metric]}" for i, r in enumerate(group, 1))
        lines.append(f"{dataset}, best to worst by {metric}: {ranking}")
    if not rankings:
        lines.append("")

    lines.append(f"The user asked: {user_query}")
    lines.append("If a requested task is not in the list above, call its tool now. "
                 "If all tasks are done, write only the Final Answer. "
                 "Use only these numbers, and make sure your recommendation agrees with the ranking.")
    return "\n".join(lines)


def run_agent_loop(user_query, max_iterations=15, required=None, check_answer=None):
    """Runs the ReAct loop until the agent gives an accepted Final Answer.
    required: tool calls that must be done first (used by the benchmark)
    check_answer: extra function that returns a list of mistakes (used by the benchmark)"""
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    print(f"User Query: {user_query}")
    completed = []
    failed = []
    failed_tool = None
    reviewed = False
    corrections = 0

    for step in range(1, max_iterations + 1):
        print(f"\n--- Step {step} ---")
        llm_output = query_local_llm(prompt)

        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", llm_output)
        input_match = re.search(r"Action Input:\s*(\{.*?\})", llm_output, re.DOTALL)
        has_action = bool(action_match and input_match)

        # If the model wrote an action and a Final Answer together, keep only the first one
        final_pos = llm_output.find("Final Answer:")
        if has_action and final_pos != -1 and final_pos < action_match.start():
            llm_output = llm_output[:action_match.start()].rstrip()
            has_action = False
        elif has_action:
            llm_output = llm_output[:input_match.end()]
        print(llm_output)

        if has_action:
            tool_name = action_match.group(1)
            observation = call_tool(tool_name, input_match.group(1), completed, failed)
            if observation.startswith("Tool error"):
                failed_tool = tool_name
            elif tool_name == failed_tool and not observation.startswith("This exact call already failed"):
                failed_tool = None

        elif "Final Answer:" in llm_output:
            missing = find_missing(required or [], completed)
            if missing:
                todo = "; ".join(f"{m['tool']} {json.dumps(m['input'])}" for m in missing)
                observation = f"Not finished. These calls are still missing: {todo}. Do the first one now."

            elif failed_tool and corrections < MAX_CORRECTIONS:
                corrections += 1
                observation = (f"Not finished. Your last {failed_tool} call failed and you did not retry it. "
                               f"Do not describe the fix, do it: call {failed_tool} now with a corrected Action Input.")

            elif not reviewed:
                reviewed = True
                observation = review_message(user_query, completed, failed)

            else:
                answer = llm_output.split("Final Answer:", 1)[1].strip()
                mistakes = check_recommendation(answer, rank_results(completed))
                if check_answer:
                    mistakes += check_answer(answer, completed)
                if failed_tool:
                    mistakes.append(f"The {failed_tool} call failed and was never fixed.")

                if not mistakes:
                    print("\n>>> Agent finished. No mistakes found by the checks.")
                    return {"answer": answer, "completed": completed, "steps": step}
                if corrections == MAX_CORRECTIONS:
                    print("\n>>> Agent finished, but these mistakes were not fixed:")
                    print("\n".join(mistakes))
                    return {"answer": answer, "completed": completed, "steps": step}

                corrections += 1
                observation = ("Your Final Answer has mistakes:\n" + "\n".join(mistakes) +
                               "\nFix them and write the complete Final Answer again.")

        else:
            observation = ("Wrong format. Reply with 'Action:' and 'Action Input:' to use a tool, "
                           "or with 'Final Answer:' to finish.")

        print(f"\nObservation: {observation}\n")
        # Rejected answers are not added to the prompt, or the model copies them again
        if has_action:
            prompt += llm_output
        prompt += f"\nObservation: {observation}\n"

    print("\n>>> Stopped: reached the maximum number of steps without an accepted answer.")
    return {"answer": None, "completed": completed, "steps": max_iterations}


if __name__ == "__main__":
    default_task = (
        "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening."
    )
    task = " ".join(sys.argv[1:]) or default_task
    run_agent_loop(task)
