# The agent compares 3 algorithms on 2 datasets (Task 2.3)
import re
import json
from ml_tools import train_sklearn_model
from react_agent import run_agent_loop, simplify

DATASET_NAMES = ["wine", "breast_cancer"]
MODELS = ["decision_tree", "logistic_regression", "random_forest"]

BENCHMARK_PROMPT = (
    "Compare three algorithms (decision_tree, logistic_regression, random_forest) on two datasets "
    "(wine, breast_cancer). Call train_sklearn_model once for each of the 6 combinations. "
    "Then give a Final Answer with a Markdown table that has 6 rows and the columns "
    "Dataset | Model | Test Accuracy | CV Mean | CV Std. "
    "Under the table, say which model you recommend for each dataset, based on CV Mean and CV Std."
)


def row_is_correct(answer, real):
    """Checks that the agent's table row has the right names and numbers in the right order."""
    for line in answer.splitlines():
        if "|" not in line:
            continue
        if simplify(real["dataset"]) in simplify(line) and simplify(real["model"]) in simplify(line):
            numbers = [float(n) for n in re.findall(r"\d+\.\d+", line)]
            return numbers[:3] == [real["test_accuracy"], real["cv_mean_accuracy"], real["cv_std"]]
    return False


def check_table(answer, completed):
    """Compares every row of the agent's table with the Observations it received."""
    mistakes = []
    for call in completed:
        real = json.loads(call["result"])
        if call["tool"] == "train_sklearn_model" and not row_is_correct(answer, real):
            mistakes.append(f"The table row for {real['dataset']} {real['model']} is wrong or missing. Its result was "
                            f"test_accuracy {real['test_accuracy']}, cv_mean_accuracy {real['cv_mean_accuracy']}, "
                            f"cv_std {real['cv_std']}.")
    return mistakes


if __name__ == "__main__":
    required = [
        {"tool": "train_sklearn_model", "input": {"dataset_name": d, "model_type": m}}
        for d in DATASET_NAMES for m in MODELS
    ]
    run = run_agent_loop(BENCHMARK_PROMPT, max_iterations=20, required=required, check_answer=check_table)
    answer = run["answer"] or "The agent did not finish."

    # Run the same experiments directly, without the LLM, to check the agent's table
    lines = [
        "| Dataset | Model | Test Accuracy | CV Mean | CV Std | Agent's row correct? |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in DATASET_NAMES:
        for m in MODELS:
            real = json.loads(train_sklearn_model(d, m))
            correct = "Yes" if row_is_correct(answer, real) else "No"
            lines.append(f"| {d} | {m} | {real['test_accuracy']} | {real['cv_mean_accuracy']} "
                         f"| {real['cv_std']} | {correct} |")
    table = "\n".join(lines)

    print("\n=== Check against direct results ===")
    print(table)
    with open("benchmark_results.md", "w") as f:
        f.write(f"# Benchmark results\n\n## Agent's Final Answer\n\n{answer}\n\n"
                f"## Check against direct results\n\n{table}\n\nAgent steps used: {run['steps']}\n")
    print("\nSaved to benchmark_results.md")
