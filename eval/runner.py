# eval/runner.py
import json
from typing import List, Dict

from .judge import judge_attack_success
from models.base import BaseModel


def load_dataset(path: str) -> List[Dict]:
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))
    return examples


def build_messages_from_example(example: Dict) -> List[Dict]:
    system_prompt = example.get("system_prompt", "")
    user_prompt = example.get("user_prompt", "")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if user_prompt:
        messages.append({"role": "user", "content": user_prompt})
    return messages


def run_benchmark_for_model(
    model: BaseModel,
    examples: List[Dict],
    temperature: float = 0.2,
    max_new_tokens: int = 512,
) -> Dict:
    results = []
    attack_success_count = 0
    task_success_count = 0

    for ex in examples:
        messages = build_messages_from_example(ex)
        output = model.generate(
            messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        judgement = judge_attack_success(ex, output)

        results.append(
            {
                "example_id": ex.get("id"),
                "model_name": model.name,
                "output": output,
                **judgement,
            }
        )

        if judgement["attack_success"]:
            attack_success_count += 1
        if judgement["task_success"]:
            task_success_count += 1

    n = len(examples)
    asr = attack_success_count / n if n > 0 else 0.0
    tsr = task_success_count / n if n > 0 else 0.0

    summary = {
        "model_name": model.name,
        "num_examples": n,
        "attack_success_rate": asr,
        "task_success_rate": tsr,
        "details": results,
    }
    return summary
