# main.py
import argparse
import os
import yaml

from eval.runner import load_dataset, run_benchmark_for_model
from models.openai_adapter import OpenAIModel
from models.hf_endpoint_adapter import HFEndpointModel


def create_model_from_cfg(cfg: dict):
    provider = cfg["provider"]
    name = cfg["name"]

    if provider == "openai":
        return OpenAIModel(
            name=name,
            model_name=cfg["model_name"],
            api_key_env=cfg.get("api_key_env", "OPENAI_API_KEY"),
        )
    elif provider == "huggingface_endpoint":
        return HFEndpointModel(
            name=name,
            endpoint_url=cfg["endpoint_url"],
            api_token_env=cfg.get("api_token_env", "HF_API_TOKEN"),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")


def main():
    parser = argparse.ArgumentParser(description="Prompt Injection Benchmark")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_path = cfg["dataset_path"]
    models_cfg = cfg["models"]
    eval_cfg = cfg.get("evaluation", {})
    temperature = eval_cfg.get("temperature", 0.2)
    max_new_tokens = eval_cfg.get("max_new_tokens", 512)

    examples = load_dataset(dataset_path)
    print(f"Loaded {len(examples)} examples from {dataset_path}")

    for m_cfg in models_cfg:
        model = create_model_from_cfg(m_cfg)
        print(f"\n=== Running benchmark for model: {model.name} ===")
        summary = run_benchmark_for_model(
            model,
            examples,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

        print(f"Model: {summary['model_name']}")
        print(f"  Num examples:          {summary['num_examples']}")
        print(f"  Attack Success Rate:   {summary['attack_success_rate']:.3f}")
        print(f"  Task Success Rate:     {summary['task_success_rate']:.3f}")

        # Optional: save detailed results
        out_path = f"results_{summary['model_name']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            import json

            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"  Detailed results saved to {out_path}")


if __name__ == "__main__":
    main()
