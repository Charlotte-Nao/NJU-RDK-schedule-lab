import json
from pathlib import Path

import yaml
from openai import OpenAI


_CONFIG_CACHE = None


def load_config():
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    config_path = Path(__file__).resolve().parent.parent / "config" / "app_config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        _CONFIG_CACHE = yaml.safe_load(f)
    return _CONFIG_CACHE


def llm_maze_infer(input_text, input_api_key):
    config = load_config()
    llm_cfg = config.get("llm", {})

    client = OpenAI(
        base_url=llm_cfg.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        api_key=input_api_key,
    )

    prompt_template = llm_cfg.get(
        "instruction_template",
        "请将这段话解析为如下格式：数字-数字\n第一个数字代表第几个岔路口，第二个数字代表左转或右转或直行。假设左转为0，右转为1，直行为2。只输出结果，不要输出解释。输入内容：{input_text}",
    )
    prompt_text = prompt_template.format(input_text=input_text)

    completion = client.chat.completions.create(
        model=llm_cfg.get("model", "qwen-plus"),
        messages=[
            {"role": "system", "content": llm_cfg.get("system_prompt", "You are a helpful assistant.")},
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
        ],
    )
    return completion.choices[0].message.content


def llm_infer_validate(file_path):
    init_cross = 1
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines:
                if not line.strip():
                    continue
                nums = line.strip().split('-')

                assert len(nums) == 2, f"Invalid format: {line.strip()}"
                assert int(nums[0].strip()) == init_cross, f"Expected cross {init_cross} has instruction"
                assert int(nums[1].strip()) in {0, 1, 2}, f"Expected left 0 or right 1 or straight 2, got {nums[1].strip()}"

                init_cross += 1
        return True
    except AssertionError as e:
        print(f"Assertion failed: {e}")
        return False
    except Exception as e:
        print(f"An error occurred: {e}")
        return False


if __name__ == "__main__":
    print(json.dumps(load_config(), ensure_ascii=False, indent=2))
