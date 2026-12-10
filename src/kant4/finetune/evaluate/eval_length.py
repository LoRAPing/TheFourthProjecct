from collections.abc import Sequence
from dataclasses import replace

from kant4.finetune.evaluate.experiment_loader import (
    EvalLengthRecord,
    EvalTarget,
    GenerationConfigRecord,
)
from kant4.finetune.train.chat_tokenization import (
    ChatTokenizer,
    render_inference_prompt,
)
from kant4.finetune.train.jsonl_source import QaRecord


def measure_longest_prompt_length(
    tokenizer: ChatTokenizer, dev_records: Sequence[QaRecord], enable_thinking: bool
) -> int:
    return max(
        (
            len(render_inference_prompt(tokenizer, record, enable_thinking).token_ids)
            for record in dev_records
        ),
        default=0,
    )


def decide_eval_max_total_tokens(
    generation_config: GenerationConfigRecord, longest_prompt_length: int
) -> int:
    training_max_total_tokens = generation_config["training_max_total_tokens"]
    if not generation_config["include_over_limit_samples"]:
        return training_max_total_tokens
    return max(
        training_max_total_tokens,
        longest_prompt_length + generation_config["max_new_tokens"],
    )


def build_eval_length_record(
    tokenizer: ChatTokenizer,
    dev_records: Sequence[QaRecord],
    generation_config: GenerationConfigRecord,
) -> EvalLengthRecord:
    longest_prompt_length = measure_longest_prompt_length(
        tokenizer, dev_records, generation_config["enable_thinking"]
    )
    return EvalLengthRecord(
        eval_max_total_tokens=decide_eval_max_total_tokens(
            generation_config, longest_prompt_length
        ),
        dev_longest_prompt_length=longest_prompt_length,
    )


def apply_eval_length_to_target(
    target: EvalTarget, eval_length: EvalLengthRecord
) -> EvalTarget:
    generation_config: GenerationConfigRecord = {
        **target.generation_config,
        "eval_length": eval_length,
    }
    return replace(
        target,
        generation_settings=replace(
            target.generation_settings,
            max_total_tokens=eval_length["eval_max_total_tokens"],
        ),
        generation_config=generation_config,
    )
