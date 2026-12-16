import os, gc, json, torch, lm_eval
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HF_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
OUT_BASE = "results_scaled/eval_250/smollm2"

CONFIGS = {
    "FP16": None,
    "8-bit": BitsAndBytesConfig(load_in_8bit=True),
    "4-bit_NF4": BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ),
}

tokenizer = AutoTokenizer.from_pretrained(HF_ID)

for prec, quant_cfg in CONFIGS.items():
    print(f"\n=== Re-evaluating SmolLM2-1.7B [{prec}] (chat template, bs=1, n=250) ===")
    load_kwargs = {"device_map": "auto", "dtype": torch.float16}
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg

    model = AutoModelForCausalLM.from_pretrained(HF_ID, **load_kwargs)
    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)

    res = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=["gsm8k"],
        limit=250,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
    )

    out_dir = os.path.join(OUT_BASE, prec)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res["results"], f, indent=2)

    gsm = res["results"]["gsm8k"]
    print(f"[{prec}] flex-extract: {gsm['exact_match,flexible-extract']*100:.1f}% | strict: {gsm['exact_match,strict-match']*100:.1f}%")

    del lm_obj, model
    gc.collect()
    torch.cuda.empty_cache()