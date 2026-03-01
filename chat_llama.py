import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

def main():
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, VRAM: {props.total_memory/1024**3:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    # 4-bit quantization is the key to fit in 4GB VRAM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        load_in_4bit=True,
    )
    model.eval()

    messages = [{"role": "system", "content": "You are a helpful assistant."}]

    print("\nType /exit to quit, /reset to clear history.\n")

    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "exit", "quit"}:
            break
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": "You are a helpful assistant."}]
            print("(history cleared)\n")
            continue

        messages.append({"role": "user", "content": user_text})

        input_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=128,     # keep small for 4GB VRAM
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.05,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0, input_ids.shape[1]:]
        assistant_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        print(f"\nLLM: {assistant_text}\n")
        messages.append({"role": "assistant", "content": assistant_text})

if __name__ == "__main__":
    main()
