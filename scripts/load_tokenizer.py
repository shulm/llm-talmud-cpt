from transformers import AutoTokenizer

# Define the model identifier from Hugging Face
model_name = "Qwen/Qwen3-1.7B"

try:
    # Download and load the tokenizer
    # trust_remote_code=True is often recommended for Qwen models 
    # as they may have custom code in their repository.
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    print(f"Tokenizer for '{model_name}' downloaded and loaded successfully!")

    # You can now use the tokenizer
    prompt = "Hello, how are you?"
    encoded_input = tokenizer(prompt, return_tensors="pt")

    print("\nExample of tokenizing a sentence:")
    print("Original sentence:", prompt)
    print("Tokenized input IDs:", encoded_input['input_ids'])

except Exception as e:
    print(f"An error occurred: {e}")
