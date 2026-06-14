import time
from transformers import pipeline

# Load the text generation pipeline using GPT-2
generator = pipeline('text-generation', model='gpt2', device=-1)  # Use CPU

def generate_text(prompt, max_length=100, temperature=0.7, num_return_sequences=1):
    results = generator(prompt, max_length=max_length, num_return_sequences=num_return_sequences, temperature=temperature)
    return [result['generated_text'] for result in results]

def save_to_file(text, filename='generated_text.txt'):
    with open(filename, 'w', encoding='utf-8') as file:
        file.write(text)
    print(f"Generated text saved to {filename}")

def main():
    print("Welcome to the Advanced Text Generator!")

    prompt = input("Enter your prompt text: ")
    # max_length = int(input("Enter the maximum length of generated text (recommended 30-100): "))
    # temperature = float(input("Enter temperature (recommended range 0.5-1.0, higher means more random): "))
    # num_return_sequences = int(input("Enter the number of text paragraphs to generate: "))

    max_length = 1000
    temperature = 0.7
    num_return_sequences = 1

    # Start timing
    start_time = time.time()

    # Generate text
    generated_texts = generate_text(prompt, max_length=max_length, temperature=temperature, num_return_sequences=num_return_sequences)

    # Stop timing
    end_time = time.time()
    print(f"\nText generation took: {end_time - start_time:.2f} seconds\n")

    for i, generated_text in enumerate(generated_texts, 1):
        print(f"Generated Text Paragraph {i}:")
        print(generated_text)
        print("-" * 40)

    save_choice = input("Would you like to save the generated text to a file? (yes/no): ")
    if save_choice.lower() == 'yes':
        all_texts = "\n\n".join(generated_texts)
        save_to_file(all_texts)

if __name__ == "__main__":
    main()