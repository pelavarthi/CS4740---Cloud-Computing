from transformers import pipeline

# Load the text generation pipeline using GPT-2
generator = pipeline('text-generation', model='gpt2', device=-1)  # Use CPU

# Load the sentiment analysis model
sentiment_analyzer = pipeline('sentiment-analysis')

def generate_text(prompts, max_length=100, temperature=0.7, num_return_sequences=1):
    """Generate text using the GPT-2 model based on a list of prompts."""
    results = []
    for prompt in prompts:
        outputs = generator(
            prompt,
            max_length=max_length,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            truncation=True,
        )
        for output in outputs:
            results.append({
                'prompt': prompt,
                'generated_text': output['generated_text'],
            })
    return results

def save_to_file(results, filename='generated_results.txt'):
    """Save generated text and sentiment results to a file."""
    with open(filename, 'w', encoding='utf-8') as file:
        for result in results:
            file.write(f"Prompt: {result['prompt']}\n")
            file.write(f"Generated Text: {result['generated_text']}\n")
            file.write(f"Sentiment: {result['sentiment']['label']} (Score: {result['sentiment']['score']:.2f})\n")
            file.write("-" * 40 + "\n")
    print(f"Results saved to {filename}")

def main():
    print("Welcome to the Advanced Text Generation Application!")

    # Get user-defined parameters
    max_length = int(input("Enter the maximum length of generated text (recommended 30-100): "))
    temperature = float(input("Enter temperature (recommended range 0.5-1.0): "))
    num_paragraphs = int(input("Enter the number of paragraphs to generate for each prompt: "))

    results_to_save = []

    # Interactive Mode: Allow users to input multiple prompts
    while True:
        user_input = input("Enter your prompts separated by commas (or type 'exit' or 'quit' to quit): ")

        if user_input.strip().lower() in ('exit', 'quit'):
            print("Exiting the application. Goodbye!")
            break

        # Clean the generated text for current batch
        results = []

        # Split the input into a list of prompts (separated by commas)
        prompts = [prompt.strip() for prompt in user_input.split(',')]

        # Generate text for a batch of prompts
        generated_texts = generate_text(prompts, max_length, temperature, num_paragraphs)

        # Analyze sentiment for each generated text and store results
        for item in generated_texts:
            sentiment = sentiment_analyzer(item['generated_text'])[0]
            results.append({
                'prompt': item['prompt'],
                'generated_text': item['generated_text'],
                'sentiment': sentiment,
            })

        # Display results clearly
        for result in results:
            print(f"Prompt: {result['prompt']}")
            print(f"Generated Text: {result['generated_text']}")
            print(f"Sentiment: {result['sentiment']['label']} (Score: {result['sentiment']['score']:.2f})")
            print("-" * 40)

        # Save results to a file after each batch
        results_to_save.extend(results)
        save_to_file(results_to_save)

if __name__ == "__main__":
    main()
