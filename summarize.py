"""
AI-Powered Text Summarizer (Google GenAI Edition)
A simple command-line tool that uses Google's free Gemini model to summarize long text.

Requirements:
- Python 3.7+
- Google Gemini API key

Usage:
    python summarize.py --text "Your long text here..."
    python summarize.py --file "document.txt"
"""

import argparse
import os
import sys
from google import genai
from google.genai import types

def get_api_key():
    """
    Retrieve Gemini API key from environment variable or user input.
    Best practice: Store API keys in environment variables, not in code.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    
    if not api_key:
        print("GEMINI_API_KEY environment variable not found.")
        api_key = input("Please enter your Gemini API key: ").strip()
        
    return api_key

def summarize_text(client, text, max_length=150, model="gemini-2.5-flash"):
    """
    Send text to Gemini API and return a summarized version.
    
    Args:
        client: GenAI client instance
        text (str): The text to summarize
        max_length (int): Approximate maximum length of summary in words
        model (str): Gemini model to use
    
    Returns:
        str: Summarized text, or None if error occurs
    """
    prompt = f"""Please summarize the following text in approximately {max_length} words. 
Focus on the main points and key information. Keep the summary clear and coherent.

Text to summarize:
{text}

Summary:"""

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=max_length * 2,
            )
        )
        return response.text.strip()
        
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return None

def read_file(filepath):
    """Read and return contents of a text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="Summarize text using Google's Gemini model."
    )
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", type=str, help="Text to summarize")
    input_group.add_argument("--file", type=str, help="Path to text file to summarize")
    
    parser.add_argument("--length", type=int, default=150, 
                        help="Approximate summary length in words (default: 150)")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash",
                        help="Gemini model to use (default: gemini-2.5-flash)")
    parser.add_argument("--output", type=str, help="Save summary to file instead of printing")
    
    args = parser.parse_args()
    
    if args.text:
        input_text = args.text
    else:
        input_text = read_file(args.file)
    
    api_key = get_api_key()
    client = genai.Client(api_key=api_key)
    
    print("Summarizing...", file=sys.stderr)
    
    summary = summarize_text(client, input_text, max_length=args.length, model=args.model)
    
    if summary is None:
        sys.exit(1)
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"Summary saved to {args.output}")
    else:
        print("\n" + "="*50)
        print("SUMMARY:")
        print("="*50)
        print(summary)
        print("="*50)

if __name__ == "__main__":
    main()