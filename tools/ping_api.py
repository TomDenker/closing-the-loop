"""
ping_api.py - one tiny request to check that the API key and the credit work.

Run it so that the key reaches only this process (never export the key in a shell profile):
  ./local_key.sh .venv/bin/python tools/ping_api.py
Prints the model's short answer and the token usage. Costs a fraction of a cent.
"""
import anthropic


def main():
    client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment of this one process
    try:
        response = client.messages.create(
            model="claude-opus-5-5",
            max_tokens=64,
            messages=[{"role": "user", "content": "Reply with exactly: key works"}],
        )
    except anthropic.AuthenticationError as error:
        print("AUTH ERROR (key not accepted):", error.message)
        return
    except anthropic.PermissionDeniedError as error:
        print("PERMISSION ERROR:", error.message)
        return
    except anthropic.BadRequestError as error:
        print("BAD REQUEST (often: no credit):", error.message)
        return
    except anthropic.RateLimitError as error:
        print("RATE LIMIT:", error.message)
        return
    except anthropic.APIStatusError as error:
        print("API ERROR", error.status_code, error.message)
        return
    except anthropic.APIConnectionError as error:
        print("CONNECTION ERROR:", error)
        return
    text = " ".join(block.text for block in response.content if block.type == "text")
    print("stop_reason:", response.stop_reason, "| text:", text.strip()[:80])
    print("usage: input", response.usage.input_tokens, "output", response.usage.output_tokens, "| model:", response.model)


if __name__ == "__main__":
    main()
