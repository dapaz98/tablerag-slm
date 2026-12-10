import time

from together import Together


class EmptyGenerationError(Exception):
    """
    Raised when the API answered but produced no usable text.

    This is a HARNESS failure, not a wrong answer: reasoning models such as
    gpt-oss-120b spend their token budget on reasoning and return an empty
    `content` field when `max_tokens` is too small. Recording these as
    incorrect SQL understates the model. Callers must count them separately.
    """


class TogetherSQLGenerator:

    # Reasoning models need room for the reasoning trace BEFORE they emit
    # any content. 256 tokens silently produced empty answers on ~35% of
    # gpt-oss-120b calls in the first benchmark run.
    DEFAULT_MAX_TOKENS = 2048

    def __init__(
        self,
        api_key: str,
        model_name: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        """
        Initializes the SQL generator for any Together AI model.
        """
        self.client = Together(api_key=api_key)
        self.model_name = model_name
        self.max_tokens = max_tokens

    @staticmethod
    def _extract_text(response):
        """
        Pull the answer out of a chat completion.

        Reasoning models may leave `content` empty and place the text in
        `reasoning` / `reasoning_content`, so both are checked before
        declaring the generation empty.
        """
        if not getattr(response, "choices", None):
            return ""

        message = response.choices[0].message

        for attribute in ("content", "reasoning_content", "reasoning"):

            value = getattr(message, attribute, None)

            if value and str(value).strip():
                return str(value).strip()

        return ""

    def generate_sql(
        self,
        prompt,
        retries=5
    ):

        for attempt in range(retries):

            try:

                response = (
                    self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0,
                        max_tokens=self.max_tokens
                    )
                )

                text = self._extract_text(response)

                if not text:
                    raise EmptyGenerationError(
                        f"{self.model_name} returned an empty completion "
                        f"(max_tokens={self.max_tokens})."
                    )

                return text

            except EmptyGenerationError:
                raise

            except Exception as e:

                error_msg = str(e).lower()

                is_rate_limit = any([
                    "rate limit" in error_msg,
                    "429" in error_msg,
                    "too many requests" in error_msg,
                ])

                is_timeout = any([
                    "timeout" in error_msg,
                    "timed out" in error_msg,
                ])

                if is_rate_limit:

                    wait = 30 * (attempt + 1)

                    print(
                        f"[RATE LIMIT] "
                        f"Attempt {attempt+1}/{retries}. "
                        f"Waiting {wait}s..."
                    )

                elif is_timeout:

                    wait = 10 * (attempt + 1)

                    print(
                        f"[TIMEOUT] "
                        f"Attempt {attempt+1}/{retries}. "
                        f"Waiting {wait}s..."
                    )

                else:
                    raise e

                # The original code computed `wait` and never slept, so all
                # five retries fired back-to-back and the backoff was a no-op.
                time.sleep(wait)

        raise Exception(
            f"Together exhausted {retries} retries."
        )
