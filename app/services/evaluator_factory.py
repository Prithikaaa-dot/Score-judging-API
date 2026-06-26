from app.core.config import settings


def get_evaluator(provider: str | None = None):

    resolved = (provider or "openai").lower()

    if resolved == "openai":
        from app.services.content_evaluator import ContentEvaluator

        return ContentEvaluator(
            api_key=settings.OPENAI_API_KEY
        )

    elif resolved == "gemini":
        from app.services.content_evaluator_gemini import ContentEvaluator

        return ContentEvaluator(
            api_key=settings.GEMINI_API_KEY
        )

    elif resolved == "claude":
        from app.services.content_evaluator_claude import ContentEvaluator

        return ContentEvaluator(
            api_key=settings.ANTHROPIC_API_KEY
        )

    raise ValueError(
        f"Unsupported provider: {resolved}"
    )