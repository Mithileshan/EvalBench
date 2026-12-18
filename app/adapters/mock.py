from app.schemas import Result


def run(case, config):
    # Recorded synthetic outputs are independent of the scoring references.
    return Result.model_validate(config["responses"][case.id])
