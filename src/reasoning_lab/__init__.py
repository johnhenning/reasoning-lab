"""Task decisions for the corridor scenario."""


def decide(*, localized: bool, blocked: bool | None) -> str:
    if not localized:
        return "relocalize"
    if blocked is None:
        return "observe"
    return "replan" if blocked else "continue"
