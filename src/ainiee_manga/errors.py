class DomainError(Exception):
    def __init__(self, code: str, message: str, status: int = 409, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.details = details or {}


def validation_issues(errors: list[dict]) -> list[dict]:
    # Extra field names can themselves contain private input.
    return [
        {
            "path": list(item["loc"][:-1] if item["type"] == "extra_forbidden" else item["loc"]),
            "type": item["type"],
        }
        for item in errors[:32]
    ]
