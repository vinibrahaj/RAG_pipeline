"""example rules for the fictional handbook."""


def remaining_equipment_credit(spent: int) -> int:
    """return the unused annual equipment credit."""
    return max(0, 350 - spent)


def eligible_for_training(months_employed: int) -> bool:
    """allow training after three months of employment."""
    return months_employed >= 3
