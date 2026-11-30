PARIS_REGION = ("Paris", "Hauts-de-Seine", "Seine-Saint-Denis", "Val-de-Marne")
NIGHT_CAP_PARIS = 170
NIGHT_CAP_OTHER = 150
MEAL_CAP = 22


def get_reimbursement(number_nights: int, number_meals: int, city: str) -> int:
    if number_nights < 0 or number_meals < 0:
        raise ValueError(
            "Le nombre de nuits et le nombre de repas doivent être positifs ou nuls."
        )
    if city in PARIS_REGION:
        nights_reimbursement = NIGHT_CAP_PARIS * number_nights
    else:
        nights_reimbursement = NIGHT_CAP_OTHER * number_nights
    meals_reimbursement = MEAL_CAP * number_meals

    return meals_reimbursement + nights_reimbursement


if __name__ == "__main__":
    print(get_reimbursement(-3, 2, "Paris"))
