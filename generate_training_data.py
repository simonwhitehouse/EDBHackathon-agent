import csv
import random

random.seed(42)

with open("credit_training_data.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["income", "age", "balance", "risk_label"])

    for _ in range(3000):
        income = random.randint(18000, 120000)
        age = random.randint(18, 75)
        balance = random.randint(0, 50000)

        score = 50

        if income >= 75000:
            score += 25
        elif income >= 45000:
            score += 10
        else:
            score -= 15

        if balance >= 15000:
            score += 20
        elif balance >= 5000:
            score += 8
        else:
            score -= 15

        if age < 21:
            score -= 10
        elif age > 60:
            score -= 5

        if score >= 70:
            label = "low"
        elif score >= 40:
            label = "medium"
        else:
            label = "high"

        writer.writerow([income, age, balance, label])