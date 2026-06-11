import pandas as pd
import random
from faker import Faker
from datetime import datetime, timedelta

fake = Faker()
random.seed(42)

rows = []

for i in range(1000):
    tenure = random.randint(1, 60)
    num_products = random.randint(1, 4)
    monthly_charges = round(random.uniform(20, 120), 2)
    total_charges = round(monthly_charges * tenure * random.uniform(0.8, 1.2), 2)
    support_calls = random.randint(0, 10)
    last_login_days = random.randint(1, 180)
    contract_type = random.choice(["month-to-month", "one-year", "two-year"])
    payment_method = random.choice(["credit card", "bank transfer", "electronic check"])

    # Churn logic — higher probability if short tenure, many support calls, month-to-month
    churn_prob = 0.1
    if contract_type == "month-to-month":
        churn_prob += 0.3
    if support_calls > 5:
        churn_prob += 0.2
    if last_login_days > 90:
        churn_prob += 0.2
    if tenure < 12:
        churn_prob += 0.1
    churn_prob = min(churn_prob, 0.95)

    churn = 1 if random.random() < churn_prob else 0

    rows.append({
        "customer_id": fake.uuid4()[:8],
        "tenure": tenure,
        "num_products": num_products,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_calls": support_calls,
        "last_login_days": last_login_days,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "churn": churn
    })

df = pd.DataFrame(rows)
df.to_csv("churn_data.csv", index=False)
print(f"Generated {len(df)} customers, {df['churn'].sum()} churned ({df['churn'].mean()*100:.1f}%)")