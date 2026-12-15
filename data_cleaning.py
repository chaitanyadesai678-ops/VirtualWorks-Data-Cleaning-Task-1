
import pandas as pd
import numpy as np
import re

# ======================================
# 1. LOAD DATA
# ======================================

file_path = r"D:\projecttt\virtualworks-data-analytics-task-1\retail_orders_raw.csv"

raw_df = pd.read_csv(file_path)
df = raw_df.copy()

cleaning_log = []

def add_log(problem, rule, count, reason):
    cleaning_log.append({
        "Problem": problem,
        "Rule Applied": rule,
        "Rows Changed": int(count),
        "Reason": reason
    })

# ======================================
# 2. REMOVE EXACT DUPLICATES
# ======================================

duplicate_count = int(df.duplicated().sum())

df = df.drop_duplicates().copy()

add_log(
    "Exact duplicates",
    "Removed exact duplicate rows",
    duplicate_count,
    "Avoid duplicate records"
)

# ======================================
# 3. STANDARDIZE CITY NAMES
# ======================================

city_map = {
    "bombay": "Mumbai",
    "bangalore": "Bengaluru",
    "gurgaon": "Gurugram",
    "new delhi": "Delhi",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "mysore": "Mysuru",
    "cochin": "Kochi",
    "trivandrum": "Thiruvananthapuram",
    "baroda": "Vadodara"
}

before = df["city"].copy()

df["city"] = df["city"].apply(
    lambda x: city_map.get(x.strip().lower(), x.strip().title())
    if isinstance(x, str) else x
)

changed = int(
    (before.fillna("") != df["city"].fillna("")).sum()
)

add_log(
    "Inconsistent city names",
    "Standardized spelling and capitalization",
    changed,
    "Maintain consistent city names"
)

# ======================================
# 4. STANDARDIZE STATE NAMES
# ======================================

before = df["state"].copy()

df["state"] = df["state"].apply(
    lambda x: x.strip().title()
    if isinstance(x, str) else x
)

changed = int(
    (before.fillna("") != df["state"].fillna("")).sum()
)

add_log(
    "Inconsistent state names",
    "Standardized capitalization and spaces",
    changed,
    "Maintain consistent state names"
)

# Fill missing state only when city mapping is known
city_state_map = {
    "Mumbai": "Maharashtra",
    "Pune": "Maharashtra",
    "Nagpur": "Maharashtra",
    "Bengaluru": "Karnataka",
    "Mysuru": "Karnataka",
    "Chennai": "Tamil Nadu",
    "Coimbatore": "Tamil Nadu",
    "Madurai": "Tamil Nadu",
    "Hyderabad": "Telangana",
    "Delhi": "Delhi",
    "Gurugram": "Haryana",
    "Jaipur": "Rajasthan",
    "Ahmedabad": "Gujarat",
    "Vadodara": "Gujarat",
    "Kolkata": "West Bengal",
    "Bhubaneswar": "Odisha",
    "Kochi": "Kerala",
    "Thiruvananthapuram": "Kerala",
    "Lucknow": "Uttar Pradesh",
    "Indore": "Madhya Pradesh",
    "Chandigarh": "Chandigarh"
}

missing_state_before = int(df["state"].isna().sum())

df["state"] = df["state"].fillna(
    df["city"].map(city_state_map)
)

state_filled = missing_state_before - int(
    df["state"].isna().sum()
)

add_log(
    "Missing state values",
    "Filled state using standardized city mapping",
    state_filled,
    "City provides a reliable state mapping for listed cities"
)

# ======================================
# 5. STANDARDIZE CATEGORY
# ======================================

category_map = {
    "fashion": "Fashion",
    "beauty": "Beauty",
    "electronics": "Electronics",
    "books": "Books",
    "sports": "Sports",
    "sport": "Sports",
    "home & kitchen": "Home & Kitchen",
    "home and kitchen": "Home & Kitchen"
}

before = df["category"].copy()

df["category"] = df["category"].apply(
    lambda x: category_map.get(x.strip().lower(), x.strip())
    if isinstance(x, str) else x
)

changed = int((before != df["category"]).sum())

add_log(
    "Inconsistent category names",
    "Standardized category labels",
    changed,
    "Maintain consistent product categories"
)

# ======================================
# 6. STANDARDIZE PAYMENT METHOD
# ======================================

payment_map = {
    "upi": "UPI",
    "cod": "Cash on Delivery",
    "cash on delivery": "Cash on Delivery",
    "net banking": "Net Banking",
    "card": "Card",
    "credit card": "Credit Card",
    "debit card": "Debit Card"
}

before = df["payment_method"].copy()

df["payment_method"] = df["payment_method"].apply(
    lambda x: payment_map.get(x.strip().lower(), x.strip())
    if isinstance(x, str) else x
)

changed = int(
    (before.fillna("") !=
     df["payment_method"].fillna("")).sum()
)

add_log(
    "Inconsistent payment methods",
    "Standardized payment method labels",
    changed,
    "Maintain consistent payment names"
)

# ======================================
# 7. STANDARDIZE DELIVERY STATUS
# ======================================

before = df["delivery_status"].copy()

df["delivery_status"] = df["delivery_status"].str.strip().str.title()

changed = int((before != df["delivery_status"]).sum())

add_log(
    "Inconsistent delivery status",
    "Standardized capitalization",
    changed,
    "Maintain consistent delivery status"
)

# ======================================
# 8. CONVERT UNIT PRICE TO NUMERIC
# ======================================

before = df["unit_price"].copy()

df["unit_price"] = pd.to_numeric(
    df["unit_price"].astype("string")
    .str.replace(r"₹|Rs\.?|,", "", regex=True)
    .str.strip(),
    errors="coerce"
)

changed = int(
    (before.notna() & df["unit_price"].notna() &
     (before.astype("string").str.replace(
         r"₹|Rs\.?|,", "", regex=True
     ).str.strip() != df["unit_price"].astype("string")
     )).sum()
)

add_log(
    "Inconsistent price formats",
    "Removed currency symbols and commas; converted to numeric",
    changed,
    "Make price values suitable for calculations"
)

# ======================================
# 9. STANDARDIZE DISCOUNT
# ======================================

def clean_discount(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().replace("%", "")

    try:
        number = float(value)

        if number > 1:
            number = number / 100

        return number

    except ValueError:
        return np.nan

before = df["discount"].copy()

df["discount"] = df["discount"].apply(clean_discount)

changed = int(
    (before.notna() & df["discount"].notna()).sum()
)

add_log(
    "Inconsistent discount formats",
    "Converted percentages to decimal format",
    changed,
    "Standardize discounts between 0 and 1"
)

# ======================================
# 10. CONVERT ORDER DATE
# ======================================

before = df["order_date"].copy()

df["order_date"] = pd.to_datetime(
    df["order_date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

invalid_dates = int(
    (before.notna() & df["order_date"].isna()).sum()
)

add_log(
    "Date format",
    "Converted dates to standard datetime format",
    len(df),
    "Invalid dates detected: " + str(invalid_dates)
)

# ======================================
# 11. CHECK MISSING VALUES
# ======================================

print("\nMISSING VALUES AFTER CLEANING:")
print(df.isnull().sum())

# ======================================
# 12. CHECK DATA QUALITY
# ======================================

print("\nDUPLICATES:", df.duplicated().sum())

print("\nDUPLICATE ORDER IDS:")
print(df["order_id"].duplicated().sum())

print("\nINVALID QUANTITY:")
print((df["quantity"] <= 0).sum())

print("\nINVALID RATING:")
print((~df["rating"].between(1, 5) & df["rating"].notna()).sum())

print("\nINVALID DISCOUNT:")
print((~df["discount"].between(0, 1) & df["discount"].notna()).sum())

print("\nNEGATIVE PRICE:")
print((df["unit_price"] < 0).sum())

# ======================================
# 13. DISPLAY CLEANING LOG
# ======================================

# DISPLAY CLEANING LOG

log_df = pd.DataFrame(cleaning_log)

print("\nCLEANING LOG:")
print(log_df.to_string(index=False))


print("\nFINAL ROWS:", len(df))
print("FINAL COLUMNS:", len(df.columns))


print("\n========== FINAL VALIDATION ==========")

print("1. Remaining exact duplicates:")
print(df.duplicated().sum())

print("\n2. Missing values:")
print(df.isnull().sum())

print("\n3. Duplicate Order IDs:")
print(df["order_id"].duplicated().sum())

print("\n4. Invalid quantities (zero or negative):")
print((df["quantity"] <= 0).sum())

print("\n5. Invalid ratings (outside 1 to 5):")
print(((df["rating"] < 1) | (df["rating"] > 5)).sum())

print("\n6. Invalid discounts (outside 0 to 1):")
print(((df["discount"] < 0) | (df["discount"] > 1)).sum())

print("\n7. Negative prices:")
print((df["unit_price"] < 0).sum())

print("\n8. Final data types:")
print(df.dtypes)



print("\n========== RECORDS NEEDING INSPECTION ==========")

print("\n1. Invalid quantity records:")
print(df[df["quantity"] <= 0][
    ["order_id", "product", "quantity"]
].to_string(index=False))

print("\n2. Invalid rating records:")
print(df[
    (df["rating"] < 1) | (df["rating"] > 5)
][
    ["order_id", "product", "rating"]
].to_string(index=False))

print("\n3. Duplicate Order ID records:")
print(df[df["order_id"].duplicated(keep=False)][
    ["order_id", "order_date", "customer_name", "product", "quantity"]
].sort_values("order_id").to_string(index=False))

print("\n4. Missing city records:")
print(df[df["city"].isna()][
    ["order_id", "customer_name", "state"]
].to_string(index=False))


# Handle invalid quantities
invalid_quantity = df["quantity"] <= 0
quantity_changed = invalid_quantity.sum()

df.loc[invalid_quantity, "quantity"] = pd.NA

# Handle invalid ratings
invalid_rating = (df["rating"] < 1) | (df["rating"] > 5)
rating_changed = invalid_rating.sum()

df.loc[invalid_rating, "rating"] = pd.NA

# Add entries to cleaning log
new_log = pd.DataFrame([
    {
        "Problem": "Invalid quantity values",
        "Rule Applied": "Replaced zero and negative quantities with missing values",
        "Rows Changed": quantity_changed,
        "Reason": "Quantity must be greater than zero"
    },
    {
        "Problem": "Invalid rating values",
        "Rule Applied": "Replaced ratings outside 1 to 5 with missing values",
        "Rows Changed": rating_changed,
        "Reason": "Rating must be between 1 and 5"
    }
])

# Add new cleaning log entries to existing list
cleaning_log.extend(new_log.to_dict("records"))

print("\nInvalid quantities corrected:", quantity_changed)
print("Invalid ratings corrected:", rating_changed)

print("\nUpdated missing values:")
print(df.isnull().sum())

print(df.isnull().sum())
print("\n========== FINAL VALIDATION ==========")

print("Final rows:", len(df))
print("Final columns:", len(df.columns))

print("Exact duplicate rows:", df.duplicated().sum())

print("Invalid quantities:",
      (df["quantity"] <= 0).sum())

print("Invalid ratings:",
      ((~df["rating"].between(1, 5)) & df["rating"].notna()).sum())

print("Invalid discounts:",
      ((~df["discount"].between(0, 1)) & df["discount"].notna()).sum())

print("Negative prices:",
      (df["unit_price"] < 0).sum())


# Create final cleaning log AFTER all cleaning operations
log_df = pd.DataFrame(cleaning_log)

# Export Excel workbook
output_path = r"D:\projecttt\Retail_Data_Cleaning_Final.xlsx"

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

    raw_df.to_excel(
        writer,
        sheet_name="Raw_Data",
        index=False
    )

    df.to_excel(
        writer,
        sheet_name="Clean_Data",
        index=False
    )

    log_df.to_excel(
        writer,
        sheet_name="Cleaning_Log",
        index=False
    )

print("\nExcel export completed successfully!")
print("Saved at:", output_path)



