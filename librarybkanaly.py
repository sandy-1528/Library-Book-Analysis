import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# SETUP
# ---------------------------------------------------------
os.makedirs("charts", exist_ok=True)
plt.style.use("ggplot")

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
df = pd.read_csv("data/books.csv", on_bad_lines="skip")
print("Shape:", df.shape)
print(df.head())
print(df.info())

# ---------------------------------------------------------
# 2. CLEANING
# ---------------------------------------------------------
df.columns = df.columns.str.strip()          # "  num_pages" -> "num_pages"
print("\nMissing values:\n", df.isnull().sum())

df = df.drop_duplicates()
df = df.dropna()

df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
df["num_pages"] = pd.to_numeric(df["num_pages"], errors="coerce")
df["ratings_count"] = pd.to_numeric(df["ratings_count"], errors="coerce")
df = df.dropna(subset=["average_rating", "num_pages", "ratings_count"])

df = df[df["num_pages"] > 0]                 # 0 page books remove
df = df[df["average_rating"] > 0]            # 0 rating remove

df["publication_date"] = pd.to_datetime(
    df["publication_date"], format="%m/%d/%Y", errors="coerce"
)
df["year"] = df["publication_date"].dt.year

print("\nAfter cleaning:", df.shape)


def save_show(filename):
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.show()
    plt.close()


# ---------------------------------------------------------
# OBJECTIVE 1: Top 10 authors with most books
# ---------------------------------------------------------
top_authors = df["authors"].value_counts().head(10).sort_values()

plt.figure(figsize=(9, 5))
plt.barh(top_authors.index, top_authors.values, color="steelblue")
for i, v in enumerate(top_authors.values):
    plt.text(v + 0.3, i, str(v), va="center")
plt.title("Objective 1: Top 10 Authors by Number of Books")
plt.xlabel("Number of Books")
plt.ylabel("Author")
save_show("obj1_top_authors.png")

# ---------------------------------------------------------
# OBJECTIVE 2: Language-wise book distribution
# ---------------------------------------------------------
lang_count = df["language_code"].value_counts().head(5)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].bar(lang_count.index, lang_count.values, color="teal")
ax[0].set_title("Top 5 Languages (Bar)")
ax[0].set_xlabel("Language Code")
ax[0].set_ylabel("Number of Books")
ax[1].pie(lang_count.values, labels=lang_count.index,
          autopct="%1.1f%%", startangle=90)
ax[1].set_title("Top 5 Languages (Pie)")
fig.suptitle("Objective 2: Language-wise Book Distribution")
save_show("obj2_language.png")

# ---------------------------------------------------------
# OBJECTIVE 3: Rating distribution
# ---------------------------------------------------------
mean_r = df["average_rating"].mean()
median_r = df["average_rating"].median()

plt.figure(figsize=(9, 5))
plt.hist(df["average_rating"], bins=25, color="orange", edgecolor="black")
plt.axvline(mean_r, color="red", linestyle="--", label=f"Mean = {mean_r:.2f}")
plt.axvline(median_r, color="green", linestyle="--", label=f"Median = {median_r:.2f}")
plt.title("Objective 3: Distribution of Average Ratings")
plt.xlabel("Average Rating")
plt.ylabel("Number of Books")
plt.legend()
save_show("obj3_rating_distribution.png")

# ---------------------------------------------------------
# OBJECTIVE 4: Top 10 highest rated books (ratings_count > 1000)
# ---------------------------------------------------------
top_rated = (
    df[df["ratings_count"] > 1000]
    .sort_values("average_rating", ascending=False)
    .head(10)
    .sort_values("average_rating")
)
titles = top_rated["title"].str.slice(0, 35)

plt.figure(figsize=(10, 6))
plt.barh(titles, top_rated["average_rating"], color="seagreen")
plt.xlim(top_rated["average_rating"].min() - 0.1, 5)
for i, v in enumerate(top_rated["average_rating"]):
    plt.text(v + 0.005, i, f"{v:.2f}", va="center")
plt.title("Objective 4: Top 10 Highest Rated Books (1000+ ratings)")
plt.xlabel("Average Rating")
save_show("obj4_top_rated_books.png")

# ---------------------------------------------------------
# OBJECTIVE 5: Page count vs rating (scatter + trend line)
# ---------------------------------------------------------
sample = df[df["num_pages"] < 1500]
x = sample["num_pages"].values
y = sample["average_rating"].values
slope, intercept = np.polyfit(x, y, 1)
corr = np.corrcoef(x, y)[0, 1]

plt.figure(figsize=(9, 5))
plt.scatter(x, y, alpha=0.3, s=10, color="purple")
xs = np.linspace(x.min(), x.max(), 100)
plt.plot(xs, slope * xs + intercept, color="red",
         label=f"Trend line (correlation = {corr:.2f})")
plt.title("Objective 5: Page Count vs Average Rating")
plt.xlabel("Number of Pages")
plt.ylabel("Average Rating")
plt.legend()
save_show("obj5_pages_vs_rating.png")

# ---------------------------------------------------------
# OBJECTIVE 6: Books published per year (trend)
# ---------------------------------------------------------
year_count = (
    df[(df["year"] >= 1950) & (df["year"] <= 2020)]
    .groupby("year")
    .size()
)

plt.figure(figsize=(10, 5))
plt.plot(year_count.index, year_count.values, marker="o",
         markersize=3, color="crimson")
plt.fill_between(year_count.index, year_count.values, alpha=0.2, color="crimson")
peak_year = year_count.idxmax()
plt.annotate(f"Peak: {peak_year}", xy=(peak_year, year_count.max()),
             xytext=(peak_year - 25, year_count.max() * 0.9),
             arrowprops=dict(arrowstyle="->"))
plt.title("Objective 6: Books Published per Year (1950-2020)")
plt.xlabel("Year")
plt.ylabel("Number of Books")
save_show("obj6_yearly_trend.png")

# ---------------------------------------------------------
# OBJECTIVE 7: Top 10 publishers + their average rating
# ---------------------------------------------------------
pub_count = df["publisher"].value_counts().head(10)
pub_rating = df[df["publisher"].isin(pub_count.index)] \
    .groupby("publisher")["average_rating"].mean().reindex(pub_count.index)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].barh(pub_count.index[::-1], pub_count.values[::-1], color="slateblue")
ax[0].set_title("Books Published")
ax[0].set_xlabel("Number of Books")
ax[1].barh(pub_rating.index[::-1], pub_rating.values[::-1], color="darkorange")
ax[1].set_xlim(3.5, 4.2)
ax[1].set_title("Average Rating")
ax[1].set_xlabel("Average Rating")
ax[1].set_yticklabels([])
fig.suptitle("Objective 7: Top 10 Publishers - Volume vs Quality")
save_show("obj7_publishers.png")

# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------
print("\n========== SUMMARY ==========")
print("Total books analysed      :", len(df))
print("Most prolific author      :", top_authors.index[-1])
print("Most common language      :", lang_count.index[0])
print(f"Average rating (mean)     : {mean_r:.2f}")
print(f"Pages vs rating corr      : {corr:.2f}")
print("Peak publication year     :", peak_year)
print("Top publisher             :", pub_count.index[0])