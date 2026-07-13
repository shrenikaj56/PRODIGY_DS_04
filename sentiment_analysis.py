import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
# Create Images Folder
os.makedirs("images", exist_ok=True)
# Load Datasets
train_df = pd.read_csv(
    "twitter_training.csv",
    header=None,
    names=["ID", "Entity", "Sentiment", "Tweet"]
)

validation_df = pd.read_csv(
    "twitter_validation.csv",
    header=None,
    names=["ID", "Entity", "Sentiment", "Tweet"]
)

# Combine datasets
df = pd.concat([train_df, validation_df], ignore_index=True)

# Data Cleaning
print("Initial Dataset Shape:", df.shape)
# Remove missing tweets
df.dropna(subset=["Tweet"], inplace=True)
# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("Final Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# Sentiment Distribution

plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Sentiment",
    order=df["Sentiment"].value_counts().index
)

plt.title("Distribution of Sentiments")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()

plt.savefig(
    "images/sentiment_distribution.png",
    bbox_inches="tight"
)

plt.show()
plt.close()

# Sentiment Percentage Pie Chart
sentiment_counts = df["Sentiment"].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sentiment Percentage Distribution")
plt.axis("equal")

plt.savefig(
    "images/sentiment_pie_chart.png",
    bbox_inches="tight"
)

plt.show()
plt.close()

# Top 10 Most Discussed Entities
top_entities = df["Entity"].value_counts().head(10)
plt.figure(figsize=(10, 6))
sns.barplot(
    x=top_entities.values,
    y=top_entities.index
)

plt.title("Top 10 Most Discussed Brands/Topics")
plt.xlabel("Number of Mentions")
plt.ylabel("Entity")
plt.tight_layout()
plt.savefig(
    "images/top_10_entities.png",
    bbox_inches="tight"
)

plt.show()
plt.close()
# Sentiment Distribution for Top Entities
top_entity_names = top_entities.index

filtered_df = df[df["Entity"].isin(top_entity_names)]

plt.figure(figsize=(12, 7))

sns.countplot(
    data=filtered_df,
    y="Entity",
    hue="Sentiment"
)

plt.title("Sentiment Distribution Across Top Entities")
plt.xlabel("Count")
plt.ylabel("Entity")
plt.tight_layout()

plt.savefig(
    "images/entity_sentiment_analysis.png",
    bbox_inches="tight"
)

plt.show()
plt.close()

# Positive Tweets Word Cloud
positive_text = " ".join(
    df[df["Sentiment"] == "Positive"]["Tweet"].astype(str)
)

positive_wc = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(positive_text)

plt.figure(figsize=(12, 6))

plt.imshow(
    positive_wc,
    interpolation="bilinear"
)

plt.axis("off")
plt.title("Positive Tweets Word Cloud")

plt.savefig(
    "images/positive_wordcloud.png",
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nAnalysis Completed Successfully!")
print("\nSaved Files:")

print("images/sentiment_distribution.png")
print("images/sentiment_pie_chart.png")
print("images/top_10_entities.png")
print("images/entity_sentiment_analysis.png")
print("images/positive_wordcloud.png")