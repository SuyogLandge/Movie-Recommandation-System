import pandas as pd
import ast
import os

# 1. Load CSV files
movies = pd.read_csv("tmdb_5000_movies.csv", encoding="utf-8-sig")
credits = pd.read_csv("archive/tmdb_5000_credits.csv", encoding="utf-8-sig")

# 2. Clean column names
movies.columns = movies.columns.str.strip().str.lower()
credits.columns = credits.columns.str.strip().str.lower()

# 3. Identify movie ID columns
movie_id_col = "id"
credit_id_col = "movie_id" if "movie_id" in credits.columns else "id"

if movie_id_col not in movies.columns:
    raise ValueError(f"Movie ID missing. Available columns: {movies.columns.tolist()}")

if credit_id_col not in credits.columns:
    raise ValueError(f"Credit ID missing. Available columns: {credits.columns.tolist()}")

# 4. Select available credit columns
credit_columns = [credit_id_col]

for col in ["cast", "crew"]:
    if col in credits.columns:
        credit_columns.append(col)

credits = credits[credit_columns].copy()
credits = credits.rename(columns={credit_id_col: "id"})

# Avoid duplicate movie records in credits
credits = credits.drop_duplicates(subset=["id"])

# 5. Merge datasets
movies = movies.merge(
    credits,
    on="id",
    how="left",
    suffixes=("", "_credits")
)

# 6. Extract names from JSON-like columns
def extract_names(value):
    try:
        data = ast.literal_eval(value)
        if isinstance(data, list):
            return " ".join(
                item.get("name", "")
                for item in data
                if isinstance(item, dict)
            )
    except (ValueError, TypeError, SyntaxError):
        pass
    return ""

# 7. Extract top 3 actors
def extract_cast(value):
    try:
        data = ast.literal_eval(value)
        if isinstance(data, list):
            return " ".join(
                item.get("name", "")
                for item in data[:3]
                if isinstance(item, dict)
            )
    except (ValueError, TypeError, SyntaxError):
        pass
    return ""

# 8. Extract director
def extract_director(value):
    try:
        data = ast.literal_eval(value)
        if isinstance(data, list):
            for person in data:
                if isinstance(person, dict) and person.get("job") == "Director":
                    return person.get("name", "")
    except (ValueError, TypeError, SyntaxError):
        pass
    return ""

# 9. Safely handle optional columns
for col in ["genres", "keywords", "overview", "title",
            "release_date", "vote_average", "cast", "crew"]:
    if col not in movies.columns:
        movies[col] = ""

# 10. Extract movie information
movies["genres_text"] = movies["genres"].apply(extract_names)
movies["keywords_text"] = movies["keywords"].apply(extract_names)
movies["cast_text"] = movies["cast"].apply(extract_cast)
movies["director_text"] = movies["crew"].apply(extract_director)

# 11. Create one text document per movie
movies["document"] = (
    movies["title"].fillna("").astype(str) + " " +
    movies["overview"].fillna("").astype(str) + " " +
    movies["genres_text"] + " " +
    movies["keywords_text"] + " " +
    movies["cast_text"] + " " +
    movies["director_text"]
)

# 12. Prepare final dataset
result = movies[
    ["id", "title", "release_date", "vote_average", "document"]
].copy()

result = result.dropna(subset=["title"])
result = result.drop_duplicates(subset=["id"])

# Remove empty movie documents
result["document"] = result["document"].str.strip()
result = result[result["document"] != ""]

# 13. Save output
os.makedirs("data/processed", exist_ok=True)

result.to_csv(
    "data/processed/movies_clean.csv",
    index=False,
    encoding="utf-8"
)

print("\nPreprocessing completed successfully!")
print("Total movies:", len(result))
print("Output: data/processed/movies_clean.csv")
print("Columns:", result.columns.tolist())
