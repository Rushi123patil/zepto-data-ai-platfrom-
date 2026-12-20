import re
import sqlite3
import requests
import pandas as pd
from bs4 import BeautifulSoup

BASE_URL = "http://toscrape.com"
GBP_TO_INR_RATE = 105.50
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

TARGET_CATEGORIES = {
    "Travel": "catalogue/category/books/travel_2/index.html",
    "Mystery": "catalogue/category/books/mystery_3/index.html",
    "Historical Fiction": "catalogue/category/books/historical-fiction_4/index.html",
    "Science Fiction": "catalogue/category/books/science-fiction_16/index.html",
}

def scrape_books() -> pd.DataFrame:
    records = []
    for category, rel_url in TARGET_CATEGORIES.items():
        url = BASE_URL + rel_url
        while url:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            for article in soup.select("article.product_pod"):
                title = article.h3.a["title"].strip()
                raw_price = article.select_one("p.price_color").get_text(strip=True)
                rating_classes = article.select_one("p.star-rating")["class"]
                raw_rating = next((c for c in rating_classes if c != "star-rating"), None)
                raw_avail = article.select_one("p.instock.availability").get_text(strip=True)

                records.append({
                    "title": title,
                    "raw_price": raw_price,
                    "raw_rating": raw_rating,
                    "raw_availability": raw_avail,
                    "category": category,
                })

            next_btn = soup.select_one("li.next a")
            if next_btn:
                base_dir = url.rsplit("/", 1)[0]
                url = f"{base_dir}/{next_btn['href']}"
            else:
                url = None

    return pd.DataFrame(records)

def clean_and_enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Clean currency string safely
    df["price_gbp"] = pd.to_numeric(
        df["raw_price"].str.replace(r"[^0-9.]", "", regex=True), errors="coerce"
    )
    # Impute numeric price failures with median if any occur
    if df["price_gbp"].isna().any():
        df["price_gbp"] = df["price_gbp"].fillna(df["price_gbp"].median())

    df["rating"] = df["raw_rating"].map(RATING_MAP)
    df = df.dropna(subset=["title", "rating", "category"]).copy()
    df["rating"] = df["rating"].astype(int)

    df["in_stock"] = df["raw_availability"].str.contains("In stock", case=False, na=False).astype(bool)
    df["price_inr"] = (df["price_gbp"] * GBP_TO_INR_RATE).round(2)

    return df[["title", "price_gbp", "price_inr", "rating", "in_stock", "category"]]

def load_to_sqlite(df: pd.DataFrame, db_path: str = "books_catalog.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()

    cur.executescript("""
        DROP TABLE IF EXISTS books;
        DROP TABLE IF EXISTS categories;

        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT UNIQUE NOT NULL
        );

        CREATE TABLE books (
            book_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            price_gbp REAL NOT NULL,
            price_inr REAL NOT NULL,
            rating INTEGER NOT NULL,
            in_stock INTEGER NOT NULL,
            category_id INTEGER NOT NULL,
            FOREIGN KEY (category_id) REFERENCES categories(category_id)
        );
    """)

    unique_cats = sorted(df["category"].unique())
    cur.executemany("INSERT INTO categories (category_name) VALUES (?)", [(c,) for c in unique_cats])

    cat_map = dict(cur.execute("SELECT category_name, category_id FROM categories").fetchall())
    book_rows = [
        (
            row.title,
            float(row.price_gbp),
            float(row.price_inr),
            int(row.rating),
            int(row.in_stock),
            cat_map[row.category],
        )
        for row in df.itertuples()
    ]
    cur.executemany(
        """INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        book_rows,
    )
    conn.commit()
    conn.close()

def run_queries_and_verify(db_path: str = "books_catalog.db"):
    conn = sqlite3.connect(db_path)

    queries = {
        "Q1_distinct_categories": "SELECT DISTINCT category_name FROM categories ORDER BY category_name;",
        "Q2_high_rated_expensive": """
            SELECT title, price_inr, rating
            FROM books
            WHERE rating >= 4 AND price_gbp BETWEEN 20.0 AND 50.0
            ORDER BY price_inr DESC
            LIMIT 10;
        """,
        "Q3_specific_ratings_in": """
            SELECT title, rating, price_gbp
            FROM books
            WHERE rating IN (1, 5) AND in_stock = 1
            ORDER BY rating DESC, price_gbp ASC
            LIMIT 10;
        """,
        "Q4_category_summary": """
            SELECT c.category_name, COUNT(b.book_id) AS book_count, ROUND(AVG(b.price_inr), 2) AS avg_inr
            FROM books b
            JOIN categories c ON b.category_id = c.category_id
            GROUP BY c.category_name
            ORDER BY avg_inr DESC;
        """,
        "Q5_top_books_join": """
            SELECT b.title, c.category_name, b.rating, b.price_gbp, b.price_inr
            FROM books b
            JOIN categories c ON b.category_id = c.category_id
            WHERE b.in_stock = 1
            ORDER BY b.rating DESC, b.price_gbp ASC
            LIMIT 10;
        """
    }

    for name, sql in queries.items():
        print(f"\n--- {name} ---")
        print(sql.strip())
        res = pd.read_sql(sql, conn)
        print(res.to_string(index=False))

    # Side-by-side verification: pd.read_sql vs pd.merge
    sql_join_df = pd.read_sql(queries["Q5_top_books_join"], conn)

    books_df = pd.read_sql("SELECT * FROM books", conn)
    cats_df = pd.read_sql("SELECT * FROM categories", conn)
    merged_df = (
        books_df[books_df["in_stock"] == 1]
        .merge(cats_df, on="category_id", how="inner")
        .sort_values(by=["rating", "price_gbp"], ascending=[False, True])
        .head(10)[["title", "category_name", "rating", "price_gbp", "price_inr"]]
        .reset_index(drop=True)
    )

    print("\n--- Verification: pd.read_sql vs pd.merge Match ---")
    print("Exact match:", sql_join_df.equals(merged_df))
    conn.close()

if __name__ == "__main__":
    raw_df = scrape_books()
    clean_df = clean_and_enrich(raw_df)
    print(f"Scraped and cleaned {len(clean_df)} books across {clean_df['category'].nunique()} categories.")
    load_to_sqlite(clean_df)
    run_queries_and_verify()
