"""
SVD-Based Movie Recommender with Cold-Start Onboarding
=======================================================

A practical POC that demonstrates how to onboard a brand-new user (zero history)
into an SVD collaborative-filtering recommender by:

1. Asking preference questions (genres, moods, actors, directors, languages)
2. Presenting popular/representative movies for the user to rate
3. Converting questionnaire answers into synthetic seed ratings
4. Folding the new user into the existing SVD model (fold-in)
5. Generating recommendations
6. Updating the profile as real interactions arrive

Design decisions
----------------
* SVD stays as the core recommender -- no LLM replacement.
* Metadata (genres, actors, etc.) is used *only* to bridge the cold-start gap
  by generating synthetic ratings; the model itself is pure collaborative
  filtering on the user-item matrix.
* The system degrades gracefully: if the user provides very little info, it
  falls back to popularity-based recommendations.

Minimum ratings guideline: 5 explicit ratings give the fold-in enough signal.
Even 3 can work when augmented with synthetic ratings from questionnaire
answers.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1.  Synthetic movie catalogue & existing ratings
# ---------------------------------------------------------------------------
# In production these come from a database; here we generate a small but
# realistic dataset so the POC is fully self-contained.

GENRES = [
    "Action", "Comedy", "Drama", "Sci-Fi", "Horror",
    "Romance", "Thriller", "Animation", "Documentary", "Fantasy",
]
MOODS = ["Feel-good", "Intense", "Thought-provoking", "Light-hearted", "Dark"]
LANGUAGES = ["English", "Spanish", "French", "Korean", "Japanese", "Hindi"]
ACTORS = [
    "Leonardo DiCaprio", "Meryl Streep", "Denzel Washington",
    "Scarlett Johansson", "Tom Hanks", "Cate Blanchett",
    "Robert Downey Jr.", "Viola Davis", "Brad Pitt", "Natalie Portman",
]
DIRECTORS = [
    "Christopher Nolan", "Steven Spielberg", "Martin Scorsese",
    "Greta Gerwig", "Denis Villeneuve", "Bong Joon-ho",
    "Quentin Tarantino", "Kathryn Bigelow", "Wes Anderson", "James Cameron",
]

np.random.seed(42)

NUM_MOVIES = 200
NUM_EXISTING_USERS = 300
RATING_DENSITY = 0.08  # ~8 % of the matrix is filled


def _build_movie_catalogue(n: int = NUM_MOVIES) -> pd.DataFrame:
    """Create a synthetic movie catalogue with metadata."""
    rows = []
    for i in range(n):
        n_genres = np.random.randint(1, 4)
        movie_genres = list(np.random.choice(GENRES, size=n_genres, replace=False))
        rows.append({
            "movie_id": i,
            "title": f"Movie_{i:03d}",
            "genres": movie_genres,
            "mood": np.random.choice(MOODS),
            "language": np.random.choice(LANGUAGES, p=[0.45, 0.12, 0.10, 0.12, 0.11, 0.10]),
            "lead_actor": np.random.choice(ACTORS),
            "director": np.random.choice(DIRECTORS),
            "popularity": round(np.random.beta(2, 5) * 10, 2),  # skewed toward lower
        })
    df = pd.DataFrame(rows)
    # Normalise popularity to 0-1 for weighting later
    df["popularity_norm"] = df["popularity"] / df["popularity"].max()
    return df


def _build_existing_ratings(
    n_users: int = NUM_EXISTING_USERS,
    n_movies: int = NUM_MOVIES,
    density: float = RATING_DENSITY,
) -> np.ndarray:
    """Generate a sparse ratings matrix (n_users x n_movies), values 1-5."""
    mask = np.random.rand(n_users, n_movies) < density
    ratings = np.random.randint(1, 6, size=(n_users, n_movies)).astype(float)
    ratings[~mask] = 0.0
    return ratings


# ---------------------------------------------------------------------------
# 2.  SVD model training
# ---------------------------------------------------------------------------

@dataclass
class SVDModel:
    """Thin wrapper around truncated SVD on the user-item matrix."""

    k: int = 50  # number of latent factors
    U: Optional[np.ndarray] = None   # (n_users, k)
    sigma: Optional[np.ndarray] = None  # (k,)
    Vt: Optional[np.ndarray] = None  # (k, n_movies)
    user_means: Optional[np.ndarray] = None  # per-user rating mean (for centering)
    ratings_matrix: Optional[np.ndarray] = None  # original dense matrix kept for updates

    def fit(self, ratings: np.ndarray) -> "SVDModel":
        """
        Train SVD on the ratings matrix.

        We mean-center each user's ratings (only over their non-zero entries)
        before decomposition, which is standard practice.
        """
        self.ratings_matrix = ratings.copy()
        n_users, n_movies = ratings.shape
        self.k = min(self.k, min(n_users, n_movies) - 1)

        # Compute per-user means (ignoring zeros = missing)
        self.user_means = np.zeros(n_users)
        centered = ratings.copy()
        for u in range(n_users):
            rated = ratings[u] != 0
            if rated.any():
                self.user_means[u] = ratings[u, rated].mean()
                centered[u, rated] -= self.user_means[u]

        sparse_centered = csr_matrix(centered)
        self.U, self.sigma, self.Vt = svds(sparse_centered, k=self.k)

        # svds returns singular values in ascending order -- reverse
        idx = np.argsort(-self.sigma)
        self.sigma = self.sigma[idx]
        self.U = self.U[:, idx]
        self.Vt = self.Vt[idx, :]

        return self

    def predict_existing_user(self, user_idx: int) -> np.ndarray:
        """Return predicted ratings for an existing user (all movies)."""
        pred = self.user_means[user_idx] + self.U[user_idx] @ np.diag(self.sigma) @ self.Vt
        return np.clip(pred, 1, 5)

    # --- Fold-in for new users -------------------------------------------

    def fold_in_new_user(
        self,
        new_ratings: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """
        Project a new user's rating vector into the existing latent space
        *without* re-training the full SVD.

        Parameters
        ----------
        new_ratings : array of shape (n_movies,)
            The new user's ratings (0 = missing).

        Returns
        -------
        user_embedding : array of shape (k,)
        user_mean : float
        """
        rated_mask = new_ratings != 0
        if not rated_mask.any():
            raise ValueError("Cannot fold in a user with zero ratings")

        user_mean = new_ratings[rated_mask].mean()
        centered = new_ratings.copy()
        centered[rated_mask] -= user_mean

        # Fold-in formula: u_new = R_new * V^T_inv_sigma
        # V^T is (k, n_movies) -> V is (n_movies, k)
        V = self.Vt.T  # (n_movies, k)
        sigma_inv = np.diag(1.0 / self.sigma)  # (k, k)

        user_embedding = centered @ V @ sigma_inv  # (k,)
        return user_embedding, user_mean

    def predict_new_user(
        self,
        user_embedding: np.ndarray,
        user_mean: float,
    ) -> np.ndarray:
        """Predict ratings for a folded-in new user."""
        pred = user_mean + user_embedding @ np.diag(self.sigma) @ self.Vt
        return np.clip(pred, 1, 5)


# ---------------------------------------------------------------------------
# 3.  Onboarding questionnaire & seed-rating builder
# ---------------------------------------------------------------------------

# Best questions to ask (ordered by information value):
#
# 1. "Which genres do you enjoy?"         -- high signal, easy to answer
# 2. "What mood are you in?"              -- helps disambiguate within genre
# 3. "Any favourite actors?"              -- strong affinity signal
# 4. "Any favourite directors?"           -- strong affinity signal
# 5. "Preferred language?"                -- hard filter
# 6. "Pick movies you've seen"            -- direct signal
# 7. "Rate the movies you picked"         -- strongest signal (explicit)

ONBOARDING_QUESTIONS = [
    {
        "key": "genres",
        "question": "Which genres do you enjoy? (pick 1-3)",
        "options": GENRES,
        "type": "multi_select",
        "max_select": 3,
    },
    {
        "key": "mood",
        "question": "What kind of mood are you looking for?",
        "options": MOODS,
        "type": "single_select",
    },
    {
        "key": "actors",
        "question": "Any favourite actors? (optional, pick up to 3)",
        "options": ACTORS,
        "type": "multi_select",
        "max_select": 3,
    },
    {
        "key": "directors",
        "question": "Any favourite directors? (optional, pick up to 2)",
        "options": DIRECTORS,
        "type": "multi_select",
        "max_select": 2,
    },
    {
        "key": "language",
        "question": "Preferred language?",
        "options": LANGUAGES,
        "type": "single_select",
    },
]

# Weights controlling how strongly each preference dimension influences
# synthetic ratings.  Tuned for the "just enough signal" sweet spot.
PREFERENCE_WEIGHTS = {
    "genre_match": 0.8,    # per matching genre
    "mood_match": 0.5,
    "actor_match": 0.6,
    "director_match": 0.7,
    "language_match": 0.3,
}

# Minimum explicit ratings we want before fold-in
MIN_EXPLICIT_RATINGS = 5
# How many synthetic ratings to generate from questionnaire answers
MAX_SYNTHETIC_RATINGS = 30


@dataclass
class UserPreferences:
    """Collected onboarding answers for a new user."""
    genres: list[str] = field(default_factory=list)
    mood: str = ""
    actors: list[str] = field(default_factory=list)
    directors: list[str] = field(default_factory=list)
    language: str = ""
    selected_movies: dict[int, float] = field(default_factory=dict)  # movie_id -> rating


def compute_affinity_scores(
    prefs: UserPreferences,
    catalogue: pd.DataFrame,
) -> np.ndarray:
    """
    Score every movie by how well it matches the user's stated preferences.

    Returns an array of shape (n_movies,) with values roughly in [0, 5].
    These scores are NOT final ratings -- they are *affinity signals* that
    will be converted to synthetic ratings.
    """
    n = len(catalogue)
    scores = np.zeros(n)

    for idx, row in catalogue.iterrows():
        s = 0.0
        # Genre overlap
        if prefs.genres:
            overlap = len(set(row["genres"]) & set(prefs.genres))
            s += PREFERENCE_WEIGHTS["genre_match"] * overlap

        # Mood match
        if prefs.mood and row["mood"] == prefs.mood:
            s += PREFERENCE_WEIGHTS["mood_match"]

        # Actor match
        if prefs.actors and row["lead_actor"] in prefs.actors:
            s += PREFERENCE_WEIGHTS["actor_match"]

        # Director match
        if prefs.directors and row["director"] in prefs.directors:
            s += PREFERENCE_WEIGHTS["director_match"]

        # Language match
        if prefs.language and row["language"] == prefs.language:
            s += PREFERENCE_WEIGHTS["language_match"]

        scores[idx] = s

    return scores


def build_seed_ratings(
    prefs: UserPreferences,
    catalogue: pd.DataFrame,
    n_movies: int = NUM_MOVIES,
    max_synthetic: int = MAX_SYNTHETIC_RATINGS,
) -> np.ndarray:
    """
    Combine explicit ratings + synthetic ratings into a single rating vector
    for the new user.

    Strategy
    --------
    1. Start with a zero vector (all missing).
    2. Fill in explicit ratings the user gave during onboarding.
    3. Compute affinity scores from questionnaire answers.
    4. Convert the top-N affinity scores into synthetic ratings (3.0-4.5 range)
       -- we deliberately keep synthetic ratings moderate to avoid over-
       committing to metadata-only signals.
    5. If we still have fewer than MIN_EXPLICIT_RATINGS total non-zero entries,
       add the most popular movies at a neutral rating (3.0) as a popularity
       fallback.

    The result is a rating vector suitable for SVD fold-in.
    """
    ratings = np.zeros(n_movies)

    # --- Step 1: explicit ratings -----------------------------------------
    for mid, rating in prefs.selected_movies.items():
        if 0 <= mid < n_movies:
            ratings[mid] = rating

    # --- Step 2: synthetic ratings from affinity --------------------------
    affinity = compute_affinity_scores(prefs, catalogue)

    # Exclude movies the user already rated explicitly
    already_rated = set(prefs.selected_movies.keys())
    candidate_mask = np.ones(n_movies, dtype=bool)
    for mid in already_rated:
        if 0 <= mid < n_movies:
            candidate_mask[mid] = False

    # Pick top-scoring candidates
    candidate_scores = affinity.copy()
    candidate_scores[~candidate_mask] = -1
    top_indices = np.argsort(-candidate_scores)[:max_synthetic]

    for mid in top_indices:
        if candidate_scores[mid] <= 0:
            break
        # Map affinity (roughly 0-3) to a moderate rating range [3.0, 4.5]
        synthetic_rating = 3.0 + min(candidate_scores[mid], 3.0) * 0.5
        ratings[mid] = round(synthetic_rating, 1)

    # --- Step 3: popularity fallback --------------------------------------
    total_rated = np.count_nonzero(ratings)
    if total_rated < MIN_EXPLICIT_RATINGS:
        popularity_order = catalogue.sort_values("popularity", ascending=False).index
        for mid in popularity_order:
            if ratings[mid] == 0:
                ratings[mid] = 3.0  # neutral rating
                total_rated += 1
            if total_rated >= MIN_EXPLICIT_RATINGS:
                break

    return ratings


# ---------------------------------------------------------------------------
# 4.  Recommendation generation
# ---------------------------------------------------------------------------

def recommend_for_new_user(
    model: SVDModel,
    new_ratings: np.ndarray,
    catalogue: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Generate top-N recommendations for a new user after onboarding.

    Steps:
      1. Fold the new user's seed ratings into the SVD latent space.
      2. Predict ratings for all movies.
      3. Exclude movies the user has already rated/seen.
      4. Return the top-N by predicted rating.
    """
    user_emb, user_mean = model.fold_in_new_user(new_ratings)
    predicted = model.predict_new_user(user_emb, user_mean)

    already_rated = np.where(new_ratings != 0)[0]
    predicted[already_rated] = -np.inf  # exclude seen movies

    top_idx = np.argsort(-predicted)[:top_n]
    results = catalogue.loc[top_idx, ["movie_id", "title", "genres", "mood", "language"]].copy()
    results["predicted_rating"] = predicted[top_idx].round(2)
    return results.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5.  Profile update strategy
# ---------------------------------------------------------------------------

def update_user_profile(
    model: SVDModel,
    current_ratings: np.ndarray,
    new_movie_id: int,
    new_rating: float,
    decay_synthetic: float = 0.9,
) -> np.ndarray:
    """
    Update the user's rating vector after a new real interaction.

    Strategy:
    - Add the new explicit rating.
    - Optionally decay synthetic ratings so that real data gradually
      dominates.  In practice you'd track which entries are synthetic vs
      real; here we apply a mild decay to *all* existing entries as a
      simplified approach.

    After calling this, re-run fold_in_new_user + predict_new_user to
    refresh recommendations.

    In production, once the user has enough real ratings (e.g. 20+), you
    would re-train the full SVD periodically to incorporate them as a
    first-class row in the matrix.
    """
    updated = current_ratings.copy()
    updated[new_movie_id] = new_rating

    # Mild decay on all other entries (simulates increasing confidence in
    # real ratings over synthetic ones).  Real ratings are re-written at
    # full strength each time.
    mask = np.arange(len(updated)) != new_movie_id
    rated_mask = (updated != 0) & mask
    # Shift synthetic ratings slightly toward neutral (3.0)
    updated[rated_mask] = 3.0 + decay_synthetic * (updated[rated_mask] - 3.0)
    # Re-set all known explicit ratings at full value
    updated[new_movie_id] = new_rating

    return updated


# ---------------------------------------------------------------------------
# 6.  Interactive onboarding simulation (CLI)
# ---------------------------------------------------------------------------

def _present_movies_for_selection(catalogue: pd.DataFrame, prefs: UserPreferences, n: int = 15):
    """
    Choose representative movies to show the user for rating.

    Strategy: mix of popular movies + movies matching stated preferences so
    the user is likely to recognize some *and* the ratings carry signal.
    """
    affinity = compute_affinity_scores(prefs, catalogue)
    combined = 0.6 * affinity / (affinity.max() + 1e-9) + 0.4 * catalogue["popularity_norm"].values
    top_idx = np.argsort(-combined)[:n]
    return catalogue.loc[top_idx]


def interactive_onboarding(catalogue: pd.DataFrame) -> UserPreferences:
    """Run the CLI onboarding flow and return collected preferences."""
    prefs = UserPreferences()
    print("\n" + "=" * 60)
    print("  Welcome!  Let's set up your movie profile.")
    print("=" * 60 + "\n")

    # --- Questionnaire ----------------------------------------------------
    for q in ONBOARDING_QUESTIONS:
        print(f"\n{q['question']}")
        for i, opt in enumerate(q["options"], 1):
            print(f"  {i}. {opt}")

        if q["type"] == "multi_select":
            raw = input(f"Enter numbers separated by commas (or press Enter to skip): ").strip()
            if raw:
                indices = [int(x.strip()) - 1 for x in raw.split(",") if x.strip().isdigit()]
                max_sel = q.get("max_select", len(q["options"]))
                chosen = [q["options"][i] for i in indices if 0 <= i < len(q["options"])][:max_sel]
                setattr(prefs, q["key"], chosen)
        else:
            raw = input("Enter number (or press Enter to skip): ").strip()
            if raw and raw.isdigit():
                idx = int(raw) - 1
                if 0 <= idx < len(q["options"]):
                    setattr(prefs, q["key"], q["options"][idx])

    # --- Movie selection & rating ----------------------------------------
    print("\n--- Now let's rate a few movies ---")
    candidates = _present_movies_for_selection(catalogue, prefs)

    print("\nHere are some movies you might know:\n")
    for i, (_, row) in enumerate(candidates.iterrows(), 1):
        genres_str = ", ".join(row["genres"])
        print(f"  {i:2d}. {row['title']}  [{genres_str}]  ({row['language']})")

    print("\nFor each movie you've seen, enter a rating 1-5 (or press Enter to skip).\n")
    movie_rows = list(candidates.iterrows())
    for i, (_, row) in enumerate(movie_rows, 1):
        raw = input(f"  {row['title']}: ").strip()
        if raw and raw.replace(".", "").isdigit():
            rating = max(1.0, min(5.0, float(raw)))
            prefs.selected_movies[row["movie_id"]] = rating

    n_rated = len(prefs.selected_movies)
    print(f"\nYou rated {n_rated} movie(s).")
    if n_rated < MIN_EXPLICIT_RATINGS:
        print(f"(We recommend at least {MIN_EXPLICIT_RATINGS} ratings for best results; "
              f"we'll fill in the gaps with your preferences.)")

    return prefs


# ---------------------------------------------------------------------------
# 7.  Non-interactive demo (for automated testing / CI)
# ---------------------------------------------------------------------------

def demo_onboarding(catalogue: pd.DataFrame) -> UserPreferences:
    """Simulated onboarding -- no stdin required."""
    prefs = UserPreferences(
        genres=["Sci-Fi", "Thriller"],
        mood="Intense",
        actors=["Leonardo DiCaprio", "Scarlett Johansson"],
        directors=["Christopher Nolan"],
        language="English",
    )
    # Simulate the user rating 4 movies they recognised
    sci_fi_movies = catalogue[catalogue["genres"].apply(lambda g: "Sci-Fi" in g)].head(6)
    for i, (_, row) in enumerate(sci_fi_movies.iterrows()):
        if i >= 4:
            break
        prefs.selected_movies[row["movie_id"]] = np.random.choice([3.0, 4.0, 4.5, 5.0])
    return prefs


# ---------------------------------------------------------------------------
# 8.  Main: end-to-end pipeline
# ---------------------------------------------------------------------------

def main(interactive: bool = False):
    print("=" * 60)
    print(" SVD Cold-Start Onboarding POC")
    print("=" * 60)

    # --- Build data -------------------------------------------------------
    print("\n[1/6] Building movie catalogue and existing ratings ...")
    catalogue = _build_movie_catalogue()
    existing_ratings = _build_existing_ratings()
    print(f"      Catalogue: {len(catalogue)} movies")
    print(f"      Existing users: {existing_ratings.shape[0]}")
    print(f"      Rating density: {(existing_ratings != 0).mean():.1%}")

    # --- Train SVD --------------------------------------------------------
    print("\n[2/6] Training SVD model (k=50) ...")
    model = SVDModel(k=50)
    model.fit(existing_ratings)
    print(f"      Latent factors: {model.k}")
    print(f"      Sigma range: [{model.sigma.min():.2f}, {model.sigma.max():.2f}]")

    # --- Onboarding -------------------------------------------------------
    print("\n[3/6] Onboarding new user ...")
    if interactive:
        prefs = interactive_onboarding(catalogue)
    else:
        prefs = demo_onboarding(catalogue)
        print(f"      Genres: {prefs.genres}")
        print(f"      Mood: {prefs.mood}")
        print(f"      Actors: {prefs.actors}")
        print(f"      Directors: {prefs.directors}")
        print(f"      Language: {prefs.language}")
        print(f"      Explicit ratings: {len(prefs.selected_movies)} movies")

    # --- Build seed ratings -----------------------------------------------
    print("\n[4/6] Building seed ratings from onboarding data ...")
    seed_ratings = build_seed_ratings(prefs, catalogue)
    n_explicit = len(prefs.selected_movies)
    n_synthetic = int(np.count_nonzero(seed_ratings)) - n_explicit
    print(f"      Explicit ratings: {n_explicit}")
    print(f"      Synthetic ratings (from preferences): {n_synthetic}")
    print(f"      Total non-zero entries: {int(np.count_nonzero(seed_ratings))}")

    # --- Generate recommendations ----------------------------------------
    print("\n[5/6] Generating recommendations ...")
    recs = recommend_for_new_user(model, seed_ratings, catalogue, top_n=10)
    print("\n      Top-10 Recommended Movies:")
    print("      " + "-" * 55)
    for _, row in recs.iterrows():
        genres_str = ", ".join(row["genres"])
        print(f"      {row['predicted_rating']:.2f}  {row['title']:12s}  "
              f"[{genres_str}]  ({row['language']})")

    # --- Simulate profile update ------------------------------------------
    print("\n[6/6] Simulating profile update after real interaction ...")
    # User watches and rates a new movie
    unwatched = np.where(seed_ratings == 0)[0]
    new_movie = unwatched[0] if len(unwatched) > 0 else 0
    new_rating = 5.0
    print(f"      User rates {catalogue.loc[new_movie, 'title']} = {new_rating}")

    updated_ratings = update_user_profile(model, seed_ratings, new_movie, new_rating)
    recs_updated = recommend_for_new_user(model, updated_ratings, catalogue, top_n=5)
    print("\n      Updated Top-5 after new rating:")
    print("      " + "-" * 55)
    for _, row in recs_updated.iterrows():
        genres_str = ", ".join(row["genres"])
        print(f"      {row['predicted_rating']:.2f}  {row['title']:12s}  "
              f"[{genres_str}]  ({row['language']})")

    # --- Summary ----------------------------------------------------------
    print("\n" + "=" * 60)
    print(" Design Summary")
    print("=" * 60)
    print("""
Cold-Start Onboarding Design for SVD Recommender
-------------------------------------------------

Onboarding questions (in order of information value):
  1. Preferred genres (1-3)     -- high signal, easy to answer
  2. Current mood               -- disambiguates within genre
  3. Favourite actors (0-3)     -- strong affinity
  4. Favourite directors (0-2)  -- strong affinity
  5. Preferred language          -- hard filter

Minimum ratings: 5 explicit movie ratings recommended.
  Even 3 work when supplemented with synthetic ratings from
  questionnaire answers.

How questionnaire answers become model input:
  - Each movie is scored by how well it matches the user's
    stated preferences (genre overlap, mood, actor, director,
    language) using weighted affinity scoring.
  - Top-N highest-affinity movies receive synthetic ratings
    in the range [3.0, 4.5] -- moderate to avoid over-fitting
    to metadata.
  - Explicit ratings override synthetic ones.
  - If total non-zero entries < 5, popular movies are added at
    a neutral 3.0 rating (popularity fallback).

How the new user enters the SVD model:
  - Fold-in projection: u_new = R_centered * V * Sigma^{-1}
  - No full re-training required.
  - Predictions: R_hat = user_mean + u_new * Sigma * V^T

Profile update strategy:
  - New explicit ratings are added immediately.
  - Synthetic ratings decay toward neutral (3.0) over time so
    real behaviour gradually dominates.
  - Once ~20+ real ratings exist, include user in full SVD
    re-training.

Limitations & trade-offs:
  - Synthetic ratings are metadata-based, not collaborative --
    they can only approximate taste, not capture subtle
    preference patterns.
  - Fold-in is an approximation; it's less accurate than full
    re-training but much cheaper.
  - Popularity fallback is a lowest-common-denominator signal.
  - The decay heuristic is simple; in production, track
    synthetic vs real ratings explicitly.
  - Genre/actor/director metadata quality directly affects
    cold-start quality.
""")


if __name__ == "__main__":
    import sys
    interactive = "--interactive" in sys.argv
    main(interactive=interactive)
