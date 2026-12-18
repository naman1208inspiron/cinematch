"""Writes a small TMDB-format sample (data/sample/) used by the tests and the quick demo.

Overviews are short summaries written for this project, not copied from TMDB.
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"

FILMS = [
    # id, title, date, rating, votes, popularity, genres, keywords, cast, director, overview
    (1, "Inception", "2010-07-15", 8.1, 13752, 167.6, ["Action", "Science Fiction", "Thriller"],
     ["dream", "subconscious", "heist", "mind"], ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"],
     "Christopher Nolan", "A thief who steals secrets from inside dreams is offered a chance to plant an idea in a target's mind."),
    (2, "Interstellar", "2014-11-05", 8.1, 10867, 724.2, ["Adventure", "Drama", "Science Fiction"],
     ["space travel", "wormhole", "time", "farmer"], ["Matthew McConaughey", "Anne Hathaway", "Jessica Chastain"],
     "Christopher Nolan", "A former pilot joins a mission through a wormhole to find a new home for humanity."),
    (3, "The Dark Knight", "2008-07-16", 8.2, 12002, 187.3, ["Action", "Crime", "Drama", "Thriller"],
     ["superhero", "joker", "vigilante", "gotham"], ["Christian Bale", "Heath Ledger", "Aaron Eckhart"],
     "Christopher Nolan", "Batman faces a criminal mastermind who pushes Gotham into chaos."),
    (4, "The Prestige", "2006-10-17", 8.0, 4391, 49.9, ["Drama", "Mystery", "Thriller"],
     ["magician", "rivalry", "obsession", "illusion"], ["Hugh Jackman", "Christian Bale", "Michael Caine"],
     "Christopher Nolan", "Two rival stage magicians become obsessed with outdoing each other's greatest illusion."),
    (5, "The Matrix", "1999-03-30", 7.9, 8907, 104.3, ["Action", "Science Fiction"],
     ["simulation", "hacker", "artificial intelligence", "dystopia"], ["Keanu Reeves", "Laurence Fishburne", "Carrie-Anne Moss"],
     "Lana Wachowski", "A hacker learns that his world is a simulation run by machines and joins the resistance."),
    (6, "Blade Runner 2049", "2017-10-04", 7.4, 6000, 60.0, ["Science Fiction", "Drama"],
     ["android", "dystopia", "artificial intelligence", "detective"], ["Ryan Gosling", "Harrison Ford", "Ana de Armas"],
     "Denis Villeneuve", "A replicant officer uncovers a secret that could break what is left of society."),
    (7, "Arrival", "2016-11-10", 7.3, 7000, 45.0, ["Drama", "Science Fiction", "Mystery"],
     ["alien", "language", "time", "first contact"], ["Amy Adams", "Jeremy Renner", "Forest Whitaker"],
     "Denis Villeneuve", "A linguist is recruited to communicate with alien visitors before nations turn to war."),
    (8, "Gravity", "2013-09-27", 7.3, 7000, 40.0, ["Science Fiction", "Thriller", "Drama"],
     ["space", "astronaut", "survival", "space station"], ["Sandra Bullock", "George Clooney", "Ed Harris"],
     "Alfonso Cuaron", "Two astronauts are stranded in orbit after debris destroys their shuttle."),
    (9, "The Martian", "2015-09-30", 7.6, 7268, 167.9, ["Drama", "Adventure", "Science Fiction"],
     ["mars", "astronaut", "survival", "botanist"], ["Matt Damon", "Jessica Chastain", "Kristen Wiig"],
     "Ridley Scott", "An astronaut left behind on Mars must grow food and signal Earth to survive."),
    (10, "The Notebook", "2004-06-25", 7.7, 3067, 41.0, ["Romance", "Drama"],
     ["love", "summer", "letters", "memory"], ["Ryan Gosling", "Rachel McAdams", "James Garner"],
     "Nick Cassavetes", "A young couple's summer love is tested by class, war and years of silence."),
    (11, "La La Land", "2016-11-29", 7.9, 4745, 48.0, ["Comedy", "Drama", "Romance", "Music"],
     ["jazz", "musician", "actress", "los angeles"], ["Ryan Gosling", "Emma Stone", "John Legend"],
     "Damien Chazelle", "A jazz pianist and an aspiring actress fall in love while chasing their dreams."),
    (12, "Whiplash", "2014-10-10", 8.3, 4376, 64.3, ["Drama", "Music"],
     ["jazz", "drummer", "music school", "obsession"], ["Miles Teller", "J.K. Simmons", "Melissa Benoist"],
     "Damien Chazelle", "A young drummer is pushed to his limits by a ruthless music teacher."),
    (13, "The Hangover", "2009-06-05", 7.2, 7000, 50.0, ["Comedy"],
     ["bachelor party", "las vegas", "hangover", "friends"], ["Bradley Cooper", "Ed Helms", "Zach Galifianakis"],
     "Todd Phillips", "Three friends wake up after a bachelor party in Las Vegas and cannot find the groom."),
    (14, "Superbad", "2007-08-17", 7.0, 3000, 30.0, ["Comedy"],
     ["high school", "party", "friends", "teenager"], ["Jonah Hill", "Michael Cera", "Christopher Mintz-Plasse"],
     "Greg Mottola", "Two high school friends try to make the most of their last weeks before college."),
    (15, "Toy Story", "1995-10-30", 7.7, 5269, 73.6, ["Animation", "Comedy", "Family"],
     ["toy", "friendship", "rivalry", "boy"], ["Tom Hanks", "Tim Allen", "Don Rickles"],
     "John Lasseter", "A cowboy doll feels threatened when a new space ranger toy becomes the favourite."),
    (16, "Up", "2009-05-13", 7.7, 6000, 60.0, ["Animation", "Comedy", "Family", "Adventure"],
     ["balloon", "old man", "adventure", "south america"], ["Ed Asner", "Jordan Nagai", "Christopher Plummer"],
     "Pete Docter", "An old man ties balloons to his house and flies to South America with a young stowaway."),
]


def to_list(names, start=1):
    return json.dumps([{"id": start + i, "name": n} for i, n in enumerate(names)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    movies, credits = [], []
    for (mid, title, date, rating, votes, pop, genres, kws, cast, director, overview) in FILMS:
        movies.append({"id": mid, "title": title, "overview": overview, "release_date": date,
                       "vote_average": rating, "vote_count": votes, "popularity": pop,
                       "genres": to_list(genres), "keywords": to_list(kws)})
        crew = json.dumps([{"id": 1, "name": director, "job": "Director"}])
        credits.append({"movie_id": mid, "title": title, "cast": to_list(cast), "crew": crew})
    pd.DataFrame(movies).to_csv(OUT / "tmdb_5000_movies.csv", index=False)
    pd.DataFrame(credits).to_csv(OUT / "tmdb_5000_credits.csv", index=False)
    print(f"Wrote {len(movies)} sample movies to {OUT}")


if __name__ == "__main__":
    main()
