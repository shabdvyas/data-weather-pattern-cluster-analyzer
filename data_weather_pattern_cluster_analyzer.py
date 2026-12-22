"""Cluster daily weather observations into recognisable patterns.

Implements a small deterministic k-means over temperature, humidity,
wind and rainfall, then labels each cluster in plain language.
Standard library only.
"""
import math
import statistics
from dataclasses import dataclass


@dataclass
class WeatherDay:
    date: str
    temp_c: float
    humidity_pct: float
    wind_kmh: float
    rainfall_mm: float

    def features(self):
        return [self.temp_c, self.humidity_pct / 4.0,
                self.wind_kmh, self.rainfall_mm * 1.5]


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def initial_centroids(points, k):
    """Farthest-point seeding keeps the demo deterministic."""
    centroids = [points[0]]
    while len(centroids) < k:
        farthest = max(points, key=lambda p: min(
            distance(p, c) for c in centroids))
        centroids.append(farthest)
    return [list(c) for c in centroids]


def kmeans(days, k=3, max_iterations=50):
    points = [day.features() for day in days]
    centroids = initial_centroids(points, k)
    assignments = [0] * len(days)
    for _ in range(max_iterations):
        new_assignments = [
            min(range(k), key=lambda i: distance(p, centroids[i]))
            for p in points]
        if new_assignments == assignments:
            break
        assignments = new_assignments
        for cluster in range(k):
            members = [points[i] for i in range(len(points))
                       if assignments[i] == cluster]
            if members:
                centroids[cluster] = [
                    statistics.mean(col) for col in zip(*members)]
    return assignments, centroids


def cluster_profile(days, assignments, cluster):
    members = [d for d, a in zip(days, assignments) if a == cluster]
    if not members:
        return None
    return {
        "days": len(members),
        "avg_temp": round(statistics.mean(d.temp_c for d in members), 1),
        "avg_humidity": round(
            statistics.mean(d.humidity_pct for d in members), 1),
        "avg_wind": round(statistics.mean(d.wind_kmh for d in members), 1),
        "avg_rain": round(
            statistics.mean(d.rainfall_mm for d in members), 1),
        "dates": [d.date for d in members],
    }


def label_cluster(profile):
    if profile["avg_rain"] >= 8:
        return "Rainy / monsoon-like"
    if profile["avg_temp"] >= 34 and profile["avg_humidity"] < 45:
        return "Hot and dry"
    if profile["avg_temp"] >= 30 and profile["avg_humidity"] >= 65:
        return "Hot and humid"
    if profile["avg_temp"] <= 18:
        return "Cool and calm"
    if profile["avg_wind"] >= 25:
        return "Windy"
    return "Mild / pleasant"


def within_cluster_spread(days, assignments, centroids):
    total = 0.0
    for day, cluster in zip(days, assignments):
        total += distance(day.features(), centroids[cluster]) ** 2
    return round(total, 1)


def closest_pattern(day, centroids):
    return min(range(len(centroids)),
               key=lambda i: distance(day.features(), centroids[i]))


def main():
    days = [
        WeatherDay("Dec 01", 24, 45, 10, 0), WeatherDay("Dec 02", 23, 42, 12, 0),
        WeatherDay("Dec 03", 36, 30, 14, 0), WeatherDay("Dec 04", 38, 28, 11, 0),
        WeatherDay("Dec 05", 31, 82, 18, 24), WeatherDay("Dec 06", 29, 88, 22, 38),
        WeatherDay("Dec 07", 25, 50, 9, 0), WeatherDay("Dec 08", 37, 33, 16, 0),
        WeatherDay("Dec 09", 30, 85, 20, 19), WeatherDay("Dec 10", 22, 48, 8, 0),
        WeatherDay("Dec 11", 35, 36, 13, 0), WeatherDay("Dec 12", 28, 90, 24, 42),
    ]
    assignments, centroids = kmeans(days, k=3)
    print("Weather Pattern Cluster Analyzer")
    print("=" * 60)
    for cluster in range(3):
        profile = cluster_profile(days, assignments, cluster)
        if not profile:
            continue
        print(f"\nCluster {cluster}: {label_cluster(profile)} "
              f"({profile['days']} days)")
        print(f"  temp={profile['avg_temp']}C "
              f"humidity={profile['avg_humidity']}% "
              f"wind={profile['avg_wind']}km/h "
              f"rain={profile['avg_rain']}mm")
        print("  dates:", ", ".join(profile["dates"]))
    print("\nWithin-cluster spread (lower is tighter):",
          within_cluster_spread(days, assignments, centroids))
    tomorrow = WeatherDay("Dec 13", 33, 80, 19, 15)
    print("Tomorrow's forecast matches cluster:",
          closest_pattern(tomorrow, centroids))


if __name__ == "__main__":
    main()
