"""Load test for the fire-risk API (Monitoring lecture: Locust).

Pretend users of a fire-agency dashboard: mostly look at the weekly risk map,
sometimes check one cell, and the monitoring tool pings /health.

Run from the project folder (20 users, 2 minutes, results saved in results/):
    locust -f locustfile.py --host http://<EC2-IP>:8000 --headless -u 20 -r 2 -t 2m
           --csv results/load_test --html results/load_test.html
"""
from locust import HttpUser, between, task

EXAMPLE_CELL = {"week_start": "2026-09-07", "province": "Central Kalimantan",
                "features": {"cell_lat": -2.0, "cell_lon": 113.5, "fires": 3,
                             "fires_last_4w": 12, "days_since_rain": 20, "peat_frac": 0.6}}


class FireAgencyUser(HttpUser):
    """One pretend user, waiting 1 to 3 seconds between requests."""
    wait_time = between(1, 3)

    @task(3)
    def weekly_risk_map(self):
        """Most common: open the top-20 riskiest cells for next week."""
        self.client.get("/risk?top=20")

    @task(1)
    def check_one_cell(self):
        """Sometimes: ask the risk for one cell-week."""
        self.client.post("/predict", json=EXAMPLE_CELL)

    @task(1)
    def health_check(self):
        """The uptime monitor checking the service is alive."""
        self.client.get("/health")
